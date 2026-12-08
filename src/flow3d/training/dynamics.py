"""Fit and freely roll out the conditioned, deterministic Clean/Query model on frozen latents."""
from __future__ import annotations

from time import monotonic
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.conditions import ConditionEncoder
from flow3d.models.dynamics import CleanQueryModeRes, validate_increment_factor
from flow3d.training.forecast import _sequence


class ConditionedForecaster(nn.Module):
    def __init__(self, channels, history_length=4, width=64, num_heads=4, *,
                 increment_factor=1.0, patch_size=1, spatiotemporal_depth=1, ffn_dim=None,
                 update_rule="mode_res"):
        super().__init__()
        if not 1 <= history_length <= 4:
            raise ValueError("Clean/Query supports a history of one to four frames")
        if update_rule not in ("mode_res", "latent_rate", "direct_lead"):
            raise ValueError("Clean/Query update_rule must be mode_res, latent_rate or direct_lead")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.increment_factor = validate_increment_factor(increment_factor)
        self.update_rule = update_rule
        self.conditions = ConditionEncoder(dim=256)
        self.dynamics = CleanQueryModeRes(channels=channels, history_length=history_length,
                                          width=width, num_heads=num_heads, condition_dim=256, patch_size=patch_size,
                                          spatiotemporal_depth=spatiotemporal_depth, ffn_dim=ffn_dim)
        if update_rule == "direct_lead":
            self.lead_embedding = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, z, b, conditions, origin_times_s, horizon, *, mixed_precision=False, increment_factor=None,
                detach_feedback=False, predict_background: bool = True, feedback_background=None, lead_steps=None):
        """Predict at a fixed issue time with rolling or direct time-conditioned queries."""
        if horizon < 1 or z.size(1) > self.history_length:
            raise ValueError("expected a positive horizon and a supported history length")
        if self.update_rule == "direct_lead":
            if feedback_background is not None:
                raise ValueError("Direct lead forecasts only condition on observed history")
            return self._direct_forecast(z, b, conditions, origin_times_s, horizon, lead_steps,
                                         mixed_precision=mixed_precision, predict_background=predict_background)
        if lead_steps is not None:
            raise ValueError("Explicit forecast leads require the direct lead model")
        if feedback_background is not None and (
            predict_background or feedback_background.shape != (z.size(0), horizon, b.size(-1))
        ):
            raise ValueError("Observed background feedback requires latent-only rollout and b[B,H,6]")
        factor = self.increment_factor if increment_factor is None else validate_increment_factor(increment_factor)
        dt = z.new_tensor([condition_cadence(row, "dt_ctu", required=True) for row in conditions])
        cadence_s = [condition_cadence(row, "dt_phys_s", required=True) for row in conditions]
        forecasts, statistics = [], []
        for lead in range(1, horizon + 1):
            times = [origin + lead * step for origin, step in zip(origin_times_s, cadence_s, strict=True)]
            lead_factor = 1.0 if lead == 1 else factor
            if self.update_rule == "latent_rate":
                lead_factor = 0.0
            with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                tokens = self.conditions(conditions, z, b, origin_times_s=origin_times_s, target_times_s=times)
                next_z, next_b = self.dynamics(z, b, tokens, dt, increment_factor=lead_factor,
                                               predict_background=predict_background)
            next_z = next_z.float()
            forecasts.append(next_z)
            if feedback_background is not None:
                next_b = feedback_background[:, lead - 1]
            elif next_b is None:
                next_b = b[:, -1]
            else:
                next_b = next_b.float()
                statistics.append(next_b)
            feedback_z = next_z.detach() if detach_feedback else next_z
            feedback_b = next_b.detach() if detach_feedback else next_b
            z = torch.cat((z, feedback_z[:, None]), dim=1)[:, -self.history_length:]
            b = torch.cat((b, feedback_b[:, None]), dim=1)[:, -self.history_length:]
        return torch.stack(forecasts, dim=1), torch.stack(statistics, dim=1) if predict_background else None

    def _direct_forecast(self, z, b, conditions, origin_times_s, horizon, lead_steps, *,
                         mixed_precision, predict_background):
        if lead_steps is None:
            lead_steps = torch.arange(1, horizon + 1).expand(z.size(0), -1)
        if (lead_steps.shape != (z.size(0), horizon) or lead_steps.dtype not in (torch.int32, torch.int64)
                or not (lead_steps > 0).all()):
            raise ValueError("Direct lead steps must be positive integers with shape [B, requested targets]")
        dt_ctu = [condition_cadence(row, "dt_ctu", required=True) for row in conditions]
        dt_s = [condition_cadence(row, "dt_phys_s", required=True) for row in conditions]
        lead_columns = lead_steps.transpose(0, 1).tolist()
        last = z[:, -1]
        forecasts = []
        with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            clean = self.dynamics.clean_tokens(z)
            history_kv = self.dynamics.memory_kv(clean.flatten(1, 2))
            for leads in lead_columns:
                times = [t + k * dt for t, k, dt in zip(origin_times_s, leads, dt_s, strict=True)]
                elapsed = torch.tensor([[k * dt] for k, dt in zip(leads, dt_ctu, strict=True)],
                                       device=z.device, dtype=torch.float32)
                tokens = self.conditions(conditions, z, b, origin_times_s=origin_times_s, target_times_s=times)
                query = self.dynamics.query_tokens(clean, tokens, history_kv=history_kv,
                                                   lead_embedding=self.lead_embedding(elapsed.log1p()))
                delta = self.dynamics.predict_latent_rate(query, last)
                forecasts.append(last.float() + delta.float())
        persisted_b = b[:, -1:].expand(-1, horizon, -1) if predict_background else None
        return torch.stack(forecasts, dim=1), persisted_b


def train_conditioned(train_sequences, *, history_length, rollout_steps, epochs, learning_rate, batch_size,
                      seed, device, width=64, increment_factor=1.0, patch_size=1):
    if min(history_length, rollout_steps, epochs, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("positive history, rollout steps, epochs, batch size, and learning rate are required")
    device = torch.device(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    segments, windows = [], []
    length = history_length + rollout_steps
    for row in train_sequences:
        if row["split"] != "train" or any(frame["split"] != "train" for frame in row["frames"]):
            raise ValueError("conditioned dynamics accepts train segments only")
        z, b = _sequence(row["z_clean"], row["b"])
        if (b[:, 4:] <= 0).any() or len(row["time_physical_s"]) != len(z):
            raise ValueError("invalid training scales or time axis")
        windows.extend((len(segments), i) for i in range(len(z) - length + 1))
        segments.append((z, b, row["conditions"], row["time_physical_s"]))
    if not windows:
        raise ValueError("no contiguous train window is long enough")
    model = ConditionedForecaster(segments[0][0].size(1), history_length, width,
                                  increment_factor=increment_factor, patch_size=patch_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    effective_lengths = sorted({1, min(2, history_length), history_length})
    epoch_history = []
    sdpa_operators = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(epochs):
        started = monotonic()
        order = torch.randperm(len(windows), generator=generator).tolist()
        total_z = total_b = 0.
        for offset in range(0, len(order), batch_size):
            selected = [windows[i] for i in order[offset:offset + batch_size]]
            z = torch.stack([segments[s][0][i:i + length] for s, i in selected]).to(device)
            b = torch.stack([segments[s][1][i:i + length] for s, i in selected]).to(device)
            rows = [segments[s][2] for s, _ in selected]
            origins = [float(segments[s][3][i + history_length - 1]) for s, i in selected]
            active = effective_lengths[int(torch.randint(len(effective_lengths), (), generator=generator))]
            history = slice(history_length - active, history_length)
            context = z[:, history] + 0.01 * torch.randn_like(z[:, history])
            # Capture dispatch names from the first real training batch (CPU operator events
            # include ATen's concrete CUDA SDPA backend without recording GPU tensor data).
            trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if epoch == 0 and offset == 0 else None
            with trace if trace is not None else nullcontext():
                pred, stats = model(context, b[:, history], rows, origins, rollout_steps, mixed_precision=mixed_precision)
            if trace is not None:
                sdpa_operators = sorted(event.key for event in trace.key_averages() if "_scaled_dot_product_" in event.key)
            # Put errors in SI means and scales on comparable units using only the last observation.
            sigma_u, sigma_p = b[:, history_length - 1, 4:6].clamp_min(1e-6).unbind(-1)
            scale = torch.stack((sigma_u, sigma_u, sigma_u, sigma_p, sigma_u, sigma_p), -1)
            loss_z = F.mse_loss(pred, z[:, history_length:])
            loss_b = ((stats - b[:, history_length:]) / scale[:, None]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (loss_z + loss_b).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_z += float(loss_z.detach()) * len(selected)
            total_b += float(loss_b.detach()) * len(selected)
        epoch_history.append({"epoch": epoch+1, "latent_mse": total_z/len(windows),
                              "scaled_b_mse": total_b/len(windows), "seconds": monotonic()-started})
        print(f"Conditioned epoch {epoch+1}/{epochs}: {epoch_history[-1]}", flush=True)
    return model.eval(), {
        "model": "clean_query_mode_res", "model_width": width, "condition_width": 256,
        "num_heads": model.num_heads, "history_length": history_length, "rollout_steps": rollout_steps,
        "increment_factor": model.increment_factor,
        **({"patch_size": patch_size} if patch_size != 1 else {}),
        "epochs": epochs, "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
        "train_segments": len(segments), "train_windows": len(windows), "history": epoch_history,
        "b_rule": "learned_history_only", "context_noise_std": 0.01, "effective_history_lengths": effective_lengths,
        "training_precision": "bf16_autocast" if mixed_precision else "float32",
        "first_batch_sdpa_operators": sdpa_operators,
        "peak_training_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
