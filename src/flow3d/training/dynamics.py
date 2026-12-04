"""Fit and freely roll out the conditioned, deterministic Clean/Query model on frozen latents."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import math
from time import monotonic

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.conditions import ConditionEncoder
from flow3d.models.dynamics import CleanQueryModeRes, validate_increment_factor
from flow3d.training.forecast import (
    _compute_latent_near_wall_weights,
    _resolve_rollout_curriculum,
    _sequence,
    _weighted_latent_mse,
)


class ConditionedForecaster(nn.Module):
    def __init__(
        self,
        channels,
        history_length=4,
        width=64,
        num_heads=4,
        *,
        increment_factor=1.0,
        dt_normalized_momentum: bool = False,
        damping_alpha: float = 0.5,
        streamwise_conv: bool = False,
        b_conditioned_delta: bool = False,
        anti_shortcut: bool = False,
        history_regime_dropout: float = 0.0,
    ):
        super().__init__()
        if not 1 <= history_length <= 4:
            raise ValueError("Clean/Query supports a history of one to four frames")
        if not math.isfinite(history_regime_dropout) or not (0.0 <= history_regime_dropout < 1.0):
            raise ValueError("history_regime_dropout must be in [0, 1)")
        if dt_normalized_momentum and (not math.isfinite(damping_alpha) or not (0.0 < damping_alpha < 1.0)):
            raise ValueError("damping_alpha must be strictly in (0, 1) when dt_normalized_momentum=True")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.increment_factor = validate_increment_factor(increment_factor)
        self.dt_normalized_momentum = bool(dt_normalized_momentum)
        self.damping_alpha = float(damping_alpha)
        self.streamwise_conv = bool(streamwise_conv)
        self.b_conditioned_delta = bool(b_conditioned_delta)
        self.anti_shortcut = bool(anti_shortcut)
        self.history_regime_dropout = float(history_regime_dropout)

        cond_kwargs = {}
        if self.anti_shortcut:
            cond_kwargs["anti_shortcut"] = True
        if self.history_regime_dropout > 0.0:
            cond_kwargs["history_regime_dropout"] = self.history_regime_dropout
        self.conditions = ConditionEncoder(dim=256, **cond_kwargs)

        dyn_kwargs = {}
        if self.dt_normalized_momentum:
            dyn_kwargs["dt_normalized_momentum"] = True
            dyn_kwargs["damping_alpha"] = self.damping_alpha
        if self.streamwise_conv:
            dyn_kwargs["streamwise_conv"] = True
        if self.b_conditioned_delta:
            dyn_kwargs["b_conditioned_delta"] = True
        self.dynamics = CleanQueryModeRes(
            channels=channels,
            history_length=history_length,
            width=width,
            num_heads=num_heads,
            condition_dim=256,
            **dyn_kwargs,
        )

    def forward(
        self,
        z,
        b,
        conditions,
        origin_times_s,
        horizon,
        *,
        mixed_precision=False,
        increment_factor=None,
        detach_feedback=False,
        regime_drop_mask: Tensor | None = None,
        rollout_noise_std: float = 0.0,
    ):
        """Free rollout at a fixed issue time, optionally stopping gradients through predicted history."""
        if horizon < 1 or z.size(1) > self.history_length:
            raise ValueError("expected a positive horizon and a supported history length")
        if not math.isfinite(rollout_noise_std) or rollout_noise_std < 0.0:
            raise ValueError("rollout_noise_std must be finite and non-negative")
        factor = self.increment_factor if increment_factor is None else validate_increment_factor(increment_factor)
        dt = z.new_tensor([condition_cadence(row, "dt_ctu", required=True) for row in conditions])
        cadence_s = [condition_cadence(row, "dt_phys_s", required=True) for row in conditions]
        if regime_drop_mask is None and self.training and self.history_regime_dropout > 0.0:
            regime_drop_mask = torch.rand(len(z), device=z.device) < self.history_regime_dropout
        cond_kwargs = {"regime_drop_mask": regime_drop_mask} if regime_drop_mask is not None else {}
        forecasts, statistics = [], []
        for lead in range(1, horizon + 1):
            times = [origin + lead * step for origin, step in zip(origin_times_s, cadence_s, strict=True)]
            with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                tokens = self.conditions(
                    conditions, z, b, origin_times_s=origin_times_s, target_times_s=times, **cond_kwargs
                )
                next_z, next_b = self.dynamics(z, b, tokens, dt, increment_factor=1.0 if lead == 1 else factor)
            next_z, next_b = next_z.float(), next_b.float()
            forecasts.append(next_z)
            statistics.append(next_b)
            feedback_z = next_z.detach() if detach_feedback else next_z
            if rollout_noise_std > 0.0 and lead < horizon:
                feedback_z = feedback_z + rollout_noise_std * torch.randn_like(feedback_z)
            feedback_b = next_b.detach() if detach_feedback else next_b
            z = torch.cat((z, feedback_z[:, None]), dim=1)[:, -self.history_length:]
            b = torch.cat((b, feedback_b[:, None]), dim=1)[:, -self.history_length:]
        return torch.stack(forecasts, dim=1), torch.stack(statistics, dim=1)


def train_conditioned(
    train_sequences,
    *,
    history_length,
    rollout_steps,
    epochs,
    learning_rate,
    batch_size,
    seed,
    device,
    width=64,
    increment_factor=1.0,
    rollout_curriculum: Sequence[int] | None = None,
    context_noise_std: float = 0.01,
    rollout_noise_std: float = 0.0,
    near_wall_weight: float = 0.0,
    wall_sdf_tau: float = 0.5,
    detach_feedback: bool = False,
    dt_normalized_momentum: bool = False,
    damping_alpha: float = 0.5,
    streamwise_conv: bool = False,
    b_conditioned_delta: bool = False,
    anti_shortcut: bool = False,
    history_regime_dropout: float = 0.0,
):
    curriculum, max_steps = _resolve_rollout_curriculum(rollout_steps, rollout_curriculum)
    if min(history_length, max_steps, epochs, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("positive history, rollout steps, epochs, batch size, and learning rate are required")
    if not math.isfinite(context_noise_std) or context_noise_std < 0:
        raise ValueError("context_noise_std must be finite and non-negative")
    if not math.isfinite(rollout_noise_std) or rollout_noise_std < 0:
        raise ValueError("rollout_noise_std must be finite and non-negative")
    if not math.isfinite(near_wall_weight) or near_wall_weight < 0:
        raise ValueError("near_wall_weight must be finite and non-negative")
    if not math.isfinite(wall_sdf_tau) or wall_sdf_tau <= 0:
        raise ValueError("wall_sdf_tau must be finite and positive")

    device = torch.device(device)
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    generator = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 1)
    torch.manual_seed(seed)
    segments, windows = [], []
    length = history_length + max_steps
    any_geometry = False
    for row in train_sequences:
        if row["split"] != "train" or any(frame["split"] != "train" for frame in row["frames"]):
            raise ValueError("conditioned dynamics accepts train segments only")
        z, b = _sequence(row["z_clean"], row["b"])
        if (b[:, 4:] <= 0).any() or len(row["time_physical_s"]) != len(z):
            raise ValueError("invalid training scales or time axis")
        w_lat = None
        if near_wall_weight > 0 and row.get("geometry") is not None:
            w_lat = _compute_latent_near_wall_weights(
                row["geometry"], tuple(z.shape[2:]), near_wall_weight, wall_sdf_tau
            )
            any_geometry = True
        windows.extend((len(segments), i) for i in range(len(z) - length + 1))
        segments.append((z, b, row["conditions"], row["time_physical_s"], w_lat))
    if not windows:
        raise ValueError("no contiguous train window is long enough")
    model = ConditionedForecaster(
        segments[0][0].size(1),
        history_length,
        width,
        increment_factor=increment_factor,
        dt_normalized_momentum=dt_normalized_momentum,
        damping_alpha=damping_alpha,
        streamwise_conv=streamwise_conv,
        b_conditioned_delta=b_conditioned_delta,
        anti_shortcut=anti_shortcut,
        history_regime_dropout=history_regime_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    effective_lengths = sorted({1, min(2, history_length), history_length})
    epoch_history = []
    sdpa_operators = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(epochs):
        started = monotonic()
        current_steps = curriculum[min(epoch, len(curriculum) - 1)] if curriculum is not None else rollout_steps
        cur_length = history_length + current_steps
        order = torch.randperm(len(windows), generator=generator).tolist()
        total_z = total_b = 0.
        for offset in range(0, len(order), batch_size):
            selected = [windows[i] for i in order[offset:offset + batch_size]]
            z = torch.stack([segments[s][0][i:i + cur_length] for s, i in selected]).to(device)
            b = torch.stack([segments[s][1][i:i + cur_length] for s, i in selected]).to(device)
            rows = [segments[s][2] for s, _ in selected]
            origins = [float(segments[s][3][i + history_length - 1]) for s, i in selected]
            active = effective_lengths[int(torch.randint(len(effective_lengths), (), generator=generator))]
            history = slice(history_length - active, history_length)
            context = z[:, history]
            if context_noise_std > 0:
                context = context + context_noise_std * torch.randn_like(context)
            drop_mask = None
            if history_regime_dropout > 0.0:
                drop_mask = torch.rand(len(z), generator=noise_rng, device=device) < history_regime_dropout
            # Capture dispatch names from the first real training batch (CPU operator events
            # include ATen's concrete CUDA SDPA backend without recording GPU tensor data).
            trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if epoch == 0 and offset == 0 else None
            with trace if trace is not None else nullcontext():
                pred, stats = model(
                    context,
                    b[:, history],
                    rows,
                    origins,
                    current_steps,
                    mixed_precision=mixed_precision,
                    detach_feedback=detach_feedback,
                    regime_drop_mask=drop_mask,
                    rollout_noise_std=rollout_noise_std,
                )
            if trace is not None:
                sdpa_operators = sorted(event.key for event in trace.key_averages() if "_scaled_dot_product_" in event.key)
            # Put errors in SI means and scales on comparable units using only the last observation.
            sigma_u, sigma_p = b[:, history_length - 1, 4:6].clamp_min(1e-6).unbind(-1)
            scale = torch.stack((sigma_u, sigma_u, sigma_u, sigma_p, sigma_u, sigma_p), -1)
            w_batch = None
            if any_geometry:
                default_w = torch.ones((1, *segments[0][0].shape[2:]), dtype=torch.float32)
                w_batch = torch.stack(
                    [(segments[s][4] if segments[s][4] is not None else default_w).to(device) for s, _ in selected]
                )
            loss_z = _weighted_latent_mse(pred, z[:, history_length:], w_batch)
            loss_b = ((stats - b[:, history_length:]) / scale[:, None]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            (loss_z + loss_b).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_z += float(loss_z.detach()) * len(selected)
            total_b += float(loss_b.detach()) * len(selected)
        epoch_history.append({
            "epoch": epoch + 1,
            "rollout_steps": current_steps,
            "latent_mse": total_z / len(windows),
            "scaled_b_mse": total_b / len(windows),
            "seconds": monotonic() - started,
        })
        print(f"Conditioned epoch {epoch+1}/{epochs}: {epoch_history[-1]}", flush=True)
    return model.eval(), {
        "model": "clean_query_mode_res", "model_width": width, "condition_width": 256,
        "num_heads": model.num_heads, "history_length": history_length, "rollout_steps": rollout_steps,
        "rollout_curriculum": list(curriculum) if curriculum is not None else None,
        "increment_factor": model.increment_factor,
        "epochs": epochs, "seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
        "train_segments": len(segments), "train_windows": len(windows), "history": epoch_history,
        "b_rule": "learned_history_only", "context_noise_std": context_noise_std,
        "rollout_noise_std": rollout_noise_std, "near_wall_weight": near_wall_weight,
        "wall_sdf_tau": wall_sdf_tau, "detach_feedback": detach_feedback,
        "dt_normalized_momentum": dt_normalized_momentum, "damping_alpha": damping_alpha,
        "streamwise_conv": streamwise_conv, "b_conditioned_delta": b_conditioned_delta,
        "anti_shortcut": anti_shortcut, "history_regime_dropout": history_regime_dropout,
        "effective_history_lengths": effective_lengths,
        "training_precision": "bf16_autocast" if mixed_precision else "float32",
        "first_batch_sdpa_operators": sdpa_operators,
        "peak_training_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
