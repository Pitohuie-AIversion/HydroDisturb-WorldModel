"""Training and checkpoint contract for noisy-source conditional flow matching."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from time import monotonic

import torch
from torch.nn import functional as F

from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge
from flow3d.training.forecast import _sequence


MEMBER_SEEDS = tuple(range(9100, 9116))
FORMAT = "flow3d.conditional-flow-matching.v1"


def _noise_like(x, rng):
    return torch.randn(x.shape, generator=rng, device=x.device, dtype=x.dtype)


def _two_step_loss(model, z, b, conditions, origins, active_history, rng, *, context_noise):
    history = model.history_length
    observed = slice(history - active_history, history)
    hz, hb = z[:, observed], b[:, observed]
    sigma_u, sigma_p = b[:, history - 1, 4:].unbind(-1)
    units = torch.stack([sigma_u, sigma_u, sigma_u, sigma_p, sigma_u, sigma_p], dim=-1).clamp_min(1e-6)
    vector_losses, background_losses = [], []
    for head in range(2):
        perturbed = hz + context_noise * _noise_like(hz, rng)
        ctx = model.context(hz, hb, conditions, origins, head + 1, clean_input=perturbed)
        source = ctx.last + model.source_sigma * _noise_like(ctx.last, rng)
        tau = torch.rand(len(z), device=z.device, generator=rng)
        bridge, tangent = straight_bridge(source, z[:, history + head], tau)
        vector_losses.append(F.mse_loss(model.velocity(ctx, bridge, tau), tangent))
        background_losses.append(((ctx.next_b - b[:, history + head]) / units).square().mean())
        if head == 0:
            # The second physical step sees a model sample built without the first future label.
            # Use a fresh source independent of the supervised bridge sample.
            with torch.no_grad():
                free_source = ctx.last + model.source_sigma * _noise_like(ctx.last, rng)
                following = model.integrate(ctx, free_source)
                hz = torch.cat((hz, following[:, None]), dim=1)[:, -history:]
                hb = torch.cat((hb, ctx.next_b[:, None]), dim=1)[:, -history:]
    return torch.stack(vector_losses).mean(), torch.stack(background_losses).mean()


def train_flow_matching(train_sequences, *, device, epochs=6, seed=42, batch_size=2, learning_rate=2e-4,
                        width=64, num_heads=4, history_length=4, ode_steps=4, source_sigma=0.05,
                        context_noise=0.01, candidate_conditions=False, structured_actions=False,
                        fixed_history=False, patch_size=1):
    if min(epochs, batch_size, history_length) < 1 or learning_rate <= 0 or context_noise < 0:
        raise ValueError("invalid flow matching training settings")
    device = torch.device(device)
    torch.manual_seed(seed)
    ordering = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 1)
    segments, windows = [], []
    length = history_length + 2
    for segment in train_sequences:
        if segment["split"] != "train" or any(row["split"] != "train" for row in segment["frames"]):
            raise ValueError("CFM accepts training segments only")
        z, b = _sequence(segment["z_clean"], segment["b"])
        if (b[:, 4:] <= 0).any() or len(segment["time_physical_s"]) != len(z):
            raise ValueError("invalid SI background scales or physical timestamps")
        if segments and z.shape[1:] != segments[0][0].shape[1:]:
            raise ValueError("train segments must share the same latent grid")
        windows.extend((len(segments), i) for i in range(len(z) - length + 1))
        segments.append((z, b, segment["conditions"], segment["time_physical_s"]))
    if not windows:
        raise ValueError("no consecutive train windows support the two-step loss")
    model = FlowMatchingForecaster(segments[0][0].shape[1], history_length, width, num_heads,
                                    source_sigma, ode_steps, candidate_conditions=candidate_conditions,
                                    structured_actions=structured_actions, patch_size=patch_size)
    with BytesIO() as initial_state:
        torch.save(model.state_dict(), initial_state)
        initial_sha256 = sha256(initial_state.getbuffer()).hexdigest()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    lengths = [history_length] if fixed_history else sorted({1, min(2, history_length), history_length})
    schedule = sha256()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    updates = 0
    for epoch in range(epochs):
        start = monotonic()
        order = torch.randperm(len(windows), generator=ordering).tolist()
        cfm_sum = bg_sum = 0.
        for at in range(0, len(order), batch_size):
            group = [windows[i] for i in order[at:at + batch_size]]
            z, b = (torch.stack([segments[s][channel][i:i + length] for s, i in group]).to(device)
                    for channel in (0, 1))
            conditions = [segments[s][2] for s, _ in group]
            origins = [float(segments[s][3][i + history_length - 1]) for s, i in group]
            active = history_length if fixed_history else lengths[int(torch.randint(len(lengths), (), generator=ordering))]
            schedule.update(json.dumps([epoch, group, active], separators=(",", ":")).encode() + b"\n")
            cfm, bg = _two_step_loss(model, z, b, conditions, origins, active, noise_rng,
                                     context_noise=context_noise)
            loss = cfm + bg
            if not torch.isfinite(loss):
                raise ValueError("nonfinite CFM training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            cfm_sum += float(cfm.detach()) * len(group)
            bg_sum += float(bg.detach()) * len(group)
        row = {"epoch": epoch + 1, "cfm_mse": cfm_sum / len(windows),
               "scaled_background_mse": bg_sum / len(windows), "seconds": monotonic() - start}
        history.append(row)
        print(row, flush=True)
    return model.eval(), {"history": history, "optimizer_updates": updates, "train_windows": len(windows),
                          "train_segments": len(segments), "effective_history_lengths": lengths,
                          "initial_state_sha256": initial_sha256, "batch_schedule_sha256": schedule.hexdigest(),
                          "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                          "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def save_flow_matching(model, path, metadata):
    path = Path(path)
    config = {key: getattr(model, key) for key in
              ("channels", "width", "history_length", "num_heads", "source_sigma", "ode_steps")}
    if model.candidate_conditions:
        config["candidate_conditions"] = True
    if model.structured_actions:
        config["structured_actions"] = True
    if not model.history_secant:
        config["history_secant"] = False
    if model.dynamics.patch_size != 1:
        config["patch_size"] = model.dynamics.patch_size
    if model.dynamics.spatiotemporal_depth != 1:
        config["spatiotemporal_depth"] = model.dynamics.spatiotemporal_depth
    payload = {"format": FORMAT, "config": config, "metadata": metadata, "state_dict": model.state_dict()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".fm-", delete=False) as f:
        name = Path(f.name)
        try:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def load_flow_matching(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError("unsupported Mode-FM model format")
    model = FlowMatchingForecaster(**payload["config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    metadata = payload["metadata"]
    if (metadata["ode_steps"] != model.ode_steps or metadata["source_sigma"] != model.source_sigma
            or len(set(metadata["member_seeds"])) != len(metadata["member_seeds"])):
        raise ValueError("incompatible registered CFM sampling metadata")
    return model.to(device).eval(), metadata
