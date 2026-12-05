"""Training and checkpoint contract for noisy-source conditional flow matching."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from time import monotonic

import torch
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge
from flow3d.training.forecast import (
    _compute_latent_near_wall_weights,
    _resolve_rollout_curriculum,
    _sequence,
    _weighted_latent_mse,
)


MEMBER_SEEDS = tuple(range(9100, 9116))
FORMAT = "flow3d.conditional-flow-matching.v1"
_G52_METADATA_CLOCK_TRAINER_SHA256 = "cf290d2d9220184f5b6809b91b0992986f8c8e6fe061a49751c7d4d9f9ede03e"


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


def _multi_step_loss(
    model,
    z,
    b,
    conditions,
    origins,
    active_history,
    rng,
    *,
    rollout_steps: int,
    context_noise: float,
    near_wall_weights=None,
    detach_feedback: bool = True,
    regime_drop_mask=None,
    clock_cap: bool = True,
):
    if rollout_steps < 1:
        raise ValueError("rollout_steps must be positive")
    history = model.history_length
    observed = slice(history - active_history, history)
    hz, hb = z[:, observed], b[:, observed]
    sigma_u, sigma_p = b[:, history - 1, 4:].unbind(-1)
    units = torch.stack([sigma_u, sigma_u, sigma_u, sigma_p, sigma_u, sigma_p], dim=-1).clamp_min(1e-6)
    if regime_drop_mask is None and getattr(model, "history_regime_dropout", 0.0) > 0.0 and model.training:
        regime_drop_mask = torch.rand(len(z), generator=rng, device=z.device) < model.history_regime_dropout
    ctx_kwargs = {"regime_drop_mask": regime_drop_mask} if regime_drop_mask is not None else {}

    cap_tensor = None
    if (
        clock_cap
        and rollout_steps > 2
        and getattr(model, "candidate_conditions", False)
        and getattr(model, "history_clock_cap", None) is None
    ):
        dt = z.new_tensor([condition_cadence(c, "dt_ctu", required=True) for c in conditions])
        cap_tensor = (dt[:, None] * torch.arange(2 - history, 2, device=z.device))[..., None]

    vector_losses, background_losses = [], []
    for head in range(rollout_steps):
        perturbed = hz + context_noise * _noise_like(hz, rng) if context_noise > 0 else hz
        clock_hook = (
            model.history_clock.register_forward_pre_hook(
                lambda _mod, _args: (cap_tensor[:, -_args[0].shape[1]:],)
            )
            if head >= 2 and cap_tensor is not None
            else nullcontext()
        )
        with clock_hook:
            ctx = model.context(hz, hb, conditions, origins, head + 1, clean_input=perturbed, **ctx_kwargs)
        source = ctx.last + model.source_sigma * _noise_like(ctx.last, rng)
        tau = torch.rand(len(z), device=z.device, generator=rng)
        bridge, tangent = straight_bridge(source, z[:, history + head], tau)
        pred_vel = model.velocity(ctx, bridge, tau)
        vector_losses.append(_weighted_latent_mse(pred_vel, tangent, near_wall_weights))
        background_losses.append(((ctx.next_b - b[:, history + head]) / units).square().mean())
        if head + 1 < rollout_steps:
            with torch.no_grad() if detach_feedback else nullcontext():
                free_source = ctx.last + model.source_sigma * _noise_like(ctx.last, rng)
                following = model.integrate(ctx, free_source)
                next_b = ctx.next_b
                if detach_feedback:
                    following = following.detach()
                    next_b = next_b.detach()
                hz = torch.cat((hz, following[:, None]), dim=1)[:, -history:]
                hb = torch.cat((hb, next_b[:, None]), dim=1)[:, -history:]
    return torch.stack(vector_losses).mean(), torch.stack(background_losses).mean()


def train_flow_matching(
    train_sequences,
    *,
    device,
    epochs=6,
    seed=42,
    batch_size=2,
    learning_rate=2e-4,
    width=64,
    num_heads=4,
    history_length=4,
    ode_steps=4,
    source_sigma=0.05,
    context_noise=0.01,
    candidate_conditions=False,
    structured_actions=False,
    fixed_history=False,
    history_secant: bool = True,
    rollout_steps: int = 2,
    rollout_curriculum: Sequence[int] | None = None,
    near_wall_weight: float = 0.0,
    wall_sdf_tau: float = 0.5,
    detach_feedback: bool = True,
    dt_normalized_momentum: bool = False,
    damping_alpha: float = 0.5,
    streamwise_conv: bool = False,
    b_conditioned_delta: bool = False,
    anti_shortcut: bool = False,
    history_regime_dropout: float = 0.0,
    clock_cap: bool = True,
    history_clock_cap: int | None = None,
):
    curriculum, max_steps = _resolve_rollout_curriculum(rollout_steps, rollout_curriculum)
    if min(epochs, batch_size, history_length, max_steps) < 1 or learning_rate <= 0 or context_noise < 0:
        raise ValueError("invalid flow matching training settings")
    if not math.isfinite(near_wall_weight) or near_wall_weight < 0:
        raise ValueError("near_wall_weight must be finite and non-negative")
    if not math.isfinite(wall_sdf_tau) or wall_sdf_tau <= 0:
        raise ValueError("wall_sdf_tau must be finite and positive")
    if not math.isfinite(history_regime_dropout) or not (0.0 <= history_regime_dropout < 1.0):
        raise ValueError("history_regime_dropout must be in [0, 1)")
    if not (
        history_clock_cap is None
        or (isinstance(history_clock_cap, int) and not isinstance(history_clock_cap, bool) and history_clock_cap >= 1)
    ):
        raise ValueError("history_clock_cap must be None or a positive integer")

    device = torch.device(device)
    torch.manual_seed(seed)
    ordering = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 1)
    segments, windows = [], []
    length = history_length + max_steps
    any_geometry = False
    for segment in train_sequences:
        if segment["split"] != "train" or any(row["split"] != "train" for row in segment["frames"]):
            raise ValueError("CFM accepts training segments only")
        z, b = _sequence(segment["z_clean"], segment["b"])
        if (b[:, 4:] <= 0).any() or len(segment["time_physical_s"]) != len(z):
            raise ValueError("invalid SI background scales or physical timestamps")
        if segments and z.shape[1:] != segments[0][0].shape[1:]:
            raise ValueError("train segments must share the same latent grid")
        w_lat = None
        if near_wall_weight > 0 and segment.get("geometry") is not None:
            w_lat = _compute_latent_near_wall_weights(
                segment["geometry"], tuple(z.shape[2:]), near_wall_weight, wall_sdf_tau
            )
            any_geometry = True
        windows.extend((len(segments), i) for i in range(len(z) - length + 1))
        segments.append((z, b, segment["conditions"], segment["time_physical_s"], w_lat))
    if not windows:
        raise ValueError("no consecutive train windows support the rollout loss")

    extra_model_kwargs = {}
    if not history_secant:
        extra_model_kwargs["history_secant"] = False
    if dt_normalized_momentum:
        extra_model_kwargs["dt_normalized_momentum"] = True
        extra_model_kwargs["damping_alpha"] = damping_alpha
    if streamwise_conv:
        extra_model_kwargs["streamwise_conv"] = True
    if b_conditioned_delta:
        extra_model_kwargs["b_conditioned_delta"] = True
    if anti_shortcut:
        extra_model_kwargs["anti_shortcut"] = True
    if history_regime_dropout > 0.0:
        extra_model_kwargs["history_regime_dropout"] = history_regime_dropout
    if history_clock_cap is not None:
        extra_model_kwargs["history_clock_cap"] = history_clock_cap

    model = FlowMatchingForecaster(
        segments[0][0].shape[1],
        history_length,
        width,
        num_heads,
        source_sigma,
        ode_steps,
        candidate_conditions=candidate_conditions,
        structured_actions=structured_actions,
        **extra_model_kwargs,
    )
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
        current_steps = curriculum[min(epoch, len(curriculum) - 1)] if curriculum is not None else rollout_steps
        cur_length = history_length + current_steps
        order = torch.randperm(len(windows), generator=ordering).tolist()
        cfm_sum = bg_sum = 0.
        for at in range(0, len(order), batch_size):
            group = [windows[i] for i in order[at:at + batch_size]]
            z, b = (torch.stack([segments[s][channel][i:i + cur_length] for s, i in group]).to(device)
                    for channel in (0, 1))
            conditions = [segments[s][2] for s, _ in group]
            origins = [float(segments[s][3][i + history_length - 1]) for s, i in group]
            active = history_length if fixed_history else lengths[int(torch.randint(len(lengths), (), generator=ordering))]
            schedule.update(json.dumps([epoch, group, active], separators=(",", ":")).encode() + b"\n")
            if (
                current_steps == 2
                and curriculum is None
                and near_wall_weight == 0.0
                and history_regime_dropout == 0.0
                and detach_feedback
            ):
                cfm, bg = _two_step_loss(
                    model, z, b, conditions, origins, active, noise_rng, context_noise=context_noise
                )
            else:
                w_batch = None
                if any_geometry:
                    default_w = torch.ones((1, *segments[0][0].shape[2:]), dtype=torch.float32)
                    w_batch = torch.stack(
                        [(segments[s][4] if segments[s][4] is not None else default_w).to(device) for s, _ in group]
                    )
                cfm, bg = _multi_step_loss(
                    model,
                    z,
                    b,
                    conditions,
                    origins,
                    active,
                    noise_rng,
                    rollout_steps=current_steps,
                    context_noise=context_noise,
                    near_wall_weights=w_batch,
                    detach_feedback=detach_feedback,
                    clock_cap=clock_cap,
                )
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
        row = {"epoch": epoch + 1, "rollout_steps": current_steps, "cfm_mse": cfm_sum / len(windows),
               "scaled_background_mse": bg_sum / len(windows), "seconds": monotonic() - start}
        history.append(row)
        print(row, flush=True)
    return model.eval(), {
        "history": history, "optimizer_updates": updates, "train_windows": len(windows),
        "train_segments": len(segments), "effective_history_lengths": lengths,
        "rollout_steps": rollout_steps,
        "rollout_curriculum": list(curriculum) if curriculum is not None else None,
        "near_wall_weight": near_wall_weight,
        "initial_state_sha256": initial_sha256, "batch_schedule_sha256": schedule.hexdigest(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }


def _validate_model_metadata_agreement(model, metadata, *, check_sampling: bool) -> None:
    if check_sampling and (
        metadata["ode_steps"] != model.ode_steps
        or metadata["source_sigma"] != model.source_sigma
        or len(set(metadata["member_seeds"])) != len(metadata["member_seeds"])
    ):
        raise ValueError("incompatible registered CFM sampling metadata")
    if "history_clock_cap" in metadata:
        meta_cap = metadata["history_clock_cap"]
        model_cap = getattr(model, "history_clock_cap", None)
        if (meta_cap is not None and type(meta_cap) is not int) or meta_cap != model_cap:
            raise ValueError(
                f"incompatible registered CFM sampling metadata: history_clock_cap "
                f"metadata={meta_cap!r} != model={model_cap!r}"
            )
    if "history_secant" in metadata:
        meta_secant = metadata["history_secant"]
        if not isinstance(meta_secant, bool) or meta_secant != bool(model.history_secant):
            raise ValueError(
                f"incompatible registered CFM sampling metadata: history_secant "
                f"metadata={meta_secant!r} != model={bool(model.history_secant)!r}"
            )


def save_flow_matching(model, path, metadata):
    path = Path(path)
    _validate_model_metadata_agreement(model, metadata, check_sampling=False)
    config = {key: getattr(model, key) for key in
              ("channels", "width", "history_length", "num_heads", "source_sigma", "ode_steps")}
    if model.candidate_conditions:
        config["candidate_conditions"] = True
    if model.structured_actions:
        config["structured_actions"] = True
    if not model.history_secant:
        config["history_secant"] = False
    if getattr(model, "dt_normalized_momentum", False):
        config["dt_normalized_momentum"] = True
        config["damping_alpha"] = float(model.damping_alpha)
    if getattr(model, "streamwise_conv", False):
        config["streamwise_conv"] = True
    if getattr(model, "b_conditioned_delta", False):
        config["b_conditioned_delta"] = True
    if getattr(model, "anti_shortcut", False):
        config["anti_shortcut"] = True
    if getattr(model, "history_regime_dropout", 0.0) > 0.0:
        config["history_regime_dropout"] = float(model.history_regime_dropout)
    if getattr(model, "history_clock_cap", None) is not None:
        config["history_clock_cap"] = int(model.history_clock_cap)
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


def _checkpoint_model_config(config, metadata):
    # The archived G52 writer recorded the H2 clock only in metadata. Its rollout
    # evaluator capped the history clock with a hook, leaving target time intact.
    sources = metadata.get("source_code")
    if (
        "history_clock_cap" in config
        or metadata.get("format") != "flow3d.g52.stage2.v1"
        or not isinstance(sources, dict)
        or sources.get("train_g52_stage2.py") != _G52_METADATA_CLOCK_TRAINER_SHA256
    ):
        return config
    cap = metadata.get("history_clock_cap")
    if (
        type(cap) is not int or cap != 2
        or config.get("candidate_conditions") is not True
        or config.get("structured_actions") is not True
        or config.get("history_secant") is not False
        or metadata.get("training_secant") is not False
    ):
        raise ValueError("incompatible registered G52 history_clock_cap or conditioning settings")
    return {**config, "history_clock_cap": cap}


def load_flow_matching(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError("unsupported Mode-FM model format")
    metadata = payload["metadata"]
    model = FlowMatchingForecaster(**_checkpoint_model_config(payload["config"], metadata))
    model.load_state_dict(payload["state_dict"], strict=True)
    _validate_model_metadata_agreement(model, metadata, check_sampling=True)
    return model.to(device).eval(), metadata
