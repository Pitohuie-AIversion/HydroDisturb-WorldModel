"""Deterministic Stage 2 on live DC-AE latents with oracle or learned background."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from functools import partial
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from flow3d.data.cadence import build_strided_condition, select_cadence_stride
from flow3d.data.re350k_windows import (
    DIRECT_LEAD_BANDS, build_stratified_lead_bands, load_re350k_held_out_windows, load_re350k_temporal_windows,
    load_re350k_windows,
)
from flow3d.models.dimensionless_predictor import (
    DimensionlessConditionedForecaster, background_huber_loss, target_background_coordinates,
)
from flow3d.training.decoded_physics_losses import DEFAULT_SPECTRAL_FLOOR, AdaptiveDecodedPhysicsLoss
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.forecast_diagnostics import summarize_lead_rmse, write_forecast_snapshot
from flow3d.training.joint_forecast import mean_forecast_losses, step_batch, validate
from flow3d.training.re350k_rollout_diagnostics import DEFAULT_ROLLOUT_INTERVAL, ISSUE, Re350kRolloutDiagnostics
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, Stage1TensorBoard
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, CheckpointManager, sha256_file


HISTORY, HORIZON, SEED = 4, 2, 42
WIDTH, HEADS, DEPTH, PATCH_SIZE = 256, 4, 6, 1
LR_DYNAMICS = 1e-4
LR_DIMENSIONLESS_DIRECT = 5e-4
AE_LR_RATIO = 0.1
DEFAULT_MAX_NATIVE_HORIZON = 180
DEFAULT_NUM_LEAD_BANDS = 4
VALIDATION_LOG_LEADS = (2, 8)
STAGE2_ROLLOUTS = {
    "legacy": (HORIZON, "mode_res", False),
    "mode-res-h2": (2, "mode_res", True),
    "mode-res-h8": (8, "mode_res", True),
    "latent-rate-h2": (2, "latent_rate", True),
    "latent-rate-h8": (8, "latent_rate", True),
    "direct-lead": (DIRECT_LEAD_BANDS[-1][1], "direct_lead", False),
    "dimensionless-direct": (DIRECT_LEAD_BANDS[-1][1], "direct_lead", False),
}
TRUE_B_READOUT = "true_future_readout_only"
TRUE_B_FEEDBACK = "true_future_readout_and_feedback"
LEARNED_B = "learned_dimensionless"


def resolve_stage2_rollout(rollout, b_mode):
    horizon, update_rule, oracle_feedback = STAGE2_ROLLOUTS[rollout]
    if b_mode in ("learned", LEARNED_B) or rollout.startswith("dimensionless-"):
        if update_rule != "direct_lead":
            raise ValueError("Learned dimensionless background mode only supports direct_lead")
        return horizon, update_rule, LEARNED_B
    return horizon, update_rule, "oracle_feedback" if oracle_feedback else "oracle_readout"


def resolve_cadence_stride(manifest, *, cadence_stride=None, auto_cadence=False, target_dt_ctu=.28):
    if cadence_stride is not None or not auto_cadence:
        return 1 if cadence_stride is None else cadence_stride
    native_dt_ctu = build_strided_condition(manifest)["dt_ctu"]
    return select_cadence_stride(native_dt_ctu, target_dt_ctu=target_dt_ctu)


def resolve_direct_horizon_and_bands(rollout, b_mode, cadence_stride, *, max_native_horizon=None, num_lead_bands=None):
    """Resolve the native horizon, preserving legacy defaults when neither option was supplied."""
    horizon, update_rule, mode = resolve_stage2_rollout(rollout, b_mode)
    if update_rule != "direct_lead":
        return horizon, None
    if mode != LEARNED_B and max_native_horizon is None and num_lead_bands is None:
        return horizon, DIRECT_LEAD_BANDS
    if type(cadence_stride) is not int or cadence_stride < 1:
        raise ValueError("cadence_stride must be a positive int")
    native_horizon = DEFAULT_MAX_NATIVE_HORIZON if max_native_horizon is None else max_native_horizon
    num_bands = DEFAULT_NUM_LEAD_BANDS if num_lead_bands is None else num_lead_bands
    if type(native_horizon) is not int or native_horizon < 1:
        raise ValueError("max_native_horizon must be a positive int")
    if type(num_bands) is not int or num_bands < 1:
        raise ValueError("num_lead_bands must be a positive int")
    horizon = max(num_bands, native_horizon // cadence_stride)
    return horizon, build_stratified_lead_bands(horizon, num_bands=num_bands)


def resolve_stage2_learning_rate(b_mode, predictor_lr, lr_schedule):
    learned_b = b_mode in ("learned", LEARNED_B)
    default_lr = LR_DIMENSIONLESS_DIRECT if learned_b else LR_DYNAMICS
    default_schedule = "warmup_cosine" if learned_b else "constant"
    return (default_lr if predictor_lr is None else predictor_lr,
            default_schedule if lr_schedule == "auto" else lr_schedule)


def stage2_convergence_run_suffix(lead_bands, *, b_mode, cadence_stride, predictor_lr, lr_schedule,
                                  warmup_steps, min_lr_ratio, a_loss_weight=0.0, spectrum_loss_weight=0.0,
                                  random_paired_band=False):
    """Describe the lead sampling and learning-rate options in the run directory name."""
    fields = []
    if lead_bands == DIRECT_LEAD_BANDS:
        fields.append("Direct leads H1-H8 and H9-H100")
    elif lead_bands is not None:
        fields.append(f"Direct H{lead_bands[-1][1] * cadence_stride} native, {len(lead_bands)} bands")
    if b_mode == LEARNED_B:
        fields.append("Learned b")
    if cadence_stride != 1:
        fields.append(f"stride {cadence_stride}")
    default_lr, default_schedule = resolve_stage2_learning_rate(b_mode, None, "auto")
    if predictor_lr != default_lr:
        fields.append(f"predictor LR {predictor_lr:g}")
    if lr_schedule != default_schedule:
        fields.append(lr_schedule.replace("_", " "))
    if lr_schedule == "warmup_cosine":
        if warmup_steps is not None:
            fields.append(f"warmup {warmup_steps}")
        if min_lr_ratio != 0.1:
            fields.append(f"min LR ratio {min_lr_ratio:g}")
    if a_loss_weight > 0:
        fields.append(f"Physics a w={a_loss_weight:g}")
    elif random_paired_band:
        fields.append("paired band")
    if spectrum_loss_weight > 0:
        fields.append(f"SDF spectrum w={spectrum_loss_weight:g}")
    return "".join(f" - {field}" for field in fields)


def load_stage2_windows(archive, history, horizon, *, update_rule, cadence_stride: int = 1, lead_bands=None,
                        random_paired_band=False):
    if lead_bands is None and update_rule == "direct_lead":
        lead_bands = DIRECT_LEAD_BANDS
    return load_re350k_windows(archive, history, horizon, lead_bands=lead_bands, cadence_stride=cadence_stride,
                               random_paired_band=random_paired_band)


def load_stage2_temporal_windows(archive, history, horizon, *, update_rule, cadence_stride, lead_bands=None,
                                 random_paired_band=False):
    train, test, manifest, split = load_re350k_temporal_windows(
        archive, history, horizon, sparse_targets=update_rule == "direct_lead", cadence_stride=cadence_stride,
        lead_bands=lead_bands, random_paired_band=random_paired_band,
    )
    # Limit repeated validation decoding while covering the test tail.
    indices = list(range(0, len(test), test.horizon))
    if indices[-1] != len(test) - 1:
        indices.append(len(test) - 1)
    split["evaluation"] = {
        "window_indices_zero_based": indices, "eligible_windows": len(test), "horizon": test.horizon,
        "used_for_checkpoint_selection": True,
    }
    first, last = split["test_native_steps"]
    split["test_steps_seen_in_stage1_train"] = [step for step in manifest["splits"]["train"] if first <= step <= last]
    return train, Subset(test, indices), manifest, split, test


class DeterministicJointForecast(nn.Module):
    def __init__(self, ae, dynamics, *, oracle_b_feedback=False, predict_background=False, b_huber_beta=0.02):
        super().__init__()
        if oracle_b_feedback and predict_background:
            raise ValueError("Oracle background feedback and learned background prediction are mutually exclusive")
        if predict_background and getattr(dynamics, "update_rule", None) != "direct_lead":
            raise ValueError("Learned dimensionless background prediction requires direct_lead")
        self.ae = ae
        self.dynamics = dynamics
        self.oracle_b_feedback = oracle_b_feedback
        self.predict_background = predict_background
        self.b_huber_beta = b_huber_beta

    def forward(self, history, history_b, future_b, geometry, conditions, origin_s, *,
                amp, generator=None, matching_targets=None, lead_steps=None, lead_weights=None, return_norm=False):
        if matching_targets is not None:
            raise ValueError("Clean/Query Mode-Res does not use flow-matching supervision")
        with torch.autocast(history.device.type, dtype=torch.bfloat16, enabled=amp):
            z = self.ae.encode(history, geometry)
            if self.predict_background:
                predicted_z, decode_b, b_loss = self._learned_forecast(
                    z, history_b, future_b, conditions, origin_s, amp, lead_steps, lead_weights,
                )
            else:
                predicted_z, _ = self.dynamics(
                    z, history_b, conditions, origin_s, future_b.shape[1],
                    mixed_precision=amp, predict_background=False, detach_feedback=False,
                    feedback_background=future_b if self.oracle_b_feedback else None,
                    lead_steps=lead_steps,
                )
                decode_b, b_loss = future_b, None
            decoded = self.ae.decode(predicted_z, geometry, b=decode_b)
        if return_norm:
            return decoded["phys_fields"], b_loss, decoded["norm_fields"]
        return decoded["phys_fields"], b_loss

    def _learned_forecast(self, z, history_b, future_b, conditions, origin_s, amp, lead_steps, lead_weights):
        predictor = self.dynamics.dynamics
        predicted_z, predicted_b, pred_b_coords = self.dynamics(
            z, history_b, conditions, origin_s, future_b.shape[1],
            mixed_precision=amp, predict_background=True,
            lead_steps=lead_steps, return_background_coords=True,
        )
        anchor_b = history_b[:, -1:].expand_as(future_b)
        true_coords = target_background_coordinates(anchor_b, future_b, predictor.scale_floors)
        b_loss = background_huber_loss(pred_b_coords, true_coords, beta=self.b_huber_beta, lead_weights=lead_weights)
        return predicted_z, predicted_b.detach(), b_loss


def _publish(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _gradient_audit(model):
    modules = {"encoder": model.ae.encoder, "decoder": model.ae.decoder,
               "head_a": model.ae.head, "dynamics": model.dynamics}
    if model.predict_background:
        modules["background_head"] = model.dynamics.dynamics.background_mlp
    result = {}
    for name, module in modules.items():
        grads = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
        norm = float(torch.linalg.vector_norm(torch.stack(grads))) if grads else 0.0
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"First Stage 2 update did not reach {name}: gradient norm={norm}")
        result[name] = norm
    return result


def _record_validation(writer, result, step):
    writer.add_scalar("validation/forecast_loss", result["val_loss"], step)
    if "val_background_loss" in result:
        writer.add_scalar("validation/background_loss", result["val_background_loss"], step)
    for name, value in result.items():
        if name.startswith("physics_"):
            writer.add_scalar(f"validation/{name}", value, step)
    by_lead = summarize_lead_rmse(result["per_lead"])
    for lead in VALIDATION_LOG_LEADS:
        for method, metrics in by_lead.get(lead, {}).items():
            for metric, value in metrics.items():
                writer.add_scalar(f"validation/H{lead}/{method}/{metric}", value, step)
    writer.flush()


def _setup_artifacts(output, parent_checkpoint, config):
    parent_checkpoint = Path(parent_checkpoint).resolve(strict=True)
    parent = torch.load(parent_checkpoint, mmap=True, map_location="cpu", weights_only=True)
    config["stage1_config"] = parent["config"]
    config["contract"] = {
        "schema": "flow3d.stage2.joint.oracle_b.ddp.mode_res.v1",
        "reynolds_number": 350000,
        "b_rule": config["b_rule"],
        "split_sha256": parent["contract"]["split_sha256"],
        "stage1_parent_sha256": sha256_file(parent_checkpoint),
        "stage1_weight_source": "raw",
        "stage1_epoch": parent["epoch"],
        "stage1_updates": parent["global_step"],
    }
    if (config["horizon"], config["update_rule"], config["b_rule"]) != (HORIZON, "mode_res", TRUE_B_READOUT):
        config["contract"].update(
            schema="flow3d.stage2.joint.oracle_b.ddp.clean_query.v2",
            update_rule=config["update_rule"], horizon=config["horizon"],
            validation_horizon=config["validation_horizon"],
        )
    if "sampled_lead_bands" in config:
        config["contract"]["sampled_lead_bands"] = config["sampled_lead_bands"]
    if config.get("cadence_stride", 1) != 1:
        config["contract"]["cadence_stride"] = config["cadence_stride"]
    if config["b_rule"] == LEARNED_B:
        config["contract"]["schema"] = "flow3d.stage2.joint.learned_b.ddp.dimensionless.v1"
        config["contract"]["include_reynolds"] = config.get("include_reynolds", False)
    del parent
    output.mkdir(parents=True, exist_ok=True)
    if "stage2_split" in config:
        split_file = output / "stage2_split_manifest.json"
        _publish(split_file, config["stage2_split"])
        config["contract"]["stage1_split_sha256"] = config["contract"]["split_sha256"]
        config["contract"]["split_sha256"] = sha256_file(split_file)
    _publish(output / "budget.json", config)
    return CheckpointManager(output / "checkpoints", "dc_ae_clean_query_joint_ddp", contract=config["contract"])


def _set_stage2_learning_rates(optimizer, step, *, ae_lr, predictor_lr, total_updates, warmup_steps, min_lr_ratio):
    multiplier = 1.0
    if warmup_steps is not None:
        if step < warmup_steps:
            multiplier = (step + 1) / warmup_steps
        else:
            decay_updates = max(1, total_updates - warmup_steps)
            progress = min(1.0, (step - warmup_steps) / decay_updates)
            multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0
    optimizer.param_groups[0]["lr"] = ae_lr * multiplier
    optimizer.param_groups[1]["lr"] = predictor_lr * multiplier


def _peak_cuda_memory_gib(device):
    if device.type != "cuda":
        return 0.0, 0.0
    return torch.cuda.max_memory_allocated(device) / 2**30, torch.cuda.max_memory_reserved(device) / 2**30


def _batch_probe(model, parallel, optimizer, train_loader, val_loader, geometry, condition,
                 options, output, rank, world_size, updates, *, microbatch_size, set_learning_rates,
                 b_loss_weight=1.0, physics_weights=None):
    device = geometry.device
    if rank == 0:
        validate(model, val_loader, geometry, condition, HISTORY, sample_seed=SEED, **options)
    dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    parallel.train()
    for step, batch in enumerate(islice(train_loader, updates)):
        optimizer.zero_grad(set_to_none=True)
        _backward_stage2(parallel, batch, geometry, condition, options, microbatch_size,
                         b_loss_weight=b_loss_weight, physics_weights=physics_weights)
        if step == 0:
            audit = _gradient_audit(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        set_learning_rates(step)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        validate(model, val_loader, geometry, condition, HISTORY, sample_seed=SEED, **options)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        capacity_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    else:
        capacity_gib = 0.0
    local = torch.tensor([
        *_peak_cuda_memory_gib(device),
        capacity_gib,
        perf_counter() - started,
    ], device=device, dtype=torch.float64)
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    if rank == 0:
        allocated, reserved, capacity, elapsed = zip(*(item.tolist() for item in gathered), strict=True)
        batch_size = train_loader.batch_size
        report = {
            "per_gpu_batch_size": batch_size, "completed_updates": updates,
            "per_gpu_microbatch_size": microbatch_size, "first_update_gradients": audit,
            "peak_allocated_gib": allocated, "peak_reserved_gib": reserved, "capacity_gib": capacity,
            "windows_per_second": updates * world_size * batch_size / max(elapsed),
        }
        output.mkdir(parents=True, exist_ok=True)
        _publish(output / "batch_probe.json", report)
        print("BATCH PROBE", report, flush=True)


def _backward_stage2(model, batch, geometry, condition, options, microbatch_size, *, b_loss_weight=1.0,
                     physics_weights=None):
    if not math.isfinite(b_loss_weight) or b_loss_weight <= 0:
        raise ValueError("b_loss_weight must be positive and finite")
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    learned_b = getattr(raw_model, "predict_background", False)
    count = len(batch["norm"])
    physics_weights = physics_weights or {}
    physics_start = 3 if learned_b else 2
    components = torch.zeros(physics_start + len(physics_weights), device=geometry.device)
    for start in range(0, count, microbatch_size):
        part = {key: value[start:start + microbatch_size] for key, value in batch.items()}
        weight = len(part["norm"]) / count
        errors, aux_loss, _, _, _, *decoded = step_batch(model, part, geometry, condition, HISTORY, **options)
        field_loss = mean_forecast_losses(errors, part.get("lead_weights")) * weight
        objective = field_loss.sum()
        if aux_loss is not None:
            objective = objective + (b_loss_weight * aux_loss) * weight
            components[2] += aux_loss.detach() * weight
        for offset, (term, coefficient) in enumerate(physics_weights.items()):
            physics_loss = decoded[0][term]["loss"] * weight
            objective = objective + coefficient * physics_loss
            components[physics_start + offset] += physics_loss.detach()
        objective.backward()
        components[:2] += field_loss.detach()
    return components


def fit_stage2(ae, optimizer, train, val, manifest, output, *, device, rank, world_size, epochs,
               parent_checkpoint=None, max_updates_per_epoch: int | None = None,
               resume_checkpoint=None, per_gpu_batch_size=1, spatiotemporal_depth=DEPTH,
               probe_updates=None, predictor_width=WIDTH, ffn_dim=None,
               tensorboard_rollout_every=DEFAULT_ROLLOUT_INTERVAL, tensorboard_run_dir=None,
               update_rule="mode_res", oracle_b_feedback=False, predictor_lr=LR_DYNAMICS,
               microbatch_size=None, stage2_split=None, data_archive=None, test_windows=None,
               b_mode="oracle_readout", b_loss_weight=1.0, cadence_stride=1, include_reynolds=False,
               lr_schedule: str = "constant", warmup_steps: int | None = None, min_lr_ratio: float = 0.1,
               save_interval: int = DEFAULT_CHECKPOINT_INTERVAL, a_loss_weight: float = 0.0,
               spectrum_loss_weight: float = 0.0, random_paired_band: bool | None = None):
    """Fit live AE and dynamics, optionally resuming both and their optimizer."""
    device = torch.device(device)
    output = Path(output)
    if world_size not in (1, 2) or len(train) < world_size or not len(val):
        raise ValueError("Stage 2 requires one or two GPUs, training windows for every rank and validation")
    if min(epochs, per_gpu_batch_size, spatiotemporal_depth) < 1 or (
        max_updates_per_epoch is not None and max_updates_per_epoch < 1
    ):
        raise ValueError("Stage 2 epochs and update limit must be positive")
    if save_interval < 1:
        raise ValueError("Stage 2 checkpoint interval must be positive")
    if tensorboard_rollout_every < 0:
        raise ValueError("TensorBoard rollout interval must be nonnegative")
    if not math.isfinite(predictor_lr) or predictor_lr <= 0:
        raise ValueError("Stage 2 predictor learning rate must be positive and finite")
    if lr_schedule not in ("constant", "warmup_cosine"):
        raise ValueError("Stage 2 lr_schedule must be constant or warmup_cosine")
    if warmup_steps is not None and (type(warmup_steps) is not int or warmup_steps < 0):
        raise ValueError("Stage 2 warmup_steps must be a nonnegative integer")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("Stage 2 min_lr_ratio must be between zero and one")
    if not math.isfinite(b_loss_weight) or b_loss_weight <= 0:
        raise ValueError("Stage 2 background loss weight must be positive and finite")
    if microbatch_size is None:
        microbatch_size = per_gpu_batch_size
    if not 1 <= microbatch_size <= per_gpu_batch_size:
        raise ValueError("Stage 2 microbatch must be between one and the per-GPU batch size")
    learned_b = b_mode in ("learned", LEARNED_B)
    if learned_b and oracle_b_feedback:
        raise ValueError("Learned background mode cannot enable oracle_b_feedback")
    if learned_b and update_rule != "direct_lead":
        raise ValueError("Learned dimensionless background mode only supports direct_lead")
    if not learned_b and b_mode not in ("oracle", "oracle_readout", "oracle_feedback", TRUE_B_READOUT, TRUE_B_FEEDBACK):
        raise ValueError(f"Unsupported Stage 2 b_mode: {b_mode!r}")
    if b_mode in ("oracle_feedback", TRUE_B_FEEDBACK):
        oracle_b_feedback = True
    direct = update_rule == "direct_lead"
    if direct and (train.lead_bands is None or oracle_b_feedback):
        raise ValueError("Direct lead training needs sampled lead bands and cannot use oracle_b_feedback")
    if not direct and train.lead_bands is not None:
        raise ValueError("Sampled lead bands require the direct lead model")
    sampled_pairs = getattr(train, "random_paired_band", False)
    if random_paired_band is not None and random_paired_band != sampled_pairs:
        raise ValueError("random_paired_band must match the training window sampler")
    physics_weights = {"a": a_loss_weight, "spectrum": spectrum_loss_weight}
    if any(not math.isfinite(weight) or weight < 0 for weight in physics_weights.values()):
        raise ValueError("Stage 2 physics weights must be finite and nonnegative")
    physics_weights = {term: weight for term, weight in physics_weights.items() if weight > 0}
    if a_loss_weight > 0 and (train.horizon < 2 or (direct and not sampled_pairs)):
        raise ValueError("Acceleration supervision needs horizon >= 2 and paired bands for direct leads")
    ae_lr = predictor_lr * AE_LR_RATIO
    if len(optimizer.param_groups) != 1 or (resume_checkpoint is None and not optimizer.state):
        raise ValueError("Expected one AE optimizer group and, for a fresh handoff, its Stage 1 moments")
    if {id(p) for p in optimizer.param_groups[0]["params"]} != {id(p) for p in ae.parameters()}:
        raise ValueError("Stage 1 AdamW must own the live AE parameters")

    torch.manual_seed(SEED)
    if learned_b:
        dynamics = DimensionlessConditionedForecaster(
            ae.encoder.latent_channels, history_length=HISTORY, width=predictor_width, num_heads=HEADS,
            patch_size=PATCH_SIZE, spatiotemporal_depth=spatiotemporal_depth, ffn_dim=ffn_dim,
            update_rule=update_rule, use_reynolds=include_reynolds,
        )
        model = DeterministicJointForecast(ae, dynamics, predict_background=True).to(device)
    else:
        dynamics = ConditionedForecaster(
            ae.encoder.latent_channels, history_length=HISTORY, width=predictor_width, num_heads=HEADS,
            patch_size=PATCH_SIZE, spatiotemporal_depth=spatiotemporal_depth, ffn_dim=ffn_dim, update_rule=update_rule,
        )
        dynamics.dynamics.background_rate.requires_grad_(False)
        model = DeterministicJointForecast(ae, dynamics, oracle_b_feedback=oracle_b_feedback).to(device)
    optimizer.param_groups[0].update(lr=ae_lr, name="ae")
    optimizer.add_param_group({
        "params": [p for p in dynamics.parameters() if p.requires_grad],
        "lr": predictor_lr, "name": "dynamics", "weight_decay": 1e-3, "betas": (0.9, 0.999),
    })
    sampler = DistributedSampler(train, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED, drop_last=True)
    train_loader = DataLoader(train, batch_size=per_gpu_batch_size, sampler=sampler,
                              pin_memory=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=1, pin_memory=True, num_workers=0)
    if probe_updates is not None and (resume_checkpoint is not None or not 1 <= probe_updates < len(train_loader)):
        raise ValueError("Batch probe needs a new run and fewer updates than one full epoch")
    updates = len(train_loader)
    if max_updates_per_epoch is not None:
        updates = min(updates, max_updates_per_epoch)
    total_updates = epochs * updates if probe_updates is None else probe_updates
    summary = None if resume_checkpoint is None else json.loads((output / "training_summary.json").read_text())
    effective_warmup = None
    if lr_schedule == "warmup_cosine":
        effective_warmup = warmup_steps
        if effective_warmup is None and summary is not None:
            effective_warmup = summary["config"].get("warmup_steps")
        if effective_warmup is None:
            effective_warmup = min(300, max(10, total_updates // 10))
    set_learning_rates = partial(
        _set_stage2_learning_rates, optimizer, ae_lr=ae_lr, predictor_lr=predictor_lr,
        total_updates=total_updates, warmup_steps=effective_warmup, min_lr_ratio=min_lr_ratio,
    )
    if learned_b or cadence_stride != 1:
        condition = build_strided_condition(manifest, stride=cadence_stride, include_reynolds=include_reynolds if learned_b else True)
    else:
        condition = {key: manifest[key] for key in ("reynolds_number", "u0_m_s", "diameter_m")}
        condition["dt_phys_s"] = manifest["dt_s"]
        if a_loss_weight > 0:
            condition["dt_ctu"] = build_strided_condition(manifest)["dt_ctu"]
    geometry = train.geometry.to(device)
    spacing = manifest["spacing_m_zyx"]
    options = {"device": device, "amp": True}
    if physics_weights:
        physics = AdaptiveDecodedPhysicsLoss.from_manifest(manifest, geometry.shape[-3:]).to(device)
        options.update(physics=physics, physics_terms=tuple(physics_weights))
    validation_options = {**options, "sample_seed": SEED}
    if probe_updates is not None:
        parallel = model
        if world_size > 1:
            parallel = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=not learned_b)
        return _batch_probe(
            model, parallel, optimizer, train_loader, val_loader, geometry, condition, options, output,
            rank, world_size, probe_updates, microbatch_size=microbatch_size, set_learning_rates=set_learning_rates,
            b_loss_weight=b_loss_weight, physics_weights=physics_weights,
        )
    global_batch = per_gpu_batch_size * world_size
    validation_horizon = val.horizon if stage2_split is None else stage2_split["evaluation"]["horizon"]
    b_rule = LEARNED_B if learned_b else (TRUE_B_FEEDBACK if oracle_b_feedback else TRUE_B_READOUT)
    dynamics_name = f"dimensionless_{update_rule}" if learned_b else f"clean_query_{update_rule}"
    config = {
        "condition": condition, "history_frames": HISTORY, "horizon": train.horizon,
        "validation_horizon": validation_horizon, "dynamics": dynamics_name, "update_rule": update_rule,
        "b_rule": b_rule,
        "model_width": predictor_width, "num_heads": HEADS,
        "ffn_dim": dynamics.dynamics.ffn_dim,
        "spatiotemporal_depth": spatiotemporal_depth, "patch_size": PATCH_SIZE,
        "precision": "bf16", "seed": SEED, "epochs": epochs, "world_size": world_size,
        "save_interval": save_interval,
        "batch_size": global_batch, "per_gpu_batch_size": per_gpu_batch_size, "train_windows": len(train), "val_windows": len(val),
        "per_gpu_microbatch_size": microbatch_size,
        "train_windows_consumed_per_epoch": min(len(sampler) * world_size, updates * global_batch),
        "updates_per_epoch": updates,
        "total_updates": total_updates, "lr_dynamics": predictor_lr, "lr_ae": ae_lr,
        "lr_schedule": lr_schedule, "warmup_steps": effective_warmup,
        "min_lr_ratio": min_lr_ratio if effective_warmup is not None else 0.1,
        "ae_optimizer_state": "inherited", "tensorboard_step_every": DEFAULT_STEP_INTERVAL,
        "tensorboard_rollout_every": tensorboard_rollout_every,
        "a_loss_weight": a_loss_weight, "spectrum_loss_weight": spectrum_loss_weight,
        "random_paired_band": sampled_pairs,
    }
    if spectrum_loss_weight > 0:
        config["spectral_floor"] = physics.spectral_floor
    if learned_b or cadence_stride != 1:
        config["cadence_stride"] = cadence_stride
    if learned_b:
        config["include_reynolds"] = include_reynolds
        config["b_loss_weight"] = b_loss_weight
    if direct:
        config["sampled_lead_bands"] = [list(band) for band in train.lead_bands]
    if stage2_split is not None:
        config["stage2_split"] = stage2_split
    train_leads = ", ".join(f"H{lo}–H{hi}" for lo, hi in train.lead_bands) if direct else f"H{train.horizon}"
    start_epoch = 0
    step = 0
    history = []
    previous_seconds = previous_allocated = previous_reserved = 0.
    if summary is None:
        manager = _setup_artifacts(output, parent_checkpoint, config) if rank == 0 else None
    else:
        previous = summary["config"]
        previous_settings = {
            "ffn_dim": 2 * previous["model_width"], "validation_horizon": previous["horizon"],
            "update_rule": "mode_res", "b_rule": previous["contract"]["b_rule"],
            "lr_schedule": "constant", "warmup_steps": None, "min_lr_ratio": 0.1,
            "a_loss_weight": 0.0, "spectrum_loss_weight": 0.0, "random_paired_band": False,
            "spectral_floor": DEFAULT_SPECTRAL_FLOOR,
            "per_gpu_microbatch_size": previous["per_gpu_batch_size"], **previous,
        }
        runtime_settings = ("epochs", "total_updates", "tensorboard_rollout_every", "save_interval")
        for key, value in config.items():
            if key not in runtime_settings and previous_settings[key] != value:
                raise ValueError(f"Stage 2 resume setting changed: {key}")
        manager = CheckpointManager(output / "checkpoints", "dc_ae_clean_query_joint_ddp",
                                    contract=previous["contract"])
        payload = manager.load_checkpoint(resume_checkpoint, model, optimizer, expected_config=previous)
        start_epoch, step = payload["epoch"], payload["global_step"]
        history = summary["history"]
        if (start_epoch >= epochs or step != start_epoch * updates or step != summary["global_steps"]
                or len(history) != start_epoch or payload["metrics"] != history[-1]):
            raise ValueError("Expected the last completed Stage 2 checkpoint and a larger epoch budget")
        config.update(stage1_config=previous["stage1_config"], contract=previous["contract"],
                      resumed_from_epoch=start_epoch, resumed_from_step=step,
                      resumed_from_sha256=payload["loaded_sha256"])
        initial = summary["initial_validation"]
        previous_seconds = summary["fit_seconds"]
        previous_allocated = summary["peak_allocated_gib"]
        previous_reserved = summary["peak_reserved_gib"]
        del payload
        if rank == 0:
            _publish(output / "budget.json", config)
            print(f"STAGE 2 RESUMED at epoch {start_epoch}, update {step}; target epoch {epochs}, "
                  f"update {config['total_updates']}. Restored AE, predictor and AdamW.", flush=True)
    resumed_step = step
    rollout_diagnostics = None
    best_loss = min((item["val_loss"] for item in history), default=math.inf)
    parallel = model
    if world_size > 1:
        parallel = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=not learned_b)
    parameters = [p for p in model.parameters() if p.requires_grad]
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    physics_start = 3 if learned_b else 2
    tensorboard = Stage1TensorBoard(
        output / "tensorboard", "dc-ae-joint-stage2-ddp", run_dir=tensorboard_run_dir, phase="stage2",
    ) if rank == 0 else nullcontext()
    with tensorboard as tb:
        if rank == 0 and resume_checkpoint is None:
            initial = validate(model, val_loader, geometry, condition, HISTORY, **validation_options)
            _record_validation(tb.writer, initial, 0)
            print(f"Stage 2 ready: {update_rule} train {train_leads}, validation H{validation_horizon}, "
                  f"{config['total_updates']} updates, microbatch={microbatch_size}, lrs={predictor_lr:g}/{ae_lr:g}, "
                  f"TensorBoard={tb.log_dir}; initial validation={initial['val_loss']:.6g}", flush=True)
        dist.barrier()
        for epoch in range(start_epoch + 1, epochs + 1):
            sampler.set_epoch(epoch - 1)
            if direct:
                train.set_epoch(epoch - 1, seed=SEED)
            parallel.train()
            total = torch.zeros(physics_start + len(physics_weights), device=device)
            local_windows = 0
            snapshot_step = None
            for batch in islice(train_loader, updates):
                optimizer.zero_grad(set_to_none=True)
                components = _backward_stage2(parallel, batch, geometry, condition, options, microbatch_size,
                                              b_loss_weight=b_loss_weight, physics_weights=physics_weights)
                audit = _gradient_audit(model) if step == 0 else None
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                set_learning_rates(step)
                optimizer.step()
                step += 1
                window_count = len(batch["norm"])
                total += components.detach() * window_count
                local_windows += window_count
                if step == resumed_step + 1 or step % DEFAULT_STEP_INTERVAL == 0:
                    optimizer.zero_grad(set_to_none=True)
                    means = components.detach().clone()
                    dist.reduce(means, dst=0)
                    if rank == 0:
                        scaled = (means / world_size).tolist()
                        velocity, pressure = scaled[0], scaled[1]
                        if audit is not None:
                            _publish(output / "first_update_gradients.json", audit)
                        scalars = [("loss", velocity + pressure), ("velocity_loss", velocity),
                                   ("pressure_loss", pressure), ("grad_norm", float(grad_norm)),
                                   ("lr_dynamics", optimizer.param_groups[1]["lr"]),
                                   ("lr_ae", optimizer.param_groups[0]["lr"])]
                        if learned_b:
                            scalars.append(("background_loss", scaled[2]))
                        for offset, (term, coefficient) in enumerate(physics_weights.items()):
                            value = scaled[physics_start + offset]
                            scalars.extend(((f"physics_{term}_loss", value),
                                            (f"physics_{term}_weighted_loss", coefficient * value),
                                            (f"physics_{term}_raw_rmse", math.sqrt(value))))
                        for name, value in scalars:
                            tb.writer.add_scalar(f"step/{name}", value, step)
                        print(f"Stage 2 update {step}/{config['total_updates']} loss={velocity + pressure:.6g}",
                              flush=True)
                        snapshot = write_forecast_snapshot(
                            tb.writer, step, model, val_loader, geometry, condition, HISTORY, spacing,
                            section_leads=VALIDATION_LOG_LEADS, max_rmse_lead=max(VALIDATION_LOG_LEADS),
                            **validation_options,
                        )
                        _record_validation(tb.writer, snapshot, step)
                        snapshot_step = step
                    dist.barrier()
                if tensorboard_rollout_every and step % tensorboard_rollout_every == 0:
                    optimizer.zero_grad(set_to_none=True)
                    if rank == 0:
                        if rollout_diagnostics is None:
                            if test_windows is None and data_archive is not None and cadence_stride == 1:
                                test_windows, _ = load_re350k_held_out_windows(data_archive, HISTORY)
                            train_issue = max(ISSUE, train.first_issue_step)
                            rollout_diagnostics = [Re350kRolloutDiagnostics(train, manifest, issue=train_issue)]
                            if test_windows is not None:
                                rollout_diagnostics.append(Re350kRolloutDiagnostics.for_test(test_windows, manifest))
                        for diagnostic in rollout_diagnostics:
                            diagnostic.log(tb.writer, step, model, geometry, condition, amp=options["amp"])
                    dist.barrier()
            optimizer.zero_grad(set_to_none=True)
            dist.reduce(total, dst=0)
            memory = torch.tensor(_peak_cuda_memory_gib(device), device=device)
            dist.reduce(memory, dst=0, op=dist.ReduceOp.MAX)
            if rank == 0:
                result = snapshot if snapshot_step == step else validate(
                    model, val_loader, geometry, condition, HISTORY, **validation_options,
                )
                epoch_windows = local_windows * world_size
                result.update(epoch=epoch, global_step=step, train_loss=float(total[:2].sum()) / epoch_windows)
                if learned_b:
                    result["train_background_loss"] = float(total[2]) / epoch_windows
                for offset, term in enumerate(physics_weights):
                    result[f"train_physics_{term}_loss"] = float(total[physics_start + offset]) / epoch_windows
                if snapshot_step != step:
                    _record_validation(tb.writer, result, step)
                best = result["val_loss"] < best_loss
                best_loss = min(best_loss, result["val_loss"])
                history.append(result)
                if best or epoch == epochs or epoch % save_interval == 0:
                    checkpoint = manager.save_checkpoint(
                        epoch, step, model, optimizer, config=config, metrics=result, is_best=best,
                        sampler_state={"seed": SEED, "epoch": epoch - 1, "world_size": world_size},
                    )
                    peak_alloc, peak_reserved = memory.tolist()
                    # Publish history through the last resumable snapshot.
                    _publish(output / "training_summary.json", {
                        "config": config, "global_steps": step, "history": history, "initial_validation": initial,
                        "latest_checkpoint": checkpoint.name,
                        "best_checkpoint": json.loads(manager.best_pointer_path.read_text()),
                        "fit_seconds": previous_seconds + perf_counter() - started,
                        "peak_allocated_gib": max(previous_allocated, peak_alloc),
                        "peak_reserved_gib": max(previous_reserved, peak_reserved), "tensorboard_dir": str(tb.log_dir),
                    })
                print(f"Stage 2 epoch {epoch}/{epochs}: validation={result['val_loss']:.6g}", flush=True)
            dist.barrier()
    return history if rank == 0 else None
