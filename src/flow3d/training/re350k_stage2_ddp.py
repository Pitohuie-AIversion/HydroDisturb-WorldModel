"""Deterministic Stage 2 on live DC-AE latents with oracle or learned background."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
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
    DIRECT_LEAD_BANDS, load_re350k_held_out_windows, load_re350k_temporal_windows, load_re350k_windows,
)
from flow3d.models.dimensionless_predictor import (
    DimensionlessConditionedForecaster, background_huber_loss, target_background_coordinates,
)
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.forecast_diagnostics import write_forecast_snapshot
from flow3d.training.joint_forecast import step_batch, validate
from flow3d.training.re350k_rollout_diagnostics import DEFAULT_ROLLOUT_INTERVAL, ISSUE, Re350kRolloutDiagnostics
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, Stage1TensorBoard
from stage1.io.checkpoint import CheckpointManager, sha256_file


HISTORY, HORIZON, SEED = 4, 2, 42
WIDTH, HEADS, DEPTH, PATCH_SIZE = 256, 4, 6, 1
LR_DYNAMICS = 1e-4
AE_LR_RATIO = 0.1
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
    if b_mode == "learned" or rollout.startswith("dimensionless-"):
        if update_rule != "direct_lead":
            raise ValueError("Learned dimensionless background mode only supports direct_lead")
        return horizon, update_rule, LEARNED_B
    return horizon, update_rule, "oracle_feedback" if oracle_feedback else "oracle_readout"


def resolve_cadence_stride(manifest, *, cadence_stride=None, auto_cadence=False, target_dt_ctu=.28):
    if cadence_stride is not None or not auto_cadence:
        return 1 if cadence_stride is None else cadence_stride
    native_dt_ctu = build_strided_condition(manifest)["dt_ctu"]
    return select_cadence_stride(native_dt_ctu, target_dt_ctu=target_dt_ctu)


def load_stage2_windows(archive, history, horizon, *, update_rule, cadence_stride: int = 1):
    lead_bands = DIRECT_LEAD_BANDS if update_rule == "direct_lead" else None
    return load_re350k_windows(archive, history, horizon, lead_bands=lead_bands, cadence_stride=cadence_stride)


def load_stage2_temporal_windows(archive, history, horizon, *, update_rule, cadence_stride):
    train, test, manifest, split = load_re350k_temporal_windows(
        archive, history, horizon, sparse_targets=update_rule == "direct_lead", cadence_stride=cadence_stride,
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
                amp, generator=None, matching_targets=None, lead_steps=None):
        if matching_targets is not None:
            raise ValueError("Clean/Query Mode-Res does not use flow-matching supervision")
        with torch.autocast(history.device.type, dtype=torch.bfloat16, enabled=amp):
            z = self.ae.encode(history, geometry)
            if self.predict_background:
                return self._learned_forecast(z, history_b, future_b, geometry, conditions, origin_s, amp, lead_steps)
            predicted_z, _ = self.dynamics(
                z, history_b, conditions, origin_s, future_b.shape[1],
                mixed_precision=amp, predict_background=False, detach_feedback=False,
                feedback_background=future_b if self.oracle_b_feedback else None,
                lead_steps=lead_steps,
            )
            prediction = self.ae.decode(predicted_z, geometry, b=future_b)["phys_fields"]
        return prediction, None

    def _learned_forecast(self, z, history_b, future_b, geometry, conditions, origin_s, amp, lead_steps):
        predictor = self.dynamics.dynamics
        predicted_z, predicted_b, pred_b_coords = self.dynamics(
            z, history_b, conditions, origin_s, future_b.shape[1],
            mixed_precision=amp, predict_background=True,
            lead_steps=lead_steps, return_background_coords=True,
        )
        prediction = self.ae.decode(predicted_z, geometry, b=predicted_b.detach())["phys_fields"]
        anchor_b = history_b[:, -1:].expand_as(future_b)
        true_coords = target_background_coordinates(anchor_b, future_b, predictor.scale_floors)
        b_loss = background_huber_loss(pred_b_coords, true_coords, beta=self.b_huber_beta)
        return prediction, b_loss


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
    for row in result["per_lead"]:
        for method in ("forecast", "persistence_same_b"):
            for metric, value in row[method].items():
                writer.add_scalar(f"validation/H{row['lead']}/{method}/{metric}", value, step)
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


def _batch_probe(model, parallel, optimizer, train_loader, val_loader, geometry, condition,
                 options, output, rank, world_size, updates, *, b_loss_weight=1.0):
    device = geometry.device
    if rank == 0:
        validate(model, val_loader, geometry, condition, HISTORY, sample_seed=SEED, **options)
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    parallel.train()
    for batch in islice(train_loader, updates):
        optimizer.zero_grad(set_to_none=True)
        errors, aux_loss, _, _, _ = step_batch(parallel, batch, geometry, condition, HISTORY, **options)
        objective = errors.mean(dim=(0, 1)).sum()
        if aux_loss is not None:
            objective = objective + b_loss_weight * aux_loss
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        validate(model, val_loader, geometry, condition, HISTORY, sample_seed=SEED, **options)
    torch.cuda.synchronize(device)
    local = torch.tensor([
        torch.cuda.max_memory_allocated(device) / 2**30,
        torch.cuda.max_memory_reserved(device) / 2**30,
        torch.cuda.get_device_properties(device).total_memory / 2**30,
        perf_counter() - started,
    ], device=device, dtype=torch.float64)
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    if rank == 0:
        allocated, reserved, capacity, elapsed = zip(*(item.tolist() for item in gathered), strict=True)
        batch_size = train_loader.batch_size
        report = {
            "per_gpu_batch_size": batch_size, "completed_updates": updates,
            "peak_allocated_gib": allocated, "peak_reserved_gib": reserved, "capacity_gib": capacity,
            "windows_per_second": updates * world_size * batch_size / max(elapsed),
        }
        output.mkdir(parents=True, exist_ok=True)
        _publish(output / "batch_probe.json", report)
        print("BATCH PROBE", report, flush=True)


def _backward_stage2(model, batch, geometry, condition, options, microbatch_size, *, b_loss_weight=1.0):
    if not math.isfinite(b_loss_weight) or b_loss_weight <= 0:
        raise ValueError("b_loss_weight must be positive and finite")
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    learned_b = getattr(raw_model, "predict_background", False)
    count = len(batch["norm"])
    components = torch.zeros(3 if learned_b else 2, device=geometry.device)
    for start in range(0, count, microbatch_size):
        part = {key: value[start:start + microbatch_size] for key, value in batch.items()}
        weight = len(part["norm"]) / count
        errors, aux_loss, _, _, _ = step_batch(model, part, geometry, condition, HISTORY, **options)
        field_loss = errors.mean(dim=(0, 1)) * weight
        objective = field_loss.sum()
        if aux_loss is not None:
            objective = objective + (b_loss_weight * aux_loss) * weight
            components[2] += aux_loss.detach() * weight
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
               b_mode="oracle_readout", b_loss_weight=1.0, cadence_stride=1, include_reynolds=False):
    """Fit live AE and dynamics, optionally resuming both and their optimizer."""
    device = torch.device(device)
    output = Path(output)
    if world_size not in (1, 2) or len(train) < world_size or not len(val):
        raise ValueError("Stage 2 requires one or two GPUs, training windows for every rank and validation")
    if min(epochs, per_gpu_batch_size, spatiotemporal_depth) < 1 or (
        max_updates_per_epoch is not None and max_updates_per_epoch < 1
    ):
        raise ValueError("Stage 2 epochs and update limit must be positive")
    if tensorboard_rollout_every < 0:
        raise ValueError("TensorBoard rollout interval must be nonnegative")
    if not math.isfinite(predictor_lr) or predictor_lr <= 0:
        raise ValueError("Stage 2 predictor learning rate must be positive and finite")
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
    updates = len(train_loader)
    if max_updates_per_epoch is not None:
        updates = min(updates, max_updates_per_epoch)
    if learned_b or cadence_stride != 1:
        condition = build_strided_condition(manifest, stride=cadence_stride, include_reynolds=include_reynolds if learned_b else True)
    else:
        condition = {key: manifest[key] for key in ("reynolds_number", "u0_m_s", "diameter_m")}
        condition["dt_phys_s"] = manifest["dt_s"]
    geometry = train.geometry.to(device)
    spacing = manifest["spacing_m_zyx"]
    options = {"device": device, "amp": True}
    validation_options = {**options, "sample_seed": SEED}
    if probe_updates is not None:
        if resume_checkpoint is not None or not 1 <= probe_updates < len(train_loader):
            raise ValueError("Batch probe needs a new run and fewer updates than one full epoch")
        parallel = model
        if world_size > 1:
            parallel = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
        return _batch_probe(
            model, parallel, optimizer, train_loader, val_loader, geometry, condition, options, output,
            rank, world_size, probe_updates, b_loss_weight=b_loss_weight,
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
        "batch_size": global_batch, "per_gpu_batch_size": per_gpu_batch_size, "train_windows": len(train), "val_windows": len(val),
        "per_gpu_microbatch_size": microbatch_size,
        "train_windows_consumed_per_epoch": min(len(sampler) * world_size, updates * global_batch),
        "updates_per_epoch": updates,
        "total_updates": epochs * updates, "lr_dynamics": predictor_lr, "lr_ae": ae_lr,
        "ae_optimizer_state": "inherited", "tensorboard_step_every": DEFAULT_STEP_INTERVAL,
        "tensorboard_rollout_every": tensorboard_rollout_every,
    }
    if learned_b or cadence_stride != 1:
        config["cadence_stride"] = cadence_stride
    if learned_b:
        config["include_reynolds"] = include_reynolds
        config["b_loss_weight"] = b_loss_weight
    if direct:
        config["sampled_lead_bands"] = [list(band) for band in train.lead_bands]
    if stage2_split is not None:
        config["stage2_split"] = stage2_split
    train_leads = "one target H1–H8 and one H9–H100 per window" if direct else f"H{train.horizon}"
    start_epoch = 0
    step = 0
    history = []
    previous_seconds = previous_allocated = previous_reserved = 0.
    if resume_checkpoint is None:
        manager = _setup_artifacts(output, parent_checkpoint, config) if rank == 0 else None
    else:
        summary = json.loads((output / "training_summary.json").read_text())
        previous = summary["config"]
        previous_settings = {
            "ffn_dim": 2 * previous["model_width"], "validation_horizon": previous["horizon"],
            "update_rule": "mode_res", "b_rule": previous["contract"]["b_rule"],
            "per_gpu_microbatch_size": previous["per_gpu_batch_size"], **previous,
        }
        for key, value in config.items():
            if key not in ("epochs", "total_updates", "tensorboard_rollout_every") and previous_settings[key] != value:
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
        parallel = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    tensorboard = Stage1TensorBoard(
        output / "tensorboard", "dc-ae-joint-stage2-ddp", run_dir=tensorboard_run_dir,
        phase="stage2" if tensorboard_run_dir is not None else None,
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
            total = torch.zeros(3 if learned_b else 2, device=device)
            local_windows = 0
            snapshot_step = None
            for batch in islice(train_loader, updates):
                optimizer.zero_grad(set_to_none=True)
                components = _backward_stage2(parallel, batch, geometry, condition, options, microbatch_size,
                                              b_loss_weight=b_loss_weight)
                audit = _gradient_audit(model) if step == 0 else None
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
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
                                   ("lr_dynamics", predictor_lr), ("lr_ae", ae_lr)]
                        if learned_b:
                            scalars.append(("background_loss", scaled[2]))
                        for name, value in scalars:
                            tb.writer.add_scalar(f"step/{name}", value, step)
                        print(f"Stage 2 update {step}/{config['total_updates']} loss={velocity + pressure:.6g}",
                              flush=True)
                        snapshot = write_forecast_snapshot(
                            tb.writer, step, model, val_loader, geometry, condition, HISTORY, spacing,
                            **validation_options,
                        )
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
            memory = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30,
                                   torch.cuda.max_memory_reserved(device) / 2**30], device=device)
            dist.reduce(memory, dst=0, op=dist.ReduceOp.MAX)
            if rank == 0:
                result = snapshot if snapshot_step == step else validate(
                    model, val_loader, geometry, condition, HISTORY, **validation_options,
                )
                result.update(epoch=epoch, global_step=step,
                              train_loss=float(total[:2].sum()) / (local_windows * world_size))
                if learned_b:
                    result["train_background_loss"] = float(total[2]) / (local_windows * world_size)
                _record_validation(tb.writer, result, step)
                best = result["val_loss"] < best_loss
                best_loss = min(best_loss, result["val_loss"])
                manager.save_checkpoint(
                    epoch, step, model, optimizer, config=config, metrics=result, is_best=best,
                    sampler_state={"seed": SEED, "epoch": epoch - 1, "world_size": world_size},
                )
                history.append(result)
                peak_alloc, peak_reserved = memory.tolist()
                _publish(output / "training_summary.json", {
                    "config": config, "global_steps": step, "history": history, "initial_validation": initial,
                    "best_checkpoint": json.loads(manager.best_pointer_path.read_text()),
                    "fit_seconds": previous_seconds + perf_counter() - started,
                    "peak_allocated_gib": max(previous_allocated, peak_alloc),
                    "peak_reserved_gib": max(previous_reserved, peak_reserved), "tensorboard_dir": str(tb.log_dir),
                })
                print(f"Stage 2 epoch {epoch}/{epochs}: validation={result['val_loss']:.6g}", flush=True)
            dist.barrier()
    return history if rank == 0 else None
