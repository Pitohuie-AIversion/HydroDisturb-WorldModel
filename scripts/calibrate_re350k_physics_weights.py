"""Measure decoded-physics gradient ratios at fresh and trained Re350k Stage 2 weights."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from flow3d.data.cadence import build_strided_condition
from flow3d.data.re350k_windows import (
    Re350kWindows, _TEMPORAL_TRAIN_FRAMES, _load_prepared, build_stratified_lead_bands,
)
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.dimensionless_predictor import DimensionlessConditionedForecaster
from flow3d.training.decoded_physics_losses import AdaptiveDecodedPhysicsLoss
from flow3d.training.joint_forecast import mean_forecast_losses, step_batch
from flow3d.training.re350k_stage2_ddp import DeterministicJointForecast
from stage1.io.checkpoint import sha256_file

ARTIFACTS = REPO / "artifacts/dc-re350k-stage12"
STAGE2_RUN = ARTIFACTS / "stage2-dimensionless-direct-6layers-width256-ffn512-2gpu-batch8-stride3-native180-4bands-temporal80-20"
DEFAULT_STAGE1 = ARTIFACTS / "single-gpu-batch4-from-scratch/stage1/checkpoints/dc_ae_head_a_ddp_epoch_000003_step_000000924.pt"
DEFAULT_STAGE2 = STAGE2_RUN / "checkpoints/dc_ae_clean_query_joint_ddp_epoch_000094_step_000004794.pt"
STRIDE, HORIZON, WINDOWS, BATCH_SIZE = 3, 60, 12, 2
TARGET_DYNAMICS_RATIO = 0.035
MAX_DECODER_RATIO = 0.030
NEAR_WALL_WEIGHT = 0.0
PHYSICS_TERMS = ("a", "sdf_spectrum")
OBJECTIVES = ("main", *PHYSICS_TERMS)
GIB = 1024 ** 3


def _train_windows(archive, history, seed):
    norm, b, geometry, times, manifest = _load_prepared(archive)
    split = _TEMPORAL_TRAIN_FRAMES
    bands = build_stratified_lead_bands(HORIZON)
    train = Re350kWindows(
        norm[:split], b[:split], geometry, list(range(1, split + 1)), times[:split], history, HORIZON,
        lead_bands=bands, cadence_stride=STRIDE, random_paired_band=True,
    )
    train.set_epoch(0, seed=seed)
    indices = np.linspace(0, len(train) - 1, WINDOWS, dtype=np.int64)
    return train, indices.tolist(), manifest


def _new_model(stage1, stage2, device):
    config = stage2["config"]
    torch.manual_seed(config["seed"])
    ae = Flow3DStage1Autoencoder.from_config(stage1["config"])
    ae.load_state_dict(stage1["model_state_dict"], strict=True)
    if ae.probe is not None:
        raise ValueError("Expected a Stage 1 DC-AE checkpoint with no latent physics probe")
    # Stage 2 resets the seed after constructing the parent AE.
    torch.manual_seed(config["seed"])
    dynamics = DimensionlessConditionedForecaster(
        ae.encoder.latent_channels, history_length=config["history_frames"],
        width=config["model_width"], num_heads=config["num_heads"], patch_size=config["patch_size"],
        spatiotemporal_depth=config["spatiotemporal_depth"], ffn_dim=config["ffn_dim"],
        update_rule=config["update_rule"], use_reynolds=config["include_reynolds"],
    )
    return DeterministicJointForecast(ae, dynamics, predict_background=True).to(device).eval()


def _gradient_norm(grads):
    norms = [torch.linalg.vector_norm(grad.detach().float()) for grad in grads if grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0


def _measure_batch(model, physics, batch, history, geometry, condition, device):
    errors, _, _, _, _, decoded = step_batch(
        model, batch, geometry, condition, history, device=device, amp=True,
        physics=physics, physics_terms=PHYSICS_TERMS,
    )
    components = mean_forecast_losses(errors, batch["lead_weights"])
    objectives = {"main": components.sum(), **{term: decoded[term]["loss"] for term in PHYSICS_TERMS}}
    dynamics = tuple(model.dynamics.parameters())
    decoder = (*model.ae.decoder.parameters(), *model.ae.head.parameters())
    background = {id(p) for p in model.dynamics.dynamics.background_mlp.parameters()}
    background_slots = [index for index, p in enumerate(dynamics) if id(p) in background]

    metrics = {}
    for name, loss in objectives.items():
        grads = torch.autograd.grad(loss, (*dynamics, *decoder), retain_graph=name != OBJECTIVES[-1],
                                    allow_unused=True)
        background_norm = _gradient_norm(grads[index] for index in background_slots)
        if background_norm != 0.0:
            raise RuntimeError(f"Detached background received {name} gradient {background_norm}")
        row = {
            "loss": float(loss.detach()),
            "grad_dyn_l2": _gradient_norm(grads[:len(dynamics)]),
            "grad_ae_decoder_l2": _gradient_norm(grads[len(dynamics):]),
            "grad_background_head_l2": background_norm,
        }
        if name == "main":
            row.update(velocity_loss=float(components[0].detach()), pressure_loss=float(components[1].detach()))
        else:
            row["raw_rmse"] = float(decoded[name]["raw_rmse"])
        if any(not math.isfinite(value) for value in row.values()):
            raise FloatingPointError(f"Nonfinite gradient measurement for {name}")
        metrics[name] = row
    return metrics


def _operating_point(model, physics, loader, history, geometry, condition, device, label):
    batches = []
    for number, batch in enumerate(loader, start=1):
        rows = _measure_batch(model, physics, batch, history, geometry, condition, device)
        batches.append({
            "issue_steps": (batch["target_steps"][:, 0] - STRIDE * batch["lead_steps"][:, 0]).tolist(),
            "target_steps": batch["target_steps"].tolist(), "lead_steps": batch["lead_steps"].tolist(),
            "lead_pair_indices": batch["lead_pair_indices"].tolist(),
            "lead_weights": batch["lead_weights"].tolist(),
            "objectives": rows,
        })
        print(f"{label} batch {number}/{len(loader)} main={rows['main']['loss']:.6g} "
              f"peak reserved={torch.cuda.max_memory_reserved(device) / GIB:.2f} GiB", flush=True)

    summary = {}
    for objective in OBJECTIVES:
        summary[objective] = {}
        for metric in batches[0]["objectives"][objective]:
            values = [row["objectives"][objective][metric] for row in batches]
            summary[objective][metric] = float(np.sqrt(np.mean(np.square(values)))) if (
                metric.startswith("grad_") or metric == "raw_rmse"
            ) else float(np.mean(values))
    return {"summary": summary, "batches": batches}


def _calibrate_weights(points, target_dynamics_ratio=TARGET_DYNAMICS_RATIO, max_decoder_ratio=MAX_DECODER_RATIO):
    weights = {}
    for term in PHYSICS_TERMS:
        limits = []
        for point, result in points.items():
            summary = result["summary"]
            main, row = summary["main"], summary[term]
            dyn, dec = row["grad_dyn_l2"], row["grad_ae_decoder_l2"]
            dyn_limit = target_dynamics_ratio * main["grad_dyn_l2"] / dyn if dyn else None
            dec_limit = max_decoder_ratio * main["grad_ae_decoder_l2"] / dec if dec else None
            if point == "fresh_stage2" and main["grad_ae_decoder_l2"] == 0:
                dec_limit = None
            row["weight_for_target_dynamics_ratio"] = dyn_limit
            row["weight_for_max_decoder_ratio"] = dec_limit
            limits.extend(limit for limit in (dyn_limit, dec_limit) if limit is not None)
        weight = weights[term] = min(limits, default=0.0)
        for result in points.values():
            summary = result["summary"]
            main, row = summary["main"], summary[term]
            for ratio, measure in (("dynamics_gradient", "grad_dyn_l2"),
                                   ("decoder_gradient", "grad_ae_decoder_l2"), ("loss", "loss")):
                row[f"weighted_{ratio}_ratio"] = weight * row[measure] / main[measure] if main[measure] else None
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-archive", type=Path, default=REPO / "artifacts/maisi-re350k-stage1-fqFnB3")
    parser.add_argument("--stage1-checkpoint", type=Path, default=DEFAULT_STAGE1)
    parser.add_argument("--stage2-checkpoint", type=Path, default=DEFAULT_STAGE2)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "physics_weight_calibration.json")
    parser.add_argument("--target-dynamics-ratio", type=float, default=TARGET_DYNAMICS_RATIO)
    parser.add_argument("--max-decoder-ratio", type=float, default=MAX_DECODER_RATIO)
    args = parser.parse_args()
    if any(not math.isfinite(ratio) or ratio < 0 for ratio in (args.target_dynamics_ratio, args.max_decoder_ratio)):
        parser.error("Gradient ratios must be finite and nonnegative")

    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    torch.cuda.reset_peak_memory_stats(device)
    stage1 = torch.load(args.stage1_checkpoint, map_location="cpu", mmap=True, weights_only=True)
    stage2 = torch.load(args.stage2_checkpoint, map_location="cpu", mmap=True, weights_only=True)
    config = stage2["config"]
    parent_digest = sha256_file(args.stage1_checkpoint)
    if (stage2["contract"]["stage1_parent_sha256"] != parent_digest or
            config["b_rule"] != "learned_dimensionless" or config["cadence_stride"] != STRIDE):
        raise ValueError("Expected compatible Stage 1 and learned dimensionless Stage 2 checkpoints")
    history = config["history_frames"]
    train, indices, manifest = _train_windows(args.data_archive, history, config["seed"])
    if sha256_file(args.data_archive / "split_manifest.json") != stage1["contract"]["split_sha256"]:
        raise ValueError("Prepared archive differs from the Stage 1 checkpoint's registration")
    loader = DataLoader(Subset(train, indices), batch_size=BATCH_SIZE, num_workers=0)
    condition = build_strided_condition(manifest, stride=STRIDE, include_reynolds=config["include_reynolds"])
    if condition != config["condition"]:
        raise ValueError("Stage 2 checkpoint condition differs from the calibration condition")

    geometry = train.geometry.to(device)
    physics = AdaptiveDecodedPhysicsLoss.from_manifest(manifest, geometry.shape[-3:]).to(device)
    model = _new_model(stage1, stage2, device)
    points = {"fresh_stage2": _operating_point(model, physics, loader, history, geometry, condition, device, "fresh")}
    model.load_state_dict(stage2["model_state_dict"], strict=True)
    points["trained_stage2"] = _operating_point(model, physics, loader, history, geometry, condition, device, "trained")
    weights = _calibrate_weights(points, args.target_dynamics_ratio, args.max_decoder_ratio)
    report = {
        "schema": "flow3d.re350k.decoded_physics_calibration.v2",
        "calibrated_physics_weights": weights,
        "spectral_floor": physics.spectral_floor,
        "target_dynamics_gradient_ratio": args.target_dynamics_ratio,
        "max_decoder_gradient_ratio": args.max_decoder_ratio,
        "weight_method": "Minimum of the dynamics and decoder limits across fresh and trained Stage 2.",
        "gradient_aggregation": "Root mean square of L2 parameter-gradient norms over six batches. Each batch gradient is for the mean over its windows and leads.",
        "loss_aggregation": "Mean of batch losses and root mean square of batch raw RMSEs.",
        "main_loss": "Lead-weighted Stage 2 velocity + pressure field loss",
        "near_wall_velocity_weight": NEAR_WALL_WEIGHT,
        "decoder_parameters": "ae.decoder and ae.head",
        "background_head_parameters": "dynamics.dynamics.background_mlp",
        "background_gradient_audit": "Each measured objective has zero background MLP gradient norm.",
        "precision": "BF16 model autocast and FP32 physics objectives",
        "device": str(device), "gpu": props.name,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
        "batch_size": BATCH_SIZE, "windows": WINDOWS, "window_indices_zero_based": indices,
        "lead_horizon": HORIZON, "history_frames": history, "condition": condition,
        "random_paired_band": True, "seed": config["seed"],
        "archive": str(args.data_archive.resolve()),
        "stage1_checkpoint": {"path": str(args.stage1_checkpoint.resolve()), "sha256": parent_digest,
                              "epoch": stage1["epoch"], "global_step": stage1["global_step"]},
        "stage2_checkpoint": {"path": str(args.stage2_checkpoint.resolve()), "sha256": sha256_file(args.stage2_checkpoint),
                              "epoch": stage2["epoch"], "global_step": stage2["global_step"],
                              "architecture": {key: config[key] for key in (
                                  "model_width", "num_heads", "spatiotemporal_depth", "ffn_dim", "patch_size",
                              )}},
        "operating_points": points,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(weights), flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
