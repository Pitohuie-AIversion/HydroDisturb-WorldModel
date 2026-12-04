"""Train a small latent forecast model, score a free rollout, or predict from saved history."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np
import torch

from flow3d.contracts import condition_cadence
from flow3d.data.latent_cache import export_latent_cache, load_evaluation_cache, load_latent_cache
from flow3d.metrics.rollout import aggregate_cross_re_rollout, score_rollout_frame_si
from flow3d.models.dynamics import validate_increment_factor
from flow3d.physics.readout import apply_decode_residual_anchoring, compute_decode_residual
from flow3d.training.dynamics import ConditionedForecaster, train_conditioned
from flow3d.training.forecast import (
    ModeResForecaster,
    delta_z_rollout,
    load_forecaster,
    rollout_latents,
    save_forecaster,
    train_forecaster,
)
from stage1.io.manifest import sha256_file


def add_increment_factor_argument(parser, *, training=False):
    def parse_factor(text):
        try:
            return validate_increment_factor(float(text))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("expected a finite increment factor in [0, 1]") from exc

    default = "default: 1" if training else "default: checkpoint setting, 1 for legacy checkpoints"
    parser.add_argument("--increment-factor", type=parse_factor, metavar="ALPHA",
                        help=f"Clean/Query Mode-Res latent increment fraction in [0, 1] for physical "
                             f"leads 2 onward. The first lead always uses 1 ({default}).")


def mode_res_prediction_options(model, increment_factor):
    if isinstance(model, ConditionedForecaster):
        factor = model.increment_factor if increment_factor is None else validate_increment_factor(increment_factor)
        return {"increment_factor": factor}
    if increment_factor is not None:
        raise ValueError("--increment-factor requires a Clean/Query Mode-Res checkpoint")
    return {}


@torch.inference_mode()
def decode_frame(decoder, z, b, geometry, spacing, device):
    result = decoder.decode(z[None].to(device), geometry, b=b[None].to(device), spacing_zyx=spacing)
    field = result["phys_fields"][0].float().cpu().numpy()
    if not np.isfinite(field).all():
        raise ValueError("decoder produced a non-finite forecast in physical units")
    return field


@torch.inference_mode()
def forecast_latents(model, segment, start, length, horizon, device, *, baseline=False, increment_factor=None):
    history = slice(start, start + length)
    z = torch.as_tensor(segment["z_clean"][history], device=device)
    b = torch.as_tensor(segment["b"][history], device=device)
    dt_ctu = condition_cadence(segment["conditions"], "dt_ctu", required=True)
    if baseline:
        if increment_factor is not None:
            raise ValueError("the Delta-z baseline uses the full observed increment")
        return delta_z_rollout(z, b, horizon, dt_ctu=dt_ctu)
    options = mode_res_prediction_options(model, increment_factor)
    if isinstance(model, ModeResForecaster):
        return rollout_latents(model, z, b, horizon, dt_ctu=dt_ctu)
    origin = float(segment["time_physical_s"][start + length - 1])
    learned_z, learned_b = model(z[None], b[None], [segment["conditions"]], [origin], horizon, **options)
    return learned_z[0], learned_b[0]


def _validate_anchor_gamma(gamma):
    if gamma is None:
        return None
    if (isinstance(gamma, bool) or not isinstance(gamma, (int, float))
            or not math.isfinite(gamma) or not (0.0 <= float(gamma) <= 1.0)):
        raise ValueError("anchor_residual_gamma must be finite and in [0, 1]")
    return float(gamma)


def forecast_window(model, decoder, segment, start, length, horizon, device, *, baseline=False, increment_factor=None,
                    observe_decoded=None, decode_fields=True, anchor_si=None, anchor_residual_gamma=None):
    gamma = _validate_anchor_gamma(anchor_residual_gamma)
    if gamma is not None:
        if not decode_fields:
            raise ValueError("decode residual anchoring requires decode_fields=True")
        if anchor_si is None:
            raise ValueError("decode residual anchoring requires anchor_si")
        origin_idx = start + length - 1
        orig_z = torch.as_tensor(segment["z_clean"][origin_idx], device=device)
        orig_b = torch.as_tensor(segment["b"][origin_idx], device=device)
    z, b = forecast_latents(model, segment, start, length, horizon, device,
                            baseline=baseline, increment_factor=increment_factor)
    geometry = torch.as_tensor(segment["geometry"], device=device)[None]
    if gamma is not None:
        decoded_origin = decode_frame(decoder, orig_z, orig_b, geometry, segment["spacing_star"], device)
        mask_bool = np.asarray(segment["geometry"][0]) > 0.5
        decode_res = compute_decode_residual(decoded_origin, anchor_si, fluid_mask=mask_bool)
    fields = []
    for lead, (frame_z, frame_b) in enumerate(zip(z, b, strict=True), start=1):
        field = decode_frame(decoder, frame_z, frame_b, geometry, segment["spacing_star"], device) if decode_fields else None
        if observe_decoded is not None:
            observe_decoded(frame_z, frame_b, field)
        if decode_fields:
            if gamma is not None:
                field = apply_decode_residual_anchoring(field, decode_res, lead, gamma, fluid_mask=mask_bool)
            fields.append(field)
    return np.stack(fields) if decode_fields else None


def write_prediction(path, fields, segment, origin, lead_steps, *, sampling=None):
    # Forecast timestamps depend only on the origin and the known sampling interval.
    conditions = segment["conditions"]
    time_s = float(segment["time_physical_s"][origin])
    time_ctu = float(segment["time_nondim_ctu"][origin])
    field_record = (dict(fields=fields, channels=["u", "v", "w", "p"], units=["m/s", "m/s", "m/s", "Pa"],
                         axis_order="T,C,Z,Y,X") if fields is not None else {})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".forecast-", delete=False) as output:
        temp = Path(output.name)
    try:
        with temp.open("wb") as output:
            np.savez_compressed(
                output, **field_record, fluid_mask=np.asarray(segment["geometry"][0]) > 0.5,
                spacing_zyx_m=segment["spacing_m"], trajectory_id=segment["trajectory_id"],
                origin_step=segment["step_indices"][origin], origin_time_s=time_s, lead_steps=lead_steps,
                time_physical_s=time_s + lead_steps * condition_cadence(conditions, "dt_phys_s", required=True),
                time_nondim_ctu=time_ctu + lead_steps * condition_cadence(conditions, "dt_ctu", required=True),
                **(sampling or {}),
            )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


_SUMMARY_METRICS = (
    "velocity_vector_rmse_m_s",
    "pressure_rmse_pa",
    "velocity_vrmse",
    "pressure_nrmse",
    "first_shell_velocity_vector_rmse_m_s",
    "first_shell_velocity_vrmse",
    "near_wall_velocity_vector_rmse_m_s",
    "near_wall_velocity_vrmse",
)


def summarize(rows):
    """Average over origins within each ancestor, then weight ancestors equally."""
    by_lead = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        for name, score in row["scores"].items():
            by_lead[row["lead_steps"]][name][row["ancestor_id"]].append(score)
    result = []
    for lead, methods in sorted(by_lead.items()):
        means = {}
        for name, ancestors in methods.items():
            summary = {}
            for metric in _SUMMARY_METRICS:
                anc_means = [
                    float(np.mean([point[metric] for point in points if point.get(metric) is not None]))
                    for points in ancestors.values()
                    if any(point.get(metric) is not None for point in points)
                ]
                summary[metric] = float(np.mean(anc_means)) if anc_means else None
            means[name] = summary
        result.append({"lead_steps": lead, "methods": means})
    return result


def _score_origin(model, decoder, segment, start, history, horizon, device, observations, geometry, sample_path,
                  prediction_options, *, anchor_residual_gamma=None):
    gamma = _validate_anchor_gamma(anchor_residual_gamma)
    origin = start + history - 1
    mask = segment["geometry"][0]
    geom = segment.get("geometry")
    u0_m_s = segment["conditions"].get("u0_m_s")
    if gamma is not None:
        mask_bool = np.asarray(mask) > 0.5
        orig_z = torch.as_tensor(segment["z_clean"][origin], device=device)
        orig_b = torch.as_tensor(segment["b"][origin], device=device)
        decoded_origin = decode_frame(decoder, orig_z, orig_b, geometry, segment["spacing_star"], device)
        decode_res = compute_decode_residual(decoded_origin, observations[origin], fluid_mask=mask_bool)
    learned = forecast_latents(model, segment, start, history, horizon, device, **prediction_options)
    delta = forecast_latents(model, segment, start, history, horizon, device, baseline=True)
    rows = []
    # Keep the optional example on disk. Each method decodes just one SI field at a time.
    with (TemporaryFile() if sample_path is not None else nullcontext()) as sample_file:
        sample = None
        if sample_file is not None:
            sample = np.memmap(sample_file, dtype=np.float32, mode="w+",
                               shape=(horizon, *observations[origin].shape))
        for index in range(horizon):
            target = origin + index + 1
            observed = observations[target]
            scores = {"persistence": score_rollout_frame_si(observations[origin], observed, mask,
                                                            geometry=geom, u0_m_s=u0_m_s)}
            for method, (z, b) in (("mode_res", learned), ("delta_z", delta)):
                field = decode_frame(decoder, z[index], b[index], geometry, segment["spacing_star"], device)
                if gamma is not None:
                    field = apply_decode_residual_anchoring(field, decode_res, index + 1, gamma, fluid_mask=mask_bool)
                scores[method] = score_rollout_frame_si(field, observed, mask, geometry=geom, u0_m_s=u0_m_s)
                if method == "mode_res" and sample is not None:
                    sample[index] = field
                del field
            rows.append({
                "trajectory_id": segment["trajectory_id"], "ancestor_id": segment["ancestor_id"],
                "origin_step": int(segment["step_indices"][origin]),
                "target_step": int(segment["step_indices"][target]), "lead_steps": index + 1,
                "lead_seconds": float(segment["time_physical_s"][target] - segment["time_physical_s"][origin]),
                "lead_ctu": float(segment["time_nondim_ctu"][target] - segment["time_nondim_ctu"][origin]),
                "scores": scores,
            })
        if sample is not None:
            write_prediction(sample_path, sample, segment, origin, np.arange(1, horizon + 1),
                             sampling=prediction_options)
    return rows


@torch.inference_mode()
def evaluate(cache, dataset_dir, model, decoder, history, horizon, device, sample_path,
             *, split="test", origin_stride=1, increment_factor=None, anchor_residual_gamma=None):
    gamma = _validate_anchor_gamma(anchor_residual_gamma)
    prediction_options = mode_res_prediction_options(model, increment_factor)
    rows = []
    for segment in cache.sequences(split):
        eligible = len(segment["b"]) - history - horizon + 1
        starts = range(0, eligible, origin_stride)
        if not starts:
            continue
        # Read each observed SI field once per segment across all selected origins and methods.
        indices = sorted({start + history - 1 + lead for start in starts for lead in range(horizon + 1)})
        fields = cache.targets_si(segment, dataset_dir, indices)
        observations = dict(zip(indices, fields, strict=True))
        geometry = torch.as_tensor(segment["geometry"], device=device)[None]
        for start in starts:
            rows.extend(_score_origin(model, decoder, segment, start, history, horizon, device,
                                      observations, geometry, sample_path if not rows else None, prediction_options,
                                      anchor_residual_gamma=gamma))
        del observations, fields
    if not rows:
        raise ValueError(f"No {split} segment contains {history} history frames and {horizon} future frames")
    return rows


def run(args, device):
    out = args.out_dir.resolve()
    out.mkdir(exist_ok=True, parents=True)
    manifest = args.cache_manifest
    if manifest is None:
        print("Exporting the selected Stage 1 checkpoint and split-aligned latent sequences...", flush=True)
        manifest = export_latent_cache(args.checkpoint_dir, args.dataset_dir, out / "cache", device)
    cache = load_latent_cache(manifest, source_dir=args.dataset_dir)
    decoder = cache.load_model(device)
    fingerprint = sha256_file(manifest)
    eligible = sum(max(0, len(row["frames"]) - args.history - args.horizon + 1)
                   for row in cache.segments if row["split"] == args.eval_split)
    if not eligible:
        raise ValueError(f"No {args.eval_split} segment contains {args.history} history frames and "
                         f"{args.horizon} future frames")
    print("Fitting Stage 2 using training sequences...", flush=True)
    trainer = train_forecaster
    options = {}
    if getattr(args, "train_curriculum", None) is not None:
        options["rollout_curriculum"] = tuple(args.train_curriculum)
    if getattr(args, "near_wall_weight", 0.0) > 0.0:
        options["near_wall_weight"] = args.near_wall_weight
    if args.model == "clean-query":
        trainer = train_conditioned
        if args.increment_factor is not None:
            options["increment_factor"] = args.increment_factor
        if getattr(args, "dt_normalized_momentum", False):
            options["dt_normalized_momentum"] = True
            options["damping_alpha"] = args.damping_alpha
        if getattr(args, "streamwise_conv", False):
            options["streamwise_conv"] = True
        if getattr(args, "b_conditioned_delta", False):
            options["b_conditioned_delta"] = True
        if getattr(args, "anti_shortcut", False):
            options["anti_shortcut"] = True
        if getattr(args, "history_regime_dropout", 0.0) > 0.0:
            options["history_regime_dropout"] = args.history_regime_dropout
    elif getattr(args, "dt_normalized_momentum", False):
        options["dt_normalized_lags"] = True
        options["damping_alpha"] = args.damping_alpha
    model, training = trainer(
        cache.sequences("train"), history_length=args.history, rollout_steps=args.train_horizon or args.horizon,
        epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size, seed=args.seed, device=device, **options,
    )
    model_path = out / "forecaster.pt"
    save_forecaster(model, model_path, metadata={"cache_manifest_sha256": fingerprint, "history_length": args.history})
    model, _ = load_forecaster(model_path, device=device)
    print(f"Scoring free rollouts and both baselines on the {args.eval_split} segments...", flush=True)
    rows = evaluate(cache, args.dataset_dir, model, decoder, args.history, args.horizon, device,
                    None if args.no_example else out / "forecast_example.npz",
                    split=args.eval_split, origin_stride=args.origin_stride)
    split_counts = {split: len(frames) for split, frames in cache.split_identity["splits"].items()}
    by_case_records = defaultdict(list)
    for row in rows:
        by_case_records[row["trajectory_id"]].append(row)
    normalized_summary = aggregate_cross_re_rollout(
        by_case_records,
        selection_horizon=args.horizon,
        method="mode_res",
    )
    report = {
        "method": "Mode-Res", "history_length": args.history, "horizon": args.horizon,
        "stage1_weights": cache.weight_source, "stage1_split_strategy": cache.stage1_split_strategy,
        "evaluation_split_strategy": cache.split_strategy,
        "cache_manifest": str(Path(manifest).resolve()), "cache_manifest_sha256": fingerprint,
        "split_frame_counts": split_counts, "training": training,
        "eval_split": args.eval_split, "eligible_windows": eligible, "origin_stride": args.origin_stride,
        f"{args.eval_split}_windows": sum(row["lead_steps"] == 1 for row in rows),
        f"{args.eval_split}_ancestors": sorted({row["ancestor_id"] for row in rows}),
        "aggregation": "Mean of per-origin fluid-cell RMSE within each ancestor; equal weight per ancestor.",
        "background_statistics": (
            "Mode-Res predicts b from history; Delta-z persists the last observed b."
            if args.model == "clean-query" or getattr(model, "predict_background", False)
            else "Both latent methods persist the last observed b."
        ),
        "normalized_summary": normalized_summary,
        "by_horizon": summarize(rows), "records": rows,
    }
    if getattr(cache, "downstream_split_sha256", None):
        report["downstream_split_sha256"] = cache.downstream_split_sha256
    with (out / "rollout_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(f"Report: {out / 'rollout_report.json'}", flush=True)


@torch.inference_mode()
def forecast_fm_window(model, decoder, segment, origin, history, horizon, device, seeds, *, observe_decoded=None,
                       decode_fields=True, anchor_si=None, anchor_residual_gamma=None):
    """Decode each independent member into physical units before taking its mean."""
    gamma = _validate_anchor_gamma(anchor_residual_gamma)
    if gamma is not None:
        if not decode_fields:
            raise ValueError("decode residual anchoring requires decode_fields=True")
        if anchor_si is None:
            raise ValueError("decode residual anchoring requires anchor_si")
    window = slice(origin + 1 - history, origin + 1)
    z = torch.as_tensor(segment["z_clean"][window], device=device)
    b = torch.as_tensor(segment["b"][window], device=device)
    geometry = torch.as_tensor(segment["geometry"][None], device=device)
    if gamma is not None:
        decoded_origin = decode_frame(decoder, z[-1], b[-1], geometry, segment["spacing_star"], device)
        mask_bool = np.asarray(segment["geometry"][0]) > 0.5
        decode_res = compute_decode_residual(decoded_origin, anchor_si, fluid_mask=mask_bool)
    total = np.zeros((horizon, 4, *geometry.shape[-3:]), dtype=np.float64) if decode_fields else None
    for seed in seeds:
        latents, stats = model.rollout_member(z, b, segment["conditions"], segment["time_physical_s"][origin],
                                             horizon, seed=seed)
        for lead in range(horizon):
            field = None
            if decode_fields:
                field = decode_frame(decoder, latents[lead], stats[lead], geometry, segment["spacing_star"], device)
                total[lead] += field
            if observe_decoded is not None:
                observe_decoded(latents[lead], stats[lead], field)
    if total is None:
        return None
    total /= len(seeds)
    fields = total.astype(np.float32)
    if gamma is not None:
        for lead in range(1, horizon + 1):
            fields[lead - 1] = apply_decode_residual_anchoring(
                fields[lead - 1], decode_res, lead, gamma, fluid_mask=mask_bool
            )
    return fields


def predict(args, device):
    gamma = _validate_anchor_gamma(getattr(args, "anchor_residual_gamma", None))
    if gamma is not None and getattr(args, "dataset_dir", None) is None:
        raise ValueError("--anchor-residual-gamma requires --dataset-dir")
    if args.heldout_cache_manifest:
        cache = load_evaluation_cache(args.heldout_cache_manifest, args.cache_manifest, source_dir=args.dataset_dir)
    else:
        cache = load_latent_cache(args.cache_manifest, source_dir=args.dataset_dir)
    if args.flow_matching:
        from flow3d.training.flow_matching import load_flow_matching

        model, metadata = load_flow_matching(args.model, device=device)
        seeds = metadata["member_seeds"] if args.member_seed is None else (args.member_seed,)
    else:
        model, metadata = load_forecaster(args.model, device=device)
        options = mode_res_prediction_options(model, args.increment_factor)
    if metadata["cache_manifest_sha256"] != sha256_file(args.cache_manifest):
        raise ValueError("forecaster belongs to a different frozen latent cache")
    decoder = cache.load_model(device)
    history = metadata["history_length"]
    for segment in cache.sequences(args.split):
        if args.trajectory is not None and segment["trajectory_id"] != args.trajectory:
            continue
        steps = list(segment["step_indices"])
        if args.origin_step is not None and args.origin_step not in steps:
            continue
        origin = len(steps) - 1 if args.origin_step is None else steps.index(args.origin_step)
        if origin + 1 < history:
            continue
        anchor_si = cache.targets_si(segment, args.dataset_dir, [origin])[0] if gamma is not None else None
        sampling = None
        if args.flow_matching:
            fields = forecast_fm_window(model, decoder, segment, origin, history, args.horizon, device, seeds,
                                        anchor_si=anchor_si, anchor_residual_gamma=gamma)
            sampling = {"member_seeds": np.asarray(seeds, dtype=np.int64), "model_sha256": sha256_file(args.model),
                        "forecast_statistic": "SI ensemble mean" if len(seeds) > 1 else "single SI member"}
        else:
            fields = forecast_window(model, decoder, segment, origin + 1 - history, history, args.horizon,
                                     device, **options, anchor_si=anchor_si, anchor_residual_gamma=gamma)
            sampling = dict(options)
        if gamma is not None:
            sampling["anchor_residual_gamma"] = gamma
            sampling["anchor_residual_lead_weights"] = [gamma ** lead for lead in range(1, args.horizon + 1)]
        write_prediction(args.output, fields, segment, origin, np.arange(1, args.horizon + 1), sampling=sampling)
        print(f"Forecast from {segment['trajectory_id']} step {steps[origin]}: {args.output}", flush=True)
        return
    raise ValueError("no matching trajectory and origin with sufficient history in this split")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("run", help="export, train, reload and evaluate a short rollout")
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-dir", type=Path, help="Stage 1 run with a split-identified best checkpoint")
    source.add_argument("--cache-manifest", type=Path, help="reuse an existing frozen cache")
    fit.add_argument("--dataset-dir", type=Path, required=True)
    fit.add_argument("--out-dir", type=Path, required=True)
    fit.add_argument("--history", type=int, default=4)
    fit.add_argument("--model", choices=["channelwise", "clean-query"], default="channelwise")
    add_increment_factor_argument(fit, training=True)
    fit.add_argument("--train-horizon", type=int, help="pushforward loss steps (defaults to --horizon)")
    fit.add_argument("--train-curriculum", type=int, nargs="+",
                     help="multi-step pushforward curriculum horizons across epochs (e.g. 2 4 8)")
    fit.add_argument("--near-wall-weight", type=float, default=0.0,
                     help="exponential near-wall loss weight using |sdf_over_d| (default: 0.0)")
    fit.add_argument("--dt-normalized-momentum", action="store_true",
                     help="enable dt_ctu-normalized damped momentum")
    fit.add_argument("--damping-alpha", type=float, default=0.5,
                     help="initial momentum damping alpha in (0, 1) (default: 0.5)")
    fit.add_argument("--streamwise-conv", action="store_true",
                     help="enable 3D streamwise convective mixing in CleanQueryModeRes")
    fit.add_argument("--b-conditioned-delta", action="store_true",
                     help="condition latent rate on normalized background increment delta_b")
    fit.add_argument("--anti-shortcut", action="store_true",
                     help="use non-collinear dimensionless physics features in ConditionEncoder")
    fit.add_argument("--history-regime-dropout", type=float, default=0.0,
                     help="drop probability in [0, 1) for history regime slot during training")
    fit.add_argument("--eval-split", choices=["val", "test"], default="test")
    fit.add_argument("--origin-stride", type=int, default=1,
                     help="score every Nth eligible origin starting with the first in each segment")
    fit.add_argument("--no-example", action="store_true", help="skip writing the decoded example archive")
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--seed", type=int, default=42)
    infer = sub.add_parser("predict", help="decode future SI fields from cached history only")
    infer.add_argument("--cache-manifest", type=Path, required=True)
    infer.add_argument("--dataset-dir", type=Path, help="original G0 inputs for legacy caches missing action provenance")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--flow-matching", action="store_true", help="load a conditional flow matching checkpoint")
    add_increment_factor_argument(infer)
    infer.add_argument("--member-seed", type=int, help="export one seeded FM member (default: mean of all 16)")
    infer.add_argument("--heldout-cache-manifest", type=Path, help="test cache derived from --cache-manifest")
    infer.add_argument("--split", choices=["train", "val", "test"], default="test")
    infer.add_argument("--trajectory", help="trajectory ID (default: first matching trajectory)")
    infer.add_argument("--origin-step", type=int, help="last observed step (default: last step of the segment)")
    infer.add_argument("--anchor-residual-gamma", type=float, metavar="GAMMA",
                       help="opt-in origin decode residual anchoring decay factor in [0, 1] (requires --dataset-dir)")
    infer.add_argument("--output", type=Path, required=True)
    for child in (fit, infer):
        child.add_argument("--horizon", type=int, default=2)
        child.add_argument("--device", default="cpu", help="a PyTorch device, e.g. cpu or cuda:0")
    args = parser.parse_args(argv)
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    if args.command == "predict" and args.member_seed is not None and not args.flow_matching:
        parser.error("--member-seed requires --flow-matching")
    if args.command == "predict" and args.flow_matching and args.increment_factor is not None:
        parser.error("--increment-factor requires Clean/Query Mode-Res")
    if args.command == "predict" and args.heldout_cache_manifest is not None and args.split != "test":
        parser.error("--heldout-cache-manifest requires --split test")
    if args.command == "predict" and args.anchor_residual_gamma is not None:
        if not math.isfinite(args.anchor_residual_gamma) or not (0.0 <= args.anchor_residual_gamma <= 1.0):
            parser.error("--anchor-residual-gamma must be finite and in [0, 1]")
        if args.dataset_dir is None:
            parser.error("--anchor-residual-gamma requires --dataset-dir")
    if args.command == "run" and args.increment_factor is not None and args.model != "clean-query":
        parser.error("--increment-factor requires --model clean-query")
    if args.command == "run" and (args.history < 2 or min(args.epochs, args.batch_size) < 1 or args.lr <= 0):
        parser.error("run needs --history >= 2 and positive epochs, batch size and learning rate")
    if args.command == "run" and (args.origin_stride < 1 or (args.train_horizon is not None and args.train_horizon < 1)):
        parser.error("--origin-stride and --train-horizon must be positive")
    if args.command == "run":
        if not math.isfinite(args.near_wall_weight) or args.near_wall_weight < 0.0:
            parser.error("--near-wall-weight must be finite and non-negative")
        if not math.isfinite(args.damping_alpha) or not (0.0 < args.damping_alpha < 1.0):
            parser.error("--damping-alpha must be strictly in (0, 1)")
        if not math.isfinite(args.history_regime_dropout) or not (0.0 <= args.history_regime_dropout < 1.0):
            parser.error("--history-regime-dropout must be in [0, 1)")
        if args.train_curriculum is not None and any(step < 1 for step in args.train_curriculum):
            parser.error("--train-curriculum steps must be positive")
        if args.model != "clean-query" and any((
            args.streamwise_conv,
            args.b_conditioned_delta,
            args.anti_shortcut,
            args.history_regime_dropout > 0.0,
        )):
            parser.error(
                "--streamwise-conv, --b-conditioned-delta, --anti-shortcut, and --history-regime-dropout "
                "require --model clean-query"
            )
    device = torch.device(args.device)
    (run if args.command == "run" else predict)(args, device)


if __name__ == "__main__":
    main()
