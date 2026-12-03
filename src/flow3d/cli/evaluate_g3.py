"""Paired transient G3 evaluation in SI on a split-bound latent cache."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import torch

from flow3d.cli.forecast import decode_frame, forecast_latents
from flow3d.data.latent_cache import load_latent_cache
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.training.forecast import load_forecaster
from stage1.io.manifest import sha256_file


POINT = ("velocity_vector_rmse_m_s", "pressure_rmse_pa")
PROB = ("velocity_energy_score_m_s", "pressure_crps_pa")
SPREAD = ("velocity_member_spread_rms_m_s", "pressure_member_spread_rms_pa")
SEEDS = tuple(range(9100, 9116))


class MemberFields:
    """Spool decoded SI fields to disk, rejecting missing or overwritten member slots."""

    def __init__(self, file, leads, seeds, spatial_shape):
        self.leads = tuple(leads)
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError("independent ensemble requires unique seeds and at least two members")
        if not leads or len(set(leads)) != len(leads):
            raise ValueError("forecast leads must be unique and nonempty")
        self.fields = np.memmap(file, dtype=np.float32, mode="w+",
                                shape=(len(leads), len(seeds), 4, *spatial_shape))
        self.filled = np.zeros(self.fields.shape[:2], dtype=bool)

    def put(self, lead, member_index, field):
        slot = self.leads.index(lead)
        if not 0 <= member_index < self.filled.shape[1] or self.filled[slot, member_index]:
            raise ValueError("invalid or duplicate ensemble member")
        if field.shape != self.fields.shape[2:]:
            raise ValueError("decoded SI member shape differs from target grid")
        self.fields[slot, member_index] = field
        self.filled[slot, member_index] = True

    def members(self, lead):
        slot = self.leads.index(lead)
        if not self.filled[slot].all():
            raise ValueError("ensemble has unfilled member slots")
        return self.fields[slot]


@torch.inference_mode()
def ensemble_scores(members, observed, fluid_mask, device, chunk_size=8192):
    """FP64 fair scores. Chunk both reads and K-by-K work along the spatial dimension."""
    members, observed, mask = np.asarray(members), np.asarray(observed), np.asarray(fluid_mask)
    if (mask.ndim != 3 or not np.isfinite(mask).all() or observed.shape != (4, *mask.shape)
            or members.ndim != 5 or len(members) < 2 or members.shape[1:] != observed.shape or chunk_size < 1):
        raise ValueError("expected K >= 2 full SI members, one observation and matching finite mask")
    k = len(members)
    indices = np.flatnonzero(mask.ravel() > 0.5)
    if not len(indices):
        raise ValueError("no valid fluid cells")
    a, b = torch.triu_indices(k, k, offset=1, device=device)
    total = torch.zeros(6, device=device, dtype=torch.float64)
    fields, truth = members.reshape(k, 4, -1), observed.reshape(4, -1)
    for start in range(0, len(indices), chunk_size):
        ix = indices[start:start + chunk_size]
        pred = torch.as_tensor(np.ascontiguousarray(fields[:, :, ix]), device=device, dtype=torch.float64)
        target = torch.as_tensor(np.ascontiguousarray(truth[:, ix]), device=device, dtype=torch.float64)
        mean_error = pred.mean(0) - target
        member_error = pred - target
        diffs = pred[a] - pred[b]
        energy = (torch.linalg.vector_norm(member_error[:, :3], dim=1).sum() / k
                  - torch.linalg.vector_norm(diffs[:, :3], dim=1).sum() / (k * (k - 1)))
        crps = member_error[:, 3].abs().sum() / k - diffs[:, 3].abs().sum() / (k * (k - 1))
        var = pred.var(dim=0, correction=1)
        total += torch.stack((mean_error[:3].square().sum(), mean_error[3].square().sum(),
                              energy, crps, var[:3].sum(), var[3].sum()))
    averages = (total / len(indices)).cpu().numpy()
    if not np.isfinite(averages).all():
        raise ValueError("non-finite forecast or CFD observation in valid fluid cells")
    averages[[0, 1, 4, 5]] = np.sqrt(averages[[0, 1, 4, 5]])
    return {"ensemble_size": k, "fluid_cell_count": len(indices),
            **dict(zip((*POINT, *PROB, *SPREAD), averages.tolist(), strict=True))}


def sample_ensemble(fm, decoder, history_z, history_b, conditions, origin_time, horizon, leads,
                    geometry, spacing, device, store, seeds, batch_size):
    # Only four observed states, deployment-visible metadata and the origin time enter this function.
    for first in range(0, len(seeds), batch_size):
        group = seeds[first:first + batch_size]
        generators = [torch.Generator(device=device).manual_seed(seed) for seed in group]
        z = history_z.unsqueeze(0).expand(len(group), *history_z.shape).contiguous()
        b = history_b.unsqueeze(0).expand(len(group), *history_b.shape).contiguous()
        for lead in range(1, horizon + 1):
            next_z, next_b = fm.sample_step(z, b, [conditions] * len(group), [origin_time] * len(group),
                                            lead, generators)
            if not (torch.isfinite(next_z).all() and torch.isfinite(next_b).all() and (next_b[:, 4:] > 0).all()):
                raise ValueError(f"non-finite latent or invalid background at lead {lead}, seeds {group}")
            if lead in leads:
                for i in range(len(group)):
                    field = decode_frame(decoder, next_z[i], next_b[i], geometry, spacing, device)
                    store.put(lead, first + i, field)
            z = torch.cat((z[:, 1:], next_z[:, None]), dim=1)
            b = torch.cat((b[:, 1:], next_b[:, None]), dim=1)


def summarize(records):
    buckets = defaultdict(lambda: defaultdict(list))
    trajectory_buckets = defaultdict(lambda: defaultdict(list))
    for row in records:
        buckets[row["lead_steps"]][row["ancestor_id"]].append(row)
        trajectory_buckets[row["lead_steps"]][row["trajectory_id"]].append(row)

    def aggregate(rows):
        return {method: {metric: float(np.mean([r["scores"][method][metric] for r in rows]))
                         for metric in (*POINT, *PROB, *(SPREAD if method == "mode_fm" else ()))}
                for method in rows[0]["scores"]}

    by_ancestor = {lead: {anc: aggregate(rows) for anc, rows in groups.items()} for lead, groups in buckets.items()}
    by_trajectory = {lead: {tr: aggregate(rows) for tr, rows in groups.items()}
                     for lead, groups in trajectory_buckets.items()}
    macro, gates = {}, {}
    for lead, groups in by_ancestor.items():
        macro[lead] = aggregate([{"scores": scores} for scores in groups.values()])
        s = macro[lead]
        gates[lead] = {}
        for name, pool in (("primary", ("persistence", "delta_z")),
                           ("all_comparators", ("persistence", "delta_z", "si_linear", "clean_query"))):
            per_metric = {}
            for metric in (*POINT, *PROB):
                best_value = min(s[method][metric] for method in pool)
                per_metric[metric] = {"best_baselines": [method for method in pool if s[method][metric] == best_value],
                                      "best_score": best_value, "passed": s["mode_fm"][metric] < best_value}
            gates[lead][name] = {"metrics": per_metric,
                                 "point_pass": all(per_metric[m]["passed"] for m in POINT),
                                 "probability_pass": all(per_metric[m]["passed"] for m in PROB)}
    return by_trajectory, by_ancestor, macro, gates


@torch.inference_mode()
def evaluate(cache, dataset_dir, fm, deterministic, decoder, split, horizon, leads, stride, seeds, batch_size, device):
    records = []
    history = deterministic.history_length
    for segment in cache.sequences(split):
        starts = range(0, len(segment["b"]) - history - horizon + 1, stride)
        if not starts:
            continue
        indices = sorted({start + history - 1 + h for start in starts for h in (-1, 0, *leads)})
        observations = dict(zip(indices, cache.targets_si(segment, dataset_dir, indices), strict=True))
        mask, spacing = segment["geometry"][0], segment["spacing_star"]
        geometry = torch.as_tensor(segment["geometry"], device=device)[None]
        for start in starts:
            origin = start + history - 1
            prefix = slice(start, origin + 1)
            z = torch.as_tensor(segment["z_clean"][prefix], device=device)
            b = torch.as_tensor(segment["b"][prefix], device=device)
            # forecast_latents only receives the prefix, including when its caller asks for H beyond the cache.
            prefix_segment = {"z_clean": segment["z_clean"][prefix], "b": segment["b"][prefix],
                              "conditions": segment["conditions"], "time_physical_s": segment["time_physical_s"][prefix]}
            det_z, det_b = forecast_latents(deterministic, prefix_segment, 0, history, horizon, device)
            dz_z, dz_b = forecast_latents(deterministic, prefix_segment, 0, history, horizon, device, baseline=True)
            with TemporaryFile() as file:
                store = MemberFields(file, leads, seeds, mask.shape)
                sample_ensemble(fm, decoder, z, b, segment["conditions"], float(segment["time_physical_s"][origin]),
                                horizon, leads, geometry, spacing, device, store, seeds, batch_size)
                for lead in leads:
                    target = origin + lead
                    truth = observations[target]
                    last, prev = observations[origin], observations[origin-1]
                    scores = {"mode_fm": ensemble_scores(store.members(lead), truth, mask, device)}
                    for name, state, back in (("clean_query", det_z, det_b), ("delta_z", dz_z, dz_b)):
                        pred = decode_frame(decoder, state[lead-1], back[lead-1], geometry, spacing, device)
                        scores[name] = score_forecast_frame_si(pred, truth, mask)
                    scores["persistence"] = score_forecast_frame_si(last, truth, mask)
                    scores["si_linear"] = score_forecast_frame_si(last + lead * np.subtract(last, prev, dtype=np.float64), truth, mask)
                    records.append({"ancestor_id": segment["ancestor_id"], "trajectory_id": segment["trajectory_id"],
                                    "origin_step": int(segment["step_indices"][origin]), "lead_steps": lead,
                                    "target_step": int(segment["step_indices"][target]),
                                    "lead_seconds": float(segment["time_physical_s"][target] - segment["time_physical_s"][origin]),
                                    "lead_ctu": float(segment["time_nondim_ctu"][target] - segment["time_nondim_ctu"][origin]),
                                    "scores": scores})
                del store
            print(f"Scored {split} {segment['trajectory_id']} origin {segment['step_indices'][origin]}", flush=True)
        del observations, truth, last, prev
    if not records:
        raise ValueError("no complete forecast windows in selected split")
    return records


def main(argv=None):
    from flow3d.data.latent_cache import load_evaluation_cache
    from flow3d.training.flow_matching import load_flow_matching

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True, help="original training cache manifest")
    parser.add_argument("--heldout-cache-manifest", type=Path, help="verified derivative containing reserved test frames")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--fm-model", type=Path, required=True)
    parser.add_argument("--deterministic-model", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--leads", type=int, nargs="+")
    parser.add_argument("--origin-stride", type=int, default=10)
    parser.add_argument("--member-batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    leads = sorted(args.leads if args.leads is not None else {1, args.horizon})
    if (min(args.horizon, args.origin_stride, args.member_batch_size, *leads) < 1
            or len(set(leads)) != len(leads) or leads[-1] != args.horizon):
        parser.error("positive horizon, batch and stride and distinct leads ending at horizon are required")
    if (args.split == "test") != (args.heldout_cache_manifest is not None):
        parser.error("--split test requires the held-out cache manifest and validation uses the training cache")
    digest = sha256_file(args.cache_manifest)
    if args.split == "test":
        cache = load_evaluation_cache(args.heldout_cache_manifest, args.cache_manifest, source_dir=args.dataset_dir)
    else:
        cache = load_latent_cache(args.cache_manifest, source_dir=args.dataset_dir)
    device = torch.device(args.device)
    fm, meta = load_flow_matching(args.fm_model, device=device)
    deterministic, det_meta = load_forecaster(args.deterministic_model, device=device)
    if (meta["cache_manifest_sha256"] != digest or det_meta["cache_manifest_sha256"] != digest
            or fm.history_length != deterministic.history_length):
        raise ValueError("predictors must share the original frozen training cache and history length")
    if (tuple(meta["member_seeds"]) != SEEDS or meta["ode_steps"] != 4 or meta["source_sigma"] != 0.05):
        raise ValueError("checkpoint sampling settings differ from the registered G3 protocol")
    decoder = cache.load_model(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n_eligible = sum(max(len(s["frames"]) - fm.history_length - args.horizon + 1, 0)
                     for s in cache.segments if s["split"] == args.split)
    records = evaluate(cache, args.dataset_dir, fm, deterministic, decoder, args.split, args.horizon,
                       leads, args.origin_stride, SEEDS, args.member_batch_size, device)
    by_tr, by_anc, macro, gates = summarize(records)
    report = {
        "split": args.split, "history_length": fm.history_length, "horizon": args.horizon,
        "primary_lead": args.horizon, "score_leads": leads, "origin_stride": args.origin_stride,
        "member_seeds": SEEDS, "ode_steps": fm.ode_steps, "source_sigma": fm.source_sigma,
        "integrator": "explicit Euler", "member_batch_size": args.member_batch_size,
        "eligible_origins": n_eligible, "scored_origins": len(records) // len(leads),
        "cache_manifest_sha256": digest, "evaluation_cache_manifest_sha256": sha256_file(
            args.heldout_cache_manifest or args.cache_manifest),
        "downstream_split_sha256": cache.downstream_split_sha256,
        "frozen_checkpoint_sha256": cache.checkpoint_sha256, "fm_sha256": sha256_file(args.fm_model),
        "deterministic_sha256": sha256_file(args.deterministic_model),
        "aggregation": "per-cell SI scores; mean over origins within ancestor; equal ancestor mean per lead",
        "spread": "square root of mean unbiased per-cell member variance; sum all velocity component variances",
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "per_trajectory": by_tr, "per_ancestor": by_anc, "equal_ancestor_mean": macro,
        "gates": gates, "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile("w", dir=args.output.parent, prefix=".g3-", suffix=".json", delete=False) as handle:
        path = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            path.replace(args.output)
        finally:
            path.unlink(missing_ok=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
