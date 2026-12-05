"""Diagnose frozen Stage 1 cylinder-wall reconstruction on both complete public development trajectories."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from flow3d.cli.predict_from_history import load_encoder
from flow3d.data import adapters, normalization, schema
from flow3d.data.adapters import _H5_CHANNELS, _grid_spacing, _source_key
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.models import heads
from flow3d.physics import cylinder_wall, operators, torch_operators, wall_layers
from stage1.io.manifest import sha256_file

import scripts.run_architecture_probe_pipeline as run_architecture_probe_pipeline
from scripts.check_cylinder_wall_flux import PUBLIC_CASES, development_source, verified


def registered_cases(plan, index, registration, candidate):
    """Select public files from the pinned registration before accessing any CFD data."""
    expected_files = {case + ".h5" for case in PUBLIC_CASES}
    if sorted(plan["splits"]["val"]) != sorted(expected_files):
        raise ValueError("public development split differs from registration")
    protocol = candidate["codec"]["training_protocol"]
    if protocol["source_split_sha256"] != registration["registration_sha256"]:
        raise ValueError("candidate update and public validation use different registrations")
    excluded = set(plan["stage1_ancestor_ids"]) | set(registration["reserved_ancestor_ids"])
    excluded.update(row["ancestor_id"] for row in plan["trajectories"] if row["split"] != "val")
    excluded.add(protocol["train_ancestor"])
    result = []
    for case in sorted(PUBLIC_CASES):
        name = case + ".h5"
        row, = [r for r in plan["trajectories"] if r["file_name"] == name]
        source = {"case": case, "source": str(Path(plan["dataset_dir"]) / name),
                  "ancestor": row["ancestor_id"], "sha256": row["source_sha256"]}
        path, _ = development_source(plan, source)
        if row["ancestor_id"] in excluded:
            raise ValueError(f"public development ancestor overlaps a different role: {case}")
        segment, = [s for s in index["segments"] if s["file_name"] == name]
        if (segment["trajectory_id"] != case or segment["split"] != "val"
                or segment["ancestor_id"] != row["ancestor_id"]
                or index["split_identity"]["files"][name] != row["source_sha256"]):
            raise ValueError(f"development frame index differs from the split registration for {case}")
        result.append((path, row, segment))
    if len({r["ancestor_id"] for _, r, _ in result}) != len(result):
        raise ValueError("development trajectories share a solver ancestor")
    return result


def check_frame_index(h5, row, segment):
    """Require full coverage and exact solver steps and clocks for the same public source."""
    raw = h5["flow_fields"]
    n = row["num_steps"]
    case, ancestor = row["trajectory_id"], row["ancestor_id"]
    if (_source_key(str(h5.attrs["source_model"])) != ancestor or
            not np.isclose(h5.attrs["reynolds_number"], row["reynolds_number"])):
        raise ValueError(f"CFD identity differs from registered ancestor or Reynolds number for {case}")
    if (n != 50 or raw.ndim != 5 or raw.shape[:2] != (n, 6) or raw.dtype != np.float32
            or list(h5.attrs["tensor_shape"]) != list(raw.shape)
            or list(h5.attrs["tensor_channels"]) != _H5_CHANNELS
            or list(h5.attrs["channel_units"]) != ["1"] * 5 + ["binary"]):
        raise ValueError(f"expected the complete public six-channel SI-convertible CFD series for {case}")
    frames = segment["frames"]
    positions = list(range(n))
    steps, seconds, ctu = (h5[k][:] for k in ("step_indices", "time_physical_s", "time_nondim_ctu"))
    if (row["frame_indices"] != positions or [f["frame_index"] for f in frames] != positions
            or any(f["trajectory_id"] != case or f["ancestor_id"] != ancestor or f["split"] != "val"
                   or f["ground_truth_verified"] is not True for f in frames)
            or not np.array_equal(steps, row["step_indices"])
            or not np.array_equal(steps, [f["time_idx"] for f in frames])
            or not np.all(np.diff(steps) > 0)
            or not np.array_equal(seconds, [f["time_phys_s"] for f in frames])
            or not np.array_equal(ctu, [f["time_ctu"] for f in frames])
            or not np.all(np.diff(seconds) > 0) or not np.all(np.diff(ctu) > 0)):
        raise ValueError(f"missing, shifted or misidentified development frame or target clock for {case}")
    diameter = float(h5.attrs["cylinder_diameter_m"])
    spacing = np.asarray(_grid_spacing(h5, raw.shape, diameter))
    if (diameter != segment["conditions"]["diameter_m"]
            or not np.allclose(spacing, segment["spacing_m"], rtol=1e-7, atol=0)
            or not np.allclose(spacing / diameter, segment["spacing_star"], rtol=1e-7, atol=0)):
        raise ValueError(f"registered grid and CFD coordinates differ for {case}")
    return diameter, spacing


def readout_control(codec, normalized, stats, geometry, truth, mask, wall):
    """Feed normalized CFD to the actual physical readout to isolate its roundtrip error."""
    restored = codec.readout(normalized, stats, geometry[:, :1])[0].cpu().numpy()
    velocity = truth[:3, mask]
    worst = float(np.abs(restored[:3, mask] - velocity).max())
    scale = max(float(np.abs(velocity).max()), float(stats[0, 4]))
    # Subtract, divide, multiply and restore the mean, all stored in FP32.
    tolerance = 8 * np.finfo(np.float32).eps * scale
    normal_rmse = wall.measure(restored, truth)["normal_velocity_rmse_m_s"]
    # Each trace is a linear combination of x/y velocities on a one-sided stencil.
    trace_tolerance = tolerance * np.sqrt(2) * np.abs(wall.weights).sum(axis=1).max()
    if not (worst <= tolerance and normal_rmse <= trace_tolerance):
        raise ValueError("same-frame CFD normalization and physical readout failed the FP32 roundtrip")
    return {"fluid_component_max_abs_velocity_error_m_s": worst, "normal_velocity_rmse_m_s": normal_rmse,
            "field_tolerance_m_s": float(tolerance), "wall_tolerance_m_s": float(trace_tolerance)}


@torch.inference_mode()
def score_case(path, row, segment, codec, contract, normalizer, device):
    from flow3d.physics.wall_attribution import attribute_head_b_wall, summarize_wall_attributions

    verified(path, row["source_sha256"])
    results = []
    with h5py.File(path, "r") as h5:
        diameter, spacing = check_frame_index(h5, row, segment)
        spacing_star = tuple(spacing / diameter)
        for i in range(row["num_steps"]):
            sample = run_architecture_probe_pipeline.frame_sample(h5, i, row["trajectory_id"], normalizer, tuple(spacing))
            frame_geometry = sample["geometry"].numpy()
            if i == 0:
                geometry = sample["geometry"].unsqueeze(0).to(device)
                original_geometry = frame_geometry
                mask = frame_geometry[0].astype(bool)
                wall = cylinder_wall.prepare_cylinder_wall(*frame_geometry, spacing, diameter)
                if wall.reason:
                    raise ValueError(f"unavailable cylinder wall on {path.name}: {wall.reason}")
                shell = wall_layers.prepare_first_shell_velocity(*frame_geometry, spacing)
            elif not np.array_equal(frame_geometry, original_geometry):
                raise ValueError(f"CFD geometry changed at step {sample['step_index']}")
            normalized = sample["norm_field"].unsqueeze(0).to(device)
            b = sample["b"].unsqueeze(0).to(device)
            truth = sample["phys_field"].numpy()
            decoded = codec(normalized, geometry, b=b, spacing_zyx=spacing_star)
            if tuple(decoded["z_clean"].shape) != (1, *contract["latent_shape"]):
                raise ValueError("decoded latent does not match its frozen codec contract")
            measurement = attribute_head_b_wall(decoded, b, original_geometry[0], spacing_star, wall, truth,
                                                edge_order1=codec.head.edge_order1)
            prediction = decoded["phys_fields"][0].cpu().numpy()
            results.append({"frame_index": i, "step": sample["step_index"], "time_s": sample["time_physical_s"],
                            "time_ctu": sample["time_nondim_ctu"], "attribution": measurement,
                            "first_shell": shell.measure(prediction, truth),
                            "readout_control": readout_control(codec, normalized, b, geometry, truth, mask, wall)})
    summary = summarize_wall_attributions([f["attribution"] for f in results])
    summary["first_shell"] = {
        key: float(np.sqrt(np.mean([f["first_shell"][key] ** 2 for f in results])))
        for key in results[0]["first_shell"]
    }
    controls = [f["readout_control"] for f in results]
    summary["readout_control_max_over_frames"] = {k: max(c[k] for c in controls) for k in controls[0]}
    return {"source": str(path), "source_sha256": row["source_sha256"], "ancestor": row["ancestor_id"],
            "split": row["split"], "reynolds_number": row["reynolds_number"],
            "tier1_status": row["tier1_status"], "frame_count": len(results), "diameter_m": diameter,
            "spacing_zyx_m": list(spacing), "spacing_zyx_over_d": list(spacing_star),
            "first_shell_cell_count": len(shell.indices), "frames": results, "summary": summary}


def evaluate(archive_root, candidates, device):
    from flow3d.physics import wall_attribution

    registration = json.loads(PROJECT_SOURCES.read_bytes())
    plan_path = archive_root / registration["registration"]
    registration_hash = verified(plan_path, registration["registration_sha256"])
    plan = json.loads(plan_path.read_bytes())
    candidate_path = candidates / "verification.json"
    candidate = json.loads(candidate_path.read_bytes())
    if candidate["format"] != "flow3d.candidate.official-stage1.v2":
        raise ValueError("expected a frozen candidate trained through the official Stage 1 entry point")
    manifest = candidates / "cache_manifest.json"
    codec, contract, digest, checkpoint = load_encoder(manifest, candidate["hashes"][manifest.name], device)
    protocol = candidate["codec"]["training_protocol"]
    if (digest != candidate["hashes"][checkpoint.name] or contract["original_checkpoint_sha256"] != protocol["trained_checkpoint_sha256"]
            or not isinstance(codec.head, heads.VectorPotentialCurlHead3D)
            or codec.latent_norm.mode != "affine_free_rmsnorm" or list(codec.latent_norm.parameters())
            or codec.head.phi_proj is None or codec.head.mean_head is None
            or not codec.head.hard_mask_output or not codec.readout.hard_mask_output):
        raise ValueError("frozen candidate identity, expanded Head-B, or RMSNorm differs from registration")
    codec.float()
    if any(m.training for m in codec.modules()) or any(p.requires_grad for p in codec.parameters()):
        raise ValueError("frozen codec must be in inference mode with parameters fixed")
    frame_bundle = archive_root / "g2_tenstep_v1/head_b/cache"
    parent_manifest_path = frame_bundle / "cache_manifest.json"
    parent = json.loads(parent_manifest_path.read_bytes())
    index_path = frame_bundle / "index.json"
    index_hash = verified(index_path, parent["cache_index_sha256"])
    index = json.loads(index_path.read_bytes())
    if (parent["checkpoint_sha256"] != candidate["codec"]["parent_sha256"]
            or index["checkpoint_sha256"] != parent["checkpoint_sha256"]
            or index["downstream_split_sha256"] != registration_hash):
        raise ValueError("public frame index differs from registered split or candidate parent")
    sources = registered_cases(plan, index, registration, candidate)
    normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    window = {}
    for path, row, segment in sources:
        case = row["trajectory_id"]
        print(f"Scoring {case} ({row['num_steps']} frozen same-frame reconstructions)", flush=True)
        window[case] = score_case(path, row, segment, codec, contract, normalizer, device)
    return {
        "format": "flow3d.stage1-wall-attribution.v1", "cases": window,
        "model": {"checkpoint": checkpoint.name, "head": "Head-B", "latent_norm": codec.latent_norm.mode,
                  "branches": ["curl(A)", "grad(phi)", "learned_mean"], "same_frame_statistics": True,
                  "training_updates_in_this_diagnostic": 0, "training_updates_in_candidate_run": protocol["updates_in_run"]},
        "hashes": {"candidate_report_sha256": sha256_file(candidate_path), "stage1_sha256": digest,
                   "cache_manifest_sha256": candidate["hashes"][manifest.name], "registration_sha256": registration_hash,
                   "parent_checkpoint_sha256": parent["checkpoint_sha256"], "parent_index_sha256": index_hash,
                   "parent_cache_manifest_sha256": sha256_file(parent_manifest_path),
                   "source_registration_sha256": sha256_file(PROJECT_SOURCES), "head_sha256": sha256_file(Path(heads.__file__)),
                   "normalizer_sha256": sha256_file(Path(normalization.__file__)),
                   "frame_sample_module_sha256": sha256_file(Path(run_architecture_probe_pipeline.__file__)),
                   "schema_sha256": sha256_file(Path(schema.__file__)), "grid_adapter_sha256": sha256_file(Path(adapters.__file__)),
                   "derivative_sha256": sha256_file(Path(torch_operators.__file__)), "grid_derivative_sha256": sha256_file(Path(operators.__file__)),
                   "wall_operator_sha256": sha256_file(Path(cylinder_wall.__file__)),
                   "first_shell_sha256": sha256_file(Path(wall_layers.__file__)),
                   "attribution_sha256": sha256_file(Path(wall_attribution.__file__)), "scorer_sha256": sha256_file(Path(__file__))},
        "runtime": {"device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    "dtype": "float32", "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
                    "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32},
        "population": "All 50 frames from each of the two public development trajectories. Frames within a trajectory are correlated.",
        "readout_control": "The true normalized CFD field passes through the production physical readout with its same-frame statistics.",
        "branch_comparison": "Omissions reuse the other outputs of this frozen expanded Head-B. Absolute fluxes and RMSE include cancellation between terms.",
        "wall_measurements": "First-shell errors are measured at fluid centres. Sidewall traces are extrapolated from fluid centres on the circular lateral surface.",
        "blind_trajectory_used": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"choose a new path for wall attribution: {args.output}")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    report = evaluate(args.archive_root, args.candidates, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, prefix=".wall-attribution-", encoding="utf8") as tmp:
        json.dump(report, tmp, allow_nan=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
