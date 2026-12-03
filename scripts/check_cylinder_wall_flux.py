"""Score a frozen Head-B/FM SI forecast against its public development CFD wall on identical target steps."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from flow3d.cli.forecast import decode_frame
from flow3d.cli.predict_from_history import load_encoder, load_history
from flow3d.data.adapters import _grid_spacing
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.metrics.reconstruction import evaluate_stage1_frame_si
from flow3d.physics import boundary
from flow3d.physics import cylinder_wall
from stage1.io.manifest import sha256_file


PUBLIC_CASES = {"re40k_wm_50steps", "re500k_wm_50steps"}


def verified(path, digest):
    actual = sha256_file(path)
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return actual


def development_source(plan, source):
    """Resolve only a registered public validation file, independent of paths proposed by the candidate."""
    case = source["case"]
    if case not in PUBLIC_CASES:
        raise ValueError("wall-flux scoring requires a public development trajectory")
    name = case + ".h5"
    row, = [r for r in plan["trajectories"] if r["file_name"] == name]
    if (row["trajectory_id"] != case or row["split"] != "val" or name not in plan["splits"]["val"]
            or row["ancestor_id"] != source["ancestor"] or row["source_sha256"] != source["sha256"]):
        raise ValueError("candidate development role, filename, ancestor or source hash differs from registration")
    path = Path(plan["dataset_dir"]).resolve() / name
    if path.resolve() != path or Path(source["source"]).resolve() != path:
        raise ValueError("development source must resolve to its registered file")
    return path, row


def _same_clock(real, forecast):
    # CFD clocks were exported as float32; forecast timestamps advance from the known issue and cadence.
    actual = np.asarray(real, dtype=np.float64)
    other = np.asarray(forecast, dtype=np.float64)
    atol = 2 * np.finfo(np.float32).eps * max(1., float(np.abs(actual).max()))
    return other.shape == actual.shape and np.allclose(actual, other, rtol=0, atol=atol)


def score_frames(h5, prediction, history_path, source, row):
    diameter = float(h5.attrs["cylinder_diameter_m"])
    raw = h5["flow_fields"]
    spacing = _grid_spacing(h5, raw.shape, diameter)
    history = load_history(history_path, 4, tuple(raw.shape[-3:]))
    geometry = history["geometry"]
    if (history["trajectory_id"] != source["case"] or history["conditions"]["diameter_m"] != diameter
            or not np.allclose(history["spacing_m"], spacing, rtol=1e-6, atol=0)
            or not np.array_equal(prediction["fluid_mask"], geometry[0].astype(bool))
            or not np.allclose(prediction["spacing_zyx_m"], spacing, rtol=1e-6, atol=0)):
        raise ValueError("CFD, forecast and issue history must share a case and grid")

    lead = prediction["lead_steps"]
    targets = prediction["target_step_indices"]
    steps = np.asarray(source["steps"])
    if (lead.dtype.kind not in "iu" or not np.array_equal(lead, np.arange(1, len(lead) + 1))
            or len(lead) == 0 or targets.dtype.kind not in "iu" or targets.shape != lead.shape
            or not np.array_equal(steps, np.r_[history["step_indices"], targets])
            or not np.array_equal(prediction["history_step_indices"], history["step_indices"])
            or prediction["origin_step"].item() != history["step_indices"][-1]
            or not _same_clock(history["time_physical_s"][-1], prediction["origin_time_s"])
            or not _same_clock(history["time_nondim_ctu"][-1], prediction["origin_time_ctu"])):
        raise ValueError("forecast origin or target solver steps differ from registered history")
    cfd_steps = h5["step_indices"][:]
    if not np.array_equal(cfd_steps, row["step_indices"]) or not np.all(np.diff(cfd_steps) > 0):
        raise ValueError("registered CFD solver steps differ from source")
    start = int(np.searchsorted(cfd_steps, steps[0]))
    if not np.array_equal(cfd_steps[start:start + len(steps)], steps):
        raise ValueError("registered issue and targets must be consecutive CFD observations")
    for clock in ("time_physical_s", "time_nondim_ctu"):
        times = h5[clock][start:start + len(steps)]
        if (not np.array_equal(times[:4], history[clock])
                or not _same_clock(times[4:], prediction[clock])):
            raise ValueError(f"CFD and archive disagree on {clock}")
    fields = prediction["fields"]
    if (fields.shape != (len(lead), 4, *raw.shape[-3:])
            or prediction["trajectory_id"].item() != source["case"]
            or prediction["channels"].tolist() != ["u", "v", "w", "p"]
            or prediction["units"].tolist() != ["m/s", "m/s", "m/s", "Pa"]
            or prediction["axis_order"].item() != "T,C,Z,Y,X"):
        raise ValueError("the prediction must be a matching SI four-field archive")

    rows = []
    for i in range(len(steps)):
        field, cfd_geometry = convert_h5_6channel_to_field_and_geometry(raw[start + i], sdf_clip=8.)
        if not np.array_equal(cfd_geometry, geometry):
            raise ValueError(f"CFD geometry changed at step {steps[i]}")
        truth = denormalize_star_to_si(field, h5.attrs["u0_m_s"], h5.attrs["density_kg_m3"], h5.attrs.get("p_inf_pa", 0.))
        if i < 4:
            if not np.array_equal(history["fields"][i], truth, equal_nan=True):
                raise ValueError(f"issue history differs from SI CFD at solver step {steps[i]}")
            continue
        j = i - 4
        entry = {"lead": int(lead[j]), "target_step": int(steps[i]),
                 "target_time_s": float(h5["time_physical_s"][start + i]),
                 "target_time_ctu": float(h5["time_nondim_ctu"][start + i])}
        for key, predicted in (("flux", fields[j]), ("persistence_flux", history["fields"][-1])):
            result = boundary.evaluate_cylinder_boundary_conditions(
                predicted, geometry[0], geometry[1], tuple(spacing),
                reference_4ch=truth, cylinder_diameter_m=diameter,
            ).to_dict()["cylinder_wall_flux"]
            if result["status"] != "estimated":
                raise ValueError(f"wall flux unavailable at solver step {steps[i]}: {result}")
            entry[key] = result
        rows.append(entry)
    return rows


def cached_target(shard, h5, source, target, normalizer):
    """Recover the observed latent and verify its same-frame SI statistics against CFD."""
    identity = {"role": "val", "case": source["case"], "ancestor": source["ancestor"],
                "source": source["source"], "sha256": source["sha256"]}
    steps = shard["step_indices"]
    if any(shard[key].item() != value for key, value in identity.items()) or not np.array_equal(steps, source["steps"]):
        raise ValueError("development latent shard differs from registered case, ancestor, source or solver steps")
    step = target["target_step"]
    i, = np.flatnonzero(steps == step)
    j, = np.flatnonzero(h5["step_indices"][:] == step)
    for clock, key in (("time_physical_s", "target_time_s"), ("time_nondim_ctu", "target_time_ctu")):
        if shard[clock].shape != steps.shape or not (shard[clock][i] == h5[clock][j] == target[key]):
            raise ValueError(f"same-frame latent and CFD disagree on {clock}")
    field, geom = convert_h5_6channel_to_field_and_geometry(h5["flow_fields"][j], sdf_clip=8.)
    diameter = float(h5.attrs["cylinder_diameter_m"])
    spacing = np.asarray(_grid_spacing(h5, h5["flow_fields"].shape, diameter))
    star = np.asarray(shard["spacing_star"])
    if (not np.array_equal(shard["geometry"], geom) or shard["spacing_m"].shape != (3,) or star.shape != (3,)
            or not np.allclose(shard["spacing_m"], spacing, rtol=1e-6, atol=0)
            or not np.allclose(star, spacing / diameter, rtol=1e-6, atol=0)):
        raise ValueError("same-frame latent grid or mask differs from its CFD reference")
    truth = denormalize_star_to_si(field, h5.attrs["u0_m_s"], h5.attrs["density_kg_m3"], h5.attrs.get("p_inf_pa", 0.))
    backgrounds, latents = shard["b"], shard["z_clean"]
    if (backgrounds.shape != (len(steps), 6) or latents.shape[0] != len(steps)
            or not np.array_equal(backgrounds[i], normalizer.fit_frame(truth, geom[0]).as_array())):
        raise ValueError("cached target background statistics differ from same-frame normalized CFD")
    return latents[i], backgrounds[i], geom, truth, spacing, star, diameter


@torch.inference_mode()
def score_reconstruction(manifest, hashes, source, h5, paired):
    codec, contract, _, _ = load_encoder(manifest, hashes["cache_manifest_sha256"], "cpu")
    normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    with np.load(manifest.parent / "val.npz", allow_pickle=False) as shard:
        z, b, geom, truth, spacing, star, diameter = cached_target(shard, h5, source, paired, normalizer)
    if z.dtype != np.float32 or b.dtype != np.float32 or list(z.shape) != contract["latent_shape"]:
        raise ValueError("unexpected frozen CFD latent layout or precision")
    with torch.autocast("cpu", enabled=False):
        field = decode_frame(codec.float(), torch.from_numpy(z), torch.from_numpy(b),
                             torch.from_numpy(geom[None]), tuple(star), "cpu")
    result = evaluate_stage1_frame_si(field, truth, geom, spacing, cylinder_diameter_m=diameter)
    flux = result["cylinder_wall_flux"]
    for key in ("method", "normal_orientation", "status", "surface_area_m2", "reference_signed_flux_m3_s",
                "reference_absolute_flux_m3_s"):
        if flux[key] != paired["flux"][key]:
            raise ValueError(f"same-frame reconstruction and forecast use a different CFD wall reference for {key}")
    return {**{k: paired[k] for k in ("target_step", "target_time_s", "target_time_ctu")},
            "flux": flux, "velocity_vector_rmse_m_s": result["rmse_vel_ms"], "pressure_rmse_pa": result["rmse_p_pa"],
            "first_shell_velocity_vector_rmse_m_s": result["near_wall_vel_rmse_ms"]}


def evaluate_archive(archive_root, candidates):
    report_path = candidates / "verification.json"
    report = json.loads(report_path.read_bytes())
    provenance = report["hashes"]
    registration = json.loads(PROJECT_SOURCES.read_bytes())
    plan_path = archive_root / registration["registration"]
    split_hash = verified(plan_path, registration["registration_sha256"])
    source = report["sources"]["dev"]
    path, row = development_source(json.loads(plan_path.read_bytes()), source)
    history = candidates / "raw_history.npz"
    forecast = candidates / "raw_cli.npz"
    manifest = candidates / "cache_manifest.json"
    hashes = {"candidate_report_sha256": sha256_file(report_path), "split_manifest_sha256": split_hash,
              "history_sha256": verified(history, provenance[history.name]),
              "prediction_sha256": verified(forecast, provenance[forecast.name]),
              "cache_manifest_sha256": verified(manifest, provenance[manifest.name]),
              "forecaster_sha256": verified(candidates / "forecaster.pt", provenance["forecaster.pt"]),
              "source_sha256": verified(path, row["source_sha256"]),
              "boundary_diagnostics_sha256": sha256_file(Path(boundary.__file__)),
              "wall_operator_sha256": sha256_file(Path(cylinder_wall.__file__)), "scorer_sha256": sha256_file(Path(__file__))}
    frozen = json.loads(manifest.read_bytes())
    codec = frozen["checkpoint"]
    if Path(codec).name != codec or frozen["checkpoint_sha256"] != provenance[codec]:
        raise ValueError("candidate Stage 1 identity differs from cache manifest")
    hashes["stage1_sha256"] = verified(candidates / codec, provenance[codec])
    if frozen["shards_sha256"]["val.npz"] != provenance["val.npz"]:
        raise ValueError("development latent shard differs between frozen codec and candidate evidence")
    hashes["val_shard_sha256"] = verified(candidates / "val.npz", provenance["val.npz"])

    with np.load(forecast, allow_pickle=False) as prediction:
        for field, expected in (("model_sha256", hashes["forecaster_sha256"]), ("stage1_sha256", hashes["stage1_sha256"]),
                                ("history_sha256", hashes["history_sha256"]), ("cache_manifest_sha256", hashes["cache_manifest_sha256"])):
            if prediction[field].item() != expected:
                raise ValueError(f"frozen SI archive provenance mismatch for {field}")
        seeds = prediction["member_seeds"].tolist()
        if prediction["forecast_statistic"].item() != "single SI member" or seeds != report["fm_eval"]["seeds"][:1]:
            raise ValueError("expected the candidate's registered single-member SI forecast")
        with h5py.File(path, "r") as h5:
            frames = score_frames(h5, prediction, history, source, row)
            reconstruction = score_reconstruction(manifest, hashes, source, h5, frames[-1])
        return {"format": "flow3d.cylinder-wall-flux.v1", "case": source["case"], "ancestor": source["ancestor"],
                "split": "val", "source_file": path.name, "origin_step": int(prediction["origin_step"]),
                "history_steps": prediction["history_step_indices"].tolist(), "member_seeds": seeds,
                "candidate_format": report["format"], "model": "frozen candidate Head-B / conditional Flow Matching",
                "hashes": hashes, "frames": frames, "same_frame_reconstruction": reconstruction,
                "blind_trajectory_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"use a new wall-flux report path: {args.output}")
    report = evaluate_archive(args.archive_root, args.candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, prefix=".wall-flux-", encoding="utf-8") as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
