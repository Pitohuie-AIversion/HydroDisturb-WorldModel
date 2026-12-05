"""Evaluate a frozen Head-B/FM pair with a newly fitted or previously registered independent probe."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from copy import deepcopy
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn.functional import mse_loss

from flow3d.cli.forecast import decode_frame
from flow3d.cli.predict_from_history import load_encoder
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.models import LatentPhysicsProbe
from flow3d.models.heads import VectorPotentialCurlHead3D
from flow3d.physics import cylinder_wall
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from flow3d.training.probe import physics_probe_targets
from stage1.io.checkpoint import sha256_file
from scripts.run_architecture_probe_pipeline import DEV_CASES, TRAIN_CASES, frame_sample, probe_rmse, read, write

DEVICE = torch.device("cuda:0")
HISTORY, HORIZON = 4, 10
STARTS = (0, 14, 28)
LONG_LEADS = (10, 20, 45)
SI_METRICS = ("velocity_vector_rmse_m_s", "pressure_rmse_pa", "first_shell_velocity_vector_rmse_m_s")


def authenticated(path, expected):
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return digest


def load_pair(candidates):
    report = read(candidates / "verification.json")
    expected = report["hashes"]
    weights = candidates / "forecaster.pt"
    manifest = candidates / "cache_manifest.json"
    hashes = {"forecaster_sha256": authenticated(weights, expected[weights.name]),
              "cache_manifest_sha256": authenticated(manifest, expected[manifest.name]),
              "candidate_verification_sha256": sha256_file(candidates / "verification.json")}
    model, sampling = load_flow_matching(weights, device=DEVICE)
    if not model.candidate_conditions or model.history_length != HISTORY:
        raise ValueError("candidate four-frame condition encoder required")
    codec, contract, digest, path = load_encoder(manifest, sampling["cache_manifest_sha256"], DEVICE)
    if (not isinstance(codec.head, VectorPotentialCurlHead3D) or codec.probe is None
            or list(codec.latent_norm.parameters()) or expected[path.name] != digest):
        raise ValueError("expected the recorded candidate Head-B and frozen representation")
    hashes["codec_sha256"] = digest
    return codec, model.eval().requires_grad_(False), contract, sampling, hashes, report


def admitted_rows(root, candidate, *, require_project_split=False):
    bundle = root / "g2_tenstep_v1/head_b/cache"
    parent = read(bundle / "cache_manifest.json")
    if parent["checkpoint_sha256"] != candidate["codec"]["parent_sha256"]:
        raise ValueError("development manifest and candidate have different parents")
    authenticated(bundle / "index.json", parent["cache_index_sha256"])
    index = read(bundle / "index.json")
    if require_project_split and read(PROJECT_SOURCES)["registration_sha256"] != index["downstream_split_sha256"]:
        raise ValueError("input index differs from the registered project split")
    authenticated(bundle / "downstream_split.json", index["downstream_split_sha256"])
    split = read(bundle / "downstream_split.json")
    rows = {}
    for role, cases in (("train", TRAIN_CASES), ("val", DEV_CASES)):
        for case in cases:
            row, = [s for s in index["segments"] if s["split"] == role and s["trajectory_id"] == case]
            name = case + ".h5"
            if row["file_name"] != name or any(f["ancestor_id"] != row["ancestor_id"] or f["split"] != role
                                                for f in row["frames"]):
                raise ValueError(f"unexpected downstream source identity: {case}")
            if role == "val" and row["ancestor_id"] in split["stage1_ancestor_ids"]:
                raise ValueError("development ancestor was used by the Stage 1 parent")
            path = Path(split["dataset_dir"]) / name
            if require_project_split:
                registered, = [r for r in split["trajectories"] if r["file_name"] == name]
                if (registered["trajectory_id"] != case or registered["split"] != role or path.resolve() != path
                        or registered["ancestor_id"] != row["ancestor_id"] or registered["source_sha256"] != index["split_identity"]["files"][name]
                        or registered["step_indices"] != [f["time_idx"] for f in row["frames"]]
                        or registered["frame_indices"] != [f["frame_index"] for f in row["frames"]]):
                    raise ValueError(f"index differs from the registered source or public frames for {case}")
            digest = authenticated(path, index["split_identity"]["files"][name])
            rows[case] = (row, path, digest)
    if len({row["ancestor_id"] for row, _, _ in rows.values()}) != len(rows):
        raise ValueError("training and development cases must have distinct solver ancestors")
    return rows


@torch.no_grad()
def observe(entry, codec, normalizer, *, development):
    row, path, digest = entry
    case = row["trajectory_id"]
    latents, labels, backgrounds, observed, times, ctu, steps = [], [], [], [], [], [], []
    with h5py.File(path, "r") as source:
        conditions = deepcopy(row["conditions"])
        if any(f["geometry_id"] != row["frames"][0]["geometry_id"]
               or f["boundary_condition_id"] != "unspecified_solver_boundary_conditions" for f in row["frames"]):
            raise ValueError(f"unexpected geometry or boundary-condition metadata: {case}")
        conditions.update(density_kg_m3=float(source.attrs["density_kg_m3"]),
                          geometry_id=row["frames"][0]["geometry_id"], boundary_condition_id=None)
        for key, known in (("density_kg_m3", True), ("geometry_id", True), ("boundary_condition_id", False),
                           ("action_schedule", False), ("text_prompt", True)):
            conditions["known_mask"][key] = conditions["valid_mask"][key] = known
        for frame in row["frames"]:
            sample = frame_sample(source, frame["frame_index"], case, normalizer, row["spacing_m"])
            if (sample["step_index"] != frame["time_idx"] or sample["time_physical_s"] != frame["time_phys_s"]
                    or sample["time_nondim_ctu"] != frame["time_ctu"]):
                raise ValueError(f"CFD and manifest time axes differ: {case}")
            field, geo = [sample[k][None].to(DEVICE) for k in ("norm_field", "geometry")]
            if not steps:
                geometry = geo
            elif not torch.equal(geometry, geo):
                raise ValueError(f"changing geometry on trajectory {case}")
            latents.append(codec.encode(field, geometry)[0].float())
            labels.append(physics_probe_targets(field, geometry[:, :1], row["spacing_star"], 16))
            backgrounds.append(sample["b"])
            if development:
                observed.append(sample["phys_field"].numpy())
            times.append(sample["time_physical_s"])
            ctu.append(sample["time_nondim_ctu"])
            steps.append(sample["step_index"])
    required_length = HISTORY + max(STARTS[-1] + HORIZON, LONG_LEADS[-1])
    if len(steps) < required_length or not np.all(np.diff(steps) == np.diff(steps)[0]) or steps[1] <= steps[0]:
        raise ValueError(f"insufficient contiguous CFD frames: {case}")
    for axis, key in ((times, "dt_phys_s"), (ctu, "dt_ctu")):
        atol = 2 * np.finfo(np.float32).eps * max(1., max(abs(v) for v in axis))
        np.testing.assert_allclose(np.diff(axis), conditions[key], rtol=1e-4, atol=atol)
    return {"case": case, "ancestor": row["ancestor_id"], "source_sha256": digest,
            "z": torch.stack(latents), "labels": {k: torch.cat([t[k] for t in labels]) for k in labels[0]},
            "b": torch.stack(backgrounds).to(DEVICE), "geometry": geometry, "spacing": row["spacing_star"],
            "spacing_m": row["spacing_m"],
            "truth": observed, "conditions": conditions, "times": times, "ctu": ctu, "steps": steps}


def fit_probe(train, codec_sha256):
    # An independent head with the same architecture and fixed training protocol as the G15 A854 readout.
    z = torch.cat([case["z"] for case in train])
    labels = {k: torch.cat([case["labels"][k] for case in train]) for k in train[0]["labels"]}
    seed, epochs, batch_size, lr = 42, 40, 10, .001
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    probe = LatentPhysicsProbe(z.shape[1], spectrum_bins=16).to(DEVICE)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=.001)
    updates = 0
    for _ in range(epochs):
        for batch in torch.randperm(len(z), generator=rng).split(batch_size):
            indices = batch.to(DEVICE)
            prediction = probe(z[indices])
            loss = (mse_loss(prediction["enstrophy_tilde"].log1p(), labels["enstrophy_tilde"][indices].log1p())
                    + mse_loss(prediction["log_spectrum_tilde"], labels["log_spectrum_tilde"][indices]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
    protocol = {"epochs": epochs, "batch_size": batch_size, "learning_rate": lr, "seed": seed,
                "updates": updates, "training_frames": len(z), "training_ancestor_count": len(train),
                "training_cases": {c["case"]: {"ancestor": c["ancestor"], "frames": len(c["steps"]),
                                               "source_sha256": c["source_sha256"]} for c in train},
                "codec_sha256": codec_sha256, "optimizer": "AdamW", "weight_decay": .001,
                "objective": "MSE(log1p enstrophy) + MSE(log10 spectrum); fixed epochs"}
    return probe.eval().requires_grad_(False), {k: v.mean(0).cpu().numpy() for k, v in labels.items()}, protocol


def reuse_probe(directory, hashes, train):
    """Authenticate the original report, its independent probe, and the training population for its baseline."""
    ledger_path = directory.parent / "dataflow.json"
    original_path = directory / "verification.json"
    ledger = read(ledger_path)
    original_sha = authenticated(original_path, ledger["evidence_sha256"][f"{directory.name}/verification.json"])
    original = read(original_path)
    if original["blind_trajectory_used"] is not False or any(original["hashes"][k] != digest for k, digest in hashes.items()):
        raise ValueError("existing probe evaluation was not registered for this candidate pair and cache")
    path = directory / "independent_probe.pt"
    digest = authenticated(path, original["hashes"]["independent_probe_sha256"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    protocol = saved["protocol"]
    actual = {row["case"]: {"ancestor": row["ancestor"], "frames": len(row["steps"]), "source_sha256": row["source_sha256"]}
              for row in train}
    if (set(actual) != set(TRAIN_CASES) or actual != protocol["training_cases"] or original["frozen_probe"] != protocol
            or protocol["codec_sha256"] != hashes["codec_sha256"]):
        raise ValueError("registered probe and mean baseline require the same training ancestors, frames and codec")
    probe = LatentPhysicsProbe(train[0]["z"].shape[1], spectrum_bins=16)
    probe.load_state_dict(saved["state_dict"], strict=True)
    means = {key: torch.cat([case["labels"][key] for case in train]).mean(0).cpu().numpy() for key in train[0]["labels"]}
    evidence = {"path": str(path.resolve()), "independent_probe_sha256": digest,
                "original_development_sha256": original_sha, "original_ledger_sha256": sha256_file(ledger_path),
                "probe_updates_in_this_evaluation": 0}
    return probe.to(DEVICE).eval().requires_grad_(False), means, protocol, evidence


def si_scores(pred, obs, mask, shell):
    scores = score_forecast_frame_si(pred, obs, mask)
    wall_error = np.subtract(pred[:3, shell], obs[:3, shell], dtype=np.float64)
    scores["first_shell_velocity_vector_rmse_m_s"] = float(np.sqrt(np.square(wall_error).sum(axis=0).mean()))
    return {k: scores[k] for k in SI_METRICS}


def pooled(scores):
    # The mask and its cell count are constant along each trajectory.
    return {k: float(np.sqrt(np.mean([s[k] ** 2 for s in scores]))) for k in SI_METRICS}


def pool_paired_wall(reports):
    """Pool equal-area wall traces from one fixed grid with equal weight per target."""
    geometry = ("method", "normal_orientation", "surface_area_m2", "azimuth_samples", "spanwise_slabs")
    first = reports[0]
    if any(r["status"] != "estimated" or any(r[k] != first[k] for k in geometry) for r in reports):
        raise ValueError("matched development requires one resolved cylinder-wall quadrature per trajectory")
    result = {k: first[k] for k in geometry}
    fluxes = ("signed_flux_m3_s", "absolute_flux_m3_s", "reference_signed_flux_m3_s", "reference_absolute_flux_m3_s")
    for key in (*fluxes, "normal_velocity_rmse_m_s"):
        values = np.asarray([r[key] for r in reports], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"missing or nonfinite paired cylinder-wall measurement for {key}")
        result[key] = (float(np.sqrt(np.mean(values**2))) if key == "normal_velocity_rmse_m_s"
                       else float(values.mean()))
    return {**result, "status": "estimated", "reason": None, "target_count": len(reports)}


@torch.inference_mode()
def assess(case, codec, model, probe, means, seed, *, compare_wall=False):
    z, b, geometry, truth = (case[k] for k in ("z", "b", "geometry", "truth"))
    mask = geometry[0, 0].cpu().numpy()
    shell = first_fluid_shell_mask(mask)
    if not shell.any():
        raise ValueError("no first-layer near-wall fluid cells on the development grid")
    wall = prepare_cylinder_wall(
        mask, geometry[0, 1].cpu().numpy(), case["spacing_m"], case["conditions"]["diameter_m"]
    )
    if compare_wall and wall.reason is not None:
        raise ValueError(f"cannot compare unresolved cylinder walls: {wall.reason}")

    def decode(zi, bi):
        return decode_frame(codec, zi, bi, geometry, case["spacing"], DEVICE)

    recon, reconstruction_frames = [], []
    for i, (zi, bi, frame) in enumerate(zip(z, b, truth, strict=True)):
        predicted = decode(zi, bi)
        scores = si_scores(predicted, frame, mask, shell)
        recon.append(scores)
        if compare_wall:
            reconstruction_frames.append({
                "target_step": case["steps"][i], "target_s": case["times"][i], "target_ctu": case["ctu"][i],
                "reconstruction": scores, "cylinder_wall_flux": wall.measure(predicted, reference_4ch=frame),
            })
    origins = []
    for start in STARTS:
        end = start + HISTORY
        history = slice(start, end)
        horizon = LONG_LEADS[-1] if start == STARTS[0] else HORIZON
        future_z, future_b = model.rollout_member(z[history], b[history], case["conditions"],
                                                  case["times"][end - 1], horizon, seed=seed)
        if len(future_z) != horizon or len(future_b) != horizon:
            raise ValueError("incomplete free rollout")
        scored = {}
        for lead in range(1, horizon + 1):
            if lead > HORIZON and lead not in LONG_LEADS:
                continue
            index = end - 1 + lead
            predicted = decode(future_z[lead - 1], future_b[lead - 1])
            scored[lead] = {"lead": lead, "target_step": case["steps"][index],
                            "target_s": case["times"][index], "target_ctu": case["ctu"][index],
                            "forecast": si_scores(predicted, truth[index], mask, shell),
                            "persistence": si_scores(truth[end - 1], truth[index], mask, shell)}
            if lead in LONG_LEADS:
                record = scored[lead]
                record["cylinder_wall_flux"] = wall.measure(predicted, reference_4ch=truth[index])
                if compare_wall:
                    baseline = wall.measure(truth[end - 1], reference_4ch=truth[index])
                    record["persistence_cylinder_wall_flux"] = baseline
                    record["forecast"]["wall_normal_velocity_rmse_m_s"] = record["cylinder_wall_flux"]["normal_velocity_rmse_m_s"]
                    record["persistence"]["wall_normal_velocity_rmse_m_s"] = baseline["normal_velocity_rmse_m_s"]
        issue = {"issue_step": case["steps"][end - 1], "history_steps": case["steps"][history],
                 "issue_s": case["times"][end - 1], "issue_ctu": case["ctu"][end - 1]}
        origins.append({**issue, "leads": [scored[i] for i in range(1, HORIZON + 1)]})
        if start == STARTS[0]:
            long_rollout = {**issue, "horizon": horizon, "origin_count": 1,
                            "target_steps": case["steps"][end:end + horizon],
                            "lead_scores": {str(i): scored[i] for i in LONG_LEADS}}
    prediction = probe(z)
    probe_scores = {}
    for key, label in case["labels"].items():
        obs = label.cpu().numpy()
        probe_scores[key] = {"probe_rmse": probe_rmse(prediction[key].cpu().numpy(), obs),
                             "train_mean_rmse": probe_rmse(means[key], obs)}
    h10 = [o["leads"][-1] for o in origins]
    result = {"ancestor": case["ancestor"], "source_sha256": case["source_sha256"], "frame_count": len(z),
              "origin_count": len(origins), "independent_ancestor_count": 1, "fluid_cells_per_frame": int((mask > .5).sum()),
              "first_shell_cells_per_frame": int(shell.sum()), "long_rollout": long_rollout,
              "same_frame_reconstruction": pooled(recon), "origins": origins, "frozen_probe": probe_scores,
              "h10_forecast": pooled([s["forecast"] for s in h10]), "h10_persistence": pooled([s["persistence"] for s in h10])}
    if compare_wall:
        result["reconstruction_frames"] = reconstruction_frames
        for phase, rows, key in (
            ("same_frame_reconstruction", reconstruction_frames, "cylinder_wall_flux"),
            ("h10_forecast", h10, "cylinder_wall_flux"),
            ("h10_persistence", h10, "persistence_cylinder_wall_flux"),
        ):
            paired = pool_paired_wall([r[key] for r in rows])
            result[phase].update(cylinder_wall_flux=paired, wall_normal_velocity_rmse_m_s=paired["normal_velocity_rmse_m_s"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path)
    parser.add_argument("--reuse-probe-from", type=Path, help="reuse the probe in a previously registered development directory")
    parser.add_argument("--compare-wall", action="store_true", help="include all same-frame and paired H10/H20/H45 sidewall scores")
    args = parser.parse_args()
    if args.clip_weights:
        os.environ["FLOW3D_CLIP_WEIGHTS"] = str(args.clip_weights.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "verification.json").exists():
        raise FileExistsError("choose a fresh candidate development directory")
    torch.set_num_threads(16)
    codec, model, contract, sampling, hashes, candidate = load_pair(args.candidates)
    rows = admitted_rows(args.archive_root, candidate, require_project_split=bool(args.reuse_probe_from or args.compare_wall))
    norm = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    train = [observe(rows[case], codec, norm, development=False) for case in TRAIN_CASES]
    train_ancestors = [case["ancestor"] for case in train]
    reuse = None
    if args.reuse_probe_from:
        probe, means, protocol, reuse = reuse_probe(args.reuse_probe_from.resolve(), hashes, train)
    else:
        probe, means, protocol = fit_probe(train, hashes["codec_sha256"])
    del train
    seed = sampling["member_seeds"][0]
    dev = {}
    for case in DEV_CASES:
        print(f"Scoring {case}", flush=True)
        data = observe(rows[case], codec, norm, development=True)
        dev[case] = assess(data, codec, model, probe, means, seed, compare_wall=args.compare_wall)
        del data
    if any(p.requires_grad or p.grad is not None for p in codec.parameters()):
        raise ValueError("candidate codec was not frozen")
    if reuse:
        hashes["independent_probe_sha256"] = reuse["independent_probe_sha256"]
    else:
        path = args.output / "independent_probe.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save({"state_dict": probe.state_dict(), "protocol": protocol}, tmp)
        tmp.replace(path)
        hashes["independent_probe_sha256"] = sha256_file(path)
    if args.compare_wall:
        hashes.update(wall_operator_sha256=sha256_file(Path(cylinder_wall.__file__)),
                      development_metrics_script_sha256=sha256_file(Path(__file__)))
    write(args.output / "verification.json", {
        "scope": "Public development assessment of fixed checkpoints; no selection or promotion.",
        "sampling": {"members": 1, "seed_per_origin": seed, "ode_steps": model.ode_steps},
        "protocol": "Three disjoint four-observation + ten-target windows per trajectory. The first issue runs once "
                    "through H45 and supplies H10, H20, H45 scores from the same free rollout. Last observation "
                    "persistence uses the same issue and target. Near-wall RMSE uses the first fluid shell. "
                    "Within-case RMSE pools equal-size masks. Origins from the same trajectory are correlated.",
        "unevaluated": {"H50_H100": "Each recorded trajectory has 50 frames, including four required observations.",
                        "steady_window_phase": "A certified steady-window phase reference was not established."},
        "probe_target": "Same-frame normalized CFD enstrophy and 16-bin log10 spectrum; per-component raw RMSE.",
        "train_ancestors": train_ancestors, "independent_development_ancestors": len(dev), "hashes": hashes,
        "frozen_probe": protocol, "development": dev, "blind_trajectory_used": False,
        **({"reused_probe": reuse} if reuse else {})})
    print(f"Candidate development report: {args.output / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
