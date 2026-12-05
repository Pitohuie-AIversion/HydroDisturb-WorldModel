"""Evaluate G52 free forecasts using only four observed CFD frames at each issue."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
from time import monotonic

import h5py
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import scripts.evaluate_g43_rollout as native
from scripts.evaluate_g21_stage2 import scores as si_scores
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import _model_from_payload
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import field, load_codec, scores as distribution_scores
from scripts.score_g49_spatial_energy import Spectrum
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
RUN = ARCHIVE / "g52_stage2_full"
G48 = ARCHIVE / "g48_h2_source_supervision/eval"
DATA = Path(os.environ.get("FLOW3D_DATASET_DIR", _PROJECT_ROOT / "datasets/world_model"))
MONITOR = {"re40k": [641], "re500k": [941]}
FINAL = {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
DEVICE = native.DEVICE


def development_binding(case):
    if case == "re40k":
        return native.read(ARCHIVE / "g37_speed_scale/cases_truth/re40k/manifest.json")
    if case != "re500k":
        raise ValueError(f"Unregistered development case {case}")
    source = ARCHIVE / "g26_public_long_rollout"
    study = native.read(source / "study_design.json")
    index = native.read(ARCHIVE / "g20_matched_head_pair/rms_b/cache/index.json")
    segment, = [x for x in index["segments"] if x["file_name"] == study["registered_tail_file"]]
    conditions = dict(segment["conditions"])
    assert segment["split"] == "val" and segment["ancestor_id"] == study["ancestor_id"]
    assert sha256_json(conditions) == native.read(source / "sources/manifest.json")["condition_sha256"]
    conditions.update(dt_phys_s=study["native_dt_s"], dt_ctu=study["native_dt_ctu"])
    return dict(conditions=conditions, spacing_m=segment["spacing_m"], spacing_star=segment["spacing_star"])


def history_at(src, case, issue):
    first, geom = field(src, issue - 3)
    history = [first] + [native.frame(src, t, geom) for t in range(issue - 2, issue + 1)]
    reference_codec = native.read(G48 / "protocol.json")["sources"]["codec"]["sha256"]
    folder = ARCHIVE / "g41_full_trajectory/paired/development_latents" / reference_codec
    reference_issue = issue if issue in FINAL[case] else FINAL[case][0]
    with np.load(folder / f"{case}_{reference_issue}.npz", allow_pickle=False) as cache:
        assert cache["geometry_sha"].item() == native.digest(geom)
        if issue in FINAL[case]:
            assert cache["input_sha"].tolist() == [native.digest(v) for v in history]
    return history, geom, float(src["time_physical_s"][issue-1])


def average(rows):
    return {k: np.mean([r[k] for r in rows], axis=0, dtype=np.float64).tolist() for k in rows[0]}


def energy(u, mask, spectrum):
    velocity = u[:3].double()
    fluid = velocity[:, mask]
    means = fluid.mean(1)
    kinetic = .5 * fluid.square().sum(0).mean()
    centered = velocity - means[:, None, None, None]
    fluct = .5 * centered[:, mask].square().sum(0).mean()
    result = {"kinetic_m2_s2": kinetic.item(), "fluctuation_m2_s2": fluct.item()}
    if spectrum is not None:
        coeff, power = spectrum.fft(centered)
        shell, bands = spectrum.scores(coeff, power)
        result.update(shell_energy_m2_s2=shell.tolist(), band_energy_m2_s2=bands.tolist())
    return result


def endpoint_latents(model, history_z, history_b, cond, issue_time, leads, seeds):
    # This function has no access to target fields, time series, or future statistics.
    ends = {h: ([], []) for h in leads}
    counts = []
    for seed in seeds:
        count = 0
        for h, z, b in native.rollout(model, history_z, history_b, cond, issue_time, max(leads), seed):
            count += 1
            assert h == count
            if h in ends:
                ends[h][0].append(z[0])
                ends[h][1].append(b[0])
        assert count == max(leads)
        counts.append(count)
    states = {h: (torch.stack(zs), torch.stack(bs)) for h, (zs, bs) in ends.items()}
    evidence = dict(native_steps_by_member=counts, h100_z_sha256=[native.digest(z.cpu().numpy()) for z in ends[100][0]],
                    h100_b_by_member=states[100][1].tolist())
    return states, evidence


def measure_members(zs, bs, codec, geo, spacing, mask, target, measure, spectrum):
    physical = torch.stack([codec.decode(z[None], geo, b=b[None], spacing_zyx=spacing)["phys_fields"][0]
                            for z, b in zip(zs, bs, strict=True)])
    mean = physical.mean(0, dtype=torch.float64)
    metrics = measure(mean)
    probability = distribution_scores(physical[:, :, mask], target[:, mask])
    np.testing.assert_allclose(probability.pop("ensemble_mean_pressure_rmse_pa"), metrics["pressure_rmse_pa"], rtol=1e-8)
    return metrics, probability, energy(mean, mask, spectrum), average([energy(f, mask, spectrum) for f in physical])


def check_scores(actual, expected):
    for key, value in actual.items():
        np.testing.assert_allclose(value, expected[key], rtol=2e-6, atol=1e-9, err_msg=key)


def inspect(src, case, issue, binding, codec, contract, model, old_codec, leads, seeds):
    history, geom, issue_time = history_at(src, case, issue)
    condition = binding["conditions"]
    assert not condition["action_schedule"]
    segment = {"geometry": geom, "fields": history.copy()}
    encode_history(codec, contract, segment, DEVICE)
    z = segment["z_clean"][None]
    b = torch.as_tensor(segment["b"][None], device=DEVICE)
    ends, evidence = endpoint_latents(model, z, b, condition, issue_time, leads, seeds)
    # Only now retrieve the future CFD. These fields appear solely as scores and same-frame reconstructions.
    geo = torch.as_tensor(geom[None], device=DEVICE)
    mask = geo[0, 0] > .5
    shell = first_fluid_shell_mask(geom[0])
    spacing = binding["spacing_star"]
    wall = prepare_cylinder_wall(*geom, binding["spacing_m"], condition["diameter_m"])
    spectrum = Spectrum(mask, binding["spacing_m"]) if old_codec is not None else None
    hold = torch.as_tensor(history[-1], device=DEVICE)
    hold_energy = energy(hold, mask, spectrum)
    row = dict(case=case, issue=issue, history_steps=list(range(issue-3, issue+1)),
               history_sha256=[native.digest(x) for x in history], issue_time_s=issue_time,
               seeds=seeds, dt_ctu=condition["dt_ctu"], dt_s=condition["dt_phys_s"],
               target_sha256={}, metrics={}, probability={}, energy={}, latent={}, rollout_evidence=evidence)
    if spectrum is not None:
        row["k_edges_rad_m"] = spectrum.edges.tolist()
    archived = None
    if old_codec is not None:
        folder = G48 / f"B_source/{case}/issue{issue}"
        ref = native.read(folder / "row.json")
        digest = sha256_file(folder / "endpoints.npz")
        assert ref["seeds"] == seeds and ref["endpoints_sha256"] == digest
        assert digest == native.read(G48 / "verification.json")["packets"][f"{case}/{issue}"]
        row["g48_packet_sha256"] = digest
        archived = np.load(folder / "endpoints.npz", allow_pickle=False)
    try:
        for lead in leads:
            label = str(lead)
            target_np = native.frame(src, issue + lead, geom)
            row["target_sha256"][label] = native.digest(target_np)
            target = torch.as_tensor(target_np, device=DEVICE)
            def measure(f):
                return si_scores(f.cpu().numpy(), target_np, geom[0], shell, wall)

            metrics = {"hold": measure(hold)}
            energies = {"truth": energy(target, mask, spectrum), "hold": hold_energy}
            difference = (hold.double() - target.double())[:, mask]
            score_hold = dict(pressure_crps_pa=difference[3].abs().mean().item(),
                              velocity_energy_m_s=torch.linalg.vector_norm(difference[:3], dim=0).mean().item())
            probs = {"hold": dict(score_hold, fair_pressure_crps_pa=score_hold["pressure_crps_pa"],
                                  fair_velocity_energy_m_s=score_hold["velocity_energy_m_s"])}
            target_state = {"geometry": geom, "fields": [target_np]}
            encode_history(codec, contract, target_state, DEVICE)
            exact_z = target_state["z_clean"]
            exact_b = torch.as_tensor(target_state["b"], device=DEVICE)
            oracle = codec.decode(exact_z, geo, b=exact_b, spacing_zyx=spacing)["phys_fields"][0]
            metrics["same_frame_g51"] = measure(oracle)
            energies["same_frame_g51"] = energy(oracle, mask, spectrum)
            pred_z, pred_b = ends[lead]
            row["latent"][label] = dict(
                ensemble_mean_latent_rmse=(pred_z.double().mean(0) - exact_z[0]).square().mean().sqrt().item(),
                mean_member_latent_rms=pred_z.double().flatten(1).square().mean(1).sqrt().mean().item(),
                true_sigma_uvw=exact_b[0, 4].item(), mean_member_sigma_uvw=pred_b[:, 4].double().mean().item())
            groups = [("forecast", codec, pred_z, pred_b)]
            if archived is not None:
                assert ref["target_sha256"][label] == row["target_sha256"][label] and archived["seeds"].tolist() == seeds
                check_scores(metrics["hold"], ref["metrics"][label]["hold"])
                groups.append(("g48", old_codec, *[torch.as_tensor(archived[k+label], device=DEVICE) for k in ("z","b")]))
            for name, decoder, zs, bs in groups:
                matched = measure_members(zs, bs, decoder, geo, spacing, mask, target, measure, spectrum)
                metrics[name], probs[name], energies[name+"_mean_field"], energies[name+"_mean_members"] = matched
            if archived is not None:
                check_scores(metrics["g48"], ref["metrics"][label]["forecast"])
                energies["damped"] = {"kinetic_m2_s2": ref["energy_of_field_m2_s2"][label]["damped"]}
                metrics["damped"] = ref["metrics"][label]["damped"]
            row["metrics"][label], row["energy"][label], row["probability"][label] = metrics, energies, probs
    finally:
        if archived is not None:
            archived.close()
    return row


def summarize(rows):
    summary = {"origins": [r["issue"] for r in rows], "dt_s": rows[0]["dt_s"], "dt_ctu": rows[0]["dt_ctu"]}
    if "k_edges_rad_m" in rows[0]:
        summary["k_edges_rad_m"] = rows[0]["k_edges_rad_m"]
    for key in ("metrics", "energy", "probability"):
        aggregate = native.mean_rms if key == "metrics" else average
        summary[key] = {h: {name: aggregate([r[key][h][name] for r in rows]) for name in methods}
                        for h, methods in rows[0][key].items()}
    return summary


@torch.inference_mode()
def run(args, dest):
    protocol = native.read(G48 / "protocol.json")
    dev = protocol["development"]
    assert dev["origins"] == FINAL and dev["fm_member_seeds_inclusive"] == [9100, 9115]
    assert sha256_file(native.__file__) == protocol["g43_evaluator_sha256"]
    cache_file = RUN / "cache/manifest.json"
    cache = native.read(cache_file)
    codec_path = Path(cache["codec_path"])
    codec_digest = sha256_file(codec_path)
    registered = native.read(RUN / "convergence_protocol.json")
    assert codec_digest == cache["codec_sha256"] == registered["frozen_codec_sha256"]
    assert cache["trained_checkpoint_sha256"] == registered["stage1_trained_checkpoint_sha256"]
    assert {k: [v] for k,v in registered["monitor_origins"].items()} == MONITOR
    assert registered["confirmation_origins"] == FINAL and cache["blind_used"] is False
    flags = native.read(ARCHIVE / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert flags == cache["codec_precision"] and flags["torch"] == torch.__version__
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    clip = ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == cache["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    model, meta = load_flow_matching(args.forecaster, DEVICE)
    assert meta["codec_sha256"] == codec_digest and model.ode_steps == 4 and model.source_sigma == .05
    assert meta["clip_weights_sha256"] == cache["clip_weights_sha256"]
    assert meta["cache_manifest_sha256"] == sha256_file(cache_file) and meta["history_clock_cap"] == 2
    assert model.history_length == 4 and not model.history_secant and model.candidate_conditions
    model.requires_grad_(False)
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(codec_path, expected_sha256=codec_digest)
    codec = _model_from_payload(payload, DEVICE)
    contract = payload["contract"]
    del payload
    old_codec = None if args.monitor else load_codec(protocol)
    seeds = list(range(9100, 9102 if args.monitor else 9116))
    identity = dict(mode="monitor" if args.monitor else "final", model_sha256=sha256_file(args.forecaster),
                    codec_sha256=codec_digest, codec=str(codec_path), model=str(args.forecaster.resolve()),
                    cache_manifest_sha256=sha256_file(cache_file), updates=meta["optimizer_updates"],
                    seeds=seeds, script_sha256=sha256_file(__file__), protocol_sha256=sha256_file(G48 / "protocol.json"),
                    rollout_sha256=sha256_file(native.__file__), clip_sha256=cache["clip_weights_sha256"],
                    registered_selection_sha256=sha256_file(RUN / "convergence_protocol.json"), blind_used=False)
    if not args.monitor:
        identity["g48_model_sha256"] = native.read(G48 / "verification.json")["checkpoint_sha256"]
        identity["g48_codec_sha256"] = protocol["sources"]["codec"]["sha256"]
        identity["g48_pressure_projection_sha256"] = protocol["sources"]["pressure_head"]["sha256"]
    cases = {}
    for case, origins in (MONITOR if args.monitor else FINAL).items():
        rows = []
        leads = [2, 10, 45, 100] if args.monitor else sorted({*dev["native_leads"],dev["equal_physical_lead"][case+"_steps"]})
        binding = development_binding(case)
        h5_path = DATA / f"{case}_wm_full_trajectory.h5"
        with h5py.File(h5_path, "r") as src:
            for issue in origins:
                out = dest / case / f"issue{issue}.json"
                began = monotonic()
                if out.exists():
                    row = native.read(out)
                    assert row["identity"] == identity and row["source_mtime_ns"] == h5_path.stat().st_mtime_ns
                else:
                    row = inspect(src, case, issue, binding, codec, contract, model, old_codec, leads, seeds)
                    row.update(identity=identity, source=str(h5_path), source_mtime_ns=h5_path.stat().st_mtime_ns)
                    native.save(out, row)
                rows.append(row)
                print(case, issue, "H100", row["metrics"]["100"]["forecast"], round(monotonic()-began,1), "s", flush=True)
        cases[case] = summarize(rows)
    native.save(dest / "summary.json", dict(complete=True, identity=identity, cases=cases, blind_used=False,
        definitions=dict(rollout="Four consecutive observed native frames through issue; 100 fully recursive native steps; "
                     "G48 H2 clock cap, no secant, independent member noise at every native step, Euler NFE4.",
            metrics="Decode each member and average its SI fields before scoring. Equal-weight pooled squared RMSE across issues.",
            energy="Equal-weight issue snapshots at each lead. Total and fluctuation specific kinetic energy use fluid cells. "
                   "Remove the individual frame's own spatial mean per component for fluctuation energy. "
                   "mean_members is the arithmetic mean of member energies; mean_field is the energy of the mean SI field.",
            spectrum="Final panels use the G49 masked 3D Hann-tapered FFT, centered per component, with window-power "
                     "correction and 48 radial shells in rad/m. Bands are wavelengths >8, 4–8, and ≤4 grid cells.",
            probability="Per-fluid-voxel scalar pressure CRPS and three-component velocity energy score with empirical "
                        "and off-diagonal fair ensemble estimators; average across voxels and then origins.",
            same_frame_g51="Diagnostic reconstruction using the target at score time; excluded from forecast inputs.")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecaster", type=Path, default=RUN / "train/final/forecaster.pt")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.monitor and args.output is None:
        parser.error("--monitor requires --output to separate checkpoint evaluations")
    dest = args.output or RUN / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, dest)
