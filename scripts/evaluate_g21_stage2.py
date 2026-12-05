"""Score frozen G21 and historical controls on common convective and native clocks."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import torch

from scripts.check_candidate_development import DEVICE, HISTORY, STARTS, authenticated, si_scores
from scripts.evaluate_matched_stage1 import DEV_CASES, load_arm
from flow3d.cli.forecast import decode_frame, forecast_latents
from flow3d.cli.predict_from_history import encode_history, load_encoder
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from flow3d.training.forecast import load_forecaster
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import sha256_file
from scripts.train_g21_stage2 import ARMS, registered_study, verify_arm


COMMON_ISSUES = (9, 14, 19)
CADENCE = 0.07926
SEED = 9100
WALL_METRIC = "wall_normal_velocity_rmse_m_s"
FIELD_METRICS = ("velocity_vector_rmse_m_s", "pressure_rmse_pa")
METRICS = (*FIELD_METRICS, "first_shell_velocity_vector_rmse_m_s", WALL_METRIC)
RAW_BASELINES = ("persistence", "si_linear")
CONTROLS = (*RAW_BASELINES, "g13", "g20")


def scoring_protocol():
    """Register the population, endpoints, sampling and decision before scoring G21."""
    return {
        "development_cases": list(DEV_CASES), "history_frames": HISTORY,
        "common": {"cadence_ctu": CADENCE, "history_span_ctu": 3 * CADENCE,
                   "issue_indices": list(COMMON_ISSUES), "primary_lead": 10,
                   "secondary_leads": [5], "history_interpolation": "linear SI using pre-issue samples including issue",
                   "target": "nearest exact archived native frame within float32 clock precision; no target interpolation"},
        "native": {"history_start_indices": list(STARTS), "secondary_leads": [10]},
        "sampling": {"fm_member_seed": SEED, "fm_ode_steps": 4, "fm_members": 1,
                     "source_noise": "as trained in each arm"},
        "methods": [*CONTROLS, *ARMS],
        "metrics": list(METRICS),
        "aggregation": "RMS of the three origin RMSEs within each trajectory; overlapping origins are correlated",
        "comparison": "Report each arm and baseline at each regime. Full-field skill needs both velocity and pressure "
                      "below both raw baselines per regime; G13 and G20 compared separately. Report wall metrics independently.",
    }


def ctu_bracket(times, target):
    """Snap only float32 clock roundoff; otherwise return genuine interpolation weights."""
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("a finite increasing CFD clock is required")
    tolerance = 2 * np.finfo(np.float32).eps * max(1., abs(target))
    nearest = int(np.argmin(np.abs(times - target)))
    if abs(times[nearest] - target) <= tolerance:
        return nearest, nearest, 0.
    right = int(np.searchsorted(times, target))
    if right == 0 or right == len(times):
        raise ValueError("requested time is outside the available CFD brackets")
    left = right - 1
    return left, right, float((target - times[left]) / (times[right] - times[left]))


def observation_plan(seq, clock, issue):
    times = np.asarray(seq["time_nondim_ctu"], dtype=np.float64)
    condition = seq["conditions"]
    t = times[issue]
    if clock == "common":
        dt = CADENCE
        seconds_per_ctu = condition["diameter_m"] / abs(condition["u0_m_s"])
        step_seconds = dt * seconds_per_ctu
        brackets = [ctu_bracket(times[:issue+1], t + offset * dt) for offset in (-3, -2, -1, 0)]
        leads = (5, 10)
    elif clock == "native" and issue >= HISTORY - 1:
        dt = condition["dt_ctu"]
        step_seconds = condition["dt_phys_s"]
        brackets = [(index, index, 0.) for index in range(issue - HISTORY + 1, issue + 1)]
        leads = (10,)
    else:
        raise ValueError("unknown clock or insufficient history")
    targets = {}
    for lead in leads:
        left, right, _ = ctu_bracket(times, t + lead * dt)
        if left != right or left <= issue:
            raise ValueError("forecast endpoint is not a future native CFD observation")
        if clock == "native" and left != issue + lead:
            raise ValueError("native lead does not correspond to the recorded frame indices")
        targets[lead] = left
    return brackets, targets, dt, step_seconds


def observed_fields(fields, brackets):
    result = []
    for left, right, weight in brackets:
        a = fields[left]
        result.append(a if left == right else (1. - weight) * a + weight * fields[right])
    return np.stack(result)


def tensor_digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def load_control_models(root):
    g20 = root / "g20_matched_head_pair/rms_b"
    weights = root / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    authenticated(weights, CLIP_SHA256)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(weights.resolve())
    codec, model, cache, dataset, hashes = load_arm(g20, root, compare_wall=True)
    evidence = read(g20.parent / "comparison.json")["evidence_sha256"]["rms_b"]
    for name, digest in evidence.items():
        authenticated(g20 / name, digest)
    locked = root / "g13_forecast_lock"
    spec = read(locked / "lock.json")
    for name, digest in spec["bundle_sha256"].items():
        authenticated(locked / name, digest)
    temporal, settings = load_forecaster(locked / "bundle/forecaster.pt", device=DEVICE)
    autoencoder, contract, g13_sha, _ = load_encoder(locked / "bundle/cache_manifest.json",
                                                     settings["cache_manifest_sha256"], DEVICE)
    if (g13_sha != spec["original_ema_export"]["sha256"] or temporal.increment_factor != .75
            or settings["history_length"] != HISTORY):
        raise ValueError("incorrect G13 codec, history or damping")
    return (cache, dataset, {"g13": (autoencoder.eval(), contract), "g20": (codec.eval(), cache.contract)},
            {"g13": temporal.eval(), "g20": model.eval()},
            {"g13": spec["bundle_sha256"], "g20": hashes, "g20_official": evidence})


def scores(field, target, mask, shell, wall):
    values = si_scores(field, target, mask, shell)
    values[WALL_METRIC] = wall.measure(field, reference_4ch=target)["normal_velocity_rmse_m_s"]
    if any(value is None or not np.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("non-finite physical forecast score")
    return values


def pool_cases(rows):
    """Pool squared per-origin errors only within the same clock, lead and physical regime."""
    result = {}
    for row in rows:
        endpoint = f"{row['clock']}_h{row['lead']}"
        result.setdefault(row["case"], {}).setdefault(endpoint, []).append(row)
    for case, groups in result.items():
        if set(groups) != {"native_h10", "common_h10", "common_h5"}:
            raise ValueError(f"missing endpoints for {case}")
        for endpoint, records in groups.items():
            expected = [s + HISTORY - 1 for s in STARTS] if endpoint == "native_h10" else list(COMMON_ISSUES)
            if [r["issue_index"] for r in records] != expected:
                raise ValueError(f"incomplete or duplicate origins for {case} {endpoint}")
            groups[endpoint] = {
                method: {metric: float(np.sqrt(np.mean([r["scores"][method][metric] ** 2 for r in records])))
                         for metric in scores_by_metric}
                for method, scores_by_metric in records[0]["scores"].items()
            }
    return result


def paired_comparisons(rows, pooled):
    """Pair each error on the same CFD origin; pool RMSEs within each regime before subtracting."""
    pairs = [
        ("horizon_10_minus_2", f"h10_sigma{sigma}", f"h2_sigma{sigma}") for sigma in (0.05, 0.005)
    ] + [
        ("sigma_0.005_minus_0.05", f"h{h}_sigma0.005", f"h{h}_sigma0.05") for h in (2, 10)
    ] + [("arm_minus_control", arm, control) for arm in ARMS for control in CONTROLS]
    result = {}
    for case, endpoints in pooled.items():
        result[case] = {}
        for endpoint, values in endpoints.items():
            records = [r for r in rows if r["case"] == case and f"{r['clock']}_h{r['lead']}" == endpoint]
            contrasts = []
            for factor, left, right in pairs:
                contrasts.append({
                    "contrast": factor, "left": left, "right": right,
                    "pooled_rmse_difference": {m: values[left][m] - values[right][m] for m in METRICS},
                    "per_origin_rmse_difference": [
                        {"issue_index": r["issue_index"],
                         "difference": {m: r["scores"][left][m] - r["scores"][right][m] for m in METRICS}}
                        for r in records],
                })
            result[case][endpoint] = {
                "contrasts": contrasts,
                "full_field_skill": {
                    arm: all(values[arm][m] < values[baseline][m] for baseline in RAW_BASELINES for m in FIELD_METRICS)
                    for arm in ARMS},
            }
    return result


def replay_native(rows, root):
    """Validate independent raw-history replay against both archived native-clock controls."""
    g20 = read(root / "g20_matched_head_pair/rms_b/development/verification.json")["development"]
    g13 = read(root / "g13_forecast_lock/comparison.json")["rows"]
    refs = {(r["case"], r["issue"]): r for r in g13 if r["lead"] == 10}
    for row in rows:
        if row["clock"] != "native":
            continue
        old = refs[row["case"], row["issue_index"]]
        if (row["target_step"] != old["target_step"] or row["issue_step"] != old["solver_origin"]
                or row["ancestor"] != old["ancestor"]):
            raise ValueError("G13 replay used different physical targets or history")
        official = g20[row["case"]]
        origin, = [o for o in official["origins"] if o["issue_step"] == row["issue_step"]]
        record = origin["leads"][-1]
        if record["target_step"] != row["target_step"] or row["source_sha256"] != official["source_sha256"]:
            raise ValueError("G20 replay used different data")
        for method, source in (("g20", "forecast"), ("persistence", "persistence")):
            for metric, value in row["scores"][method].items():
                np.testing.assert_allclose(value, record[source][metric], rtol=1e-5, atol=1e-8)
        for method, source in (("g13", "G9_alpha075"), ("si_linear", "si_linear")):
            for metric, key in (("velocity_vector_rmse_m_s", "velocity_m_s"), ("pressure_rmse_pa", "pressure_pa"),
                                ("first_shell_velocity_vector_rmse_m_s", "shell_velocity_m_s")):
                np.testing.assert_allclose(row["scores"][method][metric], old["scores"][source][key],
                                           rtol=1e-5, atol=1e-8)


def verify_control_replay(rows, previous):
    """Compare targets, observed inputs and all four control scores at both evaluation clocks."""
    if not previous["controls_only"] or previous["scoring"] != scoring_protocol() or len(rows) != len(previous["rows"]):
        raise ValueError("unmatched development control registration")
    for record, original in zip(rows, previous["rows"], strict=True):
        if {k: v for k, v in record.items() if k != "scores"} != {k: v for k, v in original.items() if k != "scores"}:
            raise ValueError("control replay used different observations or target")
        for name in CONTROLS:
            for metric, expected in original["scores"][name].items():
                np.testing.assert_allclose(record["scores"][name][metric], expected, rtol=1e-5, atol=1e-8)


@torch.inference_mode()
def evaluate(root, run, *, controls_only=False):
    plan, study_sha = registered_study(run)
    expected_arms = [{"name": arm, "training_loss_physical_leads": [1, h], "source_sigma": sigma}
                     for arm, (h, sigma) in ARMS.items()]
    if (plan["scoring"] != scoring_protocol() or plan["arms"] != expected_arms
            or plan["format"] != "flow3d.g21.study_design.v1"):
        raise ValueError("the development population or model comparison differs from the study registration")
    cache, dataset, codecs, models, hashes = load_control_models(root)
    if hashes["g20"]["codec_sha256"] != plan["codec_sha256"]:
        raise ValueError("evaluation and study registration refer to different codecs")
    hashes["study_design_sha256"] = study_sha
    if not controls_only:
        previous_path = run / "development_controls.json"
        previous = read(previous_path)
        if previous["hashes"] != hashes:
            raise ValueError("frozen development controls use different models or study registration")
        hashes["development_controls_sha256"] = sha256_file(previous_path)
        load_trained_models(run, models, hashes)
    rows = development_rows(cache, dataset, codecs, models, {})
    replay_native(rows, root)
    pooled = pool_cases(rows)
    result = {"format": "flow3d.g21.development.v1", "scoring": scoring_protocol(), "controls_only": controls_only,
              "source_code_sha256": sha256_file(Path(__file__)), "hashes": hashes, "rows": rows, "cases": pooled}
    if not controls_only:
        verify_control_replay(rows, previous)
        result["paired_comparisons"] = paired_comparisons(rows, pooled)
    return result


@torch.inference_mode()
def development_rows(cache, dataset, codecs, models, additional_methods):
    """Score predictions from four observed frames at the registered CFD endpoints."""
    rows = []
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        if case not in DEV_CASES or seq["file_name"] != case + ".h5":
            raise ValueError("unregistered public development trajectory")
        # targets_si authenticates the entire source and verifies frame identity. The
        # forecast API below receives only explicitly bracketed pre-issue history.
        truth = cache.targets_si(seq, dataset)
        mask = seq["geometry"][0]
        shell = first_fluid_shell_mask(mask)
        wall = prepare_cylinder_wall(mask, seq["geometry"][1], seq["spacing_m"], seq["conditions"]["diameter_m"])
        geometry = torch.as_tensor(seq["geometry"][None], device=DEVICE)
        stamps = np.asarray(seq["time_physical_s"])
        times = np.asarray(seq["time_nondim_ctu"])
        steps = seq["step_indices"]
        native_issues = [s + HISTORY - 1 for s in STARTS]
        for clock, issues in (("native", native_issues), ("common", COMMON_ISSUES)):
            for issue in issues:
                brackets, targets, dt, step_seconds = observation_plan(seq, clock, issue)
                observed = observed_fields(truth, brackets)
                obs_times = stamps[issue] + np.arange(-3, 1) * step_seconds
                conditions = {**seq["conditions"], "dt_ctu": dt, "dt_phys_s": step_seconds}
                base = {"geometry": seq["geometry"], "spacing_star": seq["spacing_star"], "fields": observed,
                        "time_physical_s": obs_times, "conditions": conditions}
                histories = {}
                for kind, (codec, contract) in codecs.items():
                    history = dict(base)
                    encode_history(codec, contract, history, DEVICE)
                    histories[kind] = history
                if clock == "native":
                    for key in ("z_clean", "b"):
                        value = torch.as_tensor(histories["g20"][key], device=DEVICE)
                        original = torch.as_tensor(seq[key][issue-3:issue+1], device=DEVICE)
                        torch.testing.assert_close(value, original, rtol=1.3e-6, atol=1e-5)
                latent = {}
                for name, model in models.items():
                    if name == "g13":
                        latent[name] = forecast_latents(model, histories["g13"], 0, HISTORY, 10, DEVICE)
                    else:
                        h = histories["g20"]
                        latent[name] = model.rollout_member(h["z_clean"], h["b"], conditions, float(stamps[issue]),
                                                            10, seed=SEED)
                for name, predict in additional_methods.items():
                    history = deepcopy(histories["g20"])
                    zs, bs = predict(history, DEVICE)
                    if (tuple(zs.shape) != (10, *history["z_clean"].shape[1:])
                            or tuple(bs.shape) != (10, history["b"].shape[1])
                            or not zs.isfinite().all() or not bs.isfinite().all()):
                        raise ValueError(f"{name} returned an invalid ten-step forecast")
                    latent[name] = zs, bs
                last = observed[-1].astype(np.float64)
                increment = last - observed[-2].astype(np.float64)
                history_sha = tensor_digest(observed)
                for lead, target_index in targets.items():
                    target = truth[target_index]
                    actual_seconds = float(stamps[target_index] - stamps[issue])
                    np.testing.assert_allclose(actual_seconds, lead * step_seconds, rtol=1e-5,
                                               atol=2*np.finfo(np.float32).eps*max(1., abs(stamps[target_index])))
                    measures = {key: scores(field, target, mask, shell, wall)
                                for key, field in (("persistence", last), ("si_linear", last + lead * increment))}
                    for name, (zs, bs) in latent.items():
                        codec = codecs["g13" if name == "g13" else "g20"][0]
                        field = decode_frame(codec, zs[lead-1], bs[lead-1], geometry, seq["spacing_star"], DEVICE)
                        measures[name] = scores(field, target, mask, shell, wall)
                    rows.append({
                        "case": case, "ancestor": seq["ancestor_id"], "source_sha256": cache.split_identity["files"][seq["file_name"]],
                        "clock": clock, "lead": lead, "cadence_ctu": dt,
                        "history_brackets": [list(bracket) for bracket in brackets],
                        "history_sha256": history_sha, "issue_index": issue, "issue_step": steps[issue],
                        "issue_s": float(stamps[issue]), "issue_ctu": float(times[issue]), "target_index": target_index,
                        "target_sha256": tensor_digest(target), "target_step": steps[target_index],
                        "target_s": float(stamps[target_index]), "target_ctu": float(times[target_index]),
                        "actual_lead_ctu": float(times[target_index] - times[issue]), "actual_lead_s": actual_seconds,
                        "scores": measures,
                    })
        print(f"Scored {case} for {len(models) + len(additional_methods)} frozen models and two raw-field baselines", flush=True)
    if {r["case"] for r in rows} != set(DEV_CASES):
        raise ValueError("both public development cases are required")
    return rows


def load_trained_models(run, models, hashes):
    directory = run / "dynamics"
    expected = hashes["g20"]
    data_sha = sha256_file(run / "data/manifest.json")
    initial_hashes = set()
    hashes["g21"] = {}
    for arm in ARMS:
        summary = verify_arm(directory, arm)
        model, metadata = load_flow_matching(directory / arm / "forecaster.pt", device=DEVICE)
        if (summary["study_design_sha256"] != hashes["study_design_sha256"]
                or summary["metadata"] != metadata or metadata["data_manifest_sha256"] != data_sha
                or metadata["cache_manifest_sha256"] != expected["cache_manifest_sha256"]
                or metadata["source_split_sha256"] != expected["source_split_sha256"]
                or metadata["codec_sha256"] != expected["codec_sha256"]
                or metadata["stage1_original_checkpoint_sha256"] != expected["stage1_checkpoint_sha256"]
                or metadata["clip_weights_sha256"] != CLIP_SHA256 or metadata["member_seeds"][0] != SEED
                or model.history_length != HISTORY or model.source_sigma != ARMS[arm][1] or model.ode_steps != 4):
            raise ValueError(f"unmatched weights, training source or inference conditions in {arm}")
        initial_hashes.add(summary["initial_state_sha256"])
        models[arm] = model.eval()
        hashes["g21"][arm] = {k: summary[k] for k in ("checkpoint_sha256", "protocol_sha256", "schedule_sha256",
                                                      "initial_state_sha256", "data_manifest_sha256",
                                                      "target_leads", "source_sigma", "ode_steps")}
    if len(initial_hashes) != 1:
        raise ValueError("initial weights differ across G21 arms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(16)
    result = evaluate(args.archive_root.resolve(), args.run_dir.resolve(), controls_only=args.controls_only)
    out = args.run_dir / ("development_controls.json" if args.controls_only else "development.json")
    write(out, result)
    print(out, flush=True)


if __name__ == "__main__":
    main()
