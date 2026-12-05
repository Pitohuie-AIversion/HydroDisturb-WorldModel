"""Score native H50/H100 forecasts on the registered sparse Re=500k development observations."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import math
from pathlib import Path
from time import monotonic

import h5py
import numpy as np
import torch

from scripts.evaluate_g21_stage2 import load_control_models, scores, tensor_digest
from flow3d.cli.forecast import decode_frame, forecast_latents
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from scripts.register_g26_long_rollout import CASE, CODEC_SHA, LEADS, METRICS, registration
from scripts.run_architecture_probe_pipeline import read
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.train_g22_mode_res import register, verify_arm

RUN = "g26_public_long_rollout"
STUDY_SHA = "9859d91dc1a5db6d1b28e311a076062e2ad242d32d0103af4526124d5b666769"
UPSTREAM_METADATA_SHA = "fe31f66a27d2eb6dc401e26cbb9c7bd92fbf768c03d998bb40a05b27630b4843"
FULL_FILE_SHA = "5a3495e0c33eb2a6973b560ff0a89889cf996d9d9f73ac302b97b8d6240c3019"
METHODS = ("persistence", "si_linear", "g13", "g20", "g22_one_step")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def frame_index(manifest, study, upstream):
    check(manifest["format"] == "flow3d.g26.public_sparse_source.v1" and manifest["trajectory_id"] == CASE
          and manifest["split"] == "val" and manifest["ancestor_id"] == study["ancestor_id"]
          and manifest["registered_tail_sha256"] == study["registered_tail_sha256"], "unexpected sparse CFD source")
    if "origins" in manifest:
        check(manifest["origins"] == study["origins"], "sparse forecast origins differ from registration")
    steps = set()
    for origin in study["origins"]:
        issue = origin["issue_step"]
        check(origin["history_steps"] == list(range(issue - 3, issue + 1))
              and origin["target_steps"] == {str(h): issue + h for h in LEADS},
              "a forecast requires four native observations and exact future endpoints")
        steps.update(origin["history_steps"])
        steps.update(origin["target_steps"].values())
    rows = {row["step"]: row for row in manifest["frames"]}
    check(len(rows) == len(manifest["frames"]) and set(rows) == steps,
          "sparse manifest has missing, repeated or unregistered frames")
    for step, row in rows.items():
        remote = upstream["frames"][str(step)]
        check(all(row[k] == remote[k] for k in ("step", "time_s", "ctu", "array_sha256", "raw_six_sha256", "geometry_source_sha256"))
              and row["geometry_source_sha256"] == manifest["geometry_source_sha256"],
              f"SI values or clocks differ from upstream frame {step}")
        check(math.isclose(row["time_s"], (step - 1) * study["native_dt_s"], rel_tol=0, abs_tol=2e-6)
              and math.isclose(row["ctu"], (step - 1) * study["native_dt_ctu"], rel_tol=0, abs_tol=2e-5),
              f"incorrect native time for sparse frame {step}")
    return rows


def checked_field(source, row, shape, mask):
    file = (source / row["relpath"]).resolve()
    check(file.is_relative_to(source.resolve()) and file.is_file() and sha256_file(file) == row["npy_sha256"],
          "sparse frame file differs from its publication")
    field = np.load(file, mmap_mode="r", allow_pickle=False)
    check(field.dtype == np.dtype("<f4") and field.shape == (4, *shape) and field.flags.c_contiguous
          and np.isfinite(field).all() and tensor_digest(field) == row["array_sha256"],
          "invalid sparse SI array or digest")
    check(np.all(field[:, ~mask] == 0), "solid interior differs from the registered SI masking convention")
    return field


def inputs(root):
    run = root / RUN
    source = run / "sources"
    study = read(run / "study_design.json")
    check(sha256_file(run / "study_design.json") == STUDY_SHA and study == registration(root),
          "G26 registration differs from original origin selection or model bindings")
    check(sha256_file(source / "remote_metadata.json") == UPSTREAM_METADATA_SHA, "upstream capture changed")
    upstream = read(source / "remote_metadata.json")
    manifest = read(source / "manifest.json")
    published_capture = source / "remote_si_metadata.json"
    receipt_path = source / "upstream_whole_sha256.json"
    receipt = read(receipt_path)
    check(manifest["study_sha256"] == STUDY_SHA and manifest["source_split_sha256"] == study["source_split_sha256"]
          and manifest["full_file_sha256"] == receipt["file_sha256"] == FULL_FILE_SHA
          and manifest["parent"] == receipt["identity"] == upstream["identity"]
          and manifest["remote_metadata_sha256"] == sha256_file(published_capture)
          and manifest["upstream_whole_receipt_sha256"] == sha256_file(receipt_path)
          and manifest["overlap_sha256"] == sha256_file(source / "verified_overlap.json")
          and manifest["stored_channels"] == ["u", "v", "w", "p"] and manifest["units"] == ["m/s", "m/s", "m/s", "Pa"]
          and manifest["solid_values"] == 0. and all(manifest[k] == study[k] for k in ("native_dt_s", "native_dt_ctu")),
          "sparse source parent, SI conversion or registered cadence differs")
    rows = frame_index(manifest, study, upstream)
    cache = root / "g20_matched_head_pair/rms_b/cache"
    index = read(cache / "index.json")
    segment, = [s for s in index["segments"] if s["file_name"] == study["registered_tail_file"]]
    check(segment["ancestor_id"] == study["ancestor_id"] and segment["split"] == "val", "wrong cache geometry")
    digest = read(cache / "cache_manifest.json")["shards_sha256"][segment["shard"]]
    check(sha256_file(cache / segment["shard"]) == digest, "geometry shard changed")
    with np.load(cache / segment["shard"], allow_pickle=False) as shard:
        geometry = shard["geometry"]  # Read static grid only; encoded future states are never used.
    mask = geometry[0] > .5
    fields = {step: checked_field(source, row, mask.shape, mask) for step, row in rows.items()}
    split = read(root / "g2_tenstep_v1/data/split_manifest.json")
    tail = Path(split["dataset_dir"]) / study["registered_tail_file"]
    check(sha256_file(tail) == study["registered_tail_sha256"], "registered short development trajectory changed")
    positions = {f["time_idx"]: f["frame_index"] for f in segment["frames"]}
    conditions = dict(segment["conditions"])
    check(not conditions["action_schedule"] and conditions["reynolds_number"] == 500000
          and sha256_json(conditions) == manifest["condition_sha256"], "unexpected CFD conditions")
    with h5py.File(tail, "r") as data:
        for step in study["targets_in_registered_tail"]:
            raw = data["flow_fields"][positions[step]]
            remote = upstream["frames"][str(step)]
            check(tensor_digest(raw) == remote["raw_six_sha256"], "registered six-channel CFD anchor differs")
            star, geom = convert_h5_6channel_to_field_and_geometry(raw, sdf_clip=8.)
            np.testing.assert_array_equal(geom, geometry)
            si = denormalize_star_to_si(star, conditions["u0_m_s"], conditions["density_kg_m3"], data.attrs.get("p_inf_pa", 0.))
            si[:, ~mask] = 0.
            np.testing.assert_array_equal(si, fields[step])
    conditions.update(dt_phys_s=study["native_dt_s"], dt_ctu=study["native_dt_ctu"])
    bindings = {
        "study_sha256": STUDY_SHA, "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "source_full_file_sha256": FULL_FILE_SHA, "overlap_sha256": manifest["overlap_sha256"],
        "upstream_metadata_sha256": UPSTREAM_METADATA_SHA, "registered_tail_sha256": study["registered_tail_sha256"],
        "geometry_array_sha256": tensor_digest(geometry), "cache_geometry_shard_sha256": digest,
        "spacing_m": segment["spacing_m"], "spacing_star": segment["spacing_star"], "conditions": conditions,
        "evaluation_code_sha256": sha256_file(Path(__file__)),
    }
    return study, rows, fields, geometry, bindings


def verify_model_files(root, plan):
    g13 = root / "g13_forecast_lock"
    g20 = root / "g20_matched_head_pair/rms_b"
    files = {
        "g13": (g13 / "bundle/dcae3d_head_a_frozen_epoch_000854_step_000015036.pt", g13 / "bundle/forecaster.pt"),
        "g20": (g20 / "cache" / read(g20 / "cache/cache_manifest.json")["checkpoint"], g20 / "dynamics/forecaster.pt"),
        "g22_one_step": (g20 / "cache" / read(g20 / "cache/cache_manifest.json")["checkpoint"],
                         root / "g22_mode_res_feedback/one_step/forecaster.pt"),
    }
    result = {}
    for name, (codec, forecaster) in files.items():
        row = plan["models"][name]
        check(sha256_file(codec) == row["codec_sha256"] and sha256_file(forecaster) == row["forecaster_sha256"],
              f"unmatched {name} codec or forecaster")
        result[name] = {"codec": str(codec), "forecaster": str(forecaster), **row}
    return result


def sparse_history(origin, rows, fields, geometry, bindings):
    steps = origin["history_steps"]
    issue = origin["issue_step"]
    check(steps == list(range(issue - 3, issue + 1)), "model input is not exactly four observations")
    return {
        "fields": np.stack([fields[step] for step in steps]), "time_physical_s": [rows[s]["time_s"] for s in steps],
        "conditions": dict(bindings["conditions"]), "spacing_star": bindings["spacing_star"], "geometry": geometry,
    }


@torch.inference_mode()
def predict(history, codecs, models, device):
    """One uninterrupted physical rollout per network; predictions depend only on the four-frame input."""
    observed = history["fields"]
    check(len(observed) == len(history["time_physical_s"]) == 4, "wrong observation count")
    last = observed[-1].astype(np.float64)
    increment = last - observed[-2].astype(np.float64)
    predictions = {lead: {"persistence": last, "si_linear": last + lead * increment} for lead in LEADS}
    encoded = {}
    for name, (codec, contract) in codecs.items():
        encoded[name] = dict(history)
        encode_history(codec, contract, encoded[name], device)
    geo = torch.as_tensor(history["geometry"][None], device=device)
    for name in ("g13", "g20", "g22_one_step"):
        kind = "g13" if name == "g13" else "g20"
        h = encoded[kind]
        model = models[name]
        if name == "g20":
            zs, bs = model.rollout_member(h["z_clean"], h["b"], h["conditions"],
                                          h["time_physical_s"][-1], max(LEADS), seed=9100)
        else:
            zs, bs = forecast_latents(model, h, 0, 4, max(LEADS), device)
        check(len(zs) == len(bs) == max(LEADS), f"incomplete free rollout from {name}")
        for lead in LEADS:
            predictions[lead][name] = decode_frame(codecs[kind][0], zs[lead-1], bs[lead-1], geo,
                                                    h["spacing_star"], device)
    return predictions


def pool(records, origins):
    result = {}
    for lead in LEADS:
        subset = [row for row in records if row["lead"] == lead]
        check([row["issue_step"] for row in subset] == [o["issue_step"] for o in origins]
              and all(row["target_step"] == row["issue_step"] + lead and set(row["scores"]) == set(METHODS)
                      for row in subset), "missing or mismatched paired long-rollout endpoints")
        result[f"h{lead}"] = {
            method: {metric: math.sqrt(sum(row["scores"][method][metric]**2 for row in subset) / len(subset))
                     for metric in METRICS} for method in METHODS
        }
    check(len(records) == len(LEADS) * len(origins), "unregistered development endpoint")
    return result


def evaluate(root, prepared, weights):
    study, frames, fields, geometry, bindings = prepared
    cache, _, codecs, models, hashes = load_control_models(root)
    mode_res, summary = verify_arm(root / "g22_mode_res_feedback", "one_step")
    device = torch.device("cuda:0")
    check(cache.checkpoint_sha256 == CODEC_SHA and hashes["g20"]["forecaster_sha256"] == weights["g20"]["forecaster_sha256"]
          and summary["checkpoint_sha256"] == weights["g22_one_step"]["forecaster_sha256"]
          and summary["metadata"]["cache_manifest_sha256"] == hashes["g20"]["cache_manifest_sha256"]
          and mode_res.increment_factor == 1.0 and models["g13"].increment_factor == .75
          and (models["g20"].ode_steps, models["g20"].source_sigma) == (4, .05),
          "unexpected model or inference settings")
    models["g22_one_step"] = mode_res.eval().to(device)
    mask = geometry[0]
    shell = first_fluid_shell_mask(mask)
    wall = prepare_cylinder_wall(mask, geometry[1], bindings["spacing_m"], bindings["conditions"]["diameter_m"])
    records = []
    for origin in study["origins"]:
        issue = origin["issue_step"]
        history = sparse_history(origin, frames, fields, geometry, bindings)
        predictions = predict(history, codecs, models, device)
        for lead in LEADS:
            target = origin["target_steps"][str(lead)]
            measures = {m: scores(predictions[lead][m], fields[target], mask, shell, wall) for m in METHODS}
            records.append({
                "case": CASE, "ancestor": study["ancestor_id"], "history_steps": origin["history_steps"],
                "history_array_sha256": [frames[s]["array_sha256"] for s in origin["history_steps"]],
                "issue_step": issue, "issue_s": frames[issue]["time_s"], "issue_ctu": frames[issue]["ctu"],
                "lead": lead, "target_step": target, "target_s": frames[target]["time_s"], "target_ctu": frames[target]["ctu"],
                "actual_lead_s": frames[target]["time_s"] - frames[issue]["time_s"],
                "actual_lead_ctu": frames[target]["ctu"] - frames[issue]["ctu"],
                "target_array_sha256": frames[target]["array_sha256"], "scores": measures,
            })
    pooled = pool(records, study["origins"])
    contrasts = {h: {m: {b: {k: values[m][k] - values[b][k] for k in METRICS} for b in METHODS[:2]}
                     for m in METHODS[2:]} for h, values in pooled.items()}
    return {"format": "flow3d.g26.development.v1", "case": CASE, "split": "val", "ancestor_id": study["ancestor_id"],
            "study_sha256": STUDY_SHA, "source_manifest_sha256": bindings["source_manifest_sha256"],
            "bindings": bindings, "weights": weights, "runtime_model_hashes": hashes, "rows": records,
            "cases": {CASE: pooled}, "model_minus_baseline": {CASE: contrasts}, "independent_ancestors": 1,
            "scope": study["scope"], "blind_used": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--archive-root", type=Path, default=Path(__import__("os").environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    args = parser.parse_args(argv)
    root = args.archive_root.resolve()
    run = root / RUN
    torch.set_num_threads(16)
    prepared = inputs(root)
    weights = verify_model_files(root, prepared[0])
    if args.action == "check":
        print(f"Verified {len(prepared[1])} sparse CFD frames and {len(weights)} codec/forecaster pairs on CPU.")
        return
    with (run / ".scoring.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = monotonic()
        result = evaluate(root, prepared, weights)
        register(run / "development.json", result)
        print(f"{run/'development.json'} ({monotonic()-start:.1f} s)")


if __name__ == "__main__":
    main()
