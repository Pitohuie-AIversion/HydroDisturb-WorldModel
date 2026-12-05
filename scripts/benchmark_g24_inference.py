"""Compare five V1.3.2 inference methods from four observed SI frames through all ten SI outputs."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.check_candidate_development import DEVICE, DEV_CASES, HISTORY, STARTS, authenticated
from scripts.evaluate_g21_stage2 import tensor_digest
from scripts.evaluate_matched_stage1 import load_arm
from flow3d.cli import forecast as inference
from flow3d.cli.predict_from_history import encode_history
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.models import flow_matching
from flow3d.training.forecast import delta_z_rollout
from scripts.prepare_g21_sequences import CACHE_DIGEST, CODEC_DIGEST
from stage1.io.checkpoint import sha256_file
from scripts.train_g22_mode_res import DIAGRAM, DIAGRAM_SHA, read, register, verify_arm


H = 10
SEEDS = (9100, 9101, 9102, 9103)
METHODS = {"persistence": 0, "si_linear": 0, "delta_z": 0, "mode_res": 0,
           "fm_nfe1": 1, "fm_nfe2": 2, "fm_nfe4": 4}
REPEATS = 3
POINT = ("velocity_vector_rmse_m_s", "pressure_rmse_pa")
PROB = ("velocity_energy_score_m_s", "pressure_crps_pa")


def method_order(origin_index, repeat):
    methods = list(METHODS)
    offset = (origin_index + repeat) % len(methods)
    return methods[offset:] + methods[:offset]


def registration(root):
    g20 = root / "g20_matched_head_pair/rms_b"
    auth = read(g20.parent / "comparison.json")["evidence_sha256"]["rms_b"]
    for name, digest in auth.items():
        authenticated(g20 / name, digest)
    g22 = root / "g22_mode_res_feedback/study_design.json"
    control_path = root / "g21_stage2_horizon_noise/development_controls.json"
    controls = read(control_path)
    if (not controls["controls_only"] or controls["hashes"]["g20"]["codec_sha256"] != CODEC_DIGEST
            or read(g22)["cache_manifest_sha256"] != CACHE_DIGEST or read(g22)["arms"]["one_step"]["loss_lead"] != 1
            or sha256_file(DIAGRAM) != DIAGRAM_SHA):
        raise ValueError("historical controls or the drawing do not match the requested comparison")
    return {"format": "flow3d.g24.five_method_budget.v1", "drawing_sha256": DIAGRAM_SHA, "history": HISTORY,
            "horizon": H, "native_history_start_indices": list(STARTS), "development_cases": list(DEV_CASES),
            "method_nfe_per_member_per_step": METHODS, "fm_seeds": list(SEEDS), "deterministic_members": 1,
            "warmup_rounds_per_origin_method": 1, "timed_repetitions_per_origin_method": REPEATS,
            "order": "Cyclic method order across native origins and rounds. Score the warmup output outside timing.",
            "timing": "CUDA synchronized wall time. Start with four observed SI frames in host RAM, known metadata and resident "
                      "weights. Include normalization, encoding and history preparation where needed, all ten forecast steps, "
                      "decoding each member at every lead, materializing the SI fields in host RAM, and the ensemble SI point mean. "
                      "Exclude file I/O, model load, cold backend/CLIP prompt compilation and evaluation of errors against truth.",
            "storage": "Host float32 SI fields for every member/step. Point estimate is their FP64 arithmetic mean for M>1. "
                       "Deterministic methods have one physical outcome.",
            "scoring": "Every native lead. Vector velocity and pressure RMSE for the SI point mean. Fair finite-ensemble "
                       "velocity energy score and pressure CRPS on fluid cells. Single-member scores reduce to absolute errors. "
                       "Pool RMSE via RMS of per-origin RMSE; average proper scores within each trajectory.",
            "mode_res": "G22 registered one_step, fixed final epoch, verified checkpoint bound before any timing.",
            "g22_study_sha256": sha256_file(g22), "g20_forecaster_sha256": controls["hashes"]["g20"]["forecaster_sha256"],
            "codec_sha256": CODEC_DIGEST, "cache_sha256": CACHE_DIGEST, "g21_controls_sha256": sha256_file(control_path),
            "precision": "Native precision of the locked models. FP32 codec and deterministic forecast; FM BF16 blocks "
                         "with FP32 Euler and SI output. Same dtype and same weights across FM NFE settings.",
            "limits": "Two development trajectories, three overlapping origins each; conditioning, resident weights and "
                      "batch/membership are fixed. Times describe this workstation and single-origin requests.",
            "code_sha256": {Path(f).name: sha256_file(f) for f in (__file__, inference.__file__, flow_matching.__file__)}}


def raw_fields(history, method, horizon):
    observations = history["fields"]
    fields = np.empty((1, horizon, *observations.shape[1:]), dtype=np.float32)
    if method == "persistence":
        fields[0] = observations[-1]
    elif method == "si_linear":
        last = observations[-1].astype(np.float64)
        increment = last - observations[-2].astype(np.float64)
        for lead in range(1, horizon + 1):
            fields[0, lead-1] = last + lead * increment
    else:
        raise ValueError("unknown raw SI method")
    return fields


def make_forecast(method, base, codec, contract, mode_res, fm, device):
    """Fresh SI history for each request; no latent or history attention cache is shared across calls."""
    nfe = METHODS[method]
    if method in ("persistence", "si_linear"):
        fields = raw_fields(base, method, H)
    else:
        history = dict(base)
        encode_history(codec, contract, history, device)
        geo = torch.as_tensor(history["geometry"][None], device=device)
        z = history["z_clean"]
        b = torch.as_tensor(history["b"], device=device)
        seeds = SEEDS if nfe else (None,)
        fields = np.empty((len(seeds), H, *base["fields"].shape[1:]), dtype=np.float32)
        previous_nfe = fm.ode_steps
        try:
            for i, seed in enumerate(seeds):
                if nfe:
                    fm.ode_steps = nfe
                    zs, bs = fm.rollout_member(z, b, history["conditions"], float(history["time_physical_s"][-1]), H, seed=seed)
                elif method == "delta_z":
                    zs, bs = delta_z_rollout(z, b, H, dt_ctu=history["conditions"]["dt_ctu"])
                else:
                    zs, bs = inference.forecast_latents(mode_res, history, 0, HISTORY, H, device)
                for k in range(H):
                    fields[i,k] = inference.decode_frame(codec, zs[k], bs[k], geo, history["spacing_star"], device)
        finally:
            fm.ode_steps = previous_nfe
    point = fields[0] if len(fields) == 1 else fields.mean(axis=0, dtype=np.float64)
    return fields, point


def field_scores(fields, point, target, mask):
    result = score_forecast_frame_si(fields[0] if len(fields) == 1 else fields, target, mask)
    if len(fields) > 1:
        point_scores = score_forecast_frame_si(point, target, mask)
        for k in POINT:
            np.testing.assert_allclose(result[k], point_scores[k], rtol=1e-10, atol=1e-12)
    return {k: result[k] for k in (*POINT, *PROB)}


def signature(fields):
    # Small reproducibility check across timed repeats; keep this work outside timing.
    return fields.reshape(*fields.shape[:3], -1)[..., ::65537].copy()


def aggregate(rows):
    result = {}
    for case in DEV_CASES:
        points = [r for r in rows if r["case"] == case]
        if [r["history_start_index"] for r in points] != list(STARTS):
            raise ValueError("incomplete registered origins for a development case")
        result[case] = {}
        for name in METHODS:
            methods = [r["methods"][name] for r in points]
            samples = [v for method in methods for v in method["timed_seconds"]]
            by_lead = {}
            for lead in range(1,H+1):
                metrics = [m["scores"][str(lead)] for m in methods]
                by_lead[str(lead)] = {
                    key: float(np.sqrt(np.mean([d[key]**2 for d in metrics]))) if key in POINT
                    else float(np.mean([d[key] for d in metrics])) for key in (*POINT, *PROB)}
            result[case][name] = {"median_seconds_per_H10_request": float(np.median(samples)),
                                  "min_seconds": min(samples), "max_seconds": max(samples),
                                  "measured_requests": len(samples), "by_native_lead": by_lead}
    return result


@torch.inference_mode()
def run_benchmark(root, folder, plan):
    weights = root / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    authenticated(weights, CLIP_SHA256)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(weights.resolve())
    codec, fm, cache, dataset, hashes = load_arm(root/"g20_matched_head_pair/rms_b", root, compare_wall=True)
    mode_res, info = verify_arm(root/"g22_mode_res_feedback", "one_step")
    device = torch.device(DEVICE)
    if device.type != "cuda" or (fm.ode_steps, fm.source_sigma) != (4,.05):
        raise ValueError("the benchmark requires the registered CUDA workstation and G20 FM")
    mode_res = mode_res.to(device)
    if hashes["forecaster_sha256"] != plan["g20_forecaster_sha256"] or not torch.cuda.is_bf16_supported():
        raise ValueError("wrong FM weights or precision")
    control_rows = read(root/"g21_stage2_horizon_noise/development_controls.json")["rows"]
    references = {(r["case"],r["issue_index"]):r for r in control_rows if r["clock"]=="native"}
    bindings = {"study_sha256": sha256_file(folder/"study_design.json"), "g20": hashes,
                "g22_checkpoint_sha256": info["checkpoint_sha256"], "g22_training_sha256": sha256_file(
                    root/"g22_mode_res_feedback/one_step/training_summary.json"),
                "clip_sha256": CLIP_SHA256, "device": torch.cuda.get_device_name(device),
                "cuda": torch.version.cuda, "torch": str(torch.__version__), "python": platform.python_version(),
                "device_capability": list(torch.cuda.get_device_capability(device)), "cpu_threads": torch.get_num_threads(),
                "fp32_matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    register(folder/"runtime.json", bindings)
    rows = []
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        if case not in DEV_CASES or seq["file_name"] != case+".h5":
            raise ValueError("unexpected development trajectory")
        truth = cache.targets_si(seq, dataset)
        mask = seq["geometry"][0]
        for start in STARTS:
            issue = start + HISTORY - 1
            h = slice(start, issue+1)
            base = {"fields": truth[h], "geometry": seq["geometry"], "spacing_star": seq["spacing_star"],
                    "conditions": seq["conditions"], "time_physical_s": seq["time_physical_s"][h]}
            ref = references[case,issue]
            if (tensor_digest(base["fields"]) != ref["history_sha256"] or tensor_digest(truth[issue+H]) != ref["target_sha256"]
                    or seq["step_indices"][issue] != ref["issue_step"] or seq["step_indices"][issue+H] != ref["target_step"]):
                raise ValueError("native history or target differs from frozen development controls")
            row = {"case": case, "ancestor": seq["ancestor_id"], "source_sha256": ref["source_sha256"],
                   "history_start_index": start, "issue_index": issue, "issue_step": ref["issue_step"],
                   "issue_ctu": ref["issue_ctu"], "history_sha256": ref["history_sha256"],
                   "target_steps": seq["step_indices"][issue+1:issue+1+H],
                   "target_ctu": seq["time_nondim_ctu"][issue+1:issue+1+H],
                   "target_sha256": [tensor_digest(frame) for frame in truth[issue+1:issue+1+H]], "methods": {}}
            receipt = folder/f"{case}-issue{ref['issue_step']}.json"
            if receipt.exists():
                previous = read(receipt)
                if previous["runtime_sha256"] != sha256_file(folder/"runtime.json") or not same_origin(previous["origin"], row):
                    raise ValueError("existing timing receipt has different inputs or runtime")
                validate_measurements(previous["origin"]["methods"])
                rows.append(previous["origin"])
                continue
            signatures = {}
            for round_idx in range(1+REPEATS):
                for name in method_order(len(rows), round_idx):
                    torch.cuda.synchronize(device)
                    before = perf_counter()
                    fields, point = make_forecast(name, base, codec, cache.contract, mode_res, fm, device)
                    torch.cuda.synchronize(device)
                    elapsed = perf_counter() - before
                    if round_idx == 0:
                        signatures[name] = signature(fields)
                        metrics = {str(lead):field_scores(fields[:, lead-1], point[lead-1], truth[issue+lead], mask)
                                   for lead in range(1,H+1)}
                        if name in ("persistence","si_linear","fm_nfe4"):
                            historical = ref["scores"]["g20" if name == "fm_nfe4" else name]
                            first = score_forecast_frame_si(fields[0,-1], truth[issue+H], mask)
                            for k in POINT:
                                np.testing.assert_allclose(first[k], historical[k], rtol=1e-5, atol=1e-8)
                        row["methods"][name] = {"members": len(fields), "nfe_per_member_per_step": METHODS[name],
                                                "decoded_frames": 0 if name in ("persistence","si_linear") else H*len(fields),
                                                "warmup_seconds": elapsed, "timed_seconds": [], "scores": metrics}
                    else:
                        np.testing.assert_allclose(signature(fields), signatures[name], rtol=1e-5, atol=1e-7)
                        row["methods"][name]["timed_seconds"].append(elapsed)
                    del fields, point
            validate_measurements(row["methods"])
            publish_origin = {"runtime_sha256":sha256_file(folder/"runtime.json"), "origin":row}
            register(receipt, publish_origin)
            print(case, ref["issue_step"], "complete", flush=True)
            rows.append(row)
    return {"format":"flow3d.g24.inference_result.v1", "runtime":bindings, "study":plan, "origins":rows,"cases":aggregate(rows)}


def same_origin(existing, current):
    return {k:v for k,v in existing.items() if k!="methods"} == {k:v for k,v in current.items() if k!="methods"}


def validate_measurements(methods):
    if set(methods) != set(METHODS):
        raise ValueError("incomplete benchmark methods")
    for name, r in methods.items():
        members = len(SEEDS) if METHODS[name] else 1
        if (r["members"] != members or r["nfe_per_member_per_step"] != METHODS[name]
                or r["decoded_frames"] != (0 if name in ("persistence", "si_linear") else H*members)
                or len(r["timed_seconds"]) != REPEATS or not all(np.isfinite(x) and x>0 for x in [r["warmup_seconds"], *r["timed_seconds"]])
                or set(r["scores"]) != {str(h) for h in range(1,H+1)} or any(set(v) != {*POINT,*PROB}
                    or not np.isfinite(list(v.values())).all() for v in r["scores"].values())):
            raise ValueError("invalid benchmark timing or scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","run"))
    parser.add_argument("--archive-root",type=Path,default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    args = parser.parse_args()
    root = args.archive_root.resolve()
    folder = root/"g24_inference_budget"
    folder.mkdir(exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = registration(root)
        register(folder/"study_design.json", plan)
        if args.action == "prepare":
            print(folder/"study_design.json")
            return
        torch.set_num_threads(16)
        report = run_benchmark(root,folder,plan)
        register(folder/"development.json",report)
        print(folder/"development.json")


if __name__ == "__main__":
    main()
