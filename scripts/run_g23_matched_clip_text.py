"""Test the V1.3.2 empty-text versus Reynolds-template training comparison on the G20 pure-Curl codec."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from flow3d.cli.train_flow_matching import publish
from flow3d.data.latent_cache import load_latent_cache
from flow3d.models.clip_text import CLIP_SHA256, FrozenCLIPPrompts
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching, train_flow_matching
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.run_architecture_probe_pipeline import codec_precision, read
from scripts.verify_matched_head_budget import expected_fm_schedule, registered_fm_inputs, verify_fm, verify_fm_weights


REPO = Path(__file__).resolve().parents[1]
DRAWING = REPO / "docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio"
G20 = Path("g20_matched_head_pair/rms_b")
COMPARISON_SHA = "04693cba87ad19cf37b19f235aaded7f20c60895fda81bf671e91dcb8ef59147"
RUN = "g23_matched_clip_text"
ARMS = ("template", "empty")
TRAIN_KEYS = ("epochs", "seed", "batch_size", "learning_rate", "width", "num_heads", "history_length",
              "ode_steps", "source_sigma", "context_noise", "candidate_conditions", "structured_actions", "fixed_history")


def arm_conditions(conditions, arm):
    """Change only the content of the text slot, including when the experiment asks for an empty prompt."""
    template = f"3D cylinder wake Re={conditions['reynolds_number']:g}"
    if (arm not in ARMS or conditions.get("text_prompt") != template
            or any(conditions[k].get("text_prompt") is not True for k in ("known_mask", "valid_mask"))):
        raise ValueError("expected the registered available Reynolds template")
    return {**conditions, "text_prompt": template if arm == "template" else ""}


def runtime_flags(flags):
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    if codec_precision() != flags:
        raise ValueError("G23 requires the G20 torch runtime and numerical policy")


def registration(root):
    arm = root / G20
    control_path = arm.parent / "comparison.json"
    if sha256_file(control_path) != COMPARISON_SHA:
        raise ValueError("unrecognized G20 comparison")
    control = read(control_path)
    protocol = read(arm.parent / "protocol.json")
    if (sha256_file(arm.parent/"protocol.json") != control["protocol_sha256"]
            or sha256_file(DRAWING) != protocol["design_sha256"]):
        raise ValueError("drawing or G20 protocol changed")
    for name, h in control["evidence_sha256"]["rms_b"].items():
        if sha256_file(arm/name) != h:
            raise ValueError(f"changed G20 evidence: {name}")
    summary = read(arm / "dynamics/training_summary.json")
    meta = summary["metadata"]
    for name, h in meta["sources_sha256"].items():
        if sha256_file(REPO/"src/flow3d"/name) != h:
            raise ValueError(f"G20 model or training code changed: {name}")
    if sha256_file(REPO/"scripts/train_matched_dynamics.py") != summary["script_sha256"]:
        raise ValueError("G20 dynamics wrapper changed")
    split = root / "g2_tenstep_v1/data/split_manifest.json"
    spec = protocol["stage2"]
    source_rows = registered_fm_inputs(read(split), spec["training_cases"])
    budget = expected_fm_schedule([len(s["steps"]) for s in source_rows], spec)
    recorded = control["verified_training_budget"]["arms"]["rms_b"]
    replay = verify_fm(arm, sha256_file(split), source_rows, budget, spec, recorded["stage1"])
    if replay != recorded["stage2"] or (budget["windows"], budget["updates"]) != (90, 270):
        raise ValueError("original template run failed weight and training population replay")
    clip = root / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    if sha256_file(clip) != summary["clip_weights_sha256"] or summary["clip_weights_sha256"] != CLIP_SHA256:
        raise ValueError("unexpected CLIP weights")
    template, _ = load_flow_matching(arm/"dynamics/forecaster.pt")
    rows = summary["training_inputs"]
    prompts = {arm_conditions(row["conditions"], "template")["text_prompt"] for row in rows}
    if set(template.conditions.clip_prompts.features) != prompts:
        raise ValueError("template weights lack the exact registered training prompts")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip.resolve())
    ordered_prompts = sorted(prompts)
    fresh = FrozenCLIPPrompts()(ordered_prompts + [""], "cpu", torch.float32)
    expected = template.conditions.clip_prompts(ordered_prompts + [""], "cpu", torch.float32)
    torch.testing.assert_close(fresh, expected, rtol=1e-5, atol=1e-6)
    if torch.count_nonzero(fresh[-1]) != 0:
        raise ValueError("empty prompt must use the native zero-input text slot")
    input_hash = {key: sha256_json([{**r, "conditions": arm_conditions(r["conditions"], key)} for r in rows])
                  for key in ARMS}
    if input_hash["template"] != summary["training_input_sha256"]:
        raise ValueError("template input binding differs")
    return {"format": "flow3d.g23.text_comparison.v1", "drawing_sha256": sha256_file(DRAWING),
            "g20_comparison_sha256": COMPARISON_SHA, "template_checkpoint_sha256": replay["checkpoint_sha256"],
            "template_training_summary_sha256": sha256_file(arm/"dynamics/training_summary.json"),
            "g20_source_hashes": meta["sources_sha256"], "entry_sha256": sha256_file(Path(__file__)),
            "codec_sha256": summary["codec_sha256"], "stage1_original_checkpoint_sha256": summary["stage1_original_checkpoint_sha256"],
            "cache_manifest_sha256": summary["cache_manifest_sha256"], "split_sha256": summary["source_split_sha256"],
            "clip_weights_sha256": CLIP_SHA256, "runtime": summary["codec_precision"],
            "training": {key: meta[key] for key in TRAIN_KEYS}, "training_precision": meta["training_precision"],
            "initial_state_sha256": summary["initial_state_sha256"], "schedule": budget,
            "training_rows_sha256": input_hash, "arms": list(ARMS),
            "input_difference": "Only text_prompt is replaced by an empty string; availability masks, numeric Re, geometry, action, cadence and historical states are kept.",
            "text_encoder": "Official frozen CLIP ViT-B/32 features matched to saved template embeddings on CPU. The native empty-input vector has 513 zeros and still passes through the learned text-slot projection.",
            "population": {"train": spec["training_cases"], "development": ["re40k_wm_50steps", "re500k_wm_50steps"]},
            "sampling": {"history": 4, "members": 1, "seed": 9100, "ode_steps": 4},
            "evaluation": "Paired per-regime native H10 and common H10 at 0.79260 CTU; common H5 secondary. Report velocity, pressure and both wall RMSEs. Negative empty-minus-template favors empty.",
            "limits": "Fixed Reynolds templates duplicate numeric Re; two development ancestors, overlapping origins and a single seed."}


def verify_empty(directory, spec, protocol_sha):
    summary = read(directory/"training_summary.json")
    path = directory/"forecaster.pt"
    model, meta = load_flow_matching(path)
    if (summary["metadata"] != meta or meta != empty_metadata(spec, protocol_sha)
            or summary["checkpoint_sha256"] != sha256_file(path)
            or summary["train_windows"] != spec["schedule"]["windows"] or summary["train_segments"] != 2
            or summary["optimizer_updates"] != spec["schedule"]["updates"] or summary["effective_history_lengths"] != [4]
            or summary["initial_state_sha256"] != spec["initial_state_sha256"]
            or summary["batch_schedule_sha256"] != spec["schedule"]["schedule_sha256"]
            or [r["epoch"] for r in summary["history"]] != list(range(1, spec["training"]["epochs"]+1))
            or any(not math.isfinite(r[k]) for r in summary["history"] for k in ("cfm_mse", "scaled_background_mse"))
            or model.conditions.clip_prompts.features):
        raise ValueError("empty-text training summary or prompt population differs")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    verify_fm_weights(payload, summary, {"history": 4, "seed": spec["training"]["seed"]})
    return summary


def empty_metadata(spec, protocol_sha):
    return {**spec["training"], "member_seeds": list(range(9100, 9116)), "arm": "empty",
            "protocol_sha256": protocol_sha, "training_input_sha256": spec["training_rows_sha256"]["empty"],
            **{k: spec[k] for k in ("clip_weights_sha256", "codec_sha256", "cache_manifest_sha256", "split_sha256")}}


def train_empty(root, run, spec, protocol_sha):
    dest = run/"empty"
    if not dest.exists():
        cache = load_latent_cache(root/G20/"cache/cache_manifest.json")
        train = [{**s, "conditions": arm_conditions(s["conditions"], "empty")} for s in cache.sequences("train")]
        actual_rows = [{"case": s["trajectory_id"], "ancestor": s["ancestor_id"], "conditions": s["conditions"],
                        "sha256": cache.split_identity["files"][s["file_name"]], "steps": s["step_indices"],
                        "times_s": s["time_physical_s"]} for s in train]
        if sha256_json(actual_rows) != spec["training_rows_sha256"]["empty"]:
            raise ValueError("actual empty-text training input rows differ")
        with TemporaryDirectory(dir=run, prefix=".fit-") as tmp:
            staging = Path(tmp)/"empty"
            model, summary = train_flow_matching(train, device="cuda:0", **spec["training"])
            meta = empty_metadata(spec, protocol_sha)
            save_flow_matching(model, staging/"forecaster.pt", meta)
            summary.update(metadata=meta, checkpoint_sha256=sha256_file(staging/"forecaster.pt"))
            publish(staging/"training_summary.json", summary)
            verify_empty(staging, spec, protocol_sha)
            staging.rename(dest)
    return verify_empty(dest, spec, protocol_sha)


def forecaster(model, arm):
    def predict(history, device):
        conditions = arm_conditions(history["conditions"], arm)
        return model.rollout_member(history["z_clean"], history["b"], conditions,
                                    float(history["time_physical_s"][-1]), 10, seed=9100)
    return predict


def contrast(result):
    effects = {}
    for case, endpoints in result["cases"].items():
        effects[case] = {endpoint: {m: scores["empty"][m]-reference for m, reference in scores["g20"].items()}
                         for endpoint, scores in endpoints.items()}
    for row in result["rows"]:
        scores = row["scores"]
        row["empty_minus_template"] = {m: scores["empty"][m]-v for m,v in scores["g20"].items()}
    return effects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--prepare-only", action="store_true", help="verify the frozen template and register the pair on CPU")
    args = parser.parse_args(argv)
    torch.set_num_threads(16)
    root = args.archive_root.resolve()
    run = root/RUN
    run.mkdir(exist_ok=True)
    with (run/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = registration(root)
        protocol = run/"protocol.json"
        if not protocol.exists():
            publish(protocol, {"registered_utc": datetime.now(timezone.utc).isoformat(), "study": spec})
        if read(protocol)["study"] != spec:
            raise ValueError("G23 registration differs from the current study inputs")
        if args.prepare_only:
            print(protocol)
            return
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("the matched G20 precision requires a BF16-capable GPU")
        runtime_flags(spec["runtime"])
        os.environ["FLOW3D_CLIP_WEIGHTS"] = str(root/"g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
        protocol_sha = sha256_file(protocol)
        empty = train_empty(root, run, spec, protocol_sha)
        from scripts.evaluate_frozen_development_arms import evaluate_arms
        empty_model, _ = load_flow_matching(run/"empty/forecaster.pt", device="cuda:0")
        result = evaluate_arms(root, {"empty": forecaster(empty_model, "empty")})
        effects = contrast(result)
        report = {"format": "flow3d.g23.development.v1", "protocol_sha256": protocol_sha,
                  "weights": {"template": spec["template_checkpoint_sha256"], "empty": empty["checkpoint_sha256"]},
                  "score_keys": {"template": "g20", "empty": "empty"},
                  "training_budget_per_arm": spec["schedule"], "initial_state_sha256": spec["initial_state_sha256"],
                  "empty_minus_template": effects, "development": result, "blind_used": False}
        path = run/"development.json"
        if path.exists():
            if read(path) != report:
                raise ValueError("G23 development replay differs from the saved report")
        else:
            publish(path, report)
        print(path)


if __name__ == "__main__":
    main()
