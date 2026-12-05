"""Export one matched Stage 1 arm's train/dev cache and train its registered four-frame conditional FM."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from flow3d.cli import train_flow_matching
from flow3d.data.latent_cache import export_downstream_cache, load_latent_cache
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.run_architecture_probe_pipeline import DEV_CASES, TRAIN_CASES, codec_precision, read, write


def train_arm(root, arm_dir, clip_weights, epochs, device):
    stage1 = arm_dir / "stage1"
    selected = read(arm_dir / "stage1_evidence.json")["new_checkpoint_sha256"]
    plan_path = root / "g2_tenstep_v1/data/split_manifest.json"
    plan = read(plan_path)
    for role, cases in (("train", TRAIN_CASES), ("val", DEV_CASES)):
        if plan["splits"][role] != [case + ".h5" for case in cases]:
            raise ValueError(f"unexpected {role} trajectories in the downstream split")

    dataset = Path(plan["dataset_dir"])
    manifest = arm_dir / "cache/cache_manifest.json"
    if not manifest.is_file():
        export_downstream_cache(stage1, root / "g1_ab_plateau_20261123/data", dataset, plan_path,
                                manifest.parent, device, expected_checkpoint_sha256=selected)
    cache = load_latent_cache(manifest, source_dir=dataset)
    source_split = sha256_file(plan_path)
    if cache.contract["original_checkpoint_sha256"] != selected or cache.downstream_split_sha256 != source_split:
        raise ValueError("cache does not belong to this arm's selected Stage 1 and registered split")
    actual_roles = [(s["split"], s["trajectory_id"]) for s in cache.segments]
    requested_roles = [(role, case) for role, cases in (("train", TRAIN_CASES), ("val", DEV_CASES)) for case in cases]
    if actual_roles != requested_roles:
        raise ValueError("cache does not have the registered train/development sequence order")

    training_rows = [row for row in cache.segments if row["split"] == "train"]
    train_inputs = []
    for row in training_rows:
        cond = row["conditions"]
        for mask in ("known_mask", "valid_mask"):
            if (not all(cond[mask][key] for key in ("text_prompt", "dt_phys_s", "density_kg_m3", "geometry_id"))
                    or cond[mask]["action_schedule"] or cond[mask]["boundary_condition_id"]):
                raise ValueError("train conditions disagree with source availability")
        train_inputs.append({"case": row["trajectory_id"], "ancestor": row["ancestor_id"], "conditions": cond,
                             "sha256": cache.split_identity["files"][row["file_name"]],
                             "steps": [f["time_idx"] for f in row["frames"]],
                             "times_s": [f["time_phys_s"] for f in row["frames"]]})
    fingerprint = sha256_file(manifest)
    source_binding = {
        "cache_manifest_sha256": fingerprint, "codec_sha256": cache.checkpoint_sha256,
        "source_split_sha256": source_split, "stage1_original_checkpoint_sha256": selected,
        "training_input_sha256": sha256_json(train_inputs), "clip_weights_sha256": sha256_file(clip_weights),
        "codec_precision": codec_precision(),
    }
    if source_binding["clip_weights_sha256"] != CLIP_SHA256:
        raise ValueError("matched training requires the frozen registered CLIP ViT-B/32 weights")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip_weights.resolve())
    windows = sum(len(x["steps"]) - 5 for x in train_inputs)
    expected_updates = epochs * math.ceil(windows / 2)

    def verify(output):
        summary = read(output / "training_summary.json")
        model, metadata = load_flow_matching(output / "forecaster.pt", device="cpu")
        prompts = {row["conditions"]["text_prompt"] for row in training_rows}
        if (any(summary[key] != value for key, value in source_binding.items())
                or summary["checkpoint_sha256"] != sha256_file(output / "forecaster.pt")
                or sha256_file(output / "protocol.json") != metadata["protocol_sha256"]
                or summary["metadata"] != metadata or metadata["cache_manifest_sha256"] != fingerprint
                or not model.candidate_conditions or not model.structured_actions
                or set(model.conditions.clip_prompts.features) != prompts
                or metadata.get("fixed_history") is not True or metadata["epochs"] != epochs
                or summary["effective_history_lengths"] != [4] or summary["train_segments"] != len(train_inputs)
                or summary["train_windows"] != windows or summary["optimizer_updates"] != expected_updates
                or len(summary["history"]) != epochs or not all(math.isfinite(row[k]) for row in summary["history"]
                                                             for k in ("cfm_mse", "scaled_background_mse"))):
            raise ValueError("frozen matched FM or its measured training budget differs from the registered run")
        return summary

    target = arm_dir / "dynamics"
    if target.exists():
        return verify(target)
    with TemporaryDirectory(prefix=".matched-fm-", dir=arm_dir) as temp:
        staged = Path(temp) / "dynamics"
        args = ["--cache-manifest", str(manifest), "--expected-cache-sha256", fingerprint, "--out-dir", str(staged),
                "--epochs", str(epochs), "--device", str(device), "--fixed-history", "--candidate-conditions",
                "--structured-actions"]
        if device.type == "cuda":
            args.extend(["--gpu-memory-gib", str(torch.cuda.get_device_properties(device).total_memory / 2**30)])
        train_flow_matching.main(args)
        summary_path = staged / "training_summary.json"
        summary = read(summary_path)
        summary.update(source_binding, training_inputs=train_inputs, script_sha256=sha256_file(Path(__file__)),
                       blind_trajectory_used=False)
        write(summary_path, summary)
        verify(staged)
        staged.rename(target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--arm-dir", required=True, type=Path)
    parser.add_argument("--clip-weights", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    arm = args.arm_dir.resolve()
    torch.set_num_threads(16)
    with (arm / ".matched-fm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = train_arm(args.archive_root.resolve(), arm, args.clip_weights, args.epochs, torch.device(args.device))
    print(f"{arm.name}: {summary['optimizer_updates']} FM updates, {summary['checkpoint_sha256']}", flush=True)


if __name__ == "__main__":
    main()
