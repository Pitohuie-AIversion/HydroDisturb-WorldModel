"""Score one frozen arm of the V1.3.2 matched Stage 1 comparison on the public development trajectories."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flow3d.data.latent_cache import load_latent_cache
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.models.heads import DirectFieldHead3D, VectorPotentialCurlHead3D
from flow3d.physics import cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import sha256_file
from scripts.check_candidate_development import DEVICE, HISTORY, HORIZON, LONG_LEADS, STARTS
from scripts.check_candidate_development import assess, authenticated, fit_probe, observe
from scripts.run_architecture_probe_pipeline import DEV_CASES, TRAIN_CASES, codec_precision, read, write
from scripts.train_matched_stage1 import ARMS, SUPPORTED_ARMS


def load_arm(directory, archive, *, compare_wall=False):
    name = directory.name
    expected_norm, expected_head = SUPPORTED_ARMS[name]
    stage1 = read(directory / "stage1_evidence.json")
    summary = read(directory / "dynamics/training_summary.json")
    cache_path = directory / "cache/cache_manifest.json"
    fm_path = directory / "dynamics/forecaster.pt"
    manifest_sha = authenticated(cache_path, summary["cache_manifest_sha256"])
    fm_sha = authenticated(fm_path, summary["checkpoint_sha256"])
    model, sampling = load_flow_matching(fm_path, device=DEVICE)
    if (sampling != summary["metadata"] or sampling["cache_manifest_sha256"] != manifest_sha
            or sampling.get("fixed_history") is not True or sampling["member_seeds"][0] != 9100
            or summary["clip_weights_sha256"] != CLIP_SHA256
            or not model.candidate_conditions or not model.structured_actions
            or model.history_length != HISTORY or model.ode_steps != 4):
        raise ValueError("FM sampling or conditioning differs from the registered matched comparison")
    # Inspect the segment roles before the cache loader reads any latent shards.
    manifest = read(cache_path)
    if manifest["cache_index"] != "index.json":
        raise ValueError("expected this arm's downstream index")
    index_path = cache_path.parent / "index.json"
    authenticated(index_path, manifest["cache_index_sha256"])
    index = read(index_path)
    allowed = [(case, role, f"{case}.h5") for role, names in (("train", TRAIN_CASES), ("val", DEV_CASES)) for case in names]
    if (index["format"] != "flow3d.downstream.latents.v1" or
            [(r["trajectory_id"], r["split"], r["file_name"]) for r in index["segments"]] != allowed
            or index["shards"] != [r["shard"] for r in index["segments"]]):
        raise ValueError("unexpected cached trajectories")
    cache = load_latent_cache(cache_path)
    if (stage1["arm"] != name or (stage1["latent_norm"], stage1["head"]) != (expected_norm, expected_head)
            or cache.checkpoint_sha256 != summary["codec_sha256"]
            or cache.contract["original_checkpoint_sha256"] != stage1["new_checkpoint_sha256"]
            or cache.contract["split_sha256"] != stage1["split_sha256"]):
        raise ValueError("Stage 1, frozen cache and FM point to different arms or splits")
    split = archive / "g2_tenstep_v1/data/split_manifest.json"
    split_sha = authenticated(split, summary["source_split_sha256"])
    plan = read(split)
    if cache.downstream_split_sha256 != split_sha or cache.training_cache_sha256 is not None:
        raise ValueError("expected the original downstream training/development split")
    if compare_wall:
        if split_sha != read(PROJECT_SOURCES)["registration_sha256"]:
            raise ValueError("sidewall comparison requires the registered project split")
        for segment in cache.segments:
            filename = segment["file_name"]
            registered, = [r for r in plan["trajectories"] if r["file_name"] == filename]
            if (registered["trajectory_id"] != segment["trajectory_id"] or registered["split"] != segment["split"]
                    or registered["ancestor_id"] != segment["ancestor_id"]
                    or registered["source_sha256"] != cache.split_identity["files"][filename]
                    or registered["step_indices"] != [f["time_idx"] for f in segment["frames"]]
                    or registered["frame_indices"] != [f["frame_index"] for f in segment["frames"]]):
                raise ValueError(f"sidewall comparison cache differs from the registered trajectory {filename}")
    downstream_ancestors = {r["ancestor_id"] for r in cache.segments}
    if (len(downstream_ancestors) != len(allowed) or not stage1["train_ancestor_ids"]
            or downstream_ancestors.intersection(stage1["train_ancestor_ids"])
            or downstream_ancestors.intersection(plan["stage1_ancestor_ids"])):
        raise ValueError("independent solver ancestry required")
    flags = summary["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    if codec_precision() != flags:
        raise ValueError("evaluation and cache precision differ")
    codec = cache.load_model(DEVICE)
    expected_class = DirectFieldHead3D if expected_head == "head_a" else VectorPotentialCurlHead3D
    expanded = name == "rms_b_expanded"
    if (not isinstance(codec.head, expected_class) or codec.latent_norm.mode != expected_norm
            or codec.probe is None or (expected_head == "head_b" and
                ((codec.head.phi_proj is not None) != expanded or (codec.head.mean_head is not None) != expanded))):
        raise ValueError("frozen codec architecture differs from the registered arm")
    hashes = {"codec_sha256": cache.checkpoint_sha256, "stage1_checkpoint_sha256": stage1["new_checkpoint_sha256"],
              "cache_manifest_sha256": manifest_sha, "forecaster_sha256": fm_sha, "source_split_sha256": split_sha,
              "stage1_evidence_sha256": sha256_file(directory / "stage1_evidence.json"),
              "dynamics_summary_sha256": sha256_file(directory / "dynamics/training_summary.json")}
    return codec, model.requires_grad_(False), cache, Path(plan["dataset_dir"]), hashes


def replay(seq, source_dir, codec, norm, source_sha):
    """Compare predictions' raw-CFD input encoding with the independently exported FM cache."""
    name = seq["trajectory_id"]
    if name not in (*TRAIN_CASES, *DEV_CASES) or seq["file_name"] != name + ".h5":
        raise ValueError("unexpected CFD filename")
    path = source_dir / seq["file_name"]
    source_sha = authenticated(path, source_sha)
    case = observe((seq, path, source_sha), codec, norm, development=seq["split"] == "val")
    cached_conditions = seq["conditions"]
    # The cache omits an unavailable boundary ID. Raw replay represents it as null.
    if (cached_conditions["known_mask"]["boundary_condition_id"] is False
            and cached_conditions["valid_mask"]["boundary_condition_id"] is False):
        cached_conditions = {"boundary_condition_id": None, **cached_conditions}
    if case["conditions"] != cached_conditions:
        raise ValueError(f"raw-CFD and cached forecast conditions differ for {name}")
    np.testing.assert_array_equal(case["steps"], seq["step_indices"])
    np.testing.assert_array_equal(case["geometry"][0].cpu().numpy(), seq["geometry"])
    differences = {}
    for key, attr in (("z_clean", "z"), ("b", "b")):
        cached = torch.from_numpy(seq[key]).to(case[attr].device)
        torch.testing.assert_close(case[attr], cached, rtol=1.3e-6, atol=1e-5)
        differences[key] = float((case[attr] - cached).abs().max())
    return case, {"frames": len(case["steps"]), "source_sha256": source_sha,
                  "max_abs_error": differences, "rtol": 1.3e-6, "atol": 1e-5}


def evaluate(directory, archive, weights, output, *, compare_wall=False):
    if compare_wall and directory.name not in ("rms_b", "rms_b_expanded"):
        raise ValueError("matched sidewall comparison requires the pure or expanded RMSNorm Head-B arm")
    if not compare_wall and directory.name not in ARMS:
        raise ValueError("the expanded arm requires --compare-wall")
    authenticated(weights, CLIP_SHA256)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(weights.resolve())
    torch.set_num_threads(16)
    codec, model, cache, dataset, hashes = load_arm(directory, archive, compare_wall=compare_wall)
    norm = Flow3DNormalizer(**cache.contract["normalization"], version=cache.contract["normalizer_version"])
    train, raw_checks = [], {}
    for seq in cache.sequences("train"):
        case, raw_checks[seq["trajectory_id"]] = replay(seq, dataset, codec, norm, cache.split_identity["files"][seq["file_name"]])
        train.append(case)
    probe, means, protocol = fit_probe(train, hashes["codec_sha256"])
    del train
    seed = 9100
    development = {}
    for seq in cache.sequences("val"):
        case, raw_checks[seq["trajectory_id"]] = replay(seq, dataset, codec, norm, cache.split_identity["files"][seq["file_name"]])
        development[case["case"]] = assess(case, codec, model, probe, means, seed, compare_wall=compare_wall)
        del case
    if any(p.requires_grad or p.grad is not None for network in (codec, model) for p in network.parameters()):
        raise ValueError("development must use frozen Stage 1 and Stage 2 weights")
    probe_path = output / "independent_probe.pt"
    torch.save({"state_dict": probe.state_dict(), "protocol": protocol}, probe_path)
    hashes["independent_probe_sha256"] = sha256_file(probe_path)
    hashes["evaluation_script_sha256"] = sha256_file(Path(__file__))
    hashes["development_metrics_script_sha256"] = sha256_file(Path(__file__).with_name("check_candidate_development.py"))
    if compare_wall:
        hashes["wall_operator_sha256"] = sha256_file(Path(cylinder_wall.__file__))
    write(output / "verification.json", {
        "arm": directory.name, "hashes": hashes, "train_ancestors": [c["ancestor"] for c in protocol["training_cases"].values()],
        "independent_development_ancestors": len(development), "raw_cache_encoding": raw_checks,
        "sampling": {"members": 1, "seed_per_origin": seed, "ode_steps": model.ode_steps,
                     "history_frames": HISTORY, "start_frame_indices": STARTS,
                     "horizon_each_origin": HORIZON, "long_leads_first_origin": LONG_LEADS},
        "frozen_probe": protocol, "development": development, "blind_trajectory_used": False,
        "scope": "Each development Re has one independent trajectory. Its three H10 windows are correlated. "
                 "H20 and H45 use the first issue only. Each case pools equal-size SI masks; "
                 "the scalar and binned probe targets are same-frame normalized CFD quantities.",
        **({"wall_comparison": "Paired fluid-side cylinder estimates in SI. Full sidewall normal RMSE pools "
            "squared errors across 50 same-frame targets or three H10 origins on a fixed quadrature. "
            "Signed and absolute fluxes are arithmetic means over the same targets. H20 and H45 use the first issue."}
           if compare_wall else {})})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--arm-dir", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--compare-wall", action="store_true", help="score matched pure/expanded Head-B sidewall diagnostics")
    args = parser.parse_args()
    directory = args.arm_dir.resolve()
    allowed = ("rms_b", "rms_b_expanded") if args.compare_wall else tuple(ARMS)
    if directory.name not in allowed:
        parser.error(f"expected an arm directory named one of {allowed}")
    output = directory / "development"
    if output.exists():
        raise FileExistsError(f"development output already exists: {output}")
    with TemporaryDirectory(prefix=".development-", dir=directory) as tmp:
        staging = Path(tmp)
        evaluate(directory, args.archive_root.resolve(), args.clip_weights, staging, compare_wall=args.compare_wall)
        staging.rename(output)
    print(output / "verification.json", flush=True)


if __name__ == "__main__":
    main()
