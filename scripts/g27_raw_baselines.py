"""Score persistence and two-frame SI extrapolation on the original G17 native targets."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

import numpy as np

from scripts.check_candidate_development import HISTORY, SI_METRICS, STARTS, pooled, si_scores
from scripts.evaluate_g21_stage2 import tensor_digest
from flow3d.cli.train_flow_matching import publish
from flow3d.data.latent_cache import load_latent_cache
from flow3d.physics.boundary import first_fluid_shell_mask
from scripts.prepare_g21_sequences import CACHE_DIGEST
from scripts.run_architecture_probe_pipeline import DEV_CASES, read
from stage1.io.checkpoint import sha256_file


def raw_controls(root):
    root = Path(root)
    cache_path = root / "g20_matched_head_pair/rms_b/cache/cache_manifest.json"
    split_path = cache_path.with_name("downstream_split.json")
    g17 = root / "g17_matched_architecture"
    comparison_path = g17 / "comparison.json"
    reference_path = g17 / "rms_b/development/verification.json"
    controls_path = root / "g21_stage2_horizon_noise/development_controls.json"
    comparison = read(comparison_path)
    if (sha256_file(cache_path) != CACHE_DIGEST or sha256_file(reference_path)
            != comparison["evidence_sha256"]["rms_b"]["development/verification.json"]):
        raise ValueError("the frozen public development sources or G17 model report changed")
    cache = load_latent_cache(cache_path)
    if (sha256_file(split_path) != cache.downstream_split_sha256
            or tuple(r["trajectory_id"] for r in cache.segments if r["split"] == "val") != tuple(DEV_CASES)):
        raise ValueError("incorrect public development split or ordering")
    dataset = Path(read(split_path)["dataset_dir"])
    reference = read(reference_path)["development"]
    controls = read(controls_path)
    if not controls["controls_only"] or controls["hashes"]["g20"]["cache_manifest_sha256"] != CACHE_DIGEST:
        raise ValueError("unmatched historical native H10 controls")
    native = {(r["case"], r["issue_index"]): r for r in controls["rows"] if r["clock"] == "native"}
    cases, records = {}, []
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        archived = reference[case]
        source = cache.split_identity["files"][seq["file_name"]]
        if (archived["source_sha256"] != source or seq["file_name"] != case + ".h5"
                or archived["ancestor"] != seq["ancestor_id"] or seq["conditions"]["action_schedule"]):
            raise ValueError("G17 observation source, conditions or ancestry differs")
        truth = cache.targets_si(seq, dataset)
        mask = seq["geometry"][0]
        shell = first_fluid_shell_mask(mask)
        by_lead = {10: [], 45: []}
        for start, origin in zip(STARTS, archived["origins"], strict=True):
            issue = start + HISTORY - 1
            hist = truth[start:issue+1]
            history_sha = tensor_digest(hist)
            old10 = native[case, issue]
            if (origin["history_steps"] != seq["step_indices"][start:issue+1] or old10["history_sha256"] != history_sha
                    or origin["issue_step"] != seq["step_indices"][issue]):
                raise ValueError("observed history differs from the frozen targets")
            last = hist[-1].astype(np.float64)
            increment = last - hist[-2].astype(np.float64)
            for lead in ((10, 45) if start == STARTS[0] else (10,)):
                target = issue + lead
                target_step = seq["step_indices"][target]
                if lead == 10:
                    archived_scores = origin["leads"][-1]
                    if archived_scores["target_step"] != target_step or tensor_digest(truth[target]) != old10["target_sha256"]:
                        raise ValueError("unmatched native H10 target")
                else:
                    long = archived["long_rollout"]
                    if long["history_steps"] != origin["history_steps"] or long["target_steps"][lead-1] != target_step:
                        raise ValueError("unmatched native H45 target")
                    archived_scores = long["lead_scores"][str(lead)]
                scores = {name: si_scores(field, truth[target], mask, shell) for name, field in (
                    ("persistence", last), ("si_linear", last + lead * increment))}
                for metric in SI_METRICS:
                    np.testing.assert_allclose(scores["persistence"][metric], archived_scores["persistence"][metric],
                                               rtol=1e-5, atol=1e-8)
                    if lead == 10:
                        for name in scores:
                            np.testing.assert_allclose(scores[name][metric], old10["scores"][name][metric],
                                                       rtol=1e-5, atol=1e-8)
                by_lead[lead].append(scores)
                records.append({"case": case, "ancestor": seq["ancestor_id"], "source_sha256": source,
                                "issue_step": origin["issue_step"], "lead": lead, "target_step": target_step,
                                "history_sha256": history_sha, "target_array_sha256": tensor_digest(truth[target]),
                                "scores": scores})
        cases[case] = {f"h{lead}": {name: pooled([scores[name] for scores in group])
                                    for name in ("persistence", "si_linear")} for lead, group in by_lead.items()}
    return {"format": "flow3d.g27.raw_native_baselines.v1", "cases": cases, "rows": records,
            "hashes": {"cache_manifest_sha256": CACHE_DIGEST, "g17_comparison_sha256": sha256_file(comparison_path),
                       "g17_reference_sha256": sha256_file(reference_path), "downstream_split_sha256": sha256_file(split_path),
                       "g21_controls_sha256": sha256_file(controls_path), "scoring_code_sha256": sha256_file(__file__)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(__import__("os").environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    root = parser.parse_args().archive_root.resolve()
    path = root / "g27_stage1_temporal_coverage/raw_baselines.json"
    result = raw_controls(root)
    if path.exists():
        if read(path) != result:
            raise ValueError("G27 native SI baseline replay differs")
    else:
        publish(path, result)
    print(path)
