"""Register and reproduce the paired control and Re/time-stratified continuation windows."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path

PROJECT = _PROJECT_ROOT
CONFIG = PROJECT / "configs/flow3d/g44_stage2_feedback.yaml"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def draw_strata(eligible, times, quota, bins, rng):
    issue_time = np.array(
        [times[start + 3] for _, start, _ in eligible], dtype=np.float64
    )
    boundaries = np.linspace(issue_time.min(), issue_time.max(), bins + 1)
    labels = np.searchsorted(boundaries[1:-1], issue_time, side="right")
    if quota % bins:
        raise ValueError("Exposure count must be divisible by the number of time bins")
    selected, report = [], []
    for idx in range(bins):
        pool = np.flatnonzero(labels == idx)
        if not len(pool):
            raise ValueError(f"Empty physical-time bin {idx}")
        bucket = []
        while len(bucket) < quota // bins:
            bucket.extend(rng.permutation(pool).tolist()[: quota // bins - len(bucket)])
        selected.extend(eligible[i] for i in bucket)
        report.append(
            {
                "ctu_edges": boundaries[idx : idx + 2].tolist(),
                "candidates": len(pool),
                "exposures": len(bucket),
                "distinct": len(set(bucket)),
            }
        )
    return selected, report


def main():
    cfg = yaml.safe_load(CONFIG.read_bytes())
    ref = PROJECT / cfg["reference"]
    assert sha(ref) == cfg["reference_sha256"]
    original = yaml.safe_load(ref.read_bytes())
    sources = original["sources"]
    inputs = {k: resolve_repo_path(sources[k]["path"]) for k in ("schedule", "segments")}
    for k, path in inputs.items():
        assert sha(path) == sources[k]["sha256"]
    archive = json.loads(inputs["schedule"].read_bytes())
    segments = json.loads(inputs["segments"].read_bytes())
    assert not archive["blind_used"] and archive["train_splits"] == ["re300k", "re3m"]
    assert [s["split"] for s in segments] == ["train"] * 3
    assert [round(s["conditions"]["reynolds_number"]) for s in segments] == [
        300000,
        300000,
        3000000,
    ]
    phase = original["schedule"]["phase1"]
    numbers = [
        i
        for i in range(
            phase["first_archive_batch_1based"], phase["last_archive_batch_1based"] + 1
        )
        if i not in phase["omitted_archive_batches_1based"]
    ]
    control = [archive["batches"][i - 1] for i in numbers]
    assert digest(control) == phase["batch_digest"]
    control_set = {tuple(w) for batch in control for w in batch}
    parent_set = {tuple(w) for batch in archive["batches"][:270] for w in batch}
    design = cfg["balanced_sampling"]
    rng = np.random.Generator(np.random.PCG64(design["seed"]))
    slots, stats = [], []
    for slot, segment in enumerate(segments):
        steps = segment["step_indices"]
        pool = [
            (slot, i, steps[i + 3])
            for i in range(len(steps) - 7)
            if steps[i : i + 8] == list(range(steps[i + 3] - 3, steps[i + 3] + 5))
        ]
        if slot == 2:
            pool = [w for w in pool if w in control_set]
        assert len(pool) == (534 if slot == 2 else 31)
        chosen, bins = draw_strata(
            pool,
            segment["time_nondim_ctu"],
            design["exposures_by_slot"][slot],
            design["equal_duration_bins_per_segment"],
            rng,
        )
        counts = Counter(chosen)
        stats.append(
            {
                "slot": slot,
                "case": segment["trajectory_id"],
                "period": segment["period"],
                "bins": bins,
                "n_eligible": len(pool),
                "n_distinct": len(counts),
                "n_exposures": len(chosen),
                "repeat_range": [min(counts.values()), max(counts.values())],
                "distinct_shared_with_control": len(set(chosen) & control_set),
                "distinct_seen_in_parent": len(set(chosen) & parent_set),
                "h2_duration_ctu": 2 * segment["conditions"]["dt_ctu"],
            }
        )
        slots.append(chosen)
    low, high = slots[0] + slots[1], slots[2]
    rng.shuffle(low)
    rng.shuffle(high)
    first_is_low = np.repeat([True, False], len(numbers) // 2)
    rng.shuffle(first_is_low)
    batches = [
        [l, h] if flag else [h, l]
        for l, h, flag in zip(low, high, first_is_low, strict=True)
    ]
    assert len(batches) == len(numbers) == phase["updates"] == 270
    assert len({tuple(w) for b in batches for w in b}) == 332
    receipt = {
        "config_sha256": sha(CONFIG),
        "source_sha256": {k: sha(v) for k, v in inputs.items()},
        "sampler_seed": design["seed"],
        "original_batch_numbers_1based": numbers,
        "control_schedule_sha256": digest(control),
        "schedule_sha256": digest(batches),
        "stats": stats,
        "train_splits": archive["train_splits"],
        "blind_used": False,
        "batches": batches,
    }
    dest = resolve_repo_path(cfg["output"]) / "balanced_schedule.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text() != blob:
            raise ValueError(f"Conflicting registered schedule at {dest}")
    else:
        dest.write_text(blob)
    print(dest, receipt["schedule_sha256"], [s["n_distinct"] for s in stats])


if __name__ == "__main__":
    main()
