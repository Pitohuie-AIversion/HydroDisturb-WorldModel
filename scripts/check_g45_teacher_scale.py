"""Measure H1 velocity-scale direction on the identical 596 observed histories and six paired dev issues."""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import importlib.util
import json

import numpy as np
import yaml
from scripts.check_g43_rollout_design import read
from scripts.train_g44_feedback import ARCHIVE, BASE_CONFIG
from scripts.train_g44_feedback import OUTPUT as G44

from stage1.io.checkpoint import sha256_file

ROOT = ARCHIVE / "g45_velocity_scale_gradient"
DEST = ROOT / "audit/teacher_scale.json"
CANDIDATE = "B_stop_sigma"
REFERENCE = G44 / "audit/background_teacher_train.json"
PROBE = G44 / "audit/background_teacher_train.py"
STRATA = ["re300k_early", "re300k_tail", "re3m"]
DIRECTIONS = ["down", "equal", "up"]


def summarize(items):
    """Rows are ordered origin, target, predicted. Exact ties include equal FP32 predictions."""
    values = np.asarray(items, dtype=np.float64)
    origin, truth, estimate = values.T
    actual = np.sign(truth - origin).astype(np.int64) + 1
    forecast = np.sign(estimate - origin).astype(np.int64) + 1
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (actual, forecast), 1)
    relative_error = (estimate - truth) / origin
    observed_movement = np.abs(truth - origin) / origin
    relative_prediction_step = (estimate - origin) / origin
    assert confusion.sum() == len(items)
    return {
        "windows": len(items),
        "persistence_mae_over_issue": float(observed_movement.mean()),
        "predictions_with_rel_step_abs_below_1e_5": int(
            (np.abs(relative_prediction_step) < 1e-5).sum()
        ),
        "truth_with_rel_step_abs_below_1e_5": int((observed_movement < 1e-5).sum()),
        "directions": DIRECTIONS,
        "confusion_truth_rows_prediction_columns": confusion.tolist(),
        "true_down_equal_up": confusion.sum(1).tolist(),
        "pred_down_equal_up": confusion.sum(0).tolist(),
        "down_recall": float(confusion[0, 0] / confusion[0].sum())
        if confusion[0].sum()
        else None,
        "up_recall": float(confusion[2, 2] / confusion[2].sum())
        if confusion[2].sum()
        else None,
        "mean_signed_error_over_issue": float(relative_error.mean()),
        "mean_absolute_error_over_issue": float(np.abs(relative_error).mean()),
        "predicted_median_abs_move_over_issue": float(
            np.median(np.abs(estimate - origin) / origin)
        ),
        "true_median_abs_move_over_issue": float(
            np.median(np.abs(truth - origin) / origin)
        ),
    }


def compare(metric, original):
    assert metric["windows"] == original["windows"]
    assert metric["true_down_equal_up"] == [
        original[k] for k in ("truth_down", "truth_constant", "truth_up")
    ]
    assert metric["pred_down_equal_up"] == [
        original[k] for k in ("predicted_down", "predicted_constant", "predicted_up")
    ]
    assert (
        metric["up_recall"] == original["up_recall"]
        and metric["down_recall"] == original["down_recall"]
    )
    np.testing.assert_allclose(
        metric["mean_signed_error_over_issue"],
        original["signed_error_over_origin"],
        rtol=0,
        atol=0,
    )


def load_protocol():
    ref = read(REFERENCE)
    assert sha256_file(PROBE) == ref["script_sha256"]
    spec = importlib.util.spec_from_file_location("g44_native_teacher_scale", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, ref


def run(dev_only):
    protocol, ref = load_protocol()
    if dev_only:
        result = read(DEST)
        assert result["control_sha256"] == sha256_file(REFERENCE)
    else:
        protocol.ARMS = {CANDIDATE: (ROOT, CANDIDATE)}
        result = protocol.score_train()
        assert len(result["windows"]) == 596
        np.testing.assert_array_equal(result["windows"], ref["windows"])
        for key in (
            "origin_sigma",
            "target_sigma",
            "counts_by_membership",
            "training_source_config_sha256",
            "balanced_schedule_sha256",
            "original_schedule_sha256",
            "units",
        ):
            assert result[key] == ref[key]
        assert result["native_batch_check"][CANDIDATE]["model_parameters_unmodified"]
        grouping = np.array(result["windows"])[:, 0]
        res = {}
        for arm, packet in (("B_off", ref), (CANDIDATE, result)):
            values = np.column_stack(
                (
                    result["origin_sigma"],
                    result["target_sigma"],
                    packet["prediction"][arm],
                )
            )
            res[arm] = {}
            for idx, label in enumerate(STRATA):
                metric = summarize(values[grouping == idx])
                compare(metric, packet["training"][arm][label])
                res[arm][label] = metric
            res[arm]["pooled_unique_train"] = summarize(values)
        result["paired_train"] = res
        result["control_model_sha256"] = ref["checkpoint_sha256"]["B_off"]
        result["control_sha256"] = sha256_file(REFERENCE)
        result["control_native_probe_sha256"] = sha256_file(PROBE)
        result["candidate_native_pair_check"] = result["native_batch_check"][CANDIDATE]
    config = yaml.safe_load(BASE_CONFIG.read_bytes())
    result["development_from_archived_H1_only"] = protocol.dev(
        {"B_off": (G44, "B_off"), CANDIDATE: (ROOT, CANDIDATE)},
        config["development"]["origins"],
    )
    dev = result["development_from_archived_H1_only"]
    result["paired_dev"] = {}
    if dev["complete"]:
        for arm in ("B_off", CANDIDATE):
            result["paired_dev"][arm] = {}
            for case, issues in config["development"]["origins"].items():
                rows = [dev["rows"][arm][f"{case}_{i}"] for i in issues]
                metric = summarize(
                    [[r["origin"], r["truth"], r["forecast"]] for r in rows]
                )
                compare(metric, dev["metrics"][arm][case])
                result["paired_dev"][arm][case] = metric
    result["candidate_audit_sha256"] = sha256_file(__file__)
    result["blind_used"] = False
    DEST.parent.mkdir(exist_ok=True, parents=True)
    tmp = DEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(DEST)
    print(
        "G45 train directional comparison",
        result["paired_train"][CANDIDATE],
        flush=True,
    )
    print("development cases complete", dev["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only", action="store_true")
    run(parser.parse_args().dev_only)
