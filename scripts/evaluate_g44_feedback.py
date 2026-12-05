"""Evaluate G44 using the native, member-wise G43 deployment and registered wake protocol."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import scripts.evaluate_g43_rollout as native
import numpy as np
import yaml

from stage1.io.checkpoint import sha256_file

ROOT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model")) / "g44_stage2_feedback"
OLD = ROOT.parent / "g43_rollout_design"
ARMS = ("A_off", "B_off", "B_balanced")
SEEDS = list(range(9100, 9116))
CONTROL = {"A_off": "A", "B_off": "B", "B_balanced": "B"}
PRESSURE = "pressure_rmse_pa"
WALL = "wall_normal_velocity_rmse_m_s"


def prepare_protocol(root):
    cfg = yaml.safe_load(native.DEFAULT.read_bytes())
    design_path = native.PROJECT / "configs/flow3d/g44_stage2_feedback.yaml"
    design = yaml.safe_load(design_path.read_bytes())
    assert design["reference_sha256"] == sha256_file(native.DEFAULT)
    assert design["development"]["histories"] == cfg["development"]["origins"]
    assert design["common"]["history_secant_inference"] is False
    old_eval = native.read(OLD / "eval/verification.json")
    assert old_eval["complete"]
    dev = cfg["development"]
    assert dev["native_leads"] == [1, 10, 45, 100]
    protocol = {
        "schema": "flow3d.g44.development-evaluation.v1",
        "inference_secant": False,
        "g44_design_sha256": sha256_file(design_path),
        "g43_config_sha256": sha256_file(native.DEFAULT),
        "g43_evaluator_sha256": sha256_file(native.__file__),
        "sources": cfg["sources"],
        "development": {**dev, "native_leads": [1, 2, 10, 45, 100]},
    }
    dest = root / "eval/protocol.json"
    if dest.exists():
        assert native.read(dest) == protocol
    else:
        native.save(dest, protocol)
    for case in dev["origins"]:
        name = f"eval/truth/{case}_sigma.json"
        source = native.read(OLD / name)
        if (root / name).exists():
            assert native.read(root / name) == source
        else:
            native.save(root / name, source)
    return protocol, dest


def verify_checkpoint(arm, root, cfg):
    folder = root / "train" / arm / "update540"
    rec = native.read(folder / "training_summary.json")
    meta, bind = rec["metadata"], rec["bindings"]
    assert meta["training_arm"] == arm and meta["optimizer_updates"] == 540
    assert meta["training_secant"] is False and bind["training_secant"] is False
    assert bind["config_sha256"] == cfg["g43_config_sha256"]
    assert bind["parent_checkpoint_sha256"] == cfg["sources"]["forecaster"]["sha256"]
    assert bind["parent_optimizer_sha256"] == cfg["sources"]["optimizer"]["sha256"]
    assert meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert bind["pressure_head_sha256"] == cfg["sources"]["pressure_head"]["sha256"]
    assert rec["optimizer_updates_this_arm"] == 270 and rec["blind_used"] is False
    assert rec["checkpoint_sha256"] == sha256_file(folder / "forecaster.pt")
    if arm != "B_balanced":
        old = native.read(
            OLD / "train" / CONTROL[arm] / "update540/training_summary.json"
        )
        assert bind["schedule_sha256"] == old["bindings"]["schedule_sha256"]
    else:
        assert bind["balanced_manifest_sha256"]
    return rec


def cross_check(arm, root, cfg):
    summary_path = root / "eval" / arm / "summary.json"
    summary = native.read(summary_path)
    ident = summary["identity"]
    assert not summary["blind_used"] and ident["updates"] == 540
    assert ident["model_sha256"] == sha256_file(ident["model"])
    assert ident["source_sha256"] == cfg["g43_evaluator_sha256"]
    assert ident["config_sha256"] == sha256_file(root / "eval/protocol.json")
    ct = 0
    for case, issues in cfg["development"]["origins"].items():
        h2 = native.read(OLD / f"audit/H2_{CONTROL[arm]}_{case}.json")
        agg, rows = summary["cases"][case], []
        for issue, old_h2 in zip(issues, h2["rows"], strict=True):
            path = root / f"eval/{arm}/{case}/issue{issue}"
            row = native.read(path / "row.json")
            rows.append(row)
            old = native.read(OLD / f"eval/{CONTROL[arm]}/{case}/issue{issue}/row.json")
            assert (
                row["identity"] == ident
                and not row["blind_used"]
                and row["seeds"] == SEEDS
            )
            assert row["history_cache_sha256"] == old["history_cache_sha256"]
            assert row["target_sha256"] == {
                **old["target_sha256"],
                "2": old_h2["target_sha256"],
            }
            assert old_h2["issue"] == issue
            assert set(row["metrics"]) == {"2", *old["metrics"]}
            for label in old["metrics"]:
                for key in ("hold", "damped", "same_frame"):
                    assert row["metrics"][label][key] == old["metrics"][label][key]
            assert row["waveform_sha256"] == sha256_file(path / "waveform.npz")
            assert row["endpoints_sha256"] == sha256_file(path / "endpoints.npz")
            with (
                np.load(path / "endpoints.npz") as pack,
                np.load(path / "waveform.npz") as wave,
            ):
                assert pack["seeds"].tolist() == wave["seeds"].tolist() == SEEDS
                assert (
                    wave["v_m_s"].shape == (16, 100)
                    and np.isfinite(wave["v_m_s"]).all()
                )
                assert [native.digest(z) for z in pack["z100"]] == row[
                    "h100_member_z_sha256"
                ]
                assert str(pack["target_sha100"]) == row["target_sha256"]["100"]
                with np.load(
                    OLD / f"eval/{CONTROL[arm]}/{case}/issue{issue}/waveform.npz"
                ) as oldwave:
                    np.testing.assert_array_equal(
                        wave["true_sigma"], oldwave["true_sigma"]
                    )
                for h in row["metrics"]:
                    assert pack["z" + h].shape == (16, 256, 8, 12, 24)
                    assert pack["b" + h].shape == (16, 6)
                    if h != "teacher_H100":
                        np.testing.assert_array_equal(
                            pack["b" + h][:, 4], wave["predicted_sigma"][:, int(h) - 1]
                        )
            ct += 1
        assert agg == native.summarize(rows)
    return ct


def score_phase(arm, root, cfg, config_path):
    script = OLD / "phase/score.py"
    assert (
        sha256_file(script)
        == native.read(OLD / f"phase/{CONTROL[arm]}.json")["score_sha256"]
    )
    spec = importlib.util.spec_from_file_location("registered_g43_phase", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key in ("phase_protocol", "phase_archive"):
        ref = cfg["sources"][key]
        assert sha256_file(ref["path"]) == ref["sha256"]
    # Keep original registered G42 truth, fixed pre-issue frequency and same-frame oracle.
    module.SITE, module.HERE, module.CONFIG = root, root / "phase", config_path
    phase = module.score_arm(
        cfg,
        module.load_source(),
        arm,
        native.read(module.AUX / "truth.json"),
        native.read(module.AUX / "results.json"),
    )
    assert phase["complete"]
    return phase


def verify_all(root, cfg):
    scores = {}
    for arm, base in [
        ("G43_A", OLD / "eval/A/summary.json"),
        *[(a, root / f"eval/{a}/summary.json") for a in ARMS],
    ]:
        s = native.read(base)["cases"]
        phase_path = (
            OLD / "phase/A.json" if arm == "G43_A" else root / f"phase/{arm}.json"
        )
        p = native.read(phase_path)["summary"]["re500k"]["ensemble"]
        scores[arm] = {
            "re500k_pressure_pa": s["re500k"]["metrics"]["100"]["forecast"][PRESSURE],
            "re40k_wall_m_s": s["re40k"]["metrics"]["100"]["forecast"][WALL],
            "aligned_re500k": p["n_aligned_45deg"],
            "identifiable_re500k": p["n_identifiable"],
        }
    gate = cfg["development"]["gates"]["final_development_target"]
    target_pa = gate["pressure_re500k_H100_pa_strictly_below"]
    n = gate["min_re500k_identifiable_and_aligned_origins_out_of_three"]
    for arm in ARMS:
        row = scores[arm]
        row.update(
            pressure_pass=row["re500k_pressure_pa"] < target_pa,
            phase_pass=row["aligned_re500k"] >= n,
            wall_vs_A_on_pass=row["re40k_wall_m_s"]
            <= scores["G43_A"]["re40k_wall_m_s"],
            wall_vs_A_off_pass=row["re40k_wall_m_s"]
            <= scores["A_off"]["re40k_wall_m_s"],
        )
        row["all_pass_original"] = (
            row["pressure_pass"] and row["phase_pass"] and row["wall_vs_A_on_pass"]
        )
        assert cross_check(arm, root, cfg) == 6
    native.save(
        root / "eval/verification.json",
        {
            "scores": scores,
            "complete": True,
            "cases": 2,
            "issues_per_arm": 6,
            "draws_per_issue": 16,
            "new_waveform_frames": 3 * 6 * 16 * 100,
            "horizon": 100,
            "native_leads": cfg["development"]["native_leads"],
            "includes_equal_ctu_and_teacher": True,
            "truth_and_controls_match_g43": True,
            "blind_used": False,
            "protocol_sha256": sha256_file(root / "eval/protocol.json"),
            "wrapper_sha256": sha256_file(__file__),
        },
    )


def run(arm, root):
    cfg, path = prepare_protocol(root)
    if arm == "verify":
        verify_all(root, cfg)
        return
    dst = root / "eval" / arm
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / ".lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rec = verify_checkpoint(arm, root, cfg)
        native.run(arm, path, root)
        phase = score_phase(arm, root, cfg, path)
        ct = cross_check(arm, root, cfg)
        native.save(
            dst / "verification.json",
            {
                "arm": arm,
                "issues": ct,
                "model_sha256": rec["checkpoint_sha256"],
                "native_scores_sha256": sha256_file(dst / "summary.json"),
                "phase_sha256": sha256_file(root / f"phase/{arm}.json"),
                "phase_complete": phase["complete"],
                "wrapper_sha256": sha256_file(__file__),
                "blind_used": False,
            },
        )
        print("verified", arm, ct, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.arm, args.root)
