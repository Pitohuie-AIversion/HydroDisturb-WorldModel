"""Evaluate the G45 selective velocity-scale gradient ablation on the unchanged G44 protocol."""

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
from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g44_feedback import PRESSURE, SEEDS, WALL

from stage1.io.checkpoint import sha256_file

ROOT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model")) / "g45_velocity_scale_gradient"
CONTROL = ROOT.parent / "g44_stage2_feedback"
ARM = "B_stop_sigma"
DESIGN = native.PROJECT / "configs/flow3d/g45_velocity_scale_gradient.yaml"


def prepare(root):
    audit = native.read(CONTROL / "eval/verification.json")
    assert audit["complete"] and not audit["blind_used"]
    path = root / "eval/protocol.json"
    reference = CONTROL / "eval/protocol.json"
    protocol = native.read(reference)
    design = yaml.safe_load(DESIGN.read_bytes())
    control = design["control"]
    assert resolve_repo_path(control["root"]) == CONTROL and control["arm"] == "B_off"
    assert (
        sha256_file(CONTROL / "eval/B_off/summary.json")
        == control["eval_summary_sha256"]
    )
    assert sha256_file(CONTROL / "phase/B_off.json") == control["phase_sha256"]
    assert (
        sha256_file(CONTROL / "train/B_off/update540/forecaster.pt")
        == control["checkpoint_sha256"]
    )
    assert design["development"]["histories"] == protocol["development"]["origins"]
    assert design["development"]["seeds_inclusive"] == [SEEDS[0], SEEDS[-1]]
    assert (
        design["development"]["deployment_secant"] is False
        and design["development"]["protected_blind"] == "re100k"
    )
    gates = protocol["development"]["gates"]["final_development_target"]
    expected = design["development"]["acceptance"]
    assert (
        expected["re500k_h100_pressure_pa_strictly_below"]
        == gates["pressure_re500k_H100_pa_strictly_below"]
    )
    assert (
        expected["min_re500k_phase_identifiable_and_aligned"]
        == gates["min_re500k_identifiable_and_aligned_origins_out_of_three"]
    )
    assert expected["re40k_h100_wall_normal_guard"] == "G43_A_update540"
    assert sha256_file(reference) == audit["protocol_sha256"]
    assert sha256_file(native.__file__) == protocol["g43_evaluator_sha256"]
    assert protocol["inference_secant"] is False
    assert protocol["development"]["native_leads"] == [1, 2, 10, 45, 100]
    assert protocol["development"]["origins"] == {
        "re40k": [752, 776, 801],
        "re500k": [1052, 1076, 1101],
    }
    native.save(path, protocol)
    assert sha256_file(path) == sha256_file(reference)
    for case in protocol["development"]["origins"]:
        rel = Path("eval/truth") / f"{case}_sigma.json"
        native.save(root / rel, native.read(CONTROL / rel))
        assert sha256_file(root / rel) == sha256_file(CONTROL / rel)
    return protocol, path


def direction_scores(wave):
    truth = np.asarray(wave["true_sigma"], dtype=np.float64)
    forecasts = np.r_[truth[0], wave["predicted_sigma"].mean(axis=0, dtype=np.float64)]
    changes = np.diff(truth)
    next_changes = np.diff(forecasts)
    assert changes.shape == next_changes.shape == (100,)
    return {
        f"{kind}_{test}": int(np.sum(value))
        for kind, mask, predicted in (
            ("rises", changes > 0, next_changes > 0),
            ("falls", changes < 0, next_changes < 0),
        )
        for test, value in (
            ("true", mask),
            ("forecast", predicted),
            ("detected", mask & predicted),
        )
    }


def validate_oracle_and_packets(root, cfg, weights):
    dest = root / "eval" / ARM
    summary = native.read(dest / "summary.json")
    ident = summary["identity"]
    assert (
        summary["arm"] == ARM and not summary["blind_used"] and ident["updates"] == 540
    )
    assert ident["model_sha256"] == weights
    assert ident["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert ident["pressure_head_sha256"] == cfg["sources"]["pressure_head"]["sha256"]
    assert ident["source_sha256"] == cfg["g43_evaluator_sha256"]
    assert ident["config_sha256"] == sha256_file(root / "eval/protocol.json")
    totals = {}
    for case, issues in cfg["development"]["origins"].items():
        rows, counts = [], []
        for issue in issues:
            stem = Path(case) / f"issue{issue}"
            target = dest / stem
            old = CONTROL / "eval/B_off" / stem
            row = native.read(target / "row.json")
            ctrl = native.read(old / "row.json")
            assert row["identity"] == ident and (
                row["arm"],
                row["case"],
                row["issue"],
            ) == (ARM, case, issue)
            assert row["seeds"] == ctrl["seeds"] == SEEDS and not row["blind_used"]
            assert (
                row["history_cache_sha256"] == ctrl["history_cache_sha256"]
                and row["target_sha256"] == ctrl["target_sha256"]
            )
            assert row["metrics"].keys() == ctrl["metrics"].keys()
            assert row["waveform_sha256"] == sha256_file(target / "waveform.npz")
            assert row["endpoints_sha256"] == sha256_file(target / "endpoints.npz")
            with (
                np.load(target / "waveform.npz") as wave,
                np.load(old / "waveform.npz") as wave_control,
                np.load(target / "endpoints.npz") as packet,
            ):
                assert wave["seeds"].tolist() == packet["seeds"].tolist() == SEEDS
                assert wave["v_m_s"].shape == wave["predicted_sigma"].shape == (16, 100)
                assert (
                    np.isfinite(wave["v_m_s"]).all()
                    and np.isfinite(wave["predicted_sigma"]).all()
                )
                np.testing.assert_array_equal(
                    wave["true_sigma"], wave_control["true_sigma"]
                )
                assert packet["target_sha100"].item() == row["target_sha256"]["100"]
                assert [native.digest(z) for z in packet["z100"]] == row[
                    "h100_member_z_sha256"
                ]
                counts.append(direction_scores(wave))
                for lead in row["metrics"]:
                    for name in ("hold", "damped", "same_frame"):
                        assert row["metrics"][lead][name] == ctrl["metrics"][lead][name]
                    z, b = packet["z" + lead], packet["b" + lead]
                    assert z.shape == (16, 256, 8, 12, 24) and b.shape == (16, 6)
                    assert np.isfinite(z).all() and np.isfinite(b).all()
                    if lead != native.TEACHER:
                        np.testing.assert_array_equal(
                            b[:, 4], wave["predicted_sigma"][:, int(lead) - 1]
                        )
            rows.append(row)
        case_result = native.summarize(rows)
        assert summary["cases"][case] == case_result
        totals[case] = {k: sum(v[k] for v in counts) for k in counts[0]}
        assert totals[case]["falls_true"] == case_result["sigma_decrease"]["true_falls"]
        assert (
            totals[case]["falls_detected"]
            == case_result["sigma_decrease"]["detected_falls"]
        )
    return summary["cases"], totals


def score_wake(cfg, config_path, root):
    reference = native.read(CONTROL / "phase/B_off.json")
    script = root.parent / "g43_rollout_design/phase/score.py"
    assert sha256_file(script) == reference["score_sha256"]
    for key in ("phase_protocol", "phase_archive"):
        src = cfg["sources"][key]
        assert sha256_file(src["path"]) == src["sha256"]
    spec = importlib.util.spec_from_file_location("g43_wake_protocol", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE, module.SITE, module.CONFIG = root / "phase", root, config_path
    phase = module.score_arm(
        cfg,
        module.load_source(),
        ARM,
        native.read(module.AUX / "truth.json"),
        native.read(module.AUX / "results.json"),
    )
    assert phase["complete"] and phase["reference"] == reference["reference"]
    for case, issues in cfg["development"]["origins"].items():
        for issue in map(str, issues):
            for key in ("truth_sha256", "hold", "damped", "same_frame"):
                assert (
                    phase["issues"][case][issue][key]
                    == reference["issues"][case][issue][key]
                )
    return phase["summary"]["re500k"]["ensemble"]


def run(root):
    cfg, path = prepare(root)
    dest = root / "eval" / ARM
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = root / "train" / ARM / "update540/training_summary.json"
        rec = native.read(summary)
        ctrl = native.read(CONTROL / "train/B_off/update540/training_summary.json")
        assert (
            rec["metadata"]["training_secant"] is False
            and rec["metadata"]["training_arm"] == ARM
        )
        assert (
            rec["metadata"]["optimizer_updates"] == 540
            and rec["optimizer_updates_this_arm"] == 270
        )
        assert (
            rec["actual_schedule_sha256"] == ctrl["actual_schedule_sha256"]
            and not rec["blind_used"]
        )
        assert rec["checkpoint_sha256"] == sha256_file(
            summary.with_name("forecaster.pt")
        )
        native.run(ARM, path, root)
        cases, counts = validate_oracle_and_packets(root, cfg, rec["checkpoint_sha256"])
        phase = score_wake(cfg, path, root)
        gate = cfg["development"]["gates"]["final_development_target"]
        reference = native.read(CONTROL / "eval/verification.json")["scores"]
        final = {
            "re500k_pressure_pa": cases["re500k"]["metrics"]["100"]["forecast"][
                PRESSURE
            ],
            "re40k_wall_m_s": cases["re40k"]["metrics"]["100"]["forecast"][WALL],
            "aligned_re500k": phase["n_aligned_45deg"],
            "identifiable_re500k": phase["n_identifiable"],
        }
        final["pressure_pass"] = (
            final["re500k_pressure_pa"] < gate["pressure_re500k_H100_pa_strictly_below"]
        )
        final["phase_pass"] = (
            final["aligned_re500k"]
            >= gate["min_re500k_identifiable_and_aligned_origins_out_of_three"]
        )
        final["wall_vs_A_on_pass"] = (
            final["re40k_wall_m_s"] <= reference["G43_A"]["re40k_wall_m_s"]
        )
        final["wall_vs_A_off_pass"] = (
            final["re40k_wall_m_s"] <= reference["A_off"]["re40k_wall_m_s"]
        )
        final["all_pass_original"] = bool(
            final["pressure_pass"]
            and final["phase_pass"]
            and final["wall_vs_A_on_pass"]
        )
        scores = {"G43_A": reference["G43_A"], "B_off": reference["B_off"], ARM: final}
        native.save(
            root / "eval/verification.json",
            {
                "scores": scores,
                "scale_directions": counts,
                "complete": True,
                "cases": 2,
                "issues_per_arm": 6,
                "draws_per_issue": 16,
                "new_waveform_frames": 9600,
                "horizon": 100,
                "native_leads": cfg["development"]["native_leads"],
                "includes_equal_ctu_and_teacher": True,
                "truth_and_controls_match_g44": True,
                "blind_used": False,
                "model_sha256": rec["checkpoint_sha256"],
                "protocol_sha256": sha256_file(path),
                "design_sha256": sha256_file(DESIGN),
                "wrapper_sha256": sha256_file(__file__),
                "native_scores_sha256": sha256_file(dest / "summary.json"),
                "phase_sha256": sha256_file(root / f"phase/{ARM}.json"),
            },
        )
        print(f"Verified {ARM}: {final}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
