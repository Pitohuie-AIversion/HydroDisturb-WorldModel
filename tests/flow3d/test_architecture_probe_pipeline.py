"""Keep Stage 1 training's process-wide CUDA flags outside frozen-codec phases."""
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")


def test_all_replays_each_precision_sensitive_phase_in_a_new_process(tmp_path, monkeypatch):
    driver = Path(__file__).resolve().parents[2] / "scripts/run_architecture_probe_pipeline.py"
    archive, output = tmp_path / "archives", tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [str(driver), "--archive-root", str(archive), "--output", str(output),
                                      "--phase", "all", "--batch-size", "5"])
    children = []

    def invoke(args, *, check):
        assert check and args[:2] == [sys.executable, str(driver)]
        assert args[args.index("--archive-root") + 1] == str(archive)
        assert args[args.index("--output") + 1] == str(output)
        assert args[args.index("--batch-size") + 1] == "5"
        children.append(args[args.index("--phase") + 1])

    monkeypatch.setattr(subprocess, "run", invoke)
    runpy.run_path(str(driver), run_name="__main__")
    assert children == ["stage1", "stage2", "forecast", "frozen-probe"]


def test_original_diagram_keeps_candidate_evidence_separate_from_baseline_and_final_test():
    script = Path(__file__).resolve().parents[2] / "scripts/run_flow3d_architecture_pipeline.py"
    module = runpy.run_path(str(script))
    records = {row["id"]: row for row in module["diagram_edges"](candidate_development=True)}
    original = [row for row in records.values() if row["diagram"] == module["DIAGRAM"].name]
    assert len(original) == 93
    assert all(row["execution_page"] for row in original)
    assert records["e_076"]["route"] == "reserved_final_test"
    assert records["e_076"]["evidence"] == []
    for edge in ("e_025", "e_026", "e_077"):
        assert records[edge]["evidence"] == ["candidate_development/verification.json"]
    historical = {row["id"]: row for row in module["diagram_edges"]()}
    assert historical["e_025"]["evidence"] == []
    assert historical["e_025"]["route"] == "pending_candidate_development"
    with_flux = module["diagram_edges"](candidate_development=True, wall_flux=True)
    flux_report = module["WALL_FLUX_REPORT"]
    readout_edges = {row["id"] for row in original if "n_READ" in (row["source"], row["target"])}
    assert {row["id"] for row in with_flux if flux_report in row["evidence"]} == readout_edges
    assert readout_edges == {"e_018", "e_019", "e_022", "e_023"}
    assert all(flux_report not in row["evidence"] for row in historical.values())


def test_wall_replay_rejects_stale_provenance_shifted_target_and_altered_baseline():
    from copy import deepcopy

    script = Path(__file__).resolve().parents[2] / "scripts/run_flow3d_architecture_pipeline.py"
    verify = runpy.run_path(str(script))["verify_wall_replay"]
    measurement = {"status": "estimated", "normal_velocity_rmse_m_s": .001}
    replay = {"hashes": {"wall_operator_sha256": "current"}, "same_frame_reconstruction": {
        "target_step": 856, "target_time_s": 42.75, "target_time_ctu": 22.59,
        "flux": measurement.copy(), "rmse_vel_ms": .02}, "frames": [
        {"lead": 1, "target_step": 856, "flux": measurement, "persistence_flux": measurement.copy()}
    ]}
    verify(deepcopy(replay), replay)
    stale = deepcopy(replay)
    stale["hashes"]["wall_operator_sha256"] = "old"
    with pytest.raises(ValueError, match="provenance"):
        verify(stale, replay)
    shifted = deepcopy(replay)
    shifted["frames"][0]["target_step"] += 1
    with pytest.raises(ValueError, match="target clocks"):
        verify(shifted, replay)
    altered = deepcopy(replay)
    altered["frames"][0]["persistence_flux"]["normal_velocity_rmse_m_s"] *= 2
    with pytest.raises(ValueError, match="persistence_flux"):
        verify(altered, replay)
    changed_reconstruction = deepcopy(replay)
    changed_reconstruction["same_frame_reconstruction"]["flux"]["normal_velocity_rmse_m_s"] *= 2
    with pytest.raises(ValueError, match="same-frame G1 flux"):
        verify(changed_reconstruction, replay)
