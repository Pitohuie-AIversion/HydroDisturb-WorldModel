"""Convective-time alignment and independent native control pairing for G21."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scoring(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("evaluate_g21_stage2")


def sequence(dt, t0):
    return {
        "time_nondim_ctu": (t0 + np.arange(50) * dt).astype(np.float32),
        "conditions": {"diameter_m": .3, "u0_m_s": 1.2, "dt_ctu": dt, "dt_phys_s": dt * .25},
    }


@pytest.mark.parametrize(("dt", "t0", "target_offsets", "interpolated"),
                         [(.02642, 22.5, (15, 30), False), (.099075, 114., (4, 8), True)])
def test_common_horizons_match_native_targets_with_forecast_time_history(scoring, dt, t0, target_offsets, interpolated):
    seq = sequence(dt, t0)
    times = seq["time_nondim_ctu"].astype(np.float64)
    for issue in scoring.COMMON_ISSUES:
        brackets, tgt, cadence, dt_s = scoring.observation_plan(seq, "common", issue)
        assert [tgt[h] - issue for h in (5, 10)] == list(target_offsets)
        assert all(0 <= left <= right <= issue for left, right, _ in brackets)
        assert any(left != right for left, right, _ in brackets) == interpolated
        assert dt_s == pytest.approx(cadence * .25)
        np.testing.assert_allclose(scoring.observed_fields(times, brackets),
                                   times[issue] + cadence * np.arange(-3, 1), atol=2e-5, rtol=0)
        assert brackets[-1] == (issue, issue, 0)
        for h, index in tgt.items():
            assert times[index] - times[issue] == pytest.approx(cadence * h, abs=2e-5)


def test_misaligned_common_target_and_incomplete_history_rejected(scoring):
    with pytest.raises(ValueError, match="future native"):
        scoring.observation_plan(sequence(.1, 15.), "common", 9)
    with pytest.raises(ValueError, match="outside"):
        scoring.observation_plan(sequence(.02642, 22.5), "common", 1)


def test_native_protocol_preserves_g20_frames(scoring):
    for start in scoring.STARTS:
        plan, targets, dt, _ = scoring.observation_plan(sequence(.099075, 114.), "native", start + 3)
        assert plan == [(i, i, 0.) for i in range(start, start + 4)]
        assert targets == {10: start + 13}
        assert dt == .099075


def test_pool_uses_origin_rmse_squared_and_requires_complete_ordered_origins(scoring):
    rows = []
    for clock, lead, issues in (("native", 10, [3, 17, 31]), ("common", 10, scoring.COMMON_ISSUES),
                                ("common", 5, scoring.COMMON_ISSUES)):
        for value, issue in enumerate(issues, 1):
            rows.append({"case": "case", "clock": clock, "issue_index": issue, "lead": lead,
                         "scores": {"model": {"rmse": float(value)}}})
    assert scoring.pool_cases(rows)["case"]["common_h10"]["model"]["rmse"] == pytest.approx(np.sqrt(14/3))
    with pytest.raises(ValueError, match="incomplete"):
        scoring.pool_cases(rows[:-1])


def test_saved_control_replay_checks_content_target_identity_and_scores(scoring):
    from copy import deepcopy
    control = {"clock": "common", "target_sha256": "CFD",
               "history_brackets": [[1, 2, .8]], "scores": {
                   name: {"velocity_vector_rmse_m_s": .1} for name in ("g20", "g13", "si_linear", "persistence")}}
    evidence = {"controls_only": True, "scoring": scoring.scoring_protocol(), "rows": [control]}
    current = deepcopy(control)
    current["scores"]["h10_sigma0.005"] = {"velocity_vector_rmse_m_s": .02}
    scoring.verify_control_replay([current], evidence)
    current["target_sha256"] = "other CFD"
    with pytest.raises(ValueError, match="different observations or target"):
        scoring.verify_control_replay([current], evidence)
    current["target_sha256"] = "CFD"
    current["scores"]["g20"]["velocity_vector_rmse_m_s"] = .11
    with pytest.raises(AssertionError):
        scoring.verify_control_replay([current], evidence)


def test_registered_factor_effects_pair_each_origin_and_pool_within_each_case(scoring):
    rows = []
    for case in ("low", "high"):
        for clock, lead, issues in (("native", 10, [3, 17, 31]), ("common", 10, scoring.COMMON_ISSUES),
                                    ("common", 5, scoring.COMMON_ISSUES)):
            for j, issue in enumerate(issues):
                scores = {name: dict.fromkeys(scoring.METRICS, 5.) for name in (*scoring.ARMS, *scoring.CONTROLS)}
                scores["h10_sigma0.005"] = dict.fromkeys(scoring.METRICS, [1., 2., 3.][j])
                scores["h2_sigma0.005"] = dict.fromkeys(scoring.METRICS, 4.)
                if case == "high" and clock == "common" and lead == 10:
                    scores["h10_sigma0.005"]["pressure_rmse_pa"] = 5.
                scores["h10_sigma0.005"][scoring.WALL_METRIC] = 20.
                rows.append({"case": case, "clock": clock, "lead": lead, "issue_index": issue, "scores": scores})
    results = scoring.paired_comparisons(rows, scoring.pool_cases(rows))
    low = results["low"]["common_h10"]
    assert len(low["contrasts"]) == 20
    effects = {(d["contrast"], d["left"], d["right"]): d for d in low["contrasts"]}
    v = "velocity_vector_rmse_m_s"
    h = effects["horizon_10_minus_2", "h10_sigma0.005", "h2_sigma0.005"]
    assert [o["issue_index"] for o in h["per_origin_rmse_difference"]] == list(scoring.COMMON_ISSUES)
    assert [o["difference"][v] for o in h["per_origin_rmse_difference"]] == [-3., -2., -1.]
    assert h["pooled_rmse_difference"][v] == pytest.approx(np.sqrt(14/3) - 4.)
    sigma = effects["sigma_0.005_minus_0.05", "h10_sigma0.005", "h10_sigma0.05"]
    assert sigma["pooled_rmse_difference"][v] == pytest.approx(np.sqrt(14/3) - 5.)
    for control in scoring.CONTROLS:
        d = effects["arm_minus_control", "h10_sigma0.005", control]
        assert d["pooled_rmse_difference"][scoring.WALL_METRIC] == 15.
    assert low["full_field_skill"]["h10_sigma0.005"]
    assert not results["high"]["common_h10"]["full_field_skill"]["h10_sigma0.005"]
    assert results["high"]["native_h10"]["full_field_skill"]["h10_sigma0.005"]


def test_formal_evaluation_binds_registered_parameters_and_saved_control_identity(scoring, tmp_path, monkeypatch):
    import json

    arm_specs = [{"name": name, "training_loss_physical_leads": [1, h], "source_sigma": sigma}
                 for name, (h, sigma) in scoring.ARMS.items()]
    plan = {"arms": arm_specs, "format": "flow3d.g21.study_design.v1", "scoring": scoring.scoring_protocol(),
            "codec_sha256": "encoder"}
    path = tmp_path / "study_design.json"
    monkeypatch.setattr(scoring, "registered_study", lambda run: (json.loads(path.read_text()), "study"))
    plan["arms"][0]["source_sigma"] = 0.1
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="study registration"):
        scoring.evaluate(tmp_path, tmp_path)
    plan["arms"][0]["source_sigma"] = .05
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(scoring, "load_control_models",
                        lambda root: (None, None, {}, {}, {"g20": {"codec_sha256": "encoder"}}))
    with pytest.raises(FileNotFoundError, match="development_controls.json"):
        scoring.evaluate(tmp_path, tmp_path)
    (tmp_path / "development_controls.json").write_text(json.dumps({"hashes": {"study_design_sha256": "other"}}))
    with pytest.raises(ValueError, match="frozen development controls"):
        scoring.evaluate(tmp_path, tmp_path)


@pytest.mark.parametrize(("source_sigma", "ode_steps", "source_split"),
                         [(.005, 4, "split"), (.05, 5, "split"), (.05, 4, "other")])
def test_formal_scoring_rejects_mismatched_sampling_or_training_split(
        scoring, tmp_path, monkeypatch, source_sigma, ode_steps, source_split):
    from types import SimpleNamespace

    bindings = {"codec_sha256": "codec", "cache_manifest_sha256": "cache", "stage1_checkpoint_sha256": "parent",
                "source_split_sha256": "split"}
    metadata = {"data_manifest_sha256": "data", "cache_manifest_sha256": "cache", "codec_sha256": "codec",
                "stage1_original_checkpoint_sha256": "parent", "source_split_sha256": source_split,
                "clip_weights_sha256": scoring.CLIP_SHA256, "member_seeds": [scoring.SEED]}
    model = SimpleNamespace(source_sigma=source_sigma, ode_steps=ode_steps, history_length=scoring.HISTORY)
    monkeypatch.setattr(scoring, "sha256_file", lambda _: "data")
    monkeypatch.setattr(scoring, "verify_arm", lambda directory, arm: {"metadata": metadata, "study_design_sha256": "study"})
    monkeypatch.setattr(scoring, "load_flow_matching", lambda path, device: (model, metadata))
    with pytest.raises(ValueError, match="unmatched weights, training source or inference conditions"):
        scoring.load_trained_models(tmp_path, {}, {"g20": bindings, "study_design_sha256": "study"})


def test_matched_development_rejects_shadowing_frozen_method_names(scoring, tmp_path):
    evaluate = importlib.import_module("evaluate_frozen_development_arms").evaluate_arms
    for name in ("g20", "persistence", next(iter(scoring.ARMS))):
        with pytest.raises(ValueError, match="unique name"):
            evaluate(tmp_path, {name: lambda h, d: None})


def test_matched_development_requires_same_control_identity(scoring, monkeypatch, tmp_path):
    evaluate = importlib.import_module("evaluate_frozen_development_arms")
    plan = {"scoring": scoring.scoring_protocol(), "codec_sha256": "codec"}
    monkeypatch.setattr(evaluate, "registered_study", lambda _: (plan, "study"))
    monkeypatch.setattr(evaluate, "load_control_models",
                        lambda _: (None, None, {}, {}, {"g20": {"codec_sha256": "codec"}}))
    monkeypatch.setattr(evaluate, "read", lambda _: {"hashes": {"study_design_sha256": "other"}})
    with pytest.raises(ValueError, match="frozen controls changed"):
        evaluate.evaluate_arms(tmp_path, {"candidate": lambda h, d: None})
