"""Registration, preparation and observation pairing in the matched Head-B driver."""

import importlib
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from flow3d.data.fixtures import make_cylinder_geometry_3d


@pytest.fixture
def driver(monkeypatch):
    pytest.importorskip("h5py")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("run_matched_architecture")


def test_new_pair_preserves_registered_g17_protocol(driver):
    # Canonical JSON digest of the four-arm protocol registered before the Head-B pair.
    assert driver.sha256_json(driver.protocol()) == "48ab87f5f0173db4082de8e171c0eb112eb66a8cd5857c86d5b75e5a2e4045e9"
    pair = driver.protocol("head-b")
    assert tuple(pair["arms"]) == ("rms_b", "rms_b_expanded")
    assert pair["velocity_branches"] == {"rms_b": ["curl(A)"],
                                         "rms_b_expanded": ["curl(A)", "grad(phi)", "learned_mean"]}
    assert pair["primary_metrics"] == [*driver.METRICS, driver.WALL_METRIC]
    assert pair["stage2"] == driver.protocol()["stage2"]


def test_prepare_only_registers_and_rechecks_without_benchmark_or_training(driver, tmp_path, monkeypatch):
    run = tmp_path / "pair"
    archive = tmp_path / "archive"
    calls = []
    verified = []

    def preflight(script, args, log):
        assert script == "check_matched_head_pair.py"
        assert args == ["--archive-root", archive, "--output", run / "preflight.json"]
        assert driver.read(run / "protocol.json") == driver.protocol("head-b")
        driver.write(run / "preflight.json", {"optimizer_updates": 0})
        calls.append(script)

    def verify(path):
        assert driver.read(path) == {"optimizer_updates": 0}
        verified.append(path)

    monkeypatch.setattr(driver, "call", preflight)
    monkeypatch.setattr(driver, "verify_preflight", verify)
    for name in ("train_and_evaluate", "compare"):
        monkeypatch.setattr(driver, name, lambda *args: pytest.fail("prepare-only entered training or selection"))
    monkeypatch.setattr(sys, "argv", ["matched", "--archive-root", str(archive), "--run-dir", str(run),
                                       "--comparison", "head-b", "--prepare-only"])
    driver.main()
    driver.main()
    assert calls == ["check_matched_head_pair.py"]
    assert verified == [run / "preflight.json"] * 2
    assert not (run / "benchmark.json").exists()


def test_common_batch_requires_fastest_complete_timing_of_the_registered_pair(driver):
    pure, expanded = driver.HEAD_PAIR
    bench = {"selected_batch": 16, "compared": {
        "8": {pure: {"seconds": 3.}, expanded: {"seconds": 6.}},
        "16": {pure: {"seconds": 4.}, expanded: {"seconds": 4.}},
        "24": {pure: {"seconds": 2.}, expanded: {"failure": "insufficient memory"}},
    }}
    assert driver.common_batch(bench, driver.HEAD_PAIR) == 16
    for invalid in (8, 24):
        with pytest.raises(ValueError, match="fastest"):
            driver.common_batch({**bench, "selected_batch": invalid}, driver.HEAD_PAIR)
    bench["compared"]["32"] = {pure: {"seconds": 1}, "gn_a": {"seconds": 1}}
    with pytest.raises(ValueError, match="outside"):
        driver.common_batch(bench, driver.HEAD_PAIR)


@pytest.fixture
def wall_row(driver, monkeypatch):
    """Create the same data layout the official evaluator emits, on a small CPU cylinder."""
    import torch

    scoring = importlib.import_module("check_candidate_development")
    monkeypatch.setattr(scoring, "DEVICE", torch.device("cpu"))
    shape, spacing, diameter = (3, 22, 26), (.01, .02, .02), .16
    geometry, (_, y, x) = make_cylinder_geometry_3d(shape, spacing, diameter, (.21, .24))
    velocity = np.zeros((4, *shape), dtype=np.float32)
    velocity[0] = x - .24
    velocity[1] = y[:, None] - .21
    velocity[:, geometry[0] == 0] = 0
    series = torch.arange(50, dtype=torch.float32)[:, None]
    case = {"ancestor": "analytic", "source_sha256": "fixture", "z": series, "b": torch.ones(50, 6),
            "geometry": torch.from_numpy(geometry[None]), "spacing_m": spacing, "spacing": tuple(h/diameter for h in spacing),
            "conditions": {"diameter_m": diameter}, "truth": [velocity * float(x.item()) for x in series],
            "steps": list(range(200, 350, 3)), "times": [i/8 for i in range(50)],
            "ctu": [i/32 for i in range(50)], "labels": {"x": series}}

    class Decoder:
        def decode(self, z, geometry, *, b, spacing_zyx):
            return {"phys_fields": torch.from_numpy(velocity[None] * (1.1 * z.item()))}

    class Dynamics:
        def rollout_member(self, z, b, conditions, origin, horizon, *, seed):
            return z[-1] + 2 * torch.arange(1, horizon + 1)[:, None], b[-1:].expand(horizon, -1)

    return scoring.assess(case, Decoder(), Dynamics(), lambda z: {"x": z},
                          {"x": series.mean(0).numpy()}, seed=9100, compare_wall=True)


def test_wall_signature_tracks_targets_and_persistence_across_all_registered_horizons(driver, wall_row):
    targets, baselines = driver.wall_reference_signature(wall_row)
    assert [t[0] for t, _ in targets] == list(range(200, 350, 3))
    assert [t[1] for t, _ in targets] == [i/8 for i in range(50)]
    assert [t[2] for t, _ in targets] == [i/32 for i in range(50)]
    assert len(baselines) == 5
    for i, target_index in enumerate((13, 27, 41, 23, 48)):
        assert baselines[i][1]["reference_signed_flux_m3_s"] == targets[target_index][1][-2]


def test_wall_signature_rejects_shifted_times_and_altered_summaries(driver, wall_row):
    shifted = deepcopy(wall_row)
    shifted["origins"][1]["issue_s"] = shifted["origins"][0]["issue_s"]
    with pytest.raises(ValueError, match="history"):
        driver.wall_reference_signature(shifted)
    shifted = deepcopy(wall_row)
    shifted["origins"][1]["leads"][3]["target_ctu"] += .01
    with pytest.raises(ValueError, match="shifted"):
        driver.wall_reference_signature(shifted)
    shifted = deepcopy(wall_row)
    shifted["long_rollout"]["lead_scores"]["45"]["persistence_cylinder_wall_flux"]["reference_signed_flux_m3_s"] *= 2
    with pytest.raises(ValueError, match="share a target"):
        driver.wall_reference_signature(shifted)
    for phase in ("same_frame_reconstruction", "h10_forecast", "h10_persistence"):
        altered = deepcopy(wall_row)
        altered[phase][driver.WALL_METRIC] *= .5
        with pytest.raises(ValueError, match="summary differs"):
            driver.wall_reference_signature(altered)
