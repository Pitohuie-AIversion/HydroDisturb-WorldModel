import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from flow3d.data.fixtures import make_cylinder_geometry_3d


@pytest.fixture
def scoring(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("check_candidate_development")
    monkeypatch.setattr(module, "DEVICE", torch.device("cpu"))
    return module


def test_wall_reconstruction_h10_and_long_horizons_use_registered_targets_and_pooled_errors(scoring):
    import torch

    shape, spacing, diameter = (4, 30, 36), (.025, .020, .018), .2
    geometry, (_, y, x) = make_cylinder_geometry_3d(shape, spacing, diameter, (.29, .31))
    fluid = geometry[0].astype(bool)
    radius = diameter / 2
    area = np.pi * diameter * shape[0] * spacing[0]
    # Radial velocity = rate * radius exactly on the circle; the paired targets change sign.
    basis = np.zeros((4, *shape), dtype=np.float32)
    basis[0] = x[None, :] - .31
    basis[1] = y[:, None] - .29
    basis[:, ~fluid] = 0.
    rates = torch.arange(-25, 25, dtype=torch.float32)[:, None]
    times = [i / 4 for i in range(50)]
    case = {
        "ancestor": "analytic", "source_sha256": "fixture", "geometry": torch.from_numpy(geometry[None]),
        "spacing_m": spacing, "spacing": tuple(h / diameter for h in spacing), "conditions": {"diameter_m": diameter},
        "z": rates, "b": torch.zeros(50, 6), "truth": [basis * r.item() for r in rates],
        "steps": [100 + 2 * i for i in range(50)], "times": times, "ctu": [t / 2 for t in times], "labels": {"x": rates},
    }

    class Decoder:
        def decode(self, z, geometry, *, b, spacing_zyx):
            return {"phys_fields": torch.from_numpy(basis[None] * (1.25 * z.item()))}

    class Dynamics:
        def rollout_member(self, z, b, conditions, origin, horizon, *, seed):
            leads = torch.arange(1, horizon + 1, dtype=z.dtype)[:, None]
            return z[-1] + 1.5 * leads, b[-1].repeat(horizon, 1)

    scores = scoring.assess(case, Decoder(), Dynamics(), lambda z: {"x": z},
                            {"x": rates.mean(0).numpy()}, seed=9100, compare_wall=True)

    def check_flux(wall, prediction, target):
        pred, obs = np.asarray(prediction), np.asarray(target)
        assert wall["reference_signed_flux_m3_s"] == pytest.approx(area * radius * obs.mean(), abs=1e-6)
        assert wall["reference_absolute_flux_m3_s"] == pytest.approx(area * radius * np.abs(obs).mean(), abs=1e-6)
        assert wall["signed_flux_m3_s"] == pytest.approx(area * radius * pred.mean(), abs=1e-6)
        assert wall["absolute_flux_m3_s"] == pytest.approx(area * radius * np.abs(pred).mean(), abs=1e-6)
        rmse = radius * np.sqrt(np.mean((pred - obs)**2))
        assert wall["normal_velocity_rmse_m_s"] == pytest.approx(rmse, abs=1e-5)

    rates = rates.numpy().ravel()
    assert len(scores["reconstruction_frames"]) == 50
    for i, row in enumerate(scores["reconstruction_frames"]):
        assert (row["target_step"], row["target_s"], row["target_ctu"]) == (case["steps"][i], times[i], times[i] / 2)
        check_flux(row["cylinder_wall_flux"], 1.25 * rates[i], rates[i])
        assert set(row["reconstruction"]) == set(scoring.SI_METRICS)
    reconstruction = scores["same_frame_reconstruction"]
    check_flux(reconstruction["cylinder_wall_flux"], 1.25 * rates, rates)
    assert reconstruction["cylinder_wall_flux"]["target_count"] == 50
    for start, origin in zip((0, 14, 28), scores["origins"], strict=True):
        issue = start + 3
        leads = origin["leads"] if start else scores["long_rollout"]["lead_scores"].values()
        for row in leads:
            lead = row["lead"]
            if lead not in (10, 20, 45):
                assert "persistence_cylinder_wall_flux" not in row
                continue
            j = issue + lead
            assert row["target_step"] == case["steps"][j] and row["target_s"] == times[j] and row["target_ctu"] == times[j] / 2
            check_flux(row["cylinder_wall_flux"], 1.25 * (rates[issue] + 1.5 * lead), rates[j])
            check_flux(row["persistence_cylinder_wall_flux"], rates[issue], rates[j])
    issues = np.array([3, 17, 31])
    for name, predicted in (("h10_forecast", 1.25 * (rates[issues] + 15)), ("h10_persistence", rates[issues])):
        summary = scores[name]
        check_flux(summary["cylinder_wall_flux"], predicted, rates[issues + 10])
        assert summary["cylinder_wall_flux"]["target_count"] == 3
        assert summary["wall_normal_velocity_rmse_m_s"] == summary["cylinder_wall_flux"]["normal_velocity_rmse_m_s"]


def test_reuse_probe_authenticates_pair_and_recovers_training_only_mean(scoring, tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kw: pytest.fail("unexpected optimizer"))
    folder = tmp_path / "candidate_development"
    folder.mkdir()
    train = [{"case": c, "ancestor": f"solver-{i}", "source_sha256": f"sha-{i}", "steps": [1, 2],
              "z": torch.zeros(2, 8), "labels": {"x": torch.tensor([[2.*i], [2.*i+1]])}}
             for i, c in enumerate(scoring.TRAIN_CASES)]
    digest = {"codec_sha256": "codec", "forecaster_sha256": "fm", "cache_manifest_sha256": "cache",
              "candidate_verification_sha256": "candidate"}
    protocol = {"codec_sha256": "codec", "training_cases": {
        r["case"]: {"ancestor": r["ancestor"], "source_sha256": r["source_sha256"], "frames": 2} for r in train}}
    source = scoring.LatentPhysicsProbe(8, spectrum_bins=16)
    path = folder / "independent_probe.pt"
    torch.save({"state_dict": source.state_dict(), "protocol": protocol}, path)
    report = folder / "verification.json"
    report.write_text(json.dumps({"frozen_probe": protocol, "blind_trajectory_used": False,
                                  "hashes": {**digest, "independent_probe_sha256": scoring.sha256_file(path)}}))
    (tmp_path / "dataflow.json").write_text(json.dumps({"evidence_sha256": {
        "candidate_development/verification.json": scoring.sha256_file(report)}}))
    probe, means, saved, reuse = scoring.reuse_probe(folder, digest, train)
    assert not probe.training and all(not p.requires_grad for p in probe.parameters())
    assert all(torch.equal(v, source.state_dict()[k]) for k, v in probe.state_dict().items())
    assert saved == protocol and reuse["probe_updates_in_this_evaluation"] == 0
    np.testing.assert_array_equal(means["x"], [1.5])
    with pytest.raises(ValueError, match="candidate pair"):
        scoring.reuse_probe(folder, {**digest, "forecaster_sha256": "another-fm"}, train)
    with pytest.raises(ValueError, match="training ancestors"):
        scoring.reuse_probe(folder, digest, [{**r, "source_sha256": "wrong-source"} for r in train])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        scoring.reuse_probe(folder, digest, train)
