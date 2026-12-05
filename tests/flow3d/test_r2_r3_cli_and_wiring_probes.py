"""Tests for Milestone M2: R1 CLI/rollout decode residual anchoring and R3 condition-wiring/gradient probes."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli import forecast as forecast_cli
from flow3d.cli import predict_from_history as pfh_cli
from flow3d.data.normalization import Flow3DNormalizer, SI_NORMALIZER_VERSION
from flow3d.models.conditions import ConditionEncoder
from flow3d.models.dynamics import CleanQueryModeRes
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.models.probe import LatentPhysicsProbe
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.readout import apply_decode_residual_anchoring, compute_decode_residual
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.flow_matching import save_flow_matching
from flow3d.training.forecast import ModeResForecaster, save_forecaster


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------


def _make_segment(n: int = 12, shape: tuple[int, int, int] = (2, 3, 4), *, with_solid: bool = True):
    z = torch.arange(n, dtype=torch.float32)[:, None, None, None, None].expand(n, 4, *shape).clone()
    # Distinct per-channel values
    for c in range(4):
        z[:, c] += 0.25 * c
    b = torch.ones((n, 6), dtype=torch.float32)
    b[:, :4] = 0.0
    geom = np.ones((2, *shape), dtype=np.float32)
    if with_solid:
        geom[0, 0, 0, 0] = 0.0
        geom[1, 0, 0, 0] = -2.0
    return {
        "trajectory_id": "traj_0",
        "ancestor_id": "anc_0",
        "step_indices": list(range(100, 100 + n)),
        "z_clean": z.numpy(),
        "b": b.numpy(),
        "geometry": geom,
        "spacing_m": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "spacing_star": (0.1, 0.2, 0.3),
        "conditions": {"dt_ctu": 0.5, "dt_phys_s": 0.25, "u0_m_s": 1.0, "diameter_m": 1.0},
        "time_nondim_ctu": [i * 0.5 for i in range(n)],
        "time_physical_s": [i * 0.25 for i in range(n)],
    }


class _OffsetDecoder:
    """Deterministic decoder adding a constant SI offset in fluid cells and -0.0 in solid cells."""

    def __init__(self, offset: float = 0.5):
        self.offset = float(offset)
        self.calls = 0

    def decode(self, frame, geometry, *, b=None, spacing_zyx=None):
        self.calls += 1
        out = frame[:, :4].clone().float() + self.offset
        if b is not None:
            out = out + b[:, :4, None, None, None].float()
        fluid = geometry[:, :1] > 0.5
        solid_val = torch.full_like(out, -0.0)
        out = torch.where(fluid, out, solid_val)
        return {"phys_fields": out}


def _pfh_conditions():
    physical = dict(
        diameter_m=1.0, dt_phys_s=0.25, u0_m_s=1.0, dt_ctu=None,
        reynolds_number=None, viscosity_m2_s=None,
    )
    mask = dict(
        diameter_m=True, dt_phys_s=True, u0_m_s=True, dt_ctu=True,
        reynolds_number=False, viscosity_m2_s=False,
        text_prompt=False, action_schedule=False,
    )
    return {**physical, "known_mask": mask, "valid_mask": mask.copy()}


def _pfh_history_archive(shape: tuple[int, int, int] = (2, 3, 4)):
    geom = np.ones((2, *shape), dtype=np.float32)
    geom[:, 0, 0, 0] = [0.0, -2.0]
    obs = np.arange(4 * 4 * np.prod(shape), dtype=np.float32).reshape(4, 4, *shape) * 0.1 + 1.0
    obs[:, :, 0, 0, 0] = np.nan
    return dict(
        fields=obs,
        geometry=geom,
        axis_order="T,C,Z,Y,X",
        channels=["u", "v", "w", "p"],
        units=["m/s", "m/s", "m/s", "Pa"],
        geometry_channels=["fluid_mask", "sdf_over_d"],
        conditions_json=json.dumps(_pfh_conditions()),
        trajectory_id="observed",
        time_physical_s=np.arange(4, dtype=np.float32) * 0.25,
        time_nondim_ctu=np.arange(4, dtype=np.float32) * 0.25,
        step_indices=np.arange(0, 8, 2),
        spacing_zyx_m=np.array([0.1, 0.2, 0.3], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Part 1: forecast.py anchoring (forecast_window, forecast_fm_window, evaluate, predict)
# ---------------------------------------------------------------------------


def test_forecast_window_anchoring_opt_in_single_decode_and_validation():
    seg = _make_segment(n=10)
    shape = seg["geometry"].shape[1:]
    model = ModeResForecaster(4, history_length=4)
    with torch.no_grad():
        model.bias.fill_(0.0)
        model.lag_weights.zero_()

    # Legacy default (gamma=None): zero extra decodes.
    dec_raw = _OffsetDecoder(offset=0.5)
    raw = forecast_cli.forecast_window(model, dec_raw, seg, start=1, length=4, horizon=3, device="cpu")
    assert dec_raw.calls == 3
    assert raw.shape == (3, 4, *shape)

    # anchor_si has solid NaN (must be ignored inside solid cell) and fluid offset=0.
    origin_idx = 1 + 4 - 1  # index 4
    anchor_si = np.broadcast_to(seg["z_clean"][origin_idx], (4, *shape)).copy()
    anchor_si[:, 0, 0, 0] = np.nan

    observed_raw = []
    dec_anc = _OffsetDecoder(offset=0.5)
    anchored = forecast_cli.forecast_window(
        model,
        dec_anc,
        seg,
        start=1,
        length=4,
        horizon=3,
        device="cpu",
        observe_decoded=lambda _z, _b, f: observed_raw.append(f.copy()),
        anchor_si=anchor_si,
        anchor_residual_gamma=0.9,
    )
    # 3 horizon decodes + 1 origin decode = 4
    assert dec_anc.calls == 4
    # observe_decoded saw raw unanchored frames
    np.testing.assert_array_equal(np.stack(observed_raw), raw)

    mask_bool = seg["geometry"][0] > 0.5
    # Solid cell bits preserved identically (-0.0)
    np.testing.assert_array_equal(anchored[:, :, ~mask_bool].view(np.uint32), raw[:, :, ~mask_bool].view(np.uint32))
    # Fluid cells reduced by 0.9^lead * (decoded_origin - anchor_si) = 0.9^lead * 0.5
    # Note: decoded_origin has b[:, :4] = 0 and offset = 0.5, so decode_res = 0.5 everywhere in fluid.
    for lead in range(1, 4):
        expected_fluid = raw[lead - 1][:, mask_bool] - (0.9 ** lead) * 0.5
        np.testing.assert_allclose(anchored[lead - 1][:, mask_bool], expected_fluid, rtol=1e-6, atol=1e-6)

    # Validation errors
    with pytest.raises(ValueError, match="anchor_residual_gamma"):
        forecast_cli.forecast_window(model, dec_anc, seg, 1, 4, 2, "cpu", anchor_si=anchor_si, anchor_residual_gamma=1.1)
    with pytest.raises(ValueError, match="anchor_residual_gamma"):
        forecast_cli.forecast_window(model, dec_anc, seg, 1, 4, 2, "cpu", anchor_si=anchor_si, anchor_residual_gamma=True)
    with pytest.raises(ValueError, match="anchor_si"):
        forecast_cli.forecast_window(model, dec_anc, seg, 1, 4, 2, "cpu", anchor_si=None, anchor_residual_gamma=0.95)
    with pytest.raises(ValueError, match="decode_fields"):
        forecast_cli.forecast_window(
            model, dec_anc, seg, 1, 4, 2, "cpu", decode_fields=False, anchor_si=anchor_si, anchor_residual_gamma=0.95
        )


def test_forecast_fm_window_anchoring_applies_to_ensemble_mean_after_observe_decoded():
    seg = _make_segment(n=10)
    shape = seg["geometry"].shape[1:]
    fm = FlowMatchingForecaster(4, history_length=4, width=8, num_heads=2, source_sigma=0.01, ode_steps=2)
    seeds = (9100, 9101)

    dec_raw = _OffsetDecoder(offset=0.4)
    raw = forecast_cli.forecast_fm_window(fm, dec_raw, seg, origin=5, history=4, horizon=3, device="cpu", seeds=seeds)
    assert dec_raw.calls == len(seeds) * 3

    anchor_si = np.broadcast_to(seg["z_clean"][5], (4, *shape)).copy()
    anchor_si[:, 0, 0, 0] = np.nan

    per_member_seen = []
    dec_anc = _OffsetDecoder(offset=0.4)
    anchored = forecast_cli.forecast_fm_window(
        fm,
        dec_anc,
        seg,
        origin=5,
        history=4,
        horizon=3,
        device="cpu",
        seeds=seeds,
        observe_decoded=lambda _z, _b, f: per_member_seen.append(f.copy()),
        anchor_si=anchor_si,
        anchor_residual_gamma=0.95,
    )
    assert dec_anc.calls == len(seeds) * 3 + 1
    # Unanchored ensemble mean from observe_decoded matches raw
    unanchored_from_obs = np.stack(per_member_seen).reshape(len(seeds), 3, 4, *shape).mean(axis=0)
    np.testing.assert_allclose(unanchored_from_obs, raw, rtol=1e-6, atol=1e-6)

    mask_bool = seg["geometry"][0] > 0.5
    np.testing.assert_array_equal(anchored[:, :, ~mask_bool].view(np.uint32), raw[:, :, ~mask_bool].view(np.uint32))
    for lead in range(1, 4):
        expected = raw[lead - 1][:, mask_bool] - (0.95 ** lead) * 0.4
        np.testing.assert_allclose(anchored[lead - 1][:, mask_bool], expected, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="anchor_si"):
        forecast_cli.forecast_fm_window(fm, dec_anc, seg, 5, 4, 2, "cpu", seeds, anchor_residual_gamma=0.95)
    with pytest.raises(ValueError, match="decode_fields"):
        forecast_cli.forecast_fm_window(
            fm, dec_anc, seg, 5, 4, 2, "cpu", seeds, decode_fields=False, anchor_si=anchor_si, anchor_residual_gamma=0.95
        )


def test_evaluate_anchoring_preserves_legacy_calls_and_anchors_both_latent_methods():
    n = 50
    z = torch.arange(n, dtype=torch.float32).reshape(n, 1, 1, 1, 1).expand(n, 1, 1, 1, 1).clone()
    b = torch.arange(6 * n, dtype=torch.float32).reshape(n, 6)
    segment = {
        "trajectory_id": "run",
        "ancestor_id": "ancestor",
        "step_indices": list(range(100, 100 + n)),
        "z_clean": z.numpy(),
        "b": b.numpy(),
        "geometry": np.ones((2, 1, 1, 1), dtype=np.float32),
        "spacing_star": (1, 1, 1),
        "conditions": {"dt_ctu": 1.0},
        "time_nondim_ctu": list(range(n)),
        "time_physical_s": list(range(n)),
    }

    class ValidationCache:
        def sequences(self, split):
            assert split == "val"
            yield segment

        def targets_si(self, seg, directory, indices):
            return np.broadcast_to(z.numpy()[indices], (len(indices), 4, 1, 1, 1))

    class ConstantOffsetDecoder:
        def __init__(self, offset):
            self.offset = offset
            self.calls = 0

        def decode(self, frame, geometry, **kwargs):
            self.calls += 1
            return {"phys_fields": frame.expand(-1, 4, -1, -1, -1) + self.offset}

    model = ModeResForecaster(1, history_length=4)

    dec_legacy = ConstantOffsetDecoder(offset=2.0)
    rows_legacy = forecast_cli.evaluate(
        ValidationCache(), None, model, dec_legacy, 4, 10, "cpu", None, split="val", origin_stride=10
    )
    assert dec_legacy.calls == 80

    dec_anc = ConstantOffsetDecoder(offset=2.0)
    rows_anc = forecast_cli.evaluate(
        ValidationCache(),
        None,
        model,
        dec_anc,
        4,
        10,
        "cpu",
        None,
        split="val",
        origin_stride=10,
        anchor_residual_gamma=1.0,
    )
    # 4 origins -> 4 extra origin decodes = 84
    assert dec_anc.calls == 84
    for r_leg, r_anc in zip(rows_legacy, rows_anc, strict=True):
        # persistence unchanged
        assert r_anc["scores"]["persistence"] == r_leg["scores"]["persistence"]
        # delta_z predicts exact z, so raw had offset=2.0 error and gamma=1.0 cancels it to 0.0!
        assert r_leg["scores"]["delta_z"]["pressure_rmse_pa"] == pytest.approx(2.0)
        assert r_anc["scores"]["delta_z"]["pressure_rmse_pa"] == pytest.approx(0.0, abs=1e-6)
        # mode_res predicts origin z (lead off by row["lead_steps"]), raw error was |2.0 - lead|; anchored removes +2.0
        assert r_anc["scores"]["mode_res"]["pressure_rmse_pa"] == pytest.approx(float(r_anc["lead_steps"]), abs=1e-5)

    with pytest.raises(ValueError, match="anchor_residual_gamma"):
        forecast_cli.evaluate(
            ValidationCache(), None, model, dec_legacy, 4, 10, "cpu", None,
            split="val", origin_stride=10, anchor_residual_gamma=-0.1,
        )


@pytest.mark.parametrize("bad_gamma", ["-0.1", "1.1", "nan", "inf"])
def test_forecast_predict_cli_rejects_invalid_anchor_gamma_and_missing_dataset_dir(tmp_path, bad_gamma):
    base = [
        "predict",
        "--cache-manifest", str(tmp_path / "manifest.json"),
        "--model", str(tmp_path / "model.pt"),
        "--output", str(tmp_path / "out.npz"),
    ]
    with pytest.raises(SystemExit) as exc:
        forecast_cli.main([*base, "--dataset-dir", str(tmp_path), "--anchor-residual-gamma", bad_gamma])
    assert exc.value.code == 2

    # Missing --dataset-dir when --anchor-residual-gamma is provided
    with pytest.raises(SystemExit) as exc_missing:
        forecast_cli.main([*base, "--anchor-residual-gamma", "0.95"])
    assert exc_missing.value.code == 2


def test_forecast_predict_cli_anchoring_both_models_and_sampling_keys(tmp_path, monkeypatch):
    seg = _make_segment(n=8)
    shape = seg["geometry"].shape[1:]
    manifest = tmp_path / "cache_manifest.json"
    manifest.write_text("{}")
    digest = forecast_cli.sha256_file(manifest)

    det_path = tmp_path / "det.pt"
    det_model = ModeResForecaster(4, history_length=4)
    save_forecaster(det_model, det_path, metadata={"history_length": 4, "cache_manifest_sha256": digest})

    fm_path = tmp_path / "fm.pt"
    fm_model = FlowMatchingForecaster(4, history_length=4, width=8, num_heads=2, source_sigma=0.01, ode_steps=2)
    save_flow_matching(
        fm_model,
        fm_path,
        metadata={
            "history_length": 4,
            "cache_manifest_sha256": digest,
            "member_seeds": (9100, 9101),
            "ode_steps": 2,
            "source_sigma": 0.01,
        },
    )

    origin = len(seg["step_indices"]) - 1
    anchor_obs = np.broadcast_to(seg["z_clean"][origin], (4, *shape)).copy()
    anchor_obs[:, 0, 0, 0] = np.nan
    targets_calls = []

    class FakeCache:
        def load_model(self, device):
            return _OffsetDecoder(offset=0.5)

        def sequences(self, split):
            yield seg

        def targets_si(self, segment, dataset_dir, frame_indices):
            targets_calls.append((dataset_dir, list(frame_indices)))
            assert frame_indices == [origin]
            return anchor_obs[None]

    monkeypatch.setattr(forecast_cli, "load_latent_cache", lambda *a, **kw: FakeCache())

    # Direct predict() check: missing dataset_dir raises ValueError
    with pytest.raises(ValueError, match="dataset-dir"):
        forecast_cli.predict(
            SimpleNamespace(
                heldout_cache_manifest=None, cache_manifest=manifest, dataset_dir=None,
                model=det_path, flow_matching=False, increment_factor=None, member_seed=None,
                split="test", trajectory=None, origin_step=None, output=tmp_path / "err.npz",
                horizon=2, anchor_residual_gamma=0.95,
            ),
            torch.device("cpu"),
        )

    for is_fm, m_path, tag in ((False, det_path, "det"), (True, fm_path, "fm")):
        fm_flag = ["--flow-matching"] if is_fm else []
        raw_out = tmp_path / f"{tag}_raw.npz"
        anc_out = tmp_path / f"{tag}_anc.npz"
        common = ["--cache-manifest", str(manifest), "--model", str(m_path), "--horizon", "3", *fm_flag]

        forecast_cli.main(["predict", *common, "--output", str(raw_out)])
        assert targets_calls == []
        forecast_cli.main([
            "predict", *common, "--dataset-dir", str(tmp_path),
            "--anchor-residual-gamma", "0.95", "--output", str(anc_out),
        ])
        assert len(targets_calls) == 1
        targets_calls.clear()

        with np.load(raw_out) as r, np.load(anc_out) as a:
            assert "anchor_residual_gamma" not in r.files
            assert "anchor_residual_lead_weights" not in r.files
            assert a["anchor_residual_gamma"].item() == pytest.approx(0.95)
            np.testing.assert_allclose(a["anchor_residual_lead_weights"], [0.95, 0.95 ** 2, 0.95 ** 3])
            mask_bool = seg["geometry"][0] > 0.5
            for lead in range(1, 4):
                np.testing.assert_allclose(
                    a["fields"][lead - 1][:, mask_bool],
                    r["fields"][lead - 1][:, mask_bool] - (0.95 ** lead) * 0.5,
                    rtol=1e-6, atol=1e-6,
                )


# ---------------------------------------------------------------------------
# Part 2: predict_from_history.py encode_history & --anchor-residual-gamma
# ---------------------------------------------------------------------------


def test_encode_history_return_decode_residual_single_decode_and_solid_nan(tmp_path):
    data = _pfh_history_archive()
    path = tmp_path / "history.npz"
    np.savez(path, **data)

    class TrackingCodec:
        def __init__(self):
            self.decode_calls = 0

        def encode(self, field, geometry):
            return field

        def decode(self, z, geometry, *, b, spacing_zyx):
            self.decode_calls += 1
            scales = b[:, [4, 4, 4, 5], None, None, None]
            restored = z * scales + b[:, :4, None, None, None]
            return {"phys_fields": 0.5 * restored * geometry[:, :1]}

    contract = dict(
        normalization={"scale_floor_uvw": 1e-6, "scale_floor_p": 1e-6},
        normalizer_version=SI_NORMALIZER_VERSION,
        latent_shape=[4, 2, 3, 4],
    )

    # 1. return_decode_residual=False, residual_shell=None -> 0 decodes, None
    seg0 = pfh_cli.load_history(path, 4, (2, 3, 4))
    c0 = TrackingCodec()
    assert pfh_cli.encode_history(c0, contract, seg0, torch.device("cpu")) is None
    assert c0.decode_calls == 0

    # 2. return_decode_residual=True, residual_shell=None -> 1 decode, decode_res
    seg1 = pfh_cli.load_history(path, 4, (2, 3, 4))
    c1 = TrackingCodec()
    decode_res = pfh_cli.encode_history(c1, contract, seg1, torch.device("cpu"), return_decode_residual=True)
    assert c1.decode_calls == 1
    assert decode_res.shape == (4, 2, 3, 4) and decode_res.dtype == np.float32
    assert np.isfinite(decode_res).all()
    fluid_mask = data["geometry"][0] > 0.5
    np.testing.assert_array_equal(decode_res[:, ~fluid_mask], 0.0)
    # Reconstructed was 0.5 * last_frame on fluid cells, so decode_res = -0.5 * last_frame
    np.testing.assert_allclose(decode_res[:, fluid_mask], -0.5 * data["fields"][-1][:, fluid_mask], rtol=1e-5, atol=1e-5)

    # 3. Both residual_shell and return_decode_residual=True -> STILL 1 decode!
    seg2 = pfh_cli.load_history(path, 4, (2, 3, 4))
    c2 = TrackingCodec()
    shell = first_fluid_shell_mask(data["geometry"][0])
    res_tuple = pfh_cli.encode_history(
        c2, contract, seg2, torch.device("cpu"), residual_shell=shell, return_decode_residual=True
    )
    assert c2.decode_calls == 1
    assert isinstance(res_tuple, tuple) and len(res_tuple) == 2
    shell_res, d_res = res_tuple
    np.testing.assert_allclose(d_res, decode_res, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(shell_res, 0.5 * data["fields"][-1, :3][:, shell], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("extra", [
    ["--anchor-residual-gamma", "-0.1"],
    ["--anchor-residual-gamma", "1.1"],
    ["--anchor-residual-gamma", "nan"],
    ["--anchor-residual-gamma", "inf"],
    ["--anchor-residual-gamma", "0.95", "--latent-only"],
    ["--anchor-residual-gamma", "0.95", "--origin-residual", "shell-velocity"],
])
def test_predict_from_history_rejects_invalid_anchor_residual_gamma(extra):
    base = ["--history", "h.npz", "--model", "m.pt", "--cache-manifest", "c.json", "--output", "o.npz"]
    with pytest.raises(SystemExit) as exc:
        pfh_cli.main([*base, *extra])
    assert exc.value.code == 2


def test_predict_from_history_anchor_residual_gamma_det_fm_probe_and_si_blend(tmp_path, monkeypatch):
    data = _pfh_history_archive()
    history_path = tmp_path / "history.npz"
    np.savez(history_path, **data)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    digest = pfh_cli.sha256_file(manifest)

    det_path = tmp_path / "det.pt"
    det_model = ConditionedForecaster(4, width=8, num_heads=2, increment_factor=0.75)
    save_forecaster(det_model, det_path, metadata={"history_length": 4, "cache_manifest_sha256": digest})

    fm_path = tmp_path / "fm.pt"
    fm_model = FlowMatchingForecaster(4, history_length=4, width=8, num_heads=2, source_sigma=0.01, ode_steps=2)
    save_flow_matching(
        fm_model,
        fm_path,
        metadata={
            "history_length": 4,
            "cache_manifest_sha256": digest,
            "member_seeds": (9100, 9101),
            "ode_steps": 2,
            "source_sigma": 0.01,
        },
    )

    class HalfCodec:
        def __init__(self):
            self.decode_calls = 0
            self.probe = LatentPhysicsProbe(4, hidden_dim=8, spectrum_bins=3)

        def encode(self, norm, geometry):
            return norm

        def decode(self, z, geometry, *, b, spacing_zyx):
            self.decode_calls += 1
            scales = b[:, [4, 4, 4, 5], None, None, None]
            restored = z * scales + b[:, :4, None, None, None]
            return {"phys_fields": 0.5 * restored * geometry[:, :1]}

    codec = HalfCodec()
    shape = data["fields"].shape[2:]
    contract = dict(
        normalization={"scale_floor_uvw": 1e-6, "scale_floor_p": 1e-6},
        normalizer_version=SI_NORMALIZER_VERSION,
        latent_shape=[4, *shape],
        spatial_shape_zyx=shape,
    )
    monkeypatch.setattr(pfh_cli, "load_encoder", lambda *a: (codec, contract, "fixture", tmp_path / "codec.pt"))

    fluid_mask = data["geometry"][0] > 0.5
    # Expected decode_res = reconstructed - last_obs = -0.5 * last_obs on fluid cells
    expected_res = np.zeros((4, *shape), dtype=np.float32)
    expected_res[:, fluid_mask] = -0.5 * data["fields"][-1][:, fluid_mask]

    # 1. Deterministic + --latent-probe
    det_raw = tmp_path / "det_raw.npz"
    det_anc = tmp_path / "det_anc.npz"
    det_common = ["--history", str(history_path), "--model", str(det_path), "--cache-manifest", str(manifest), "--horizon", "3", "--latent-probe"]

    codec.decode_calls = 0
    pfh_cli.main([*det_common, "--output", str(det_raw)])
    assert codec.decode_calls == 3

    codec.decode_calls = 0
    pfh_cli.main([*det_common, "--anchor-residual-gamma", "0.95", "--output", str(det_anc)])
    # 1 origin decode + 3 horizon decodes (no double decode!)
    assert codec.decode_calls == 4

    with np.load(det_raw) as r, np.load(det_anc) as a:
        assert "anchor_residual_gamma" not in r.files
        assert "anchor_residual_lead_weights" not in r.files
        assert a["anchor_residual_gamma"].item() == pytest.approx(0.95)
        np.testing.assert_allclose(a["anchor_residual_lead_weights"], [0.95, 0.95 ** 2, 0.95 ** 3])
        # --latent-probe decoded_b stays on raw decoded fields
        np.testing.assert_array_equal(a["decoded_b"], r["decoded_b"])
        np.testing.assert_array_equal(r["forecast_field_b"], r["decoded_b"])
        assert not np.array_equal(a["forecast_field_b"], a["decoded_b"])
        # Solid cells preserved bit-for-bit
        np.testing.assert_array_equal(a["fields"][:, :, ~fluid_mask].view(np.uint32), r["fields"][:, :, ~fluid_mask].view(np.uint32))
        for lead in range(1, 4):
            expected_field = apply_decode_residual_anchoring(
                r["fields"][lead - 1], expected_res, lead, 0.95, fluid_mask=fluid_mask
            )
            np.testing.assert_allclose(a["fields"][lead - 1], expected_field, rtol=1e-5, atol=1e-5)

    # 2. Deterministic interaction with --si-model-weight (anchoring FIRST, then mix_si_linear)
    previous, latest = data["fields"][-2:].astype(np.float64)
    with np.load(det_anc) as a:
        anchored_fields = a["fields"]
    for w in (0.0, 0.25, 1.0):
        blend_out = tmp_path / f"blend_{w}.npz"
        pfh_cli.main([
            "--history", str(history_path), "--model", str(det_path), "--cache-manifest", str(manifest),
            "--horizon", "3", "--anchor-residual-gamma", "0.95", "--si-model-weight", str(w),
            "--output", str(blend_out),
        ])
        with np.load(blend_out) as b:
            assert b["anchor_residual_gamma"].item() == pytest.approx(0.95)
            assert b["si_model_weight"].item() == pytest.approx(w)
            assert "forecast_field_b" not in b.files
            for lead in range(1, 4):
                linear = latest[:, fluid_mask] + lead * (latest[:, fluid_mask] - previous[:, fluid_mask])
                expected_blend = (1.0 - w) * linear + w * anchored_fields[lead - 1][:, fluid_mask].astype(np.float64)
                np.testing.assert_allclose(b["fields"][lead - 1][:, fluid_mask], expected_blend.astype(np.float32), rtol=1e-5, atol=1e-5)

    # 3. Flow-matching + --latent-probe + --anchor-residual-gamma
    fm_raw = tmp_path / "fm_raw.npz"
    fm_anc = tmp_path / "fm_anc.npz"
    fm_common = [
        "--history", str(history_path), "--model", str(fm_path), "--cache-manifest", str(manifest),
        "--horizon", "3", "--flow-matching", "--latent-probe",
    ]
    codec.decode_calls = 0
    pfh_cli.main([*fm_common, "--output", str(fm_raw)])
    assert codec.decode_calls == 2 * 3

    codec.decode_calls = 0
    pfh_cli.main([*fm_common, "--anchor-residual-gamma", "0.95", "--output", str(fm_anc)])
    assert codec.decode_calls == 2 * 3 + 1

    with np.load(fm_raw) as r, np.load(fm_anc) as a:
        assert "anchor_residual_gamma" not in r.files
        assert a["anchor_residual_gamma"].item() == pytest.approx(0.95)
        np.testing.assert_allclose(a["anchor_residual_lead_weights"], [0.95, 0.95 ** 2, 0.95 ** 3])
        np.testing.assert_array_equal(a["decoded_b"], r["decoded_b"])
        for bundle in (a, r):
            assert bundle["b_components"].tolist() == ["mu_u", "mu_v", "mu_w", "mu_p", "sigma_uvw", "sigma_p"]
            assert bundle["b_units"].tolist() == ["m/s", "m/s", "m/s", "Pa", "m/s", "Pa"]
            assert bundle["forecast_field_b_layout"].item() == "lead,feature"
            expected_stats = np.stack([Flow3DNormalizer().fit_frame(frame, fluid_mask).as_array()
                                       for frame in bundle["fields"]])
            np.testing.assert_array_equal(bundle["forecast_field_b"], expected_stats)
            assert bundle["decoded_b"].shape == (2, 3, 6)
        # Positive member noise makes the velocity spread of the mean smaller than the mean member spread.
        assert (r["forecast_field_b"][:, 4] < r["decoded_b"][:, :, 4].mean(axis=0)).any()
        np.testing.assert_array_equal(a["fields"][:, :, ~fluid_mask].view(np.uint32), r["fields"][:, :, ~fluid_mask].view(np.uint32))
        for lead in range(1, 4):
            expected_field = apply_decode_residual_anchoring(
                r["fields"][lead - 1], expected_res, lead, 0.95, fluid_mask=fluid_mask
            )
            np.testing.assert_allclose(a["fields"][lead - 1], expected_field, rtol=1e-5, atol=1e-5)

    fm_latent_only = tmp_path / "fm_latent.npz"
    codec.decode_calls = 0
    pfh_cli.main([*fm_common, "--latent-only", "--output", str(fm_latent_only)])
    assert codec.decode_calls == 0
    with np.load(fm_latent_only) as fast, np.load(fm_raw) as full:
        assert {"forecast_field_b", "fields", "decoded_b"}.isdisjoint(fast.files)
        np.testing.assert_array_equal(fast["predicted_b"], full["predicted_b"])


# ---------------------------------------------------------------------------
# Part 3: R3 Condition-Wiring & Gradient-Flow Probes
# ---------------------------------------------------------------------------


def _make_probe_conditions(*, re=40_000.0, u0=0.2, dt_phys=0.15, dt_ctu=0.1, text="cylinder wake Re=40000", action=None):
    mask = {
        "reynolds_number": True,
        "u0_m_s": True,
        "diameter_m": True,
        "viscosity_m2_s": True,
        "dt_phys_s": True,
        "dt_ctu": True,
        "text_prompt": True,
        "action_schedule": action is not None,
    }
    row = {
        "reynolds_number": re,
        "u0_m_s": u0,
        "diameter_m": 0.3,
        "viscosity_m2_s": u0 * 0.3 / re,
        "dt_phys_s": dt_phys,
        "dt_ctu": dt_ctu,
        "text_prompt": text,
        "known_mask": dict(mask),
        "valid_mask": dict(mask),
        "action_schedule": [] if action is None else list(action["values"]),
        "extra_metadata": {} if action is None else dict(action["extra_metadata"]),
    }
    return row


def _seed_clip_features(encoder: ConditionEncoder, prompts: tuple[str, ...]):
    gen = torch.Generator().manual_seed(123)
    for idx, prompt in enumerate(prompts):
        vec = torch.randn(512, generator=gen)
        # Ensure distinct directions across prompts
        vec[idx % 512] += 5.0
        encoder.clip_prompts.features[prompt] = torch.nn.functional.normalize(vec, dim=0)


def test_r3_gradient_flow_across_active_slots_condition_encoder_clean_query_and_fm():
    torch.manual_seed(7)
    fm = FlowMatchingForecaster(
        4,
        history_length=4,
        width=16,
        num_heads=2,
        source_sigma=0.015,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.0,
    )
    _seed_clip_features(fm.conditions, ("cylinder wake Re=40000", "cylinder wake Re=500000"))

    action = {
        "values": [0.0, 2.5],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "cylinder_omega",
            "action_unit": "rad/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": [0.0, 0.15],
            "action_direction_xyz": [0.0, 0.0, 1.0],
            "action_frequency_hz": 1.0,
        },
    }
    conds = [
        _make_probe_conditions(re=40_000.0, action=action),
        _make_probe_conditions(re=500_000.0, text="cylinder wake Re=500000", action=action),
    ]
    z = torch.randn(2, 4, 4, 1, 2, 2)
    b = torch.rand(2, 4, 6) + 0.5
    origins = [0.0, 0.0]

    # 1. FlowMatchingForecaster gradient flow (including all 5 condition slots + dynamics condition_in & slot_embedding)
    # At init, background_rate[-1].weight is zero-initialized, so step 1 populates background_rate[-1].weight;
    # after 1 optimizer step, background_condition also receives non-zero gradients.
    opt = torch.optim.SGD(fm.parameters(), lr=0.1)
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        ctx = fm.context(z, b, conds, origins, lead=1)
        state = ctx.last + 0.01 * torch.randn_like(ctx.last)
        tau = torch.tensor([0.3, 0.7])
        vel = fm.velocity(ctx, state, tau)
        loss = vel.square().mean() + ctx.next_b.square().mean()
        loss.backward()
        if step_idx == 0:
            assert fm.dynamics.background_rate[-1].weight.grad is not None
            assert fm.dynamics.background_rate[-1].weight.grad.abs().sum() > 0
            opt.step()

    for slot_idx in range(5):
        w_grad = fm.conditions.projections[slot_idx].weight.grad
        assert w_grad is not None and torch.isfinite(w_grad).all() and w_grad.abs().sum() > 0, (
            f"ConditionEncoder slot {slot_idx} received zero gradient"
        )
    for name, param in (
        ("dynamics.condition_in", fm.dynamics.condition_in.weight),
        ("dynamics.slot_embedding", fm.dynamics.slot_embedding),
        ("history_clock", fm.history_clock.weight),
        ("background_condition", fm.background_condition.weight),
        ("dynamics.memory_kv", fm.dynamics.memory_kv[1].weight),
        ("dynamics.query", fm.dynamics.query[1].weight),
        ("dynamics.cross_out", fm.dynamics.cross_out.weight),
        ("dynamics.latent_rate", fm.dynamics.latent_rate[1].weight),
        ("dynamics.background_rate", fm.dynamics.background_rate[-1].weight),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, (
            f"{name} received zero gradient"
        )

    # 2. Direct ConditionEncoder -> CleanQueryModeRes gradient flow across all 5 active slots
    enc = ConditionEncoder(dim=16, anti_shortcut=True)
    cq = CleanQueryModeRes(channels=4, history_length=4, width=16, num_heads=2, condition_dim=16)
    with torch.no_grad():
        cq.latent_rate[-1].weight.normal_(std=0.05)
        cq.background_rate[-1].weight.normal_(std=0.05)
    tokens = enc(conds, z, b, origin_times_s=origins, target_times_s=[0.15, 0.15])
    next_z, next_b = cq(z, b, tokens, torch.tensor([0.1, 0.1]))
    (next_z.square().mean() + next_b.square().mean()).backward()
    for slot_idx in range(5):
        g = enc.projections[slot_idx].weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert cq.condition_in.weight.grad is not None and cq.condition_in.weight.grad.abs().sum() > 0
    assert cq.slot_embedding.grad is not None and cq.slot_embedding.grad.abs().sum() > 0


def test_r3_u0_only_invariance_and_independent_condition_intervention_sensitivity():
    torch.manual_seed(17)
    fm = FlowMatchingForecaster(
        4,
        history_length=4,
        width=16,
        num_heads=2,
        source_sigma=0.015,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.0,
    ).eval()
    _seed_clip_features(fm.conditions, ("cylinder wake Re=40000", "cylinder wake Re=500000"))
    # Give background_rate[-1] small non-zero weights (as after training) so next_b wiring sensitivity is also probed.
    with torch.no_grad():
        fm.dynamics.background_rate[-1].weight.normal_(std=0.05)
        fm.dynamics.delta_b_proj.weight.normal_(std=0.05)

    z = torch.randn(1, 4, 4, 1, 2, 3)
    b = torch.rand(1, 4, 6) + 0.5
    base_cond = _make_probe_conditions(re=40_000.0, u0=0.2, dt_phys=0.15, dt_ctu=0.1, text="cylinder wake Re=40000")
    state = z[:, -1] + 0.01 * torch.randn_like(z[:, -1])
    tau = torch.tensor([0.5])

    def eval_probe(cond):
        with torch.no_grad():
            tok = fm.conditions([cond], z, b, origin_times_s=[0.0], target_times_s=[cond["dt_phys_s"]])
            ctx = fm.context(z, b, [cond], [0.0], lead=1)
            vel = fm.velocity(ctx, state, tau)
            return tok[0], vel[0], ctx.next_b[0]

    base_tok, base_vel, base_nb = eval_probe(base_cond)

    # 1. u0_only (*10, holding Re, dt_ctu, dt_phys_s, diameter_m, text fixed) -> strictly invariant under anti_shortcut=True
    u0_cond = {**base_cond, "u0_m_s": 2.0, "viscosity_m2_s": 2.0 * 0.3 / 40_000.0}
    u0_tok, u0_vel, u0_nb = eval_probe(u0_cond)
    torch.testing.assert_close(u0_tok, base_tok, rtol=0.0, atol=0.0)
    torch.testing.assert_close(u0_vel, base_vel, rtol=0.0, atol=0.0)
    torch.testing.assert_close(u0_nb, base_nb, rtol=0.0, atol=0.0)

    # Contrast: anti_shortcut=False DOES expose raw u0_m_s on slot 1
    enc_collinear = ConditionEncoder(dim=16, anti_shortcut=False).eval()
    col_base = enc_collinear([base_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])
    col_u0 = enc_collinear([u0_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])
    assert (col_u0[0, 1] - col_base[0, 1]).abs().sum() > 0

    # 2. Re_only (40k -> 500k) -> slot 1 changes, velocity & next_b change
    re_cond = {**base_cond, "reynolds_number": 500_000.0, "viscosity_m2_s": 0.2 * 0.3 / 500_000.0}
    re_tok, re_vel, re_nb = eval_probe(re_cond)
    assert (re_tok[1] - base_tok[1]).norm() > 0
    assert (re_vel - base_vel).pow(2).mean().sqrt() > 0
    assert (re_nb - base_nb).abs().max() > 0

    # 3. dt_ctu_only (0.1 -> 0.5) -> slot 1 & slot 2 change, velocity & next_b change
    dt_cond = {**base_cond, "dt_ctu": 0.5}
    dt_tok, dt_vel, dt_nb = eval_probe(dt_cond)
    assert (dt_tok[1] - base_tok[1]).norm() > 0
    assert (dt_tok[2] - base_tok[2]).norm() > 0
    assert (dt_vel - base_vel).pow(2).mean().sqrt() > 0
    assert (dt_nb - base_nb).abs().max() > 0

    # 4. text_only (40k -> 500k) -> slot 0 changes, velocity & next_b change
    txt_cond = {**base_cond, "text_prompt": "cylinder wake Re=500000"}
    txt_tok, txt_vel, txt_nb = eval_probe(txt_cond)
    assert (txt_tok[0] - base_tok[0]).norm() > 0
    assert (txt_vel - base_vel).pow(2).mean().sqrt() > 0
    assert (txt_nb - base_nb).abs().max() > 0

    # 5. action (2.5 rad/s at target time) -> slot 3 changes, velocity & next_b change
    act_cond = _make_probe_conditions(
        re=40_000.0,
        u0=0.2,
        dt_phys=0.15,
        dt_ctu=0.1,
        text="cylinder wake Re=40000",
        action={
            "values": [0.0, 2.5],
            "extra_metadata": {
                "exogenous": True,
                "action_channel": "cylinder_omega",
                "action_unit": "rad/s",
                "action_known_at_time_s": 0.0,
                "action_times_s": [0.0, 0.15],
                "action_direction_xyz": [0.0, 0.0, 1.0],
                "action_frequency_hz": 1.0,
            },
        },
    )
    act_tok, act_vel, act_nb = eval_probe(act_cond)
    assert (act_tok[3] - base_tok[3]).norm() > 0
    assert (act_vel - base_vel).pow(2).mean().sqrt() > 0
    assert (act_nb - base_nb).abs().max() > 0

    # 6. CleanQueryModeRes sensitivity across Re, dt_ctu, text, and action interventions
    cq = CleanQueryModeRes(channels=4, history_length=4, width=16, num_heads=2, condition_dim=16).eval()
    with torch.no_grad():
        cq.latent_rate[-1].weight.normal_(std=0.05)
        cq.background_rate[-1].weight.normal_(std=0.05)

    def eval_cq(tok, dt_ctu):
        with torch.no_grad():
            return cq(z, b, tok[None], torch.tensor([dt_ctu]))

    # Note: fm.conditions has dim=256, so use ConditionEncoder(dim=16) for cq
    enc16 = ConditionEncoder(dim=16, anti_shortcut=True).eval()
    t_base = enc16([base_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]
    t_u0 = enc16([u0_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]
    t_re = enc16([re_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]
    t_dt = enc16([dt_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]
    t_txt = enc16([txt_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]
    t_act = enc16([act_cond], z, b, origin_times_s=[0.0], target_times_s=[0.15])[0]

    cq_base_z, cq_base_b = eval_cq(t_base, 0.1)
    cq_u0_z, cq_u0_b = eval_cq(t_u0, 0.1)
    torch.testing.assert_close(cq_u0_z, cq_base_z, rtol=0.0, atol=0.0)
    torch.testing.assert_close(cq_u0_b, cq_base_b, rtol=0.0, atol=0.0)
    for label, tok_i, dt_i in (("Re", t_re, 0.1), ("dt_ctu", t_dt, 0.5), ("text", t_txt, 0.1), ("action", t_act, 0.1)):
        nz, nb = eval_cq(tok_i, dt_i)
        assert (nz - cq_base_z).abs().max() > 0, f"CleanQueryModeRes next_z insensitive to {label}"
        if label == "dt_ctu":
            assert (nb - cq_base_b).abs().max() > 0, "CleanQueryModeRes next_b insensitive to dt_ctu"
