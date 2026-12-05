"""P0 contract tests for Stage 2 FlowMatching clock cap, serialization, and CLI cache manifests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli import forecast as forecast_cli
from flow3d.cli import predict_from_history as pfh_cli
from flow3d.data.normalization import SI_NORMALIZER_VERSION
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from stage1.io.checkpoint import CheckpointIntegrityError, CheckpointManager, sha256_file, sha256_json


def _conditions(*, with_action: bool = False) -> dict:
    physical = {
        "reynolds_number": 300000.0,
        "u0_m_s": 1.0,
        "diameter_m": 1.0,
        "viscosity_m2_s": 1.0 / 300000.0,
        "dt_phys_s": 0.05,
        "dt_ctu": 0.05,
    }
    known = {k: True for k in physical}
    known["text_prompt"] = False
    known["action_schedule"] = with_action
    row = {**physical, "known_mask": known, "valid_mask": known.copy()}
    if with_action:
        row["action_schedule"] = [0.1 * i for i in range(12)]
        row["extra_metadata"] = {
            "exogenous": True,
            "action_channel": "inlet_speed",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": [0.05 * i for i in range(12)],
        }
    return row


def _make_frozen_codec(directory: Path, *, spatial_shape=(8, 8, 8), latent_channels=8):
    cfg = {
        "encoder": {"latent_channels": latent_channels, "base_channels": 4, "gn_groups": 1},
        "latent_norm": {"num_groups": 1},
        "spatial_transformer": {"num_heads": 2, "mlp_dim": 16},
        "normalizer_version": SI_NORMALIZER_VERSION,
        "head": {"type": "head_a"},
    }
    model = Flow3DStage1Autoencoder.from_config(cfg).eval()
    original_sha = "a" * 64
    contract = {
        "schema_version": 1,
        "latent_layout": "B,T,C,Z,Y,X",
        "latent_shape": [latent_channels, *(n // 8 for n in spatial_shape)],
        "spatial_shape_zyx": list(spatial_shape),
        "normalizer_version": SI_NORMALIZER_VERSION,
        "normalization": {"scale_floor_uvw": 1e-6, "scale_floor_p": 1e-6},
        "dataset_manifest_sha256": "b" * 64,
        "original_checkpoint_sha256": original_sha,
        "weight_source": "raw",
    }
    manager = CheckpointManager(directory, model_name="dcae3d_test_frozen", contract=contract)
    ckpt_path = manager.save_checkpoint(
        epoch=1,
        global_step=1,
        model=model,
        optimizer=None,
        config=cfg,
        metrics={"val_loss": 0.1},
        include_rng=False,
    )
    return manager, ckpt_path, sha256_file(ckpt_path), contract, original_sha


def _make_history_npz(path: Path, *, spatial_shape=(8, 8, 8), history_length=4):
    geom = np.ones((2, *spatial_shape), dtype=np.float32)
    geom[0, 0, 0, 0] = 0.0
    geom[1, 0, 0, 0] = -1.0
    rng = np.random.default_rng(7)
    fields = rng.normal(loc=1.0, scale=0.2, size=(history_length, 4, *spatial_shape)).astype(np.float32)
    fields[:, :, 0, 0, 0] = np.nan
    np.savez(
        path,
        fields=fields,
        geometry=geom,
        axis_order="T,C,Z,Y,X",
        channels=["u", "v", "w", "p"],
        units=["m/s", "m/s", "m/s", "Pa"],
        geometry_channels=["fluid_mask", "sdf_over_d"],
        conditions_json=json.dumps(_conditions()),
        trajectory_id="stage2_obs",
        time_physical_s=(np.arange(history_length, dtype=np.float32) * 0.05),
        time_nondim_ctu=(np.arange(history_length, dtype=np.float32) * 0.05),
        step_indices=np.arange(1, history_length + 1, dtype=np.int64),
        spacing_zyx_m=np.array([0.1, 0.1, 0.1], dtype=np.float32),
    )


def test_rollout_member_parity_with_external_clock_cap_hook_and_secant_off():
    torch.manual_seed(101)
    model_cap = FlowMatchingForecaster(
        8,
        history_length=4,
        width=12,
        num_heads=2,
        source_sigma=0.05,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        history_clock_cap=2,
    ).eval()
    model_uncapped = FlowMatchingForecaster(
        8,
        history_length=4,
        width=12,
        num_heads=2,
        source_sigma=0.05,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        history_clock_cap=None,
    ).eval()
    model_uncapped.load_state_dict(model_cap.state_dict())
    with torch.no_grad():
        model_cap.history_clock.weight.normal_(std=0.5)
        model_uncapped.history_clock.weight.copy_(model_cap.history_clock.weight)

    z = torch.randn(4, 8, 1, 1, 1)
    b = torch.rand(4, 6) + 0.5
    cond = _conditions(with_action=True)

    # Verify history_secant=False zeroes last_increment.
    ctx = model_cap.context(z[None], b[None], [cond], [0.0], 1)
    assert torch.count_nonzero(ctx.last_increment) == 0

    # Official rollout_member without any external hooks.
    official_z, official_b = model_cap.rollout_member(z, b, cond, 0.0, 6, seed=9100)

    # Reference evaluation loop matching evaluate_g43_rollout.py's forward_pre_hook at lead >= 3.
    hz, hb = z[None].clone(), b[None].clone()
    cap_tensor = (hz.new_tensor([cond["dt_ctu"]])[:, None] * torch.arange(-2, 2))[..., None]
    rng = torch.Generator().manual_seed(9100)
    ref_zs, ref_bs = [], []
    hook = None
    try:
        for lead in range(1, 7):
            if lead == 3:
                hook = model_uncapped.history_clock.register_forward_pre_hook(lambda _m, _a: (cap_tensor,))
            step_ctx = model_uncapped.context(hz, hb, [cond], [0.0], lead)
            noise = torch.randn(step_ctx.last.shape[1:], dtype=step_ctx.last.dtype, generator=rng)
            next_z = model_uncapped.integrate(step_ctx, step_ctx.last + model_uncapped.source_sigma * noise[None])
            next_b = step_ctx.next_b
            hz = torch.cat((hz[:, 1:], next_z[:, None]), dim=1)
            hb = torch.cat((hb[:, 1:], next_b[:, None]), dim=1)
            ref_zs.append(next_z[0])
            ref_bs.append(next_b[0])
    finally:
        if hook is not None:
            hook.remove()

    torch.testing.assert_close(official_z, torch.stack(ref_zs), rtol=0.0, atol=0.0)
    torch.testing.assert_close(official_b, torch.stack(ref_bs), rtol=0.0, atol=0.0)

    # At long lead (lead=100), capped model matches lead=2 clock under static conditions.
    cond_static = _conditions(with_action=False)
    s2, b2 = model_cap.sample_step(z[None], b[None], [cond_static], [0.0], 2, [torch.Generator().manual_seed(7)])
    s100, b100 = model_cap.sample_step(z[None], b[None], [cond_static], [0.0], 100, [torch.Generator().manual_seed(7)])
    torch.testing.assert_close(s2, s100, rtol=0.0, atol=0.0)
    torch.testing.assert_close(b2, b100, rtol=0.0, atol=0.0)


def test_save_and_load_flow_matching_roundtrip_and_mismatch_detection(tmp_path):
    model = FlowMatchingForecaster(
        8,
        history_length=4,
        width=12,
        num_heads=2,
        source_sigma=0.05,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        history_clock_cap=2,
    ).eval()
    good_meta = {
        "ode_steps": 4,
        "source_sigma": 0.05,
        "member_seeds": [9100, 9101],
        "history_clock_cap": 2,
        "history_secant": False,
    }
    good_path = tmp_path / "good.pt"
    save_flow_matching(model, good_path, good_meta)
    raw = torch.load(good_path, map_location="cpu", weights_only=True)
    assert raw["config"]["history_clock_cap"] == 2
    assert raw["config"]["history_secant"] is False

    restored, loaded_meta = load_flow_matching(good_path)
    assert restored.history_clock_cap == 2
    assert restored.history_secant is False
    assert loaded_meta == good_meta

    # save_flow_matching rejects contradictory metadata before writing.
    for bad_meta in (
        {**good_meta, "history_clock_cap": 3},
        {**good_meta, "history_clock_cap": None},
        {**good_meta, "history_clock_cap": True},
        {**good_meta, "history_secant": True},
    ):
        with pytest.raises(ValueError, match="incompatible registered CFM sampling metadata"):
            save_flow_matching(model, tmp_path / "bad_save.pt", bad_meta)

    # load_flow_matching detects legacy mismatch: config omitted history_clock_cap while metadata says 2.
    legacy_payload = {
        "format": raw["format"],
        "config": {k: v for k, v in raw["config"].items() if k != "history_clock_cap"},
        "metadata": dict(good_meta),
        "state_dict": raw["state_dict"],
    }
    legacy_path = tmp_path / "legacy_mismatch.pt"
    torch.save(legacy_payload, legacy_path)
    with pytest.raises(ValueError, match="history_clock_cap"):
        load_flow_matching(legacy_path)

    # load_flow_matching detects explicit cap/secant mismatches & bool traps.
    for key, val in (("history_clock_cap", 3), ("history_clock_cap", True), ("history_secant", True)):
        tampered = {**raw, "metadata": {**good_meta, key: val}}
        bad_path = tmp_path / f"tampered_{key}_{val}.pt"
        torch.save(tampered, bad_path)
        with pytest.raises(ValueError, match=key):
            load_flow_matching(bad_path)

    # Post-init invalid mutation of history_clock_cap is caught before forward clock clamping.
    restored.history_clock_cap = 0
    z = torch.randn(1, 4, 8, 1, 1, 1)
    b = torch.rand(1, 4, 6) + 0.5
    with pytest.raises(ValueError, match="history_clock_cap"):
        restored.context(z, b, [_conditions()], [0.0], 3)


def test_cli_v2_stage2_cache_manifest_roundtrip_and_tamper_checks(tmp_path):
    cache_dir = tmp_path / "v2_cache"
    cache_dir.mkdir()
    manager, ckpt_path, codec_sha, contract, _ = _make_frozen_codec(cache_dir)

    # Create verified Stage 2 .npy shard + segments.json + v2 index.json + cache_manifest.json.
    case_dir = cache_dir / "re300k"
    case_dir.mkdir()
    n_frames = 6
    z_arr = np.random.default_rng(11).normal(size=(n_frames, *contract["latent_shape"])).astype(np.float32)
    b_arr = np.tile(np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (n_frames, 1))
    g_arr = np.ones((2, *contract["spatial_shape_zyx"]), dtype=np.float32)
    np.save(case_dir / "z.npy", z_arr)
    np.save(case_dir / "background.npy", b_arr)
    np.save(case_dir / "geometry.npy", g_arr)

    segments = [
        {
            "case_id": "re300k",
            "trajectory_id": "re300k_full",
            "ancestor_id": "re300k_parent",
            "split": "train",
            "conditions": _conditions(),
            "spacing_m": [0.1, 0.1, 0.1],
            "spacing_star": [0.1, 0.1, 0.1],
            "step_indices": list(range(1, n_frames + 1)),
            "time_physical_s": [0.05 * i for i in range(n_frames)],
            "time_nondim_ctu": [0.05 * i for i in range(n_frames)],
            "b_sha256": sha256_file(case_dir / "background.npy"),
            "geometry_sha256": sha256_file(case_dir / "geometry.npy"),
        }
    ]
    seg_path = cache_dir / "segments.json"
    seg_path.write_text(json.dumps(segments, indent=2), encoding="utf-8")

    index = {
        "format": "flow3d.stage2.latents.v1",
        "checkpoint_sha256": codec_sha,
        "contract_sha256": sha256_json(contract),
        "shards": ["re300k/z.npy"],
        "segments_path": "segments.json",
        "segments_sha256": sha256_file(seg_path),
    }
    (cache_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    manifest_path = cache_dir / "cache_manifest.json"
    manager.create_frozen_manifest(ckpt_path, contract=contract, output_path=manifest_path.name, cache_index="index.json")
    manifest_sha = sha256_file(manifest_path)

    # 1. load_encoder verifies v2 manifest cleanly.
    encoder, loaded_contract, loaded_digest, loaded_ckpt = pfh_cli.load_encoder(
        manifest_path, manifest_sha, torch.device("cpu")
    )
    assert loaded_digest == codec_sha
    assert loaded_contract == contract
    assert loaded_ckpt.resolve() == ckpt_path.resolve()
    assert not any(p.requires_grad for p in encoder.parameters())

    # 2. Save FM forecaster bound to manifest & codec, and run both CLIs end-to-end.
    fm = FlowMatchingForecaster(
        contract["latent_shape"][0],
        history_length=4,
        width=12,
        num_heads=2,
        source_sigma=0.05,
        ode_steps=2,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        history_clock_cap=2,
    ).eval()
    fm_path = tmp_path / "fm.pt"
    fm_meta = {
        "cache_manifest_sha256": manifest_sha,
        "codec_sha256": codec_sha,
        "history_length": 4,
        "ode_steps": 2,
        "source_sigma": 0.05,
        "member_seeds": [9100, 9101],
        "history_clock_cap": 2,
        "history_secant": False,
    }
    save_flow_matching(fm, fm_path, fm_meta)

    history_npz = tmp_path / "history.npz"
    _make_history_npz(history_npz)
    pfh_out = tmp_path / "pfh_out.npz"
    pfh_cli.main([
        "--history", str(history_npz),
        "--cache-manifest", str(manifest_path),
        "--model", str(fm_path),
        "--horizon", "4",
        "--flow-matching",
        "--output", str(pfh_out),
    ])
    with np.load(pfh_out) as out:
        assert out["fields"].shape == (4, 4, 8, 8, 8)
        assert np.isfinite(out["fields"]).all()
        assert out["stage1_sha256"].item() == codec_sha

    fc_out = tmp_path / "fc_out.npz"
    forecast_cli.main([
        "predict",
        "--cache-manifest", str(manifest_path),
        "--model", str(fm_path),
        "--flow-matching",
        "--split", "train",
        "--horizon", "4",
        "--output", str(fc_out),
    ])
    with np.load(fc_out) as out:
        assert out["fields"].shape == (4, 4, 8, 8, 8)
        assert np.isfinite(out["fields"]).all()

    # 3. Mismatched codec_sha256 in forecaster metadata is rejected by both CLIs.
    bad_fm_path = tmp_path / "bad_codec_fm.pt"
    save_flow_matching(fm, bad_fm_path, {**fm_meta, "codec_sha256": "c" * 64})
    with pytest.raises(ValueError, match="codec_sha256"):
        pfh_cli.main([
            "--history", str(history_npz),
            "--cache-manifest", str(manifest_path),
            "--model", str(bad_fm_path),
            "--horizon", "2",
            "--flow-matching",
            "--output", str(tmp_path / "unused1.npz"),
        ])
    with pytest.raises(ValueError, match="codec_sha256"):
        forecast_cli.main([
            "predict",
            "--cache-manifest", str(manifest_path),
            "--model", str(bad_fm_path),
            "--flow-matching",
            "--split", "train",
            "--horizon", "2",
            "--output", str(tmp_path / "unused2.npz"),
        ])

    # 4. Tampered z.npy shard is rejected by forecast.py v2 Stage 2 loader.
    with (case_dir / "z.npy").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(CheckpointIntegrityError):
        forecast_cli.main([
            "predict",
            "--cache-manifest", str(manifest_path),
            "--model", str(fm_path),
            "--flow-matching",
            "--split", "train",
            "--horizon", "2",
            "--output", str(tmp_path / "unused3.npz"),
        ])


def test_cli_stage2_legacy_codec_manifest_roundtrip_and_verification(tmp_path):
    cache_dir = tmp_path / "stage2_cache"
    codec_dir = cache_dir / "codec"
    codec_dir.mkdir(parents=True)
    _, ckpt_path, codec_sha, contract, original_sha = _make_frozen_codec(codec_dir)

    case_dir = cache_dir / "re300k"
    case_dir.mkdir()
    n_frames = 6
    z_arr = np.random.default_rng(19).normal(size=(n_frames, *contract["latent_shape"])).astype(np.float32)
    b_arr = np.tile(np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]], dtype=np.float32), (n_frames, 1))
    g_arr = np.ones((2, *contract["spatial_shape_zyx"]), dtype=np.float32)
    np.save(case_dir / "z.npy", z_arr)
    np.save(case_dir / "background.npy", b_arr)
    np.save(case_dir / "geometry.npy", g_arr)

    segments = [
        {
            "case_id": "re300k",
            "trajectory_id": "re300k_wm_full_trajectory",
            "ancestor_id": "re300k_parent",
            "split": "train",
            "conditions": _conditions(),
            "spacing_m": [0.1, 0.1, 0.1],
            "spacing_star": [0.1, 0.1, 0.1],
            "step_indices": list(range(1, n_frames + 1)),
            "time_physical_s": [0.05 * i for i in range(n_frames)],
            "time_nondim_ctu": [0.05 * i for i in range(n_frames)],
        }
    ]
    seg_path = cache_dir / "segments.json"
    seg_path.write_text(json.dumps(segments, indent=2), encoding="utf-8")

    manifest_path = cache_dir / "manifest.json"
    manifest_data = {
        "codec_path": str(ckpt_path),
        "codec_sha256": codec_sha,
        "trained_checkpoint_sha256": original_sha,
        "segments_path": str(seg_path),
        "segments_sha256": sha256_file(seg_path),
        "files": [
            {
                "slot": 0,
                "case_id": "re300k",
                "frames": n_frames,
                "z": str(case_dir / "z.npy"),
                "b": str(case_dir / "background.npy"),
                "geometry": str(case_dir / "geometry.npy"),
                "sha256": sha256_file(case_dir / "z.npy"),
                "b_sha256": sha256_file(case_dir / "background.npy"),
                "geometry_sha256": sha256_file(case_dir / "geometry.npy"),
                "codec": codec_sha,
                "source_sha256": "d" * 64,
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    fm = FlowMatchingForecaster(
        contract["latent_shape"][0],
        history_length=4,
        width=12,
        num_heads=2,
        source_sigma=0.05,
        ode_steps=2,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        history_clock_cap=2,
    ).eval()
    fm_path = tmp_path / "stage2_fm.pt"
    save_flow_matching(
        fm,
        fm_path,
        {
            "cache_manifest_sha256": manifest_sha,
            "codec_sha256": codec_sha,
            "history_length": 4,
            "ode_steps": 2,
            "source_sigma": 0.05,
            "member_seeds": [9100],
            "history_clock_cap": 2,
            "history_secant": False,
        },
    )

    history_npz = tmp_path / "history.npz"
    _make_history_npz(history_npz)
    pfh_out = tmp_path / "pfh_legacy_out.npz"
    pfh_cli.main([
        "--history", str(history_npz),
        "--cache-manifest", str(manifest_path),
        "--model", str(fm_path),
        "--horizon", "4",
        "--flow-matching",
        "--output", str(pfh_out),
    ])
    with np.load(pfh_out) as out:
        assert out["fields"].shape == (4, 4, 8, 8, 8)
        assert np.isfinite(out["fields"]).all()

    fc_out = tmp_path / "fc_legacy_out.npz"
    forecast_cli.main([
        "predict",
        "--cache-manifest", str(manifest_path),
        "--model", str(fm_path),
        "--flow-matching",
        "--split", "train",
        "--horizon", "4",
        "--output", str(fc_out),
    ])
    with np.load(fc_out) as out:
        assert out["fields"].shape == (4, 4, 8, 8, 8)
        assert np.isfinite(out["fields"]).all()

    # Reject mismatched trained_checkpoint_sha256 in Stage 2 manifest.
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps({**manifest_data, "trained_checkpoint_sha256": "e" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="trained_checkpoint_sha256|Stage 2 codec manifest"):
        pfh_cli.load_encoder(bad_manifest, sha256_file(bad_manifest), torch.device("cpu"))

    # Reject path traversal on relative codec_path in Stage 2 manifest.
    rel_escape = cache_dir / "escape_manifest.json"
    rel_escape.write_text(json.dumps({**manifest_data, "codec_path": "../outside.pt"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid frozen checkpoint path"):
        pfh_cli.load_encoder(rel_escape, sha256_file(rel_escape), torch.device("cpu"))


def test_raw_history_uses_the_joint_codec_and_checks_its_parent(tmp_path):
    _, parent_path, parent_sha, contract, original_sha = _make_frozen_codec(tmp_path / "parent")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"codec_path": str(parent_path), "codec_sha256": parent_sha,
                                    "trained_checkpoint_sha256": original_sha}))
    model_path = tmp_path / "forecaster.pt"
    paired_path = model_path.with_name("codec.pt")
    paired = torch.load(parent_path, map_location="cpu", weights_only=False)
    weight_name = "encoder.stem_conv.weight"
    paired["model_state_dict"][weight_name].add_(1)
    paired["extra_state"] = {"source_frozen_codec_sha256": parent_sha}
    torch.save(paired, paired_path)
    metadata = {"cache_manifest_sha256": sha256_file(manifest), "codec_sha256": sha256_file(paired_path)}
    model, loaded_contract, digest, paths = pfh_cli._load_history_encoder(manifest, metadata, model_path, "cpu")
    torch.testing.assert_close(model.state_dict()[weight_name], paired["model_state_dict"][weight_name])
    assert loaded_contract == contract and digest == metadata["codec_sha256"] and paths == (parent_path, paired_path)

    paired["extra_state"] = {"source_frozen_codec_sha256": "9" * 64}
    torch.save(paired, paired_path)
    with pytest.raises(CheckpointIntegrityError, match="hash mismatch"):
        pfh_cli._load_history_encoder(manifest, metadata, model_path, "cpu")
    metadata["codec_sha256"] = sha256_file(paired_path)
    with pytest.raises(ValueError, match="parent"):
        pfh_cli._load_history_encoder(manifest, metadata, model_path, "cpu")
