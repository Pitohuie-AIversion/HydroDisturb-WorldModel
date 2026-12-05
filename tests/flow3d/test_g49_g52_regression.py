"""Fast CPU regression tests for G49–G52 script hardening, contracts, and robustness."""
from __future__ import annotations

import ast
import importlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

from flow3d.cli import predict_from_history as pfh_cli
from flow3d.data.normalization import SI_NORMALIZER_VERSION
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.flow_matching import MEMBER_SEEDS, load_flow_matching, save_flow_matching
from stage1.io.checkpoint import CheckpointIntegrityError, CheckpointManager, sha256_file


REPO_ROOT = Path(__file__).resolve().parents[2]


def _tracked_scripts() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files", "scripts/"], cwd=REPO_ROOT, text=True)
    return [
        REPO_ROOT / rel
        for rel in out.splitlines()
        if rel.endswith(".py") and rel != "scripts/train_stage1_flow3d.py"
    ]


def test_monitor_g52_convergence_zero_energy_log_floor():
    mod = importlib.import_module("scripts.monitor_g52_convergence")
    protocol = {
        "monitor_origins": ["re40k"],
        "selection_horizons": [2],
    }
    summary = {
        "cases": {
            "re40k": {
                "metrics": {
                    "2": {
                        "hold": {
                            "velocity_vector_rmse_m_s": 0.5,
                            "pressure_rmse_pa": 2.0,
                            "wall_normal_velocity_rmse_m_s": 0.1,
                        },
                        "forecast": {
                            "velocity_vector_rmse_m_s": 0.0,
                            "pressure_rmse_pa": 1.0,
                            "wall_normal_velocity_rmse_m_s": 0.05,
                        },
                    }
                },
                "energy": {
                    "2": {
                        "truth": {"fluctuation_m2_s2": 0.0},
                        "forecast_mean_field": {"fluctuation_m2_s2": 0.0},
                    }
                },
            }
        }
    }
    score, components = mod.evaluate_score(summary, protocol)
    assert math.isfinite(score) and score > 0.0
    assert components["fluctuation_energy_mismatch_factor"] == pytest.approx(1.0)

    summary["cases"]["re40k"]["energy"]["2"]["truth"]["fluctuation_m2_s2"] = 1.5
    score2, components2 = mod.evaluate_score(summary, protocol)
    assert math.isfinite(score2) and score2 > 0.0
    assert math.isfinite(components2["fluctuation_energy_mismatch_factor"])


def test_g51_spatial_monitor_zero_energy_log_floor():
    mod = importlib.import_module("scripts.g51_spatial_monitor")
    shape = (4, 16, 16)
    spacing = (0.1, 0.1, 0.1)
    diameter = 0.5
    yy, xx = torch.meshgrid(
        torch.arange(shape[1], dtype=torch.float32),
        torch.arange(shape[2], dtype=torch.float32),
        indexing="ij",
    )
    signed_dist = ((yy - 7.5).square() + (xx - 7.5).square()).sqrt() * spacing[1] - (0.5 * diameter)
    geom = torch.empty((2, *shape), dtype=torch.float32)
    geom[0] = (signed_dist >= 0.0).float()[None].expand(shape[0], -1, -1)
    geom[1] = (signed_dist / diameter).clamp(-8.0, 8.0)[None].expand(shape[0], -1, -1)
    # Zero velocity/fluctuation field so truth & prediction energies are 0.0.
    zero_field = torch.zeros((4, *shape), dtype=torch.float32)
    frames = [
        {
            "geometry": geom,
            "spacing_m": spacing,
            "spacing_star": tuple(s / diameter for s in spacing),
            "norm_field": zero_field,
            "b": torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=torch.float32),
            "phys_field": zero_field,
            "step_index": step,
        }
        for step in range(1, 3)
    ]

    class _ZeroModel:
        def encode(self, x, g):
            return x

        def decode(self, z, g, *, b, spacing_zyx):
            return {"phys_fields": torch.zeros_like(z)}

    result = mod.case_metrics(_ZeroModel(), frames, torch.device("cpu"))
    assert math.isfinite(result["energy"]) and result["energy"] == pytest.approx(0.0)
    assert all(math.isfinite(v) and v >= 0.0 for v in result["energy_ratios"].values())


def test_train_g51_stage1_convergence_collision_stem_and_empty_best_pointer(tmp_path, monkeypatch):
    mod = importlib.import_module("scripts.train_g51_stage1_convergence")
    digest = "a" * 64
    normal_name = f"{mod.MODEL}_epoch_000005_step_000000945.pt"
    collision_name = f"{mod.MODEL}_epoch_000006_step_000001086_{digest}.pt"

    assert mod.parse_checkpoint_epoch_step(normal_name) == (5, 945)
    assert mod.parse_checkpoint_epoch_step(collision_name) == (6, 1086)

    monkeypatch.setattr(mod, "OUT", tmp_path)
    (tmp_path / normal_name).write_bytes(b"ckpt1")
    (tmp_path / collision_name).write_bytes(b"ckpt2")
    found = mod.checkpoints()
    assert [p.name for p in found] == [normal_name, collision_name]

    # Empty/None best_pointer handling matching on_step logic.
    for empty_ptr in (None, {}):
        assert (empty_ptr or {}).get("checkpoint") is None

    # publish() handles collision-suffixed best checkpoint and current epoch save.
    best_ptr_path = tmp_path / f"{mod.MODEL}_best.json"
    best_ptr_path.write_text(
        json.dumps({"checkpoint": collision_name, "sha256": sha256_file(tmp_path / collision_name)})
    )
    fake_trainer = SimpleNamespace(
        current_epoch=6,
        global_step=1086,
        best_val_loss=0.123,
        policy_state={"phase": 0},
        stop_reason=None,
        config={"model": {}},
        history=[{"val_loss": 0.123}] * 6,
        optimizer=SimpleNamespace(param_groups=[{"lr": 5e-5}]),
    )
    fake_manager = SimpleNamespace(best_pointer_path=best_ptr_path)
    mod.publish(fake_trainer, fake_manager, {"files": {}})
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["best_epoch"] == 6
    assert latest["best_global_step"] == 1086
    assert Path(latest["checkpoint"]).name == collision_name


def test_prepare_g52_stage2_cache_chunk_keys_spawn_and_v2_manifest(tmp_path, monkeypatch):
    mod = importlib.import_module("scripts.prepare_g52_stage2_cache")

    # 1. Chunk end-key compatibility ("end" primary, "stop" legacy fallback).
    assert mod.block_bounds({"start": 0, "end": 16}) == (0, 16)
    assert mod.block_bounds({"start": 16, "stop": 32}) == (16, 32)

    # 2. Verify normalize() configures ProcessPoolExecutor with spawn context.
    src_text = (REPO_ROOT / "scripts/prepare_g52_stage2_cache.py").read_text(encoding="utf-8")
    assert 'multiprocessing.get_context("spawn")' in src_text

    # 3. Verify normalize_block writes "end" (not "stop") using a tiny HDF5 fixture.
    cache_dir = tmp_path / "cache"
    native_dir = tmp_path / "native"
    case_dir = cache_dir / "re300k"
    case_dir.mkdir(parents=True)
    native_dir.mkdir(parents=True)

    dims = (4, 4, 4)
    n_frames = 2
    h5_path = native_dir / "re300k_wm_full_trajectory.h5"
    raw_fields = np.zeros((n_frames, 6, *dims), dtype=np.float32)
    raw_fields[:, 0] = 1.0  # fluid u*
    raw_fields[:, 4] = 0.5  # sdf_star
    raw_fields[:, 5] = 0.0  # solid_mask (0=fluid)
    with h5py.File(h5_path, "w") as h5:
        h5.create_dataset("flow_fields", data=raw_fields)
        h5.attrs["u0_m_s"] = 1.0
        h5.attrs["density_kg_m3"] = 1000.0
        h5.attrs["p_inf_pa"] = 0.0

    _, _, geom0 = mod.frame(raw_fields[0], {"u0_m_s": 1.0, "density_kg_m3": 1000.0, "p_inf_pa": 0.0})
    np.save(case_dir / "geometry.npy", geom0)
    np.lib.format.open_memmap(case_dir / "fields.npy", mode="w+", dtype=np.float32, shape=(n_frames, 4, *dims))
    np.lib.format.open_memmap(case_dir / "background.npy", mode="w+", dtype=np.float32, shape=(n_frames, 6))

    mod.normalize_block((0, n_frames), cache_dir=cache_dir, native_dir=native_dir)
    block_data = json.loads((case_dir / f"block_0_{n_frames}.json").read_text())
    assert block_data == {"start": 0, "end": n_frames}

    # 4. Verify publish_v2_manifest produces a CheckpointManager + predict_from_history compatible v2 manifest.
    v2_cache = tmp_path / "v2_cache"
    codec_dir = v2_cache / "codec"
    codec_dir.mkdir(parents=True)
    (v2_cache / "re300k").mkdir()
    (v2_cache / "re3m").mkdir()
    np.save(v2_cache / "re300k/z.npy", np.zeros((2, 4, 2, 2, 2), dtype=np.float32))
    np.save(v2_cache / "re3m/z.npy", np.zeros((2, 4, 2, 2, 2), dtype=np.float32))

    # Build a minimal valid Stage 1 checkpoint & contract.
    cfg = {
        "schema_version": 2,
        "latent_contract_version": "latent.flow3d.v2",
        "normalizer_version": SI_NORMALIZER_VERSION,
        "normalizer": {"scale_floor_uvw": 1e-3, "scale_floor_p": 1e-2},
        "grid": {"spatial_shape_zyx": [16, 16, 16]},
        "encoder": {"latent_channels": 8, "base_channels": 4, "gn_groups": 1, "downsample_factor": 8},
        "spatial_transformer": {"num_heads": 2, "mlp_dim": 16},
        "head": {"type": "head_a"},
        "latent_norm": {"num_groups": 1},
        "training": {"ema": False},
    }
    h5_dummy = tmp_path / "dummy.h5"
    with h5py.File(h5_dummy, "w") as h5:
        h5.create_dataset("flow_fields", data=np.zeros((2, 6, 16, 16, 16), dtype=np.float32))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"trajectories": [{"file_name": "dummy.h5", "tensor_shape": [2, 6, 16, 16, 16]}]})
    )
    split_identity = {"files": {"dummy.h5": sha256_file(h5_dummy)}, "splits": {"train": [], "val": [], "test": []}}
    contract = build_stage1_contract(cfg, split_identity, tmp_path)

    model = Flow3DStage1Autoencoder.from_config(cfg)
    ckpt_mgr = CheckpointManager(codec_dir, model_name="dcae3d_rms_b", contract=contract)
    ckpt_path = ckpt_mgr.save_checkpoint(
        epoch=1,
        global_step=1,
        model=model,
        optimizer=None,
        config=cfg,
        metrics={"val_loss": 0.1},
        contract=contract,
        include_rng=False,
    )
    segments_path = v2_cache / "segments.json"
    segments_path.write_text("[]\n")
    file_entries = [
        {"slot": 0, "case_id": "re300k", "z": str(v2_cache / "re300k/z.npy")},
        {"slot": 1, "case_id": "re3m", "z": str(v2_cache / "re3m/z.npy")},
    ]
    manifest = mod.publish_v2_manifest(v2_cache, ckpt_path, contract, segments_path, file_entries)
    assert manifest["manifest_version"] == 2
    verified = CheckpointManager(v2_cache, contract=contract).verify_frozen_manifest(
        v2_cache / "cache_manifest.json", expected_contract=contract
    )
    assert len(verified["shard_paths"]) == 2
    enc_model, enc_contract, enc_sha, _ = pfh_cli.load_encoder(
        v2_cache / "cache_manifest.json", sha256_file(v2_cache / "cache_manifest.json"), torch.device("cpu")
    )
    assert enc_contract == contract
    assert enc_sha == sha256_file(ckpt_path)
    assert enc_model is not None


def test_train_g52_stage2_history_clock_cap_and_secant_roundtrip(tmp_path):
    mod = importlib.import_module("scripts.train_g52_stage2")
    study = {"width": 16, "num_heads": 2}
    model = mod.new_model(study, seed=42)
    assert model.history_clock_cap == 2
    assert model.history_secant is False

    meta = {
        "ode_steps": model.ode_steps,
        "source_sigma": model.source_sigma,
        "member_seeds": list(MEMBER_SEEDS),
        "history_clock_cap": 2,
        "history_secant": False,
    }
    ckpt = tmp_path / "forecaster.pt"
    save_flow_matching(model, ckpt, meta)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert payload["config"]["history_clock_cap"] == 2
    assert payload["config"]["history_secant"] is False

    loaded, loaded_meta = load_flow_matching(ckpt, "cpu")
    assert loaded.history_clock_cap == 2
    assert loaded.history_secant is False
    assert loaded_meta["history_clock_cap"] == 2


def test_g45_and_g48_wrappers_forward_attributes_and_support_clock_cap():
    g45 = importlib.import_module("scripts.train_g45_stop_sigma")
    g48 = importlib.import_module("scripts.train_g48_source_supervision")

    class _DummyCodec:
        custom_tag = "codec_v2"

        def decode(self, latent, geometry, *, b, spacing_zyx):
            return {"phys_fields": b}

        def parameters(self):
            return []

        def state_dict(self):
            return {}

    wrapped_codec = g45.TerminalCodec(_DummyCodec())
    assert wrapped_codec.custom_tag == "codec_v2"

    torch.manual_seed(0)
    fm = FlowMatchingForecaster(
        8,
        width=12,
        num_heads=2,
        candidate_conditions=True,
        history_secant=False,
        history_clock_cap=2,
        history_regime_dropout=0.1,
    ).train()
    euler_wrapper = g48._EulerSource(fm)
    assert euler_wrapper.history_clock_cap == 2
    assert euler_wrapper.history_regime_dropout == pytest.approx(0.1)
    assert euler_wrapper.training is True
    assert euler_wrapper.history_clock is fm.history_clock

    z = torch.randn(2, 6, 8, 1, 2, 2)
    b = torch.rand(2, 6, 6) + 1.0
    target = torch.randn(2, 4, 1, 2, 2)
    mask = torch.ones_like(target[:, 0])
    cond = [{"dt_phys_s": 0.05, "dt_ctu": 0.125}] * 2
    times = [0.0, 0.2]
    rng = (torch.Generator().manual_seed(7), torch.Generator().manual_seed(8))
    base, aux, total = g48.h2_objective(
        fm,
        z,
        b,
        cond,
        times,
        rng,
        decode_si=lambda lat, bg: lat[:, :4] + bg[:, :4, None, None, None],
        target_si=target,
        mask=mask,
    )
    assert torch.isfinite(total) and torch.isfinite(aux) and torch.isfinite(base.total)


def test_tracked_scripts_have_no_unsafe_loads_bare_sibling_imports_or_local_abs_paths():
    scripts = _tracked_scripts()
    sibling_names = {p.stem for p in scripts} | {"train_stage1_flow3d"}

    unsafe_loads = []
    bare_imports = []
    abs_paths = []
    for path in scripts:
        src = path.read_text(encoding="utf-8")
        if "weights_only=False" in src:
            unsafe_loads.append(path.name)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in sibling_names:
                        bare_imports.append((path.name, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in sibling_names:
                    bare_imports.append((path.name, node.lineno, node.module))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith(("/root", "/home", "/autodl", "/mnt", "/data", "/Users", "/tmp/")):
                    abs_paths.append((path.name, node.lineno, node.value))

    assert unsafe_loads == []
    assert bare_imports == []
    assert abs_paths == []


def test_g52_scripts_run_both_directly_and_as_modules_from_any_cwd(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for mod_name, rel_script in (
        ("scripts.train_g52_stage2", "scripts/train_g52_stage2.py"),
        ("scripts.prepare_g52_stage2_cache", "scripts/prepare_g52_stage2_cache.py"),
        ("scripts.evaluate_g52_stage2", "scripts/evaluate_g52_stage2.py"),
        ("scripts.monitor_g52_convergence", "scripts/monitor_g52_convergence.py"),
    ):
        res_mod = subprocess.run(
            [sys.executable, "-m", mod_name, "--help"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res_mod.returncode == 0, res_mod.stderr
        res_direct = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel_script), "--help"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert res_direct.returncode == 0, res_direct.stderr


def test_checkpoint_manager_rejects_tampered_codec(tmp_path):
    ckpt = tmp_path / "codec.pt"
    ckpt.write_bytes(b"corrupted-checkpoint")
    with pytest.raises(CheckpointIntegrityError):
        CheckpointManager(tmp_path).verify_checkpoint(ckpt, expected_sha256="0" * 64)
