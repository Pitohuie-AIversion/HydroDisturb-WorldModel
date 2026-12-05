"""CPU unit tests for P1 Stage 1 trainer metrics/loss parity and CLI scheduler support."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import CheckpointManager, CheckpointStateError


CLI_PATH = Path(__file__).resolve().parents[2] / "scripts/train_stage1_flow3d.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("p1_stage1_cli", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_sample(value: float, step_index: int = 0) -> dict:
    fields = torch.full((4, 8, 8, 8), float(value), dtype=torch.float32)
    geometry = torch.ones((2, 8, 8, 8), dtype=torch.float32)
    geometry[0, 3:5, 3:5, 3:5] = 0.0
    return {
        "norm_field": fields,
        "phys_field": fields * 2.0,
        "geometry": geometry,
        "b": torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=torch.float32),
        "spacing_m": (0.02, 0.04, 0.06),
        "spacing_star": (0.1, 0.2, 0.3),
        "cylinder_diameter_m": 0.2,
        "case_id": "p1_case",
        "reynolds_number": 20000.0,
        "u0_m_s": 1.0,
        "time_physical_s": float(step_index) * 0.1,
        "time_nondim_ctu": float(step_index) * 0.2,
        "step_index": step_index,
    }


class _LinearXModel(torch.nn.Module):
    """Returns input norm/phys fields unchanged (with optional solid masking)."""

    def __init__(self, *, emit_phys: bool = True) -> None:
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(()))
        self.emit_phys = emit_phys

    def forward(self, field, geometry, b=None, spacing_zyx=None):
        pred = field + self.offset
        phys = pred * (geometry[:, :1] > 0.5) if (self.emit_phys and b is not None) else None
        return {"norm_fields": pred, "phys_fields": phys}


def test_div_rms_uses_interior_stencil_count_not_all_fluid_cells(tmp_path):
    # 6x6x6 grid with a 2x2x2 solid block inside: fluid count != full 3D stencil count.
    nz, ny, nx = 6, 6, 6
    dz, dy, dx = 0.02, 0.03, 0.05
    field = torch.zeros((2, 4, nz, ny, nx), dtype=torch.float32)
    # u = 2.0 * x_idx * dx -> du/dx = 2.0 s^-1 everywhere a full 3D stencil exists.
    x_coords = torch.arange(nx, dtype=torch.float32).view(1, 1, 1, nx) * dx
    field[:, 0] = 2.0 * x_coords
    geometry = torch.ones((2, 2, nz, ny, nx), dtype=torch.float32)
    # Remove a solid cell on batch 0 and a boundary face on batch 1 so interior counts differ.
    geometry[0, 0, 2, 2, 2] = 0.0
    geometry[1, 0, :, :, 0] = 0.0

    batch = {
        "norm_field": field,
        "phys_field": field.clone(),
        "geometry": geometry,
        "b": torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]).repeat(2, 1),
        "spacing_m": (dz, dy, dx),
        "spacing_star": (dz / 0.2, dy / 0.2, dx / 0.2),
    }

    trainer = Flow3DStage1Trainer(
        _LinearXModel(),
        config={"runtime": {"num_gpus": 0, "cpu_threads": 2}},
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=tmp_path,
    )

    single = trainer.evaluate([batch])
    # Every valid interior stencil cell has exact divergence = 2.0 s^-1, so RMS must equal 2.0
    # regardless of how many non-stencil boundary/near-wall fluid cells exist.
    assert single.div_rms_phys_s_inv == pytest.approx(2.0, rel=1e-6)

    split_batches = [
        {k: v[:1] if torch.is_tensor(v) else v for k, v in batch.items()},
        {k: v[1:] if torch.is_tensor(v) else v for k, v in batch.items()},
    ]
    split_eval = trainer.evaluate(split_batches)
    assert split_eval.div_rms_phys_s_inv == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("head_type", ["head_a", "head_b"])
def test_val_loss_matches_train_step_with_all_aux_losses(tmp_path, head_type):
    torch.manual_seed(7)
    cfg = {
        "encoder": {"base_channels": 8, "latent_channels": 32, "num_refine_blocks": 0},
        "spatial_transformer": {"num_heads": 4, "mlp_dim": 64, "dropout": 0.0},
        "latent_norm": {"type": "group_norm", "num_groups": 4},
        "decoder": {"base_channels": 8, "num_refine_blocks": 0, "up3_num_refine_blocks": 0},
        "head": {
            "type": head_type,
            "use_potential_branch": head_type == "head_b",
            "separate_mean_potential": True,
        },
        "probe": {"enabled": True, "hidden_dim": 16, "spectrum_bins": 4, "loss_weight": 0.03},
        "loss": {
            "reconstruction_weight": 1.2,
            "pressure_weight": 0.8,
            "divergence_weight": 0.07 if head_type == "head_a" else 0.0,
            "coulomb_gauge_weight": 0.05,
            "harmonic_laplacian_weight": 0.09,
            "first_shell_velocity_weight": 0.25,
            "vorticity_weight": 0.04,
            "stat_consistency_weight": 0.06,
            "grid_harmonic_weight": 0.02,
        },
        "runtime": {"num_gpus": 0, "cpu_threads": 2},
    }
    model = Flow3DStage1Autoencoder.from_config(cfg)
    trainer = Flow3DStage1Trainer(
        model,
        config=cfg,
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=tmp_path,
    )

    torch.manual_seed(11)
    field = torch.randn(2, 4, 8, 16, 24)
    geometry = torch.ones((2, 2, 8, 16, 24), dtype=torch.float32)
    geometry[:, 0, 3:5, 6:10, 10:14] = 0.0
    batch = {
        "norm_field": field,
        "phys_field": field.clone(),
        "geometry": geometry,
        "b": torch.tensor([[0.1, -0.2, 0.3, 0.4, 1.5, 2.0]]).repeat(2, 1),
        "spacing_star": (0.0625, 0.0625, 0.0625),
        "spacing_m": (0.01875, 0.01875, 0.01875),
    }

    eval_before = trainer.evaluate([batch])
    train_metrics = trainer.train_step(batch)

    assert eval_before.val_loss == pytest.approx(train_metrics.total_loss, rel=1e-5)
    assert "val_first_shell_velocity_loss" in eval_before.extra
    if head_type == "head_a":
        assert "val_div_loss" in eval_before.extra
        assert "val_coulomb_gauge_loss" not in eval_before.extra
    else:
        assert "val_coulomb_gauge_loss" in eval_before.extra
        assert "val_harmonic_laplacian_loss" in eval_before.extra


def test_missing_phys_fields_returns_nan_not_zero(tmp_path):
    trainer = Flow3DStage1Trainer(
        _LinearXModel(emit_phys=False),
        config={"runtime": {"num_gpus": 0, "cpu_threads": 2}},
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=tmp_path,
    )
    batch = collate_flow3d_stage1([_make_sample(1.0), _make_sample(2.0)], include_phys_field=False)
    metrics = trainer.evaluate([batch])

    assert math.isfinite(metrics.val_loss)
    assert math.isfinite(metrics.val_loss_vel)
    assert math.isfinite(metrics.val_loss_press)
    for attr in (
        "rmse_u_ms",
        "rmse_v_ms",
        "rmse_w_ms",
        "rmse_uvw_ms",
        "rmse_p_pa",
        "near_wall_vel_rmse_ms",
        "div_rms_phys_s_inv",
        "solid_interior_max_abs",
    ):
        assert math.isnan(getattr(metrics, attr)), f"{attr} should be NaN when phys_fields is absent"


def test_include_phys_field_false_with_phys_output_avoids_key_error(tmp_path):
    trainer = Flow3DStage1Trainer(
        _LinearXModel(emit_phys=True),
        config={"runtime": {"num_gpus": 0, "cpu_threads": 2}},
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=tmp_path,
    )
    # b is present so out["phys_fields"] is computed, while batch omits "phys_field".
    batch = collate_flow3d_stage1([_make_sample(1.0)], include_phys_field=False)
    assert "phys_field" not in batch

    metrics = trainer.evaluate([batch])
    assert math.isfinite(metrics.val_loss)
    for attr in ("rmse_u_ms", "rmse_v_ms", "rmse_w_ms", "rmse_uvw_ms", "rmse_p_pa", "near_wall_vel_rmse_ms"):
        assert math.isnan(getattr(metrics, attr))
    assert metrics.div_rms_phys_s_inv == pytest.approx(0.0)
    assert metrics.solid_interior_max_abs == pytest.approx(0.0)


def test_skip_train_phys_readout_warns_on_multi_gpu_fallback(tmp_path, caplog, monkeypatch):
    cfg = {
        "encoder": {"base_channels": 8, "latent_channels": 32, "num_refine_blocks": 0},
        "spatial_transformer": {"num_heads": 4, "mlp_dim": 64},
        "latent_norm": {"type": "group_norm", "num_groups": 4},
        "decoder": {"base_channels": 8, "num_refine_blocks": 0, "up3_num_refine_blocks": 0},
        "runtime": {"num_gpus": 0, "cpu_threads": 2, "skip_train_phys_readout": True},
    }
    model = Flow3DStage1Autoencoder.from_config(cfg)
    trainer = Flow3DStage1Trainer(
        model,
        config=cfg,
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=tmp_path,
    )
    # Simulate multi-GPU active count while keeping single-sample CPU forward safe.
    trainer.num_active_gpus = 2
    batch = {
        "norm_field": torch.randn(1, 4, 8, 16, 24),
        "geometry": torch.ones(1, 2, 8, 16, 24),
        "b": torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]),
        "spacing_star": (0.1, 0.1, 0.1),
    }

    with caplog.at_level(logging.WARNING, logger="flow3d.training"):
        trainer.train_step(batch)

    assert any("skip_train_phys_readout" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("scheduler_name", ["constant", "none", None])
def test_cli_supports_constant_and_none_scheduler_launch_and_resume(tmp_path, monkeypatch, scheduler_name):
    cli = _load_cli_module()
    splits = ([_make_sample(1.0, 1), _make_sample(2.0, 2)], [_make_sample(3.0, 3)], [_make_sample(4.0, 4)])
    monkeypatch.setattr(cli.Flow3DH5Dataset, "create_splits", lambda **kwargs: splits)
    monkeypatch.setattr(cli, "stage1_split_identity", lambda *args: {"dataset": "fixture"})
    monkeypatch.setattr(cli, "build_stage1_contract", lambda *args: {"dataset": "fixture"})

    class _ConstantTrainModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, field, geometry, b=None, spacing_zyx=None):
            pred = field * 0.0 + self.bias
            return {"norm_fields": pred, "phys_fields": pred}

    monkeypatch.setattr(cli.Flow3DStage1Autoencoder, "from_config", lambda cfg: _ConstantTrainModel())

    config_path = tmp_path / "config.json"
    config_data = {
        "runtime": {"cpu_threads": 1, "num_gpus": 0},
        "head": {"type": "head_a"},
        "training": {
            "scheduler": scheduler_name,
            "learning_rate": 5e-5,
            "ema": False,
            "tensorboard": False,
        },
    }
    config_path.write_text(json.dumps(config_data), encoding="utf-8")
    save_dir = tmp_path / "checkpoints"

    base_args = [
        str(CLI_PATH),
        "--config", str(config_path),
        "--save-dir", str(save_dir),
        "--no-amp",
        "--batch-size", "1",
        "--num-workers", "0",
        "--eval-interval", "1",
        "--save-interval", "1",
        "--no-tensorboard",
    ]

    monkeypatch.setattr(sys, "argv", [*base_args, "--epochs", "2"])
    cli.main()
    summary_first = json.loads((save_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in summary_first["history"]] == [1, 2]
    assert all(row["learning_rate"] == pytest.approx(5e-5) for row in summary_first["history"])
    assert all(row["next_learning_rate"] == pytest.approx(5e-5) for row in summary_first["history"])

    ckpt_ep2, = save_dir.glob("*_epoch_000002_step_*.pt")
    payload = CheckpointManager(save_dir, model_name="dcae3d_head_a").verify_checkpoint(ckpt_ep2)
    assert payload["scheduler_state_dict"] is None

    monkeypatch.setattr(sys, "argv", [*base_args, "--epochs", "3", "--resume", str(ckpt_ep2)])
    cli.main()
    summary_resumed = json.loads((save_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in summary_resumed["history"]] == [1, 2, 3]
    assert summary_resumed["history"][:2] == summary_first["history"][:2]
    assert summary_resumed["history"][2]["learning_rate"] == pytest.approx(5e-5)
    assert summary_resumed["stop_reason"] == "MAX_EPOCHS"


def test_cli_rejects_unknown_scheduler_and_trainer_rejects_adaptive_mismatch(tmp_path, monkeypatch):
    cli = _load_cli_module()
    config_path = tmp_path / "bad_config.json"
    config_path.write_text(
        json.dumps({"runtime": {"cpu_threads": 1, "num_gpus": 0}, "training": {"scheduler": "step_lr"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [str(CLI_PATH), "--config", str(config_path), "--no-amp"])
    with pytest.raises(ValueError, match="Unknown training scheduler"):
        cli.main()

    # Trainer _validate_resume allows constant<->constant, rejects constant<->warmup_plateau.
    model = _LinearXModel()
    ckpt_dir = tmp_path / "ckpt"
    trainer_const = Flow3DStage1Trainer(
        model,
        config={"runtime": {"num_gpus": 0, "cpu_threads": 1}, "training": {"scheduler": "constant"}},
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=ckpt_dir,
    )
    ckpt_path = trainer_const.checkpoint_manager.save_checkpoint(
        epoch=1,
        global_step=1,
        model=model,
        optimizer=trainer_const.optimizer,
        scheduler=None,
        config=trainer_const.config,
    )
    trainer_adaptive = Flow3DStage1Trainer(
        _LinearXModel(),
        config={"runtime": {"num_gpus": 0, "cpu_threads": 1}, "training": {"scheduler": "warmup_plateau"}},
        device="cpu",
        num_gpus=0,
        amp=False,
        save_dir=ckpt_dir,
    )
    with pytest.raises(CheckpointStateError, match="scheduler differs"):
        trainer_adaptive.resume(ckpt_path, [])
