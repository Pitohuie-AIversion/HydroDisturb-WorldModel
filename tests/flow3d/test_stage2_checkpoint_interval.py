"""Check that sparse Stage 2 saves leave an accurate resume summary."""

from itertools import count
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flow3d.training import re350k_stage2_ddp as stage2


class SingleWindow:
    geometry = torch.zeros(1)
    horizon = 2
    lead_bands = None

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {"norm": torch.zeros(1)}


class NullTensorBoard:
    def __init__(self, directory, *args, **kwargs):
        self.log_dir = directory
        self.writer = SimpleNamespace(add_scalar=lambda *args: None)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def test_resume_stage2_after_an_epoch_without_a_checkpoint(tmp_path, monkeypatch):
    def dynamics(*args, **kwargs):
        model = nn.Linear(1, 1, bias=False)
        model.dynamics = nn.Module()
        model.dynamics.ffn_dim = 4
        model.dynamics.background_rate = nn.Linear(1, 1)
        return model

    def backward(model, *args, **kwargs):
        losses = torch.stack((model.ae.weight.square().sum(), model.dynamics.weight.square().sum()))
        losses.sum().backward()
        return losses.detach()

    def setup(output, parent_checkpoint, config):
        config["stage1_config"] = {}
        config["contract"] = {"b_rule": config["b_rule"]}
        return stage2.CheckpointManager(output / "checkpoints", "dc_ae_clean_query_joint_ddp", contract=config["contract"])

    def run(first_validation, *, resume=None, interrupt=None):
        epochs = count(first_validation)

        def validate(*args, **kwargs):
            epoch = next(epochs)
            if epoch == interrupt:
                raise RuntimeError("simulated interruption")
            return {"val_loss": {1: 2.0, 7: 1.0}.get(epoch, 4.0)}

        monkeypatch.setattr(stage2, "validate", validate)
        monkeypatch.setattr(stage2, "write_forecast_snapshot", validate)
        ae = nn.Linear(1, 1, bias=False)
        ae.encoder = SimpleNamespace(latent_channels=1)
        optimizer = torch.optim.AdamW(ae.parameters())
        if resume is None:
            ae.weight.square().sum().backward()
            optimizer.step()
        manifest = {"reynolds_number": 350000, "u0_m_s": 1.0, "diameter_m": 1.0, "dt_s": 1.0,
                    "spacing_m_zyx": [1.0, 1.0, 1.0]}
        stage2.fit_stage2(ae, optimizer, SingleWindow(), SingleWindow(), manifest, tmp_path,
                          device="cpu", rank=0, world_size=1, epochs=25, resume_checkpoint=resume,
                          tensorboard_rollout_every=0)

    monkeypatch.setattr(stage2, "ConditionedForecaster", dynamics)
    monkeypatch.setattr(stage2, "Stage1TensorBoard", NullTensorBoard)
    monkeypatch.setattr(stage2, "_backward_stage2", backward)
    monkeypatch.setattr(stage2, "_setup_artifacts", setup)
    monkeypatch.setattr(stage2, "_gradient_audit", lambda model: {})
    monkeypatch.setattr(stage2, "_record_validation", lambda *args: None)
    monkeypatch.setattr(stage2.dist, "barrier", lambda: None)
    monkeypatch.setattr(stage2.dist, "reduce", lambda *args, **kwargs: None)
    for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 0)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run(0, interrupt=22)

    summary_path = tmp_path / "training_summary.json"
    checkpoints = tmp_path / "checkpoints"
    summary = json.loads(summary_path.read_text())
    assert summary["global_steps"] == len(summary["history"]) == 20
    assert summary["latest_checkpoint"].endswith("_epoch_000020_step_000000020.pt")
    assert summary["best_checkpoint"]["checkpoint"].endswith("_epoch_000007_step_000000007.pt")
    run(21, resume=checkpoints / summary["latest_checkpoint"])

    summary = json.loads(summary_path.read_text())
    assert summary["global_steps"] == len(summary["history"]) == 25
    assert summary["latest_checkpoint"].endswith("_epoch_000025_step_000000025.pt")
    manager = stage2.CheckpointManager(checkpoints, "dc_ae_clean_query_joint_ddp")
    assert [manager.verify_checkpoint(path)["epoch"] for path in sorted(checkpoints.glob("*.pt"))] == [1, 7, 20, 25]
