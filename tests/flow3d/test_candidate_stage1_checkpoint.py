"""Exercise the candidate Stage 1 training entry point with a small CPU grid."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


def test_candidate_checkpoint_matches_the_actual_weighted_update(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    candidate = importlib.import_module("check_candidate_flow_pipeline")
    model_state_sha256 = importlib.import_module("verify_candidate_resume").model_state_sha256
    monkeypatch.setattr(candidate, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    parent = tmp_path / "parent"
    output = tmp_path / "candidate"
    output.mkdir()
    parent_config = {
        "encoder": {"base_channels": 8, "latent_channels": 32},
        "spatial_transformer": {"num_heads": 4, "mlp_dim": 64},
        "latent_norm": {"type": "group_norm", "num_groups": 4},
        "normalizer": {"scale_floor_uvw": 1e-6, "scale_floor_p": 1e-6},
        "head": {"type": "head_b", "use_potential_branch": False},
        "probe": {"enabled": False, "spectrum_bins": 4},
        "loss": {"reconstruction_weight": 0.6, "pressure_weight": 1.7,
                 "harmonic_laplacian_weight": 0.03, "coulomb_gauge_weight": 0.02},
        "training": {"batch_size": 5, "amp": True, "amp_dtype": "bf16", "ema": True,
                     "scheduler": "warmup_plateau", "betas": [.9, .95], "learning_rate": 2e-4,
                     "weight_decay": 1e-4, "eligible_files": ["parent_training.h5"]},
        "runtime": {"num_gpus": 5, "amp_dtype": "bf16"},
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        parent_model = Flow3DStage1Autoencoder.from_config(parent_config)
    parent_weights = CheckpointManager(parent).save_checkpoint(
        1, 1, parent_model, optimizer=None, config=parent_config, include_rng=False)
    parent_hash = sha256_file(parent_weights)
    (parent / "cache_manifest.json").write_text(json.dumps({
        "checkpoint": parent_weights.name, "checkpoint_sha256": parent_hash}))

    shape = (16, 16, 16)
    fields = np.random.default_rng(113).standard_normal((2, 4, *shape), dtype=np.float32)
    geometry = np.ones((2, *shape), dtype=np.float32)
    geometry[:, :, 6:10, 6:10] = 0
    filename = "training_case.h5"
    source = tmp_path / filename
    with h5py.File(source, "w") as h:
        h["flow_fields"] = np.concatenate([fields, np.broadcast_to(geometry, (2, 2, *shape))], axis=1)
    (tmp_path / "manifest.json").write_text(json.dumps({"trajectories": [
        {"file_name": filename, "tensor_shape": [2, 6, *shape]}]}))
    train = {"fields": fields, "geometry": geometry, "spacing_star": (.1, .2, .3), "spacing_m": (.03, .06, .09),
             "time_physical_s": [0., .1], "time_nondim_ctu": [0., .2],
             "conditions": {"reynolds_number": 300000, "u0_m_s": .6}, "source": str(source),
             "case": "training_case", "ancestor": "one-training-ancestor", "sha256": sha256_file(source),
             "step_indices": np.array([10, 11]), "source_split_sha256": "6" * 64}

    # Capture the actual objective of the official optimizer step. Unequal weights and solid
    # cells catch a return to the candidate's former four-channel unweighted mean.
    measured = []
    original_step = Flow3DStage1Trainer.train_step

    def record_step(trainer, batch):
        values = {}

        @torch.no_grad()
        def collect(_model, _args, out):
            mask = batch["geometry"][:, 0:1] > .5
            error = (out["norm_fields"] - batch["norm_field"]).square() * mask
            values["velocity"] = (error[:, :3].sum() / mask.sum()).item()
            values["pressure"] = (error[:, 3:].sum() / mask.sum()).item()
            values["coulomb"] = out["head_aux"]["coulomb_gauge_loss"].item()
            values["harmonic"] = out["head_aux"]["harmonic_laplacian_loss"].item()

        with trainer.model.register_forward_hook(collect):
            step = original_step(trainer, batch)
        expected = (.6 * values["velocity"] + 1.7 * values["pressure"]
                    + .02 * values["coulomb"] + .03 * values["harmonic"]
                    + .01 * (step.probe_enstrophy_loss + step.probe_log_spectrum_loss))
        assert step.total_loss == pytest.approx(expected, rel=3e-6)
        measured.append((len(batch["norm_field"]), step.learning_rate, trainer.use_amp, step.total_loss,
                         model_state_sha256(trainer.model.state_dict())))
        return step

    monkeypatch.setattr(Flow3DStage1Trainer, "train_step", record_step)
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1503)
            _, _, frozen, _, report = candidate.train_codec(parent, train, tmp_path, output)
    finally:
        torch.set_num_threads(threads)
    assert measured and all(step[:3] == (1, 1e-6, False) for step in measured)
    export = CheckpointManager(output).verify_checkpoint(frozen)
    digest = export["contract"]["original_checkpoint_sha256"]
    trained, = [p for p in output.glob("*.pt") if sha256_file(p) == digest]
    payload = CheckpointManager(output).verify_checkpoint(trained, digest)
    assert (payload["checkpoint_kind"], payload["global_step"], payload["epoch"]) == ("resume", 1, 1)
    config = payload["config"]
    assert payload["config_sha256"] == sha256_json(config)
    assert payload["metrics"]["train_loss"] == report["train_metrics"]["train_loss"] == measured[0][3]
    assert report["resume_verification"]["checkpoint_sha256"] == digest
    assert report["resume_verification"]["continued_global_step"] == 2
    assert report["resume_verification"]["continued_loss"] == measured[-1][3]
    settings = config["training"]
    assert settings["batch_size"] == 1 and settings["amp"] is False and settings["amp_dtype"] == "fp32"
    assert settings["eligible_files"] == [filename]
    assert settings["scheduler"] == "none" and settings["ema"] is False
    assert settings["split_sha256"] == payload["contract"]["split_sha256"]
    provenance = config["candidate_training"]
    assert provenance["parent_checkpoint_sha256"] == parent_hash
    assert provenance["split_identity"] == {
        "files": {filename: train["sha256"]},
        "splits": {"train": [[filename, train["case"], 10]], "val": [], "test": []},
    }
    assert payload["contract"]["weight_source"] == "raw"
    assert payload["scheduler_state_dict"] is None and payload["ema_state_dict"] is None
    assert payload["scaler_state_dict"] is None and payload["rng_state"] is not None
    assert "flow3d_trainer" in payload["extra_state"]
    optimizer = payload["optimizer_state_dict"]
    assert optimizer["state"] and all(s["step"].item() == 1 for s in optimizer["state"].values())
    group, = optimizer["param_groups"]
    assert group["lr"] == settings["learning_rate"] == 1e-6
    assert tuple(group["betas"]) == tuple(settings["betas"]) == (.9, .999)
    assert group["weight_decay"] == settings["weight_decay"] == .01
    for name, weight in payload["model_state_dict"].items():
        assert torch.equal(export["model_state_dict"][name], weight)

    # The first published generation predicts the next update from its live state.
    # A separate --resume-codec run must reproduce it, then support subsequent generations.
    expected_next = report["resume_verification"]
    source_checkpoint = trained
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            for epoch in (2, 3):
                new_output = tmp_path / f"epoch_{epoch}"
                before = len(measured)
                _, _, new_frozen, _, new_report = candidate.train_codec(
                    parent, train, tmp_path, new_output, resume_codec=source_checkpoint)
                source_hash = sha256_file(source_checkpoint)
                assert new_report["training_protocol"]["trained_epoch"] == epoch
                assert new_report["training_protocol"]["trained_global_step"] == epoch
                assert new_report["training_protocol"]["resumed_from_sha256"] == source_hash
                actual = measured[before]
                assert actual[3] == expected_next["continued_loss"]
                assert actual[4] == expected_next["continued_model_state_sha256"]
                frozen_payload = CheckpointManager(new_output).verify_checkpoint(new_frozen)
                assert model_state_sha256(frozen_payload["model_state_dict"]) == actual[4]
                source_checkpoint = new_output / new_report["training_protocol"]["trained_checkpoint"]
                trained_payload = CheckpointManager(new_output).verify_checkpoint(
                    source_checkpoint, frozen_payload["contract"]["original_checkpoint_sha256"])
                assert model_state_sha256(trained_payload["model_state_dict"]) == actual[4]
                expected_next = new_report["resume_verification"]

            # Keep the same frame and model contract but substitute the upstream split digest.
            wrong_train = {**train, "source_split_sha256": "7" * 64}
            rejected_output = tmp_path / "rejected_epoch"
            before = len(measured)
            rejected_source_hash = sha256_file(source_checkpoint)
            with pytest.raises(ValueError, match="matching official-loss candidate"):
                candidate.train_codec(parent, wrong_train, tmp_path, rejected_output, resume_codec=source_checkpoint)
            assert len(measured) == before
            assert not list(rejected_output.glob("*"))
            assert sha256_file(source_checkpoint) == rejected_source_hash
            assert sha256_file(trained) == digest
    finally:
        torch.set_num_threads(threads)
