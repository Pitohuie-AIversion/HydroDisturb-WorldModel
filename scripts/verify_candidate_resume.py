"""Replay the next Stage 1 epoch from live and restored candidate state on one training frame."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state, sha256_file


def model_state_sha256(state):
    """Hash sorted tensor names, dtypes, shapes and contiguous CPU values, independent of checkpoint metadata."""
    digest = hashlib.sha256(b"flow3d.model_state.v1\0")
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode("utf-8")
        contents = memoryview(tensor.reshape(-1).view(torch.uint8).numpy())
        for block in (header, contents):
            digest.update(len(block).to_bytes(8, "little"))
            digest.update(block)
    return digest.hexdigest()


def _equal(expected, actual, path):
    """Check tensor contents and scalar leaves of optimizer, metrics and RNG states."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda msg: f"{path}: {msg}")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f"keys differ at {path}")
        for key, value in expected.items():
            _equal(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _equal(left, right, f"{path}[{i}]")
    elif expected != actual:
        raise AssertionError(f"{path}: expected {expected!r}, got {actual!r}")


def _loader_generators(loader):
    return {key: obj.generator for key, obj in (("dataloader", loader), ("sampler", getattr(loader, "sampler", None)))
            if getattr(obj, "generator", None) is not None}


def _loader_state(loader):
    return {k: generator.get_state() for k, generator in _loader_generators(loader).items()}


def _continue_one_epoch(trainer, loader):
    epoch = trainer.current_epoch + 1
    result = dict(trainer.fit(loader, epochs=epoch)[-1])
    result.pop("epoch_time_s")
    return result


def verify_candidate_resume(trainer, checkpoint_path, train_loader):
    """Use copies for both branches, preserving the released weights, loader and process RNG."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if len(train_loader) != 1:
        raise ValueError("candidate continuation check requires the original one-batch training loader")
    rng_before = capture_rng_state()
    prior_deterministic = torch.are_deterministic_algorithms_enabled()
    prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    # GPU reductions can otherwise vary across two nominally identical runs. Both
    # continuations start from the ordinarily trained snapshot and use the same kernels.
    torch.use_deterministic_algorithms(True)
    try:
        with TemporaryDirectory(prefix="flow3d-candidate-resume-") as tmp:
            reference = deepcopy(trainer)
            ref_loader, new_loader = deepcopy(train_loader), deepcopy(train_loader)
            manager = trainer.checkpoint_manager
            reference.checkpoint_manager = CheckpointManager(Path(tmp) / "live", model_name=manager.model_name,
                                                             contract=manager.contract)
            reference_metrics = _continue_one_epoch(reference, ref_loader)
            reference_rng = capture_rng_state()

            digest = sha256_file(checkpoint_path)
            payload = manager.verify_checkpoint(checkpoint_path, digest)
            config = payload["config"]
            del payload
            training = config["training"]
            destination = Path(tmp) / "restored"
            resumed = Flow3DStage1Trainer(
                Flow3DStage1Autoencoder.from_config(config), config=config, device=trainer.device,
                num_gpus=config["runtime"]["num_gpus"], amp=training["amp"], amp_dtype=training["amp_dtype"],
                clip_grad_norm=training["clip_grad_norm"], save_dir=destination,
                checkpoint_manager=CheckpointManager(destination, model_name=manager.model_name, contract=manager.contract),
            )
            # Deliberately change each stream so failing to restore it is observable.
            random.random()
            np.random.random()
            torch.rand(1)
            if resumed.device.type == "cuda":
                torch.rand(1, device=resumed.device)
            for generator in _loader_generators(new_loader).values():
                torch.rand(1, generator=generator)
            resumed.resume(checkpoint_path, new_loader)
            _equal(rng_before, capture_rng_state(), "restored.rng")
            _equal(_loader_state(train_loader), _loader_state(new_loader), "restored.loader")
            _equal(trainer.model.state_dict(), resumed.model.state_dict(), "restored.model")
            _equal(trainer.optimizer.state_dict(), resumed.optimizer.state_dict(), "restored.optimizer")
            _equal(trainer.history, resumed.history, "restored.history")
            _equal((trainer.current_epoch, trainer.global_step), (resumed.current_epoch, resumed.global_step),
                   "restored.cursor")

            restored_metrics = _continue_one_epoch(resumed, new_loader)
            _equal(reference_metrics, restored_metrics, "next_epoch")
            reference_state = reference.model.state_dict()
            _equal(reference_state, resumed.model.state_dict(), "next_epoch.model")
            _equal(reference.optimizer.state_dict(), resumed.optimizer.state_dict(), "next_epoch.optimizer")
            _equal(reference_rng, capture_rng_state(), "next_epoch.rng")
            _equal(_loader_state(ref_loader), _loader_state(new_loader), "next_epoch.loader")
            _equal((trainer.current_epoch + 1, trainer.global_step + 1),
                   (resumed.current_epoch, resumed.global_step), "next_epoch.cursor")
            changed = sum(not torch.equal(weight, reference_state[key])
                          for key, weight in trainer.model.state_dict().items())
            if not changed or not resumed.optimizer.state:
                raise ValueError("both branches must complete a real optimizer update")
            continuation_digest = model_state_sha256(reference_state)
            if continuation_digest != model_state_sha256(resumed.model.state_dict()):
                raise ValueError("continued weights differ at byte precision")
            return {
                "checkpoint_sha256": digest, "restored_epoch": trainer.current_epoch,
                "restored_global_step": trainer.global_step, "continued_epoch": resumed.current_epoch,
                "continued_global_step": resumed.global_step, "continued_loss": restored_metrics["train_loss"],
                "continued_model_state_sha256": continuation_digest,
                "model_state_tensors": len(reference_state), "changed_model_tensors": changed,
                "adamw_parameter_states": len(resumed.optimizer.state),
                "model_state_exact": True, "optimizer_state_exact": True, "metrics_exact": True,
                "rng_state_exact": True, "loader_state_exact": True, "deterministic_algorithms": True,
            }
    finally:
        restore_rng_state(rng_before)
        torch.use_deterministic_algorithms(prior_deterministic, warn_only=prior_warn_only)
