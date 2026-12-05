"""Continue G50 on its full registered training fold until the internal convergence rule fires."""
import copy
import fcntl
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.benchmark_g50_hardware import frame_key, get_targets
from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g50_fast_pass import BATCH, HARDWARE, PassLoader, next_batches
from scripts.train_g50_full_stage1 import DATA, LIMITS, load_frames

OUT = HARDWARE.parent / "g51_stage1_convergence"
MODEL = "dcae3d_rms_b"
PARENT_SHA = "ee2ce81f7e9555a5e7d9d871b72d1ea50d766d79ef0d9b078e3be28473270075"
PARENT_EPOCH = 4
PARENT_STEP = 804
FRAMES = sum(LIMITS.values())
STEPS = (FRAMES + BATCH - 1) // BATCH


def expected_step(epoch):
    return PARENT_STEP + (epoch-PARENT_EPOCH)*STEPS


_CKPT_RE = re.compile(r"_epoch_(\d+)_step_(\d+)(?:_[0-9a-fA-F]+)?\.pt$")


def parse_checkpoint_epoch_step(path):
    name = Path(path).name
    match = _CKPT_RE.search(name)
    if match is None:
        raise ValueError(f"Unrecognized checkpoint filename: {name}")
    return int(match.group(1)), int(match.group(2))


def checkpoints():
    found = []
    for p in OUT.glob(f"{MODEL}_epoch_*_step_*.pt"):
        if _CKPT_RE.search(p.name):
            found.append(p)
    return sorted(found, key=lambda p: (*parse_checkpoint_epoch_step(p), p.name))


class FullTrajectoryTrainer(Flow3DStage1Trainer):
    def _save_epoch(self, train_loader, record, is_best):
        from scripts.g51_convergence import update_policy
        from scripts.g51_spatial_monitor import measure

        # fit() processes one complete pass at a time. Only the convergence rule ends the run.
        self.stop_reason = None
        record.pop("stop_reason", None)
        record["physics"] = measure(self.model, self.validation_samples, self.device)
        self.policy_state, next_lr, converged = update_policy(self.history[PARENT_EPOCH:], self.policy_state)
        for group in self.optimizer.param_groups:
            group["lr"] = next_lr
        record["next_learning_rate"] = next_lr
        record["policy_state"] = copy.deepcopy(self.policy_state)
        if converged:
            self.stop_reason = record["stop_reason"] = "CONVERGED"
        super()._save_epoch(train_loader, record, is_best)


def publish(trainer, manager, identity):
    epoch = trainer.current_epoch
    path = OUT / f"{MODEL}_epoch_{epoch:06d}_step_{trainer.global_step:09d}.pt"
    if not path.exists():
        matches = sorted(OUT.glob(f"{MODEL}_epoch_{epoch:06d}_step_{trainer.global_step:09d}_*.pt"))
        if matches:
            path = matches[-1]
    best = read(manager.best_pointer_path)
    best_path = OUT / best["checkpoint"]
    best_epoch, best_global_step = parse_checkpoint_epoch_step(best_path)
    digest = sha256_file(path)
    receipt = dict(epoch=epoch, global_step=trainer.global_step, checkpoint=str(path), checkpoint_sha256=digest,
                   best=str(best_path), best_sha256=best["sha256"], best_val_loss=trainer.best_val_loss,
                   best_epoch=best_epoch,
                   best_global_step=best_global_step,
                   policy_state=trainer.policy_state, stop_reason=trainer.stop_reason,
                   parent_sha256=PARENT_SHA, blind_used=False)
    write(OUT / "latest.json", receipt)
    write(OUT / "history.json", trainer.history[PARENT_EPOCH:])
    write(OUT / "training_summary.json", dict(config=trainer.config, split_identity=identity,
                                               history=trainer.history, best_val_loss=trainer.best_val_loss))
    if trainer.stop_reason == "CONVERGED":
        manager.verify_checkpoint(best_path, best["sha256"])
        write(OUT / "completed.json", dict(receipt, terminal=str(path), terminal_sha256=digest,
              terminal_record=trainer.history[-1], new_epochs=epoch-PARENT_EPOCH,
              new_updates=trainer.global_step-PARENT_STEP,
              total_new_frame_exposures=(epoch-PARENT_EPOCH)*FRAMES))
    # Maintain just the restart points and best weights they reference. All older G50 artifacts are external.
    saved = checkpoints()
    keep = set(saved[-2:]) | {best_path}
    for old_path in saved[-2:]:
        old_epoch, _ = parse_checkpoint_epoch_step(old_path)
        cov_file = OUT / f"coverage/epoch_{old_epoch:06d}.json"
        pointer = read(cov_file) if (old_epoch > PARENT_EPOCH and cov_file.is_file()) else {}
        if pointer.get("best_before"):
            keep.add(OUT / pointer["best_before"])
    for old_path in saved:
        if old_path not in keep:
            old_path.unlink()
    print("published", epoch, trainer.global_step, "validation", trainer.history[-1]["val_loss"],
          "next_lr", trainer.optimizer.param_groups[0]["lr"], "stop", trainer.stop_reason, flush=True)


def train():
    from scripts.g51_convergence import initial_state

    choice = read(HARDWARE / "choice.json")
    assert choice["mode"] == "fast_all" and read(HARDWARE / "conv3d_layout/result.json")["chosen_layout"] == "contiguous"
    os.sched_setaffinity(0, choice["cpu_affinity"])
    parent = Path(read(HARDWARE / "pass1/completed.json")["checkpoint"])
    payload = CheckpointManager(parent.parent, MODEL).verify_checkpoint(parent, PARENT_SHA)
    assert (payload["epoch"], payload["global_step"]) == (PARENT_EPOCH, PARENT_STEP)
    cfg = copy.deepcopy(payload["config"])
    cfg["training"].update(save_dir=str(OUT), scheduler="g51_validation_plateau",
                           training_budget="until_internal_convergence")
    for key in ("max_epochs", "epochs"):
        cfg["training"].pop(key, None)
    assert cfg["runtime"]["skip_train_phys_readout"] and cfg["runtime"]["use_cached_probe_targets"]
    assert cfg["training"]["batch_size"] == BATCH and cfg["training"]["learning_rate"] == 5e-5
    assert not cfg["training"]["ema"]
    ready = read(DATA / "ready.json")
    assert ready["index_sha256"] == sha256_file(DATA / "inputs/index.json")
    assert ready["identity_sha256"] == sha256_file(DATA / "stage1_identity.json")
    identity = read(DATA / "stage1_identity.json")
    contract = build_stage1_contract(cfg, identity, DATA)
    assert contract == payload["contract"]
    manager = CheckpointManager(OUT, MODEL, contract)
    data = load_frames(identity)
    samples = data["train"]
    expected = {(case, step) for case, end in LIMITS.items() for step in range(1,end+1)}
    assert len(expected) == len(samples) == FRAMES and set(map(frame_key, samples)) == expected
    assert len(data["val"]) == 18
    cache_batches = [list(range(i, min(i+BATCH, FRAMES))) for i in range(0, FRAMES, BATCH)]
    targets = get_targets(samples, cache_batches, HARDWARE / "full_targets.pt")
    loader = PassLoader(samples, "fast_all", [], targets)
    val = DataLoader(data["val"], batch_size=6, pin_memory=True, num_workers=0, collate_fn=collate_flow3d_stage1)
    del payload
    trainer = FullTrajectoryTrainer(Flow3DStage1Autoencoder.from_config(cfg), cfg, device="cuda:0",
                                     num_gpus=1, amp=True, amp_dtype="bf16", clip_grad_norm=cfg["training"]["clip_grad_norm"],
                                     checkpoint_manager=manager, save_dir=OUT)
    saved = checkpoints()
    latest = saved[-1] if saved else parent
    pointer = OUT / "latest.json"
    if pointer.is_file():
        receipt = read(pointer)
        assert latest.name >= Path(receipt["checkpoint"]).name
        if latest.name == Path(receipt["checkpoint"]).name:
            assert sha256_file(latest) == receipt["checkpoint_sha256"]
    trainer.resume(latest, loader)
    trainer.validation_samples = data["val"]
    assert trainer.global_step == expected_step(trainer.current_epoch)
    assert all(s["step"].item() == trainer.global_step for s in trainer.optimizer.state.values())
    assert trainer.hw_config["torch_num_threads"] == 16 and trainer.use_amp and torch.cuda.is_bf16_supported()
    if trainer.current_epoch > PARENT_EPOCH:
        trainer.policy_state = trainer.history[-1]["policy_state"]
        publish(trainer, manager, identity)
    else:
        trainer.policy_state = initial_state()
        trainer.stop_reason = None

    while trainer.stop_reason != "CONVERGED":
        epoch = trainer.current_epoch + 1
        independent_rng = torch.Generator().set_state(loader.sampler.generator.get_state())
        loader.expected = next_batches(samples, independent_rng)
        assert len(loader.expected) == STEPS and len(loader.expected[-1]) == FRAMES % BATCH
        order = []
        case_counts = Counter()
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()

        def on_step(step, metrics):
            batch = loader.current
            order.extend(batch)
            case_counts.update(case for case, _ in batch)
            assert all(math.isfinite(v) for v in (metrics.total_loss, metrics.grad_norm,
                       metrics.loss_vel, metrics.loss_press, metrics.probe_enstrophy_loss, metrics.probe_log_spectrum_loss))
            local_step = step-expected_step(epoch-1)
            if local_step in (1,STEPS) or local_step % 10 == 0:
                write(OUT/"progress.json", dict(epoch=epoch, global_step=step, step_in_epoch=local_step,
                      steps_per_epoch=STEPS, frames_this_epoch=len(order), frames_per_second=len(order)/(monotonic()-start),
                      loss=metrics.total_loss, learning_rate=metrics.learning_rate,
                      peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30, pid=os.getpid()))
            if step == expected_step(epoch):
                assert len(order) == FRAMES and set(order) == expected and dict(case_counts) == LIMITS
                assert torch.equal(independent_rng.get_state(), loader.sampler.generator.get_state())
                write(OUT/f"coverage/epoch_{epoch:06d}.json", dict(epoch=epoch, global_step=step, frames=FRAMES,
                     frames_by_case=case_counts, order=order, schedule_sha256=sha256_json(loader.expected),
                     best_before=(trainer.best_pointer or {}).get("checkpoint")))

        trainer.fit(loader, val, epochs=epoch, eval_interval=1, save_interval=1, step_callback=on_step)
        assert trainer.global_step == expected_step(epoch)
        publish(trainer, manager, identity)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
