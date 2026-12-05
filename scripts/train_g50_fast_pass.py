"""Continue G50 for one full pass using the measured hardware mode."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import copy
import fcntl
import math
import os
from collections import Counter
from functools import partial
from pathlib import Path
from time import monotonic

import torch
from torch.utils.data import DataLoader, RandomSampler

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.g50_fast_batches import fast_batches
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g50_full_stage1 import DATA, LIMITS, ROOT, load_frames

HARDWARE = ROOT.parent / "g50_hardware"
OUT = HARDWARE / "pass1"
PARENT_SHA = "387385d98428c7ba55e80c936658476c57980504f330ad8ed8e4493951748ed7"
BATCH = 24
MODES = {"baseline", "fast", "fast_si", "fast_cache", "fast_all"}


def next_batches(samples, generator):
    order = list(RandomSampler(samples, generator=generator))
    return [order[i:i+BATCH] for i in range(0, len(order), BATCH)]


class PassLoader:
    """Publish the original PyTorch sampler state and the batches that reached the trainer."""

    def __init__(self, samples, mode, batches, targets):
        self.samples = samples
        self.mode = mode
        self.expected = batches
        self.targets = targets
        self.generator = torch.Generator()
        self.sampler = RandomSampler(samples, generator=torch.Generator())
        self.current = []

    def __len__(self):
        return len(self.expected)

    def __iter__(self):
        batches = next_batches(self.samples, self.sampler.generator)
        if batches != self.expected:
            raise RuntimeError("training sampler state differs from G50@663")
        if self.mode == "baseline":
            source = DataLoader(self.samples, batch_sampler=batches, pin_memory=True, num_workers=0,
                                generator=self.generator,
                                collate_fn=partial(collate_flow3d_stage1, include_phys_field=False))
        else:
            # DataLoader draws its per-epoch base seed even when num_workers=0.
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
            source = fast_batches(self.samples, batches, device="cuda:0", prefetch=True)
        for indices, batch in zip(batches, source, strict=True):
            self.current = [(r["case_id"], r["step_index"]) for r in batch["meta"]]
            expected = [(self.samples[i]["case_id"], self.samples[i]["step_index"]) for i in indices]
            if self.current != expected:
                raise RuntimeError("packed frame order differs from the original sampler order")
            if self.targets is not None:
                from scripts.benchmark_g50_hardware import attach_targets
                attach_targets(batch, self.targets)
            yield batch


def run():
    choice = read(HARDWARE / "choice.json")
    mode = choice["mode"]
    if mode not in MODES:
        raise ValueError(f"unknown G50 runtime mode {mode}")
    layout_result = HARDWARE / "conv3d_layout/result.json"
    layout = read(layout_result)["chosen_layout"] if layout_result.is_file() else "contiguous"
    if layout not in {"channels_last_3d", "contiguous"}:
        raise ValueError(f"unknown G50 convolution weight layout {layout}")
    # Match the NUMA-local CPU placement used in the paired timing trials.
    os.sched_setaffinity(0, choice["cpu_affinity"])
    summary = read(ROOT / "completed.json")
    parent = Path(summary["best"])
    name = "dcae3d_rms_b"
    old = CheckpointManager(parent.parent, name).verify_checkpoint(parent, PARENT_SHA)
    assert (old["epoch"], old["global_step"]) == (3, 663) and old["metrics"]["val_loss"] == min(
        r["val_loss"] for r in summary["history"])
    ready = read(DATA / "ready.json")
    assert ready["index_sha256"] == sha256_file(DATA / "inputs/index.json")
    assert ready["identity_sha256"] == sha256_file(DATA / "stage1_identity.json")
    identity = read(DATA / "stage1_identity.json")
    cfg = copy.deepcopy(old["config"])
    cfg["runtime"].update(skip_train_phys_readout=mode in {"fast_si", "fast_all"},
                          use_cached_probe_targets=mode in {"fast_cache", "fast_all"})
    cfg["training"].update(max_epochs=4, epochs=4, save_dir=str(OUT))
    assert cfg["training"]["learning_rate"] == 5e-5 and cfg["training"]["batch_size"] == BATCH
    contract = build_stage1_contract(cfg, identity, DATA)
    assert contract == old["contract"]
    manager = CheckpointManager(OUT, name, contract)
    final = OUT / f"{name}_epoch_000004_step_000000804.pt"
    data = load_frames(identity)
    samples = data["train"]
    assert len(samples) == 3368 and len(data["val"]) == 18
    sampler = torch.Generator().set_state(old["sampler_state"])
    planned = next_batches(samples, sampler)
    assert len(planned) == 141 and len(planned[-1]) == 8
    end_loader_rng = torch.Generator().set_state(old["dataloader_state"])
    torch.empty((), dtype=torch.int64).random_(generator=end_loader_rng)
    targets = None
    if cfg["runtime"]["use_cached_probe_targets"]:
        from scripts.benchmark_g50_hardware import get_targets
        targets = get_targets(samples, planned, HARDWARE / "full_targets.pt")
    loader = PassLoader(samples, mode, planned, targets)
    val = DataLoader(data["val"], batch_size=6, pin_memory=True, num_workers=0, collate_fn=collate_flow3d_stage1)
    del old
    model = Flow3DStage1Autoencoder.from_config(cfg)
    if layout == "channels_last_3d":
        torch.nn.utils.convert_conv3d_weight_memory_format(model, torch.channels_last_3d)
    trainer = Flow3DStage1Trainer(model, cfg, device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16",
                                clip_grad_norm=cfg["training"]["clip_grad_norm"], checkpoint_manager=manager, save_dir=OUT)
    trainer.resume(final if final.is_file() else parent, loader)
    assert torch.cuda.is_bf16_supported() and torch.get_num_threads() == 16
    if trainer.current_epoch == 3:
        assert all(s["step"].item() == 663 for s in trainer.optimizer.state.values())
        records, observed = [], []
        frame_counts = Counter()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = previous = monotonic()

        def update(step, metrics):
            nonlocal previous
            now = monotonic()
            observed.extend(loader.current)
            frame_counts.update(case for case, _ in loader.current)
            if not all(math.isfinite(value) for value in (metrics.total_loss, metrics.grad_norm,
                       metrics.probe_enstrophy_loss, metrics.probe_log_spectrum_loss)):
                raise FloatingPointError(f"nonfinite metric at {step}")
            assert metrics.learning_rate == 5e-5 and step == 664 + len(records)
            records.append(dict(step=step, frames=len(loader.current), seconds=now-previous,
                                frames_per_second=len(loader.current)/(now-previous), loss=metrics.total_loss,
                                grad_norm=metrics.grad_norm, probe_enstrophy=metrics.probe_enstrophy_loss,
                                probe_spectrum=metrics.probe_log_spectrum_loss))
            previous = now
            if len(records) == 1 or len(records) % 5 == 0 or step == 804:
                progress = dict(mode=mode, pid=os.getpid(), new_updates=len(records), global_step=step,
                                frames=len(observed), frames_per_second=len(observed)/(now-start),
                                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
                write(OUT / "progress.json", progress)
                print(progress, flush=True)
            if step == 804:
                assert len(set(observed)) == len(observed) == 3368 and dict(frame_counts) == LIMITS
                write(OUT / "coverage.json", dict(order=observed, frames_by_case=frame_counts, batches=records,
                                                  sampler_order_sha256=sha256_json(planned)))

        trainer.fit(loader, val, epochs=4, eval_interval=1, save_interval=1, step_callback=update)
    saved = manager.verify_checkpoint(final, expected_contract=contract)
    assert torch.equal(saved["sampler_state"], sampler.get_state())
    assert torch.equal(saved["dataloader_state"], end_loader_rng.get_state())
    assert all(s["step"].item() == 804 for s in saved["optimizer_state_dict"]["state"].values())
    history = saved["extra_state"]["flow3d_trainer"]["history"]
    assert history[:3] == summary["history"] and len(history) == 4
    cov = read(OUT / "coverage.json")
    assert cov["sampler_order_sha256"] == sha256_json(planned) and len(cov["batches"]) == 141
    best = read(manager.best_pointer_path)
    last, previous_best = history[-1], min(history[:-1], key=lambda r: r["val_loss"])
    write(OUT / "training_summary.json", dict(config=cfg, split_identity=identity, history=history,
                                               best_val_loss=min(r["val_loss"] for r in history)))
    write(OUT / "completed.json", dict(mode=mode, conv3d_weight_layout=layout, parent=str(parent), parent_sha256=PARENT_SHA,
          checkpoint=str(final), checkpoint_sha256=sha256_file(final), best=str(OUT / best["checkpoint"]),
          best_sha256=best["sha256"], frames=3368, updates=141, validation_frames=18, blind_used=False,
          previous_best_validation=previous_best, validation=last,
          frames_per_second=3368/last["epoch_time_s"], prior_epoch_frames_per_second=3368/history[-2]["epoch_time_s"],
          choice_sha256=sha256_file(HARDWARE / "choice.json"), runtime=cfg["runtime"]))
    print("completed", OUT / "completed.json", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
