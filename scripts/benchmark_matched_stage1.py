"""Choose a common Blackwell batch by timing the same full training epoch on every architecture."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import gc
import math
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.run_architecture_probe_pipeline import read, stage1_samples, write
from scripts.train_matched_stage1 import ARMS as LEGACY_ARMS, SUPPORTED_ARMS, arm_config, initial_model


ARMS = tuple(LEGACY_ARMS)


def time_epoch(arm, size, samples, out):
    cfg = arm_config(arm, size)
    net, _ = initial_model(cfg, seed=42)
    trainer = Flow3DStage1Trainer(net, config=cfg, device="cuda:0", num_gpus=1, amp=True,
                                 amp_dtype="bf16", save_dir=out)
    loader = DataLoader(samples, batch_size=size, num_workers=0, shuffle=True,
                        pin_memory=True, generator=torch.Generator().manual_seed(42),
                        collate_fn=partial(collate_flow3d_stage1, include_phys_field=False))
    trainer.train_step(next(iter(loader)))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for batch in loader:
        metrics = trainer.train_step(batch)
        if not math.isfinite(metrics.total_loss):
            raise ValueError("nonfinite Stage 1 preflight loss")
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    return {"seconds": seconds, "frames_per_second": len(samples) / seconds,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(SUPPORTED_ARMS), default=tuple(ARMS),
                        help="time every listed arm at each candidate batch size")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms requires distinct arm names")
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.archive_root
    identity = read(root/"g9_stage1_stage2_continuation/stage1/run/training_summary.json")["split_identity"]
    if set(identity["files"]) != {"re1m_wm_50steps.h5", "re200k_wm_50steps.h5", "re350k_wm_50steps.h5"}:
        raise ValueError("unexpected training source allowlist")
    # The benchmark needs only the original training rows. Keep their exact order.
    train_only = {**identity, "splits": {**identity["splits"], "val": []}}
    samples = stage1_samples(root/"g1_ab_plateau_20261123/data", train_only)["train"]
    for sample in samples:
        sample.pop("phys_field")
    torch.set_num_threads(16)
    measurements = {}
    eligible = {}
    for size in (8, 16, 18, 24, 4):
        if size == 4 and eligible:
            break
        arms = {}
        for arm in args.arms:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                arms[arm] = time_epoch(arm, size, samples, args.output.parent)
            except torch.OutOfMemoryError:
                arms[arm] = {"out_of_memory": True}
                break
        measurements[size] = arms
        if len(arms) == len(args.arms) and all("seconds" in arm for arm in arms.values()):
            eligible[size] = sum(arm["seconds"] for arm in arms.values())
        print(f"batch {size}: {arms}", flush=True)
    if not eligible:
        raise RuntimeError("no common batch completed a full training epoch")
    report = {"gpu": torch.cuda.get_device_name(), "train_frames": len(samples), "cpu_threads": 16,
              "loader_workers": 0, "precision": "bf16", "preloaded_in_ram": True,
              "selection": "lowest sum of measured epoch times over the four arms that fit",
              "compared": measurements, "selected_batch": min(eligible, key=eligible.get)}
    if tuple(args.arms) != tuple(ARMS):
        report.update(arms=list(args.arms), selection="lowest sum of measured epoch times over the requested arms that fit")
    write(args.output, report)


if __name__ == "__main__":
    main()
