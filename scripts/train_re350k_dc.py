"""Train a fresh DC-AE Head-A on the archived Re350k MAISI arm's data and budget."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
from functools import partial
from pathlib import Path
import runpy
import sys
from time import perf_counter

import h5py
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.data.schema import load_yaml_or_json_config
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, Stage1TensorBoard
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, CheckpointManager, sha256_file


def load_inputs(archive):
    budget = json.loads((archive / "budget.json").read_text())
    manifest = json.loads((archive / "split_manifest.json").read_text())
    orders = json.loads((archive / "frame_order.json").read_text())
    splits = manifest["splits"]
    expected_splits = {
        "train": list(range(1, 1232)),
        "purge_before_val": list(range(1232, 1236)),
        "val": list(range(1236, 1242)),
        "purge_before_test": list(range(1242, 1246)),
        "test_held_out": list(range(1246, 1252)),
    }
    if (
        budget["arm"] != "A"
        or budget["precision"] != "bf16"
        or splits != expected_splits
        or manifest["loaded_steps"] != splits["train"] + splits["val"]
        or budget["validation_steps"] != splits["val"]
        or len(orders) != budget["epochs"]
        or any(sorted(order) != splits["train"] for order in orders)
        or sha256_file(archive / "frame_order.json") != budget["frame_order_sha256"]
        or sha256_file(archive / "split_manifest.json") != budget["split_manifest_sha256"]
    ):
        raise ValueError("The archived MAISI split, frame order and training budget must agree")
    source_path = Path(manifest["source"])
    with h5py.File(source_path, "r") as source:
        if (
            source_path.name != "re350k_wm_full_trajectory.h5"
            or str(source_path) != budget["source"]
            or manifest["source_sha256"] != budget["source_sha256"]
            or source_path.stat().st_size != manifest["file_size_bytes"]
            or list(source["flow_fields"].shape) != manifest["source_shape"]
            or source["step_indices"][:].tolist() != list(range(1, 1252))
            or int(source.attrs["reynolds_number"]) != 350000
        ):
            raise ValueError("Unexpected Re=350,000 HDF5 file or native step metadata")
    for name in ("norm.npy", "b.npy", "geometry.npy", "val_phys.npy"):
        if sha256_file(archive / "data" / name) != manifest["prepared"][name]["sha256"]:
            raise ValueError(f"Prepared MAISI array has changed: {name}")
    return budget, manifest, orders


def benchmark(build_trainer, training, order, batch):
    trainer = build_trainer()
    warmup, measured = 3, 5
    durations = []
    torch.cuda.reset_peak_memory_stats()
    for index in range(warmup + measured):
        samples = [training[step - 1] for step in order[index * batch:(index + 1) * batch]]
        inputs = collate_flow3d_stage1(samples, include_phys_field=False)
        torch.cuda.synchronize()
        start = perf_counter()
        metrics = trainer.train_step(inputs)
        torch.cuda.synchronize()
        if not math.isfinite(metrics.total_loss) or not math.isfinite(metrics.grad_norm):
            raise FloatingPointError("Nonfinite DC-AE short-test update")
        if index >= warmup:
            durations.append(perf_counter() - start)
    capacity = torch.cuda.get_device_properties(0).total_memory
    reserved = torch.cuda.max_memory_reserved()
    return {
        "global_batch": batch, "precision": "bf16", "warmup_updates": warmup, "timed_updates": measured,
        "timed_seconds": sum(durations), "train_frames_per_second": batch * measured / sum(durations),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": reserved,
        "total_memory_bytes": capacity, "reserved_fraction": reserved / capacity,
    }


def run(archive, output):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES")
    output.mkdir(parents=True)
    print("Verifying the original HDF5 step metadata and prepared MAISI arrays.", flush=True)
    reference, manifest, orders = load_inputs(archive)

    # The archived driver already loads the exact registered arrays and native frame order.
    driver = runpy.run_path(str(archive / "train_maisi.py"))
    frames, scheduled_frames, write = (driver[name] for name in ("Frames", "ScheduledFrames", "write"))
    training, validation = frames("train", manifest), frames("val", manifest)
    batch, epochs, seed = (reference[key] for key in ("global_batch", "epochs", "seed"))
    expected_updates = math.ceil(len(training) / batch)
    if (
        len(training) != reference["train_frames_per_epoch"]
        or len(validation) != len(reference["validation_steps"])
        or expected_updates != reference["updates_per_epoch"]
        or expected_updates * epochs != reference["total_updates"]
        or reference["drop_last"]
    ):
        raise ValueError("Loaded frame counts and batch size disagree with the original budget")

    config = load_yaml_or_json_config(REPO / "configs/flow3d/stage1.yaml")
    for section in ("grid", "normalizer", "runtime", "training"):
        config[section] = dict(reference["config"][section])
    checkpoints = output / "checkpoints"
    config["training"].update(
        tensorboard=True, tensorboard_step_every=DEFAULT_STEP_INTERVAL,
        tensorboard_diagnostics_every=1, save_dir=str(checkpoints), save_interval=DEFAULT_CHECKPOINT_INTERVAL,
    )
    # A830/A854 used this same soft divergence term alongside normalized velocity and pressure MSE.
    config["loss"]["divergence_weight"] = reference["config"]["loss"]["divergence_weight"]
    clip = config["training"]["clip_grad_norm"]
    print(f"Verified {len(training)} train / {len(validation)} validation frames. "
          f"GPU visibility={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
          f"device cuda:0={torch.cuda.get_device_name(0)}.", flush=True)

    def build_trainer(manager=None):
        torch.manual_seed(seed)
        return Flow3DStage1Trainer(
            Flow3DStage1Autoencoder.from_config(config), config, checkpoint_manager=manager,
            device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16", clip_grad_norm=clip,
            save_dir=checkpoints,
        )

    short = benchmark(build_trainer, training, orders[0], batch)
    write(output / "short_benchmark.json", short)
    print("SHORT TEST", short, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    budget = {
        **reference, "arm": "B", "model": "Original 3D DC-AE Head-A f8/C256", "config": config,
        "maisi_budget_sha256": sha256_file(archive / "budget.json"),
        "maisi_run_directory": str(archive),
        "short_benchmark_sha256": sha256_file(output / "short_benchmark.json"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write(output / "budget.json", budget)
    contract = {
        "schema_version": 1, "codec": "dc_ae", "latent_layout": "B,T,C,Z,Y,X",
        "latent_shape": [256, 8, 12, 24], "spatial_shape_zyx": [64, 96, 192],
        "latent_representation": "deterministic", "weight_source": "ema",
        "normalizer_version": config["normalizer_version"],
        "latent_contract_version": config["latent_contract_version"],
        "split_sha256": budget["split_manifest_sha256"], "source_sha256": budget["source_sha256"],
        "budget_sha256": sha256_file(output / "budget.json"),
    }
    manager = CheckpointManager(checkpoints, model_name="dc_ae_head_a", contract=contract)
    trainer = build_trainer(manager)
    current_order = []
    observed_orders = []

    def collate_train(samples):
        current_order.extend(sample["step_index"] for sample in samples)
        return collate_flow3d_stage1(samples, include_phys_field=False)

    loader = DataLoader(
        training, batch_size=batch, sampler=scheduled_frames(orders, trainer), collate_fn=collate_train,
        generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        validation, batch_size=batch, shuffle=False, num_workers=0, pin_memory=True,
        collate_fn=partial(collate_flow3d_stage1, include_phys_field=True),
    )
    with Stage1TensorBoard(output / "tensorboard", "dc-ae-head-a") as tb:
        print(f"STARTING fresh DC-AE: seed={seed}, {epochs} epochs, {batch} frames/batch, "
              f"{budget['total_updates']} updates; TensorBoard={tb.log_dir}", flush=True)

        def log_step(step, metrics):
            if not math.isfinite(metrics.total_loss) or not math.isfinite(metrics.grad_norm):
                raise FloatingPointError(f"Nonfinite DC-AE update {step}")
            if step == 1 or step % DEFAULT_STEP_INTERVAL == 0:
                tb.log_step(step, metrics)
                print(f"UPDATE {step}/{budget['total_updates']} loss={metrics.total_loss:.6g} "
                      f"lr={metrics.learning_rate:.6g}", flush=True)

        def log_epoch(record):
            epoch = record["epoch"]
            if current_order != orders[epoch - 1] or record["global_step"] != expected_updates * epoch:
                raise RuntimeError(f"Epoch {epoch} differs from the registered order or update budget")
            observed_orders.append(current_order.copy())
            current_order.clear()
            write(output / "observed_frame_order.json", observed_orders)
            tb.log_epoch(record)
            print("EPOCH", record, flush=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        history = trainer.fit(
            loader, val_loader, epochs=epochs, eval_interval=budget["validation_interval_epochs"],
            save_interval=config["training"]["save_interval"], step_callback=log_step, log_callback=log_epoch,
            diagnostic_interval=1, diagnostic_callback=tb.log_diagnostics,
        )
        torch.cuda.synchronize()
        fit_seconds = perf_counter() - started

    if observed_orders != orders or trainer.global_step != budget["total_updates"]:
        raise RuntimeError("Completed fit differs from the registered budget")
    best = json.loads(manager.best_pointer_path.read_text())
    best_record = min(history, key=lambda record: record["val_loss"])
    train_seconds = sum(record["epoch_time_s"] for record in history)
    summary = {
        "config": config, "epochs": trainer.current_epoch, "global_steps": trainer.global_step,
        "batch_size": batch, "train_frames": len(training), "validation_frames": len(validation),
        "train_frame_exposures": len(training) * epochs, "train_loop_seconds": train_seconds,
        "fit_wall_seconds": fit_seconds, "train_frames_per_second": len(training) * epochs / train_seconds,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "best_epoch": best_record["epoch"], "best_val_loss": best_record["val_loss"],
        "best_checkpoint": best, "stop_reason": trainer.stop_reason, "history": history,
        "budget_sha256": contract["budget_sha256"], "split_manifest_sha256": contract["split_sha256"],
        "observed_order_sha256": sha256_file(output / "observed_frame_order.json"),
        "tensorboard_log_dir": str(tb.log_dir),
    }
    write(output / "training_summary.json", summary)
    print(f"FINISHED {trainer.global_step} updates. Summary={output / 'training_summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maisi-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.maisi_run_dir.resolve(), args.output_dir.resolve())
