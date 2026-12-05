"""Replay G41's last twelve updates to compare a low learning rate with and without grid-harmonic supervision."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.check_g43_rollout_design import resolve_repo_path
from stage1.io.checkpoint import CheckpointManager, restore_rng_state, sha256_file, sha256_json

PROJECT = _PROJECT_ROOT
DESIGN = PROJECT / "configs/flow3d/g49_stage1_velocity.yaml"
SPEC = yaml.safe_load(DESIGN.read_bytes())
SOURCE = resolve_repo_path(SPEC["source"])


def load_batches():
    index = SOURCE / "inputs/index.json"
    order = SOURCE / "train_order.json"
    assert sha256_file(index) == SPEC["sha256"]["index"] and sha256_file(order) == SPEC["sha256"]["order"]
    rows = {tuple(r["row"]): r for r in json.loads(index.read_bytes()) if r["split"] == "train"}
    epochs = json.loads(order.read_bytes())[-3:]
    batches = []
    for number, epoch in enumerate(epochs, start=58):
        assert epoch["epoch"] == number and epoch["updates"] == 4 and len(epoch["frames"]) == 90
        batches.extend([[tuple(v) for v in epoch["frames"][i:i+24]] for i in range(0, 90, 24)])
    keys = sorted({k for batch in batches for k in batch})
    folder = index.parent
    geometry_files = {rows[k]["geometry"] for k in keys}
    assert len(geometry_files) == 1
    geometry = torch.from_numpy(np.load(folder / geometry_files.pop()))
    items, hashes = {}, []
    for key in keys:
        row = rows[key]
        field = np.load(folder / (row["stem"] + ".npy"))
        hashes.append((key, hashlib.sha256(field).hexdigest()))
        items[key] = dict(row["meta"], norm_field=torch.from_numpy(field), geometry=geometry,
                          b=torch.tensor(row["meta"]["b"], dtype=torch.float32))
    return batches, items, sha256_json(hashes)


def calibrate(model, batch, items, ratio):
    from flow3d.training.field_losses import grid_harmonic_loss

    chosen = {}
    for key in batch:
        chosen.setdefault(items[key]["reynolds_number"], key)
    assert len(chosen) == 3
    rows = []
    for key in chosen.values():
        item = items[key]
        obs, geom = (item[k][None].cuda() for k in ("norm_field", "geometry"))
        mask = geom[:, :1] > 0.5
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(obs, geom, b=item["b"][None].cuda(), spacing_zyx=item["spacing_star"])["norm_fields"]
        prediction = prediction.detach().float().requires_grad_(True)
        velocity = ((prediction[:, :3] - obs[:, :3]).square() * mask).sum() / mask.sum()
        texture = grid_harmonic_loss(prediction, obs, mask)
        rows.append(dict(frame=key, velocity=velocity.item(), harmonic=texture.item(),
            velocity_grad=torch.autograd.grad(velocity, prediction)[0].norm().item(),
            harmonic_grad=torch.autograd.grad(texture, prediction)[0].norm().item()))
    texture_sq = sum(r["harmonic_grad"]**2 for r in rows)
    assert math.isfinite(texture_sq) and texture_sq > 0
    weight = ratio * math.sqrt(sum(r["velocity_grad"]**2 for r in rows) / texture_sq)
    return dict(weight=weight, target_output_gradient_ratio=ratio, frames=rows)


def run(arm, destination):
    start_file = SOURCE / SPEC["parent"]
    parent = CheckpointManager(start_file.parent).verify_checkpoint(
        start_file, expected_sha256=SPEC["sha256"]["parent"]
    )
    assert (parent["epoch"], parent["global_step"]) == (57, 228)
    manager = CheckpointManager(destination, model_name=parent["model_name"], contract=parent["contract"])
    final = destination / f'{parent["model_name"]}_epoch_000060_step_000000240.pt'
    receipt = destination / "receipt.json"
    if final.exists():
        saved = manager.verify_checkpoint(final, expected_contract=parent["contract"])
        record = saved["extra_state"]["g49"]
        assert record["design_sha256"] == sha256_file(DESIGN) and record["arm"] == arm
    else:
        cfg = copy.deepcopy(parent["config"])
        lr = SPEC["training"]["learning_rate"]
        cfg["training"].update(learning_rate=lr, save_dir=str(destination))
        torch.set_num_threads(16)
        assert cfg["runtime"]["num_workers"] == 0 and cfg["training"]["batch_size"] == 24
        assert torch.cuda.is_bf16_supported()
        batches, items, input_sha = load_batches()
        model = Flow3DStage1Autoencoder.from_config(cfg).cuda()
        model.load_state_dict(parent["model_state_dict"])
        trainer = Flow3DStage1Trainer(model, cfg, device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16",
            clip_grad_norm=cfg["training"]["clip_grad_norm"], checkpoint_manager=manager, save_dir=destination)
        calibration = None
        if arm == "harmonic":
            calibration = calibrate(model, batches[0], items, SPEC["training"]["output_gradient_ratio"])
            weight = calibration["weight"]
            cfg["loss"]["grid_harmonic_weight"] = weight
            assert "grid_harmonic" in trainer.field_weights
            trainer.field_weights["grid_harmonic"] = weight
        trainer.optimizer.load_state_dict(parent["optimizer_state_dict"])
        for group in trainer.optimizer.param_groups:
            assert group["lr"] == 0.0002
            group["lr"] = lr
        assert all(s["step"].item() == 228 for s in trainer.optimizer.state.values())
        restore_rng_state(parent["rng_state"])
        trainer.global_step = 228
        records = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = monotonic()
        for i, keys in enumerate(batches):
            trainer.current_epoch = 58 + i // 4
            batch = collate_flow3d_stage1([items[k] for k in keys], include_phys_field=False)
            metrics = trainer.train_step(batch)
            assert trainer.global_step == 229 + i and metrics.learning_rate == lr
            assert all(math.isfinite(x) for x in (metrics.total_loss, metrics.grad_norm,
                       metrics.probe_log_spectrum_loss, metrics.probe_enstrophy_loss))
            if arm == "harmonic":
                assert metrics.field_losses["grid_harmonic"] > 0
            records.append(dict(step=trainer.global_step, batch_size=len(keys), **asdict(metrics)))
            print(arm, trainer.global_step, metrics.total_loss, metrics.field_losses, flush=True)
        torch.cuda.synchronize()
        assert all(s["step"].item() == 240 for s in trainer.optimizer.state.values())
        record = dict(arm=arm, design_sha256=sha256_file(DESIGN), source_sha256=sha256_file(__file__),
            parent_sha256=SPEC["sha256"]["parent"], frame_data_sha256=input_sha, schedule_sha256=sha256_json(batches),
            updates=12, train_frames_seen=sum(map(len,batches)), distinct_frames=len(items), learning_rate=lr,
            calibration=calibration, steps=records, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            seconds=monotonic()-started, train_only=True, optimizer_slots=len(trainer.optimizer.state))
        manager.save_checkpoint(epoch=60, global_step=240, model=model, optimizer=trainer.optimizer,
            config=cfg, metrics=records[-1], extra_state={"g49": record})
        manager.verify_checkpoint(final, expected_contract=parent["contract"])
    data = {**record, "checkpoint":str(final), "checkpoint_sha256":sha256_file(final)}
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temp.replace(receipt)
    print("verified", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "harmonic", "control_repeat"))
    selected = parser.parse_args().arm
    destination = Path(SPEC["root"]) / "train" / selected
    destination.mkdir(parents=True, exist_ok=True)
    with (destination/".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(selected, destination)
