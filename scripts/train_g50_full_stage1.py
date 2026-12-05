"""Fine-tune the G49 low-LR Stage 1 model on every eligible frame of three full trajectories."""
import copy
import fcntl
import math
import os
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder, configure_elastic_hardware, resolve_elastic_runtime_plan
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import CheckpointManager, restore_rng_state, sha256_file, sha256_json
from scripts.train_g22_mode_res import register

ROOT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model")) / "g50_stage1_full3"
DATA = ROOT / "data"
TRAIN = ROOT / "train"
PROFILE = Path(__file__).resolve().parents[1] / "configs/flow3d/stage1.blackwell.yaml"
PARENT = ROOT.parent / "g49_stage1_velocity/train/control/dcae3d_rms_b_epoch_000060_step_000000240.pt"
PARENT_SHA = "9251892381c83d3748f03fa49ba2a353f8b84a960b7437403914aadbf623178c"
LIMITS = {"re200k": 656, "re350k": 1231, "re1m": 1481}
EPOCHS = 3
SEED = 42


def load_frames(identity):
    folder = DATA / "inputs"
    records = read(folder / "index.json")
    geometry = {}
    indexed = {}
    for row in records:
        key = tuple(row["row"])
        assert row["split"] in {"train", "val"} and key not in indexed
        geometry_file = row["geometry"]
        if geometry_file not in geometry:
            geometry[geometry_file] = torch.from_numpy(np.load(folder / geometry_file, mmap_mode="c"))
        meta = dict(row["meta"], geometry=geometry[geometry_file])
        meta["b"] = torch.tensor(meta["b"], dtype=torch.float32)
        assert (meta["case_id"], meta["step_index"]) == key[1:]
        field = np.load(folder / (row["stem"] + ".npy"), mmap_mode="c")
        assert field.shape == (4, 64, 96, 192) and field.dtype == np.float32
        meta["norm_field"] = torch.from_numpy(field)
        if row["split"] == "val":
            meta["phys_field"] = torch.from_numpy(np.load(folder / (row["stem"] + "_si.npy"), mmap_mode="c"))
        indexed[key] = (row["split"], meta)
    splits = {}
    for split in ("train", "val"):
        keys = [tuple(key) for key in identity["splits"][split]]
        assert len(set(keys)) == len(keys) and all(indexed[key][0] == split for key in keys)
        splits[split] = [indexed[key][1] for key in keys]
    assert len(indexed) == sum(map(len, splits.values()))
    return splits


def train():
    ready = read(DATA / "ready.json")
    assert ready["identity_sha256"] == sha256_file(DATA / "stage1_identity.json")
    assert ready["index_sha256"] == sha256_file(DATA / "inputs/index.json")
    identity = read(DATA / "stage1_identity.json")
    permitted = {(case, step) for case, end in LIMITS.items() for step in range(1, end + 1)}
    assert permitted == {(case, step) for _, case, step in identity["splits"]["train"]}
    assert len(identity["splits"]["train"]) == len(permitted) and len(identity["splits"]["val"]) == 18
    parent = CheckpointManager(PARENT.parent, "dcae3d_rms_b").verify_checkpoint(PARENT, PARENT_SHA)
    cfg = copy.deepcopy(parent["config"])
    cfg["runtime"].update(yaml.safe_load(PROFILE.read_bytes())["runtime"])
    plan = resolve_elastic_runtime_plan(cfg, num_gpus=1)
    hw = configure_elastic_hardware(plan)
    assert torch.cuda.is_bf16_supported() and plan.global_batch_size == 24 and hw["torch_num_threads"] == 16
    assert cfg["head"]["type"] == "head_b" and not cfg["head"]["use_potential_branch"]
    assert cfg["latent_norm"]["type"] == "affine_free_rmsnorm" and cfg["probe"]["spectrum_bins"] == 16
    assert cfg["probe"]["enabled"] and not cfg["loss"].get("grid_harmonic_weight", 0)
    tc = cfg["training"]
    assert tc["scheduler"] == "constant" and tc["learning_rate"] == 5e-5 and not tc["ema"]
    tc.update(save_dir=str(TRAIN), eligible_files=sorted(identity["files"]), split_sha256=sha256_json(identity),
              split_identity_file=str(DATA / "stage1_identity.json"), warm_start_sha256=PARENT_SHA,
              min_epochs=EPOCHS, max_epochs=EPOCHS, epochs=EPOCHS, eval_interval=1, save_interval=1)
    for key in ("train_ratio", "val_ratio", "test_ratio"):
        tc.pop(key, None)  # Native temporal boundaries are explicit in the registered split.
    contract = build_stage1_contract(cfg, identity, DATA)
    assert contract["model_config_sha256"] == parent["contract"]["model_config_sha256"]
    register(ROOT / "protocol.json", dict(parent=str(PARENT), parent_sha256=PARENT_SHA, parent_step=240,
             new_full_passes=EPOCHS, frames_per_pass=LIMITS, shuffle_seed=SEED, updates_per_pass=141,
             selection="minimum internal validation loss after a complete pass",
             architecture=contract["model_config_sha256"], split_sha256=contract["split_sha256"],
             runtime=hw, batch=24, loader_workers=0, precision="bf16", learning_rate=tc["learning_rate"],
             profile_sha256=sha256_file(PROFILE), source_sha256=sha256_file(__file__), blind_used=False))
    data = load_frames(identity)
    submitted = []
    observed = []

    def collate_train(items):
        batch = collate_flow3d_stage1(items, include_phys_field=False)
        submitted[:] = [(m["case_id"], m["step_index"]) for m in batch["meta"]]
        return batch

    loader = DataLoader(data["train"], batch_size=24, num_workers=0, pin_memory=True, drop_last=False,
                        sampler=RandomSampler(data["train"], generator=torch.Generator().manual_seed(SEED)),
                        generator=torch.Generator().manual_seed(SEED+1), collate_fn=collate_train)
    val = DataLoader(data["val"], batch_size=6, num_workers=0, pin_memory=True, collate_fn=collate_flow3d_stage1)
    manager = CheckpointManager(TRAIN, model_name=parent["model_name"], contract=contract)
    model = Flow3DStage1Autoencoder.from_config(cfg).cuda()
    trainer = Flow3DStage1Trainer(model, cfg, device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16",
        clip_grad_norm=tc["clip_grad_norm"], checkpoint_manager=manager, save_dir=TRAIN)
    saved = sorted(TRAIN.glob(f"{manager.model_name}_epoch_*_step_*.pt"))
    if saved:
        trainer.resume(saved[-1], loader)
    else:
        model.load_state_dict(parent["model_state_dict"])
        trainer.optimizer.load_state_dict(parent["optimizer_state_dict"])
        assert all(s["step"].item() == 240 for s in trainer.optimizer.state.values())
        restore_rng_state(parent["rng_state"])
        trainer.global_step = parent["global_step"]
    del parent
    assert len(loader) == 141 and len(data["train"]) == 3368
    started = monotonic()
    completed = 0
    torch.cuda.reset_peak_memory_stats()
    print(f"Starting GPU training, {len(data['train'])} training frames, {len(loader)} batches per pass", flush=True)

    def on_update(step, metrics):
        nonlocal completed
        assert metrics.learning_rate == tc["learning_rate"] and all(math.isfinite(v) for v in (
            metrics.total_loss, metrics.grad_norm, metrics.probe_enstrophy_loss, metrics.probe_log_spectrum_loss))
        observed.extend(submitted)
        completed += len(submitted)
        local_step = step - 240
        if local_step == 1 or local_step % 5 == 0 or len(observed) == len(permitted):
            progress = dict(epoch=trainer.current_epoch, global_step=step, new_updates=local_step,
                            planned_updates=EPOCHS*len(loader), frames_this_epoch=len(observed),
                            updated_frames_by_case=dict(Counter(case for case, _ in observed)),
                            loss=metrics.total_loss, grad_norm=metrics.grad_norm,
                            probe_enstrophy=metrics.probe_enstrophy_loss, probe_spectrum=metrics.probe_log_spectrum_loss,
                            frames_per_second=completed/(monotonic()-started),
                            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30, pid=os.getpid())
            write(ROOT / "progress.json", progress)
            print("update", step, "epoch", trainer.current_epoch, "frames", len(observed),
                  "loss", round(metrics.total_loss, 5), "fps", round(progress["frames_per_second"], 2), flush=True)
        if local_step % len(loader) == 0:
            assert len(observed) == len(permitted) and set(observed) == permitted
            write(ROOT / f"coverage/epoch_{trainer.current_epoch}.json", dict(epoch=trainer.current_epoch,
                  actual_order=observed, frames_by_case=LIMITS, global_step=step))
            observed.clear()

    def on_epoch(result):
        assert not observed
        print("validation", result, flush=True)
        write(TRAIN / "training_summary.json", dict(config=cfg, split_identity=identity,
              history=trainer.history, best_val_loss=trainer.best_val_loss))

    history = trainer.fit(loader, val, epochs=EPOCHS, eval_interval=1, save_interval=1,
                          step_callback=on_update, log_callback=on_epoch)
    assert trainer.global_step == 240 + EPOCHS*len(loader) and len(history) == EPOCHS
    best = read(manager.best_pointer_path)
    manager.verify_checkpoint(TRAIN / best["checkpoint"], best["sha256"], contract)
    assert all(s["step"].item() == trainer.global_step for s in trainer.optimizer.state.values())
    write(ROOT / "completed.json", dict(epochs=EPOCHS, new_updates=EPOCHS*len(loader),
          frame_exposures=EPOCHS*len(permitted), unique_train_frames=len(permitted),
          best=str(TRAIN / best["checkpoint"]), best_sha256=best["sha256"], history=history))


if __name__ == "__main__":
    TRAIN.mkdir(parents=True, exist_ok=True)
    with (TRAIN / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
