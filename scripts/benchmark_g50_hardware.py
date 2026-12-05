"""Measure equivalent Stage 1 training paths from the completed G50 checkpoint."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import copy
import gc
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from torch.utils.data import DataLoader

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training import probe
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.g50_fast_batches import fast_batches
from scripts.run_architecture_probe_pipeline import read, write
from stage1.io.checkpoint import CheckpointManager, restore_rng_state, sha256_file, sha256_json
from scripts.train_g50_full_stage1 import DATA, ROOT, load_frames

OUT = ROOT.parent / "g50_hardware"
MODES = ("baseline", "fast", "fast_si", "fast_cache", "fast_all")


def frame_key(row):
    return row["case_id"], row["step_index"]


def get_targets(samples, all_batches, destination_path):
    destination = Path(destination_path)
    keys = {frame_key(samples[i]) for batch in all_batches for i in batch}
    data = read(DATA / "ready.json")
    binding = dict(sources=data["source_files_sha256"], index=data["index_sha256"], geometry=data["geometry"],
                   code=sha256_file(probe.__file__), bins=16, keys=sha256_json(sorted(keys)))
    if destination.is_file():
        receipt = read(destination.with_suffix(".json"))
        if receipt["binding"] != binding or sha256_file(destination) != receipt["sha256"]:
            raise ValueError("G50 probe cache provenance or file hash failed verification")
        record = torch.load(destination, map_location="cpu", weights_only=True)
        if record["binding"] != binding or set(record["targets"]) != keys:
            raise ValueError("Probe cache differs from the requested G50 frames or computation")
        return record["targets"]
    targets = {}
    started = monotonic()
    for i, batch in enumerate(fast_batches(samples, all_batches, "cuda:0")):
        values = probe.physics_probe_targets(batch["norm_field"], batch["geometry"][:, :1],
                                             batch["spacing_star"], 16)
        cpu = {name: value.cpu() for name, value in values.items()}
        for j, item in enumerate(batch["meta"]):
            key = frame_key(item)
            if key in targets:
                raise ValueError("The probe calibration pass requires unique training frames")
            targets[key] = {name: v[j].clone() for name, v in cpu.items()}
        if i % 20 == 0:
            print("computed probe targets", len(targets), flush=True)
    assert set(targets) == keys
    temp = destination.with_suffix(".partial")
    torch.save(dict(binding=binding, targets=targets), temp)
    temp.replace(destination)
    write(destination.with_suffix(".json"), dict(binding=binding, seconds=monotonic()-started,
                                                frames=len(keys), sha256=sha256_file(destination)))
    return targets


def attach_targets(batch, targets):
    rows = [targets[frame_key(meta)] for meta in batch["meta"]]
    batch["physics_probe_targets"] = {name: torch.stack([row[name] for row in rows]) for name in rows[0]}


def run_trial(mode, data, batches, targets, parent, reference, compare):
    cfg = copy.deepcopy(parent["config"])
    cfg["runtime"].update(skip_train_phys_readout=mode in ("fast_si", "fast_all"),
                          use_cached_probe_targets=mode in ("fast_cache", "fast_all"))
    model = Flow3DStage1Autoencoder.from_config(cfg).cuda()
    model.load_state_dict(parent["model_state_dict"])
    trainer = Flow3DStage1Trainer(model, cfg, device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16",
                                  clip_grad_norm=cfg["training"]["clip_grad_norm"], save_dir=OUT)
    trainer.optimizer.load_state_dict(copy.deepcopy(parent["optimizer_state_dict"]))
    restore_rng_state(parent["rng_state"])
    trainer.global_step = parent["global_step"]
    if mode == "baseline":
        loader = DataLoader(data, batch_sampler=batches, num_workers=0, pin_memory=True,
                            collate_fn=partial(collate_flow3d_stage1, include_phys_field=False))
    else:
        loader = fast_batches(data, batches, "cuda:0")
    torch.cuda.reset_peak_memory_stats()
    observed, timing = [], []
    check = {}
    torch.cuda.synchronize()
    previous = monotonic()
    for i, batch in enumerate(loader):
        if cfg["runtime"]["use_cached_probe_targets"]:
            attach_targets(batch, targets)
        metrics = trainer.train_step(batch)
        torch.cuda.synchronize()
        now = monotonic()
        timing.append(now-previous)
        observed.append([frame_key(r) for r in batch["meta"]])
        if i == 0 and compare:
            details = asdict(metrics)
            check["losses"] = {k: details[k] for k in ("total_loss", "loss_vel", "loss_press", "grad_norm",
                                                       "probe_enstrophy_loss", "probe_log_spectrum_loss")}
            # Compare every model parameter and its clipped gradient on the first identical real batch.
            after = {n: (p.detach().cpu(), p.grad.detach().cpu()) for n, p in model.named_parameters()
                     if p.requires_grad and p.grad is not None}
            assert len(after) == len(trainer.optimizer.state)
            if not reference:
                reference.update(after)
            check["max_weight_diff"] = max((v[0]-reference[n][0]).abs().max().item() for n,v in after.items())
            check["max_gradient_diff"] = max((v[1]-reference[n][1]).abs().max().item() for n,v in after.items())
            check["parameters_checked"] = len(after)
            del after
        previous = monotonic()
    assert observed == [[frame_key(data[j]) for j in ids] for ids in batches]
    steady = timing[2:]
    return dict(mode=mode, frames=(len(batches)-2)*24, seconds=sum(steady), batch_seconds=timing,
                fps=24*len(steady)/sum(steady), order_sha256=sha256_json(observed),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, check=check)


def main(precompute_only):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    data = load_frames(read(DATA / "stage1_identity.json"))["train"]
    all_batches = [list(range(i, min(i+24, len(data)))) for i in range(0, len(data), 24)]
    targets = get_targets(data, all_batches, OUT / "full_targets.pt")
    if precompute_only:
        return
    completed = read(ROOT / "completed.json")
    parent_path = Path(completed["best"])
    parent = CheckpointManager(parent_path.parent, "dcae3d_rms_b").verify_checkpoint(parent_path, completed["best_sha256"])
    assert parent["global_step"] == 663
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(4250))[:24*8].tolist()
    batches = [indices[i:i+24] for i in range(0,len(indices),24)]
    # Repeat the baseline to measure normal single-step numerical variation on this GPU.
    trials = []
    reference = {}
    for round_no, modes in enumerate((("baseline", "baseline", *MODES[1:]), tuple(reversed(MODES)))):
        for mode in modes:
            gc.collect()
            torch.cuda.empty_cache()
            record = run_trial(mode, data, batches, targets, parent, reference, compare=round_no == 0)
            record["round"] = round_no + 1
            trials.append(record)
            write(OUT / "trials.json", trials)
            print("measured", mode, record["fps"], record["check"], flush=True)
    assert len({r["order_sha256"] for r in trials}) == 1
    fps = {mode: median([r["fps"] for r in trials if r["mode"] == mode]) for mode in MODES}
    original, repeat = (r["check"] for r in trials[:2])
    # Compare candidate differences against a stock-vs-stock repeat plus FP32 roundoff.
    valid = ["baseline"]
    for row in trials[2:6]:
        c = row["check"]
        if (c["max_weight_diff"] <= 1.5*repeat["max_weight_diff"] + 1e-7
                and c["max_gradient_diff"] <= 1.5*repeat["max_gradient_diff"] + 1e-6
                and all(abs(v-original["losses"][k]) <= 1.5*abs(repeat["losses"][k]-original["losses"][k])
                        + 1e-5*max(1.,abs(v)) for k,v in c["losses"].items())):
            valid.append(row["mode"])
    chosen = max(valid, key=fps.get)
    result = dict(mode=chosen, valid=valid, median_fps=fps, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  training_probe_cache_seconds=read((OUT / "full_targets.json"))["seconds"],
                  warmup_batches_per_trial=2, timed_full_batches_per_trial=6, checkpoint=completed["best_sha256"])
    write(OUT / "choice.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--precompute-only", action="store_true")
    main(cli.parse_args().precompute_only)
