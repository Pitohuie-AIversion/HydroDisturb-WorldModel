"""Continue the G55 joint arm by one recoverable epoch with its original AdamW moments."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import shutil
import tarfile
from time import monotonic

import numpy as np
import torch

import train_g55_end_to_end as g55
from stage1.io.checkpoint import sha256_file


DEFAULT_ROOT = Path("/root/autodl-tmp/model/g55_joint_convergence")
SOURCE = g55.ROOT / "joint"
PROJECT = Path(__file__).resolve().parents[1]
BATCHES = 135


def verification(directory, include_optimizer):
    record = g55.native.read_json(directory / "completed.json")
    files = ("codec", "forecaster", "optimizer") if include_optimizer else ("codec", "forecaster")
    for name in files:
        if sha256_file(directory / f"{name}.pt") != record[f"{name}_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {directory}/{name}.pt")
    return record


def verify_training_sources():
    original = g55.native.read_json(g55.ROOT / "source/training_sources.json")
    for name, expected in original.items():
        if sha256_file(PROJECT / name) == expected:
            continue
        if name == "scripts/train_g54_full_encoder.py":
            # The G54 finalization fix changed an unused checkpoint writer after G55 was archived.
            with tarfile.open(g55.ROOT / "source/training_sources.tar.gz") as tar:
                archived = tar.extractfile(name).read().decode()
            def training_ast(source):
                tree = ast.parse(source)
                tree.body = [node for node in tree.body
                             if not (isinstance(node, ast.FunctionDef) and node.name == "checkpoint")]
                return ast.dump(tree)
            if training_ast(archived) == training_ast((PROJECT / name).read_text()):
                continue
        raise ValueError(f"Original training source differs: {name}")


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def atomic_save(payload, path):
    temp = path.with_suffix(".new")
    torch.save(payload, temp)
    temp.replace(path)


def compare_replay(replayed, reference, original):
    report = {"tensor_count": 0, "different_tensors": 0, "max_abs": 0.0,
              "difference_over_update_l2": 0.0}
    diff_sq = update_sq = 0.0

    def compare(a, b, initial, key):
        nonlocal diff_sq, update_sq
        if isinstance(b, dict):
            if a.keys() != b.keys() or a.keys() != initial.keys():
                raise ValueError(f"Different checkpoint keys at {key}")
            for k in b:
                compare(a[k], b[k], initial[k], f"{key}.{k}")
            return
        if not isinstance(b, torch.Tensor):
            if a != b:
                raise ValueError(f"Non-tensor metadata mismatch: {key}")
            return
        report["tensor_count"] += 1
        a, b, initial = a.detach().cpu(), b.detach().cpu(), initial.detach().cpu()
        if not torch.equal(b, initial):
            update_sq += (b.double() - initial.double()).square().sum().item()
        if torch.equal(a, b):
            return
        if not b.is_floating_point():
            raise ValueError(f"Non-floating buffer mismatch: {key}")
        delta = a.double() - b.double()
        diff_sq += delta.square().sum().item()
        report["max_abs"] = max(report["max_abs"], delta.abs().max().item())
        report["different_tensors"] += 1

    compare(replayed, reference, original, "")
    report["difference_over_update_l2"] = math.sqrt(diff_sq / max(update_sq, 1e-30))
    return report


def id_for(epoch, factor, schedule, source, order):
    return dict(epoch=epoch, lr_factor=factor, schedule=schedule, order_sha256=order,
                original_joint_sha256=source["forecaster_sha256"], source_protocol_sha256=source["protocol_sha256"])


def adam_counters(optimizer):
    counters = []
    for state in optimizer.state.values():
        if not all(torch.isfinite(t).all().item() for t in state.values() if isinstance(t, torch.Tensor)):
            raise ValueError("Non-finite AdamW state")
        counters.append(int(state["step"].item()))
    return counters


def run(root, epoch, factor, finalize_only=False, memory_profile="auto"):
    base = verification(SOURCE, False)
    out = root / f"epoch{epoch:04d}" / "joint"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").exists():
        record = verification(out, True)
        if record["epoch"] != epoch or record["lr_factor"] != factor:
            raise ValueError("Requested schedule differs from completed epoch")
        print(f"Epoch {epoch} already complete.", flush=True)
        return
    verify_training_sources()
    inputs = g55.WindowInputs(g55.prior.init())
    hardware = g55.native.read_json(g55.ROOT / "hardware.json")
    schedule = hardware["schedule"]
    free_gib = torch.cuda.mem_get_info()[0]/2**30
    resume = out / "resume.pt"
    pending_state = read_pt(resume) if resume.exists() else None
    if pending_state is not None:
        schedule = pending_state["identity"]["schedule"]
    elif epoch > 1 and (memory_profile == "low" or (memory_profile == "auto" and free_gib < 68)):
        low = next(trial for trial in hardware["trials"]
                   if trial["success"] and trial["enc_backward"] == 6 and trial["decode"] == 6)
        schedule = {key:low[key] for key in schedule}
    print(f"epoch {epoch} schedule {schedule}, available VRAM {free_gib:.1f} GiB", flush=True)
    if epoch == 1:
        windows, order_seed = inputs.windows, g55.SEED
    else:
        order_seed = g55.SEED + epoch - 1
        order = torch.randperm(len(inputs.windows), generator=torch.Generator().manual_seed(order_seed)).numpy()
        windows = np.asarray(inputs.data.build_windows(g55.HORIZON))[order]
    order_hash = g55.prior.tensor_digest(torch.from_numpy(windows))
    batches = [windows[i:i+g55.GLOBAL_BATCH] for i in range(0, len(windows), g55.GLOBAL_BATCH)]
    if len(batches) != BATCHES or len(batches[-1]) != 22:
        raise ValueError("G55 frame window budget changed")
    identity = id_for(epoch, factor, schedule, base, order_hash)
    trainer = g55.EndToEnd(inputs, "joint")
    totals = {}
    first = 0
    elapsed = 0.0
    optimizer_offset = 0
    recovery = "replayed"
    if epoch > 1:
        previous = root / f"epoch{epoch-1:04d}" / "joint"
        prev = verification(previous, True)
        optimizer_offset = prev.get("optimizer_step_offset", 0)
        recovery = prev.get("optimizer_recovery", "replayed")
        identity["previous_forecaster_sha256"] = prev["forecaster_sha256"]
        identity["previous_codec_sha256"] = prev["codec_sha256"]
        identity["previous_optimizer_sha256"] = prev["optimizer_sha256"]
    if pending_state is not None:
        state, pending_state = pending_state, None
        if state["identity"] != identity:
            raise ValueError("Resume file belongs to another schedule or checkpoint")
        trainer.codec.load_state_dict(state["codec"])
        trainer.forecaster.load_state_dict(state["forecaster"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        first, elapsed, totals = state["updates"], state["seconds"], state["totals"]
        del state
    elif epoch > 1:
        trainer.codec.load_state_dict(read_pt(previous / "codec.pt")["model_state_dict"])
        trainer.forecaster.load_state_dict(read_pt(previous / "forecaster.pt")["state_dict"])
        trainer.optimizer.load_state_dict(read_pt(previous / "optimizer.pt"))
    if finalize_only and first != BATCHES:
        raise ValueError("Finalization needs the existing last-update resume checkpoint")
    for group, lr in zip(trainer.optimizer.param_groups, (g55.FORECAST_LR, g55.CODEC_LR), strict=True):
        group["lr"] = lr * factor
    trainer.codec.eval()
    trainer.forecaster.train()
    log = out / "updates.jsonl"
    # Only keep updates whose models and Adam moments were both committed.
    # A crash between the data log and a snapshot can leave a partial trailing line.
    if log.exists():
        lines = log.read_text().splitlines()[:first]
        if len(lines) != first or any(json.loads(line)["update"] != i for i, line in enumerate(lines, 1)):
            raise ValueError("Committed update log is incomplete")
        temp = log.with_suffix(".new")
        temp.write_text("".join(line+"\n" for line in lines))
        temp.replace(log)
    elif first:
        raise FileNotFoundError(log)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    last = {}
    with ThreadPoolExecutor(max_workers=1) as pool, log.open("a", buffering=1) as stream:
        pending = pool.submit(inputs.pack, batches[first], False) if first < BATCHES else None
        for i in range(first, BATCHES):
            rows = batches[i]
            packed = pending.result()
            if i+1 < BATCHES:
                pending = pool.submit(inputs.pack, batches[i+1], False)
            step = (epoch-1)*BATCHES+i
            torch.manual_seed(g55.SEED+step)
            last, audit = trainer.update(rows, packed, step, schedule, audit=(step == 0))
            del packed
            if step == 0:
                archived = g55.native.read_json(SOURCE / "gradient.json")
                for attr in ("regime_mask_sha256", "future_target_sha256", "history_sha256"):
                    if audit[attr] != archived[attr]:
                        raise ValueError(f"First-batch replay mismatch: {attr}")
                for key, value in last.items():
                    np.testing.assert_allclose(value, archived["first_loss"][key], rtol=1e-5, atol=1e-8)
            for k, value in last.items():
                totals[k] = totals.get(k, 0.) + value * len(rows)
            sec = elapsed + monotonic() - start
            update = dict(update=i+1, windows=len(rows), global_update=step+1, losses=last)
            stream.write(json.dumps(update, allow_nan=False)+"\n")
            if i % 5 == 0 or i+1 == BATCHES:
                progress = dict(epoch=epoch, updates=i+1, windows_seen=min((i+1)*g55.GLOBAL_BATCH,len(windows)),
                                seconds=sec, last_loss=last, peak_gib=torch.cuda.max_memory_allocated()/2**30)
                g55.native.write_json(out / "progress.json", progress)
                print(f"epoch {epoch} {i+1}/{BATCHES} loss={last['total']:.6g} seconds={sec:.1f}", flush=True)
            if (i+1) % 20 == 0 or i+1 == BATCHES:
                atomic_save(dict(identity=identity, updates=i+1, totals=totals, seconds=sec,
                                 codec=trainer.codec.state_dict(), forecaster=trainer.forecaster.state_dict(),
                                 optimizer=trainer.optimizer.state_dict()), resume)
    if not last:
        last = json.loads(log.read_text().splitlines()[-1])["losses"]
    replay = None
    if epoch == 1:
        replay = {}
        model_files = (("codec", "model_state_dict", inputs.data.codec_path),
                       ("forecaster", "state_dict", g55.prior.ROOT/"source/forecaster.pt"))
        for name, key, original in model_files:
            replay[name] = compare_replay(getattr(trainer,name).state_dict(),
                                          read_pt(SOURCE/f"{name}.pt")[key], read_pt(original)[key])
        mean = {k:v/len(windows) for k,v in totals.items()}
        original_loss = base["mean_loss"]
        replay["mean_loss_comparison"] = {
            k: dict(replay=mean[k], original=original_loss[k],
                    relative_difference=abs(mean[k]-original_loss[k])/max(abs(original_loss[k]), 1e-8))
            for k in mean}
        replay["max_mean_loss_abs_delta"] = max(abs(mean[k]-original_loss[k]) for k in mean)
        replay["max_mean_loss_relative_difference"] = max(
            x["relative_difference"] for x in replay["mean_loss_comparison"].values())
        errors = [replay[name]["difference_over_update_l2"] for name in ("codec", "forecaster")]
        replay["strict_weight_tolerance_passed"] = max(errors) <= .001 and max(
            replay[name]["max_abs"] for name in ("codec", "forecaster")) <= 5e-6
        replay["all_weight_tensors_exact"] = all(replay[name]["different_tensors"] == 0
                                                  for name in ("codec", "forecaster"))
        try:
            steps = adam_counters(trainer.optimizer)
            health = bool(steps) and min(steps) == max(steps) == BATCHES
        except ValueError:
            health = False
        replay["all_replayed_adam_states_finite_at_step_135"] = health
        if health and max(errors) <= .10 and replay["max_mean_loss_relative_difference"] <= .05:
            recovery = ("replay_matched_terminal_weights" if replay["all_weight_tensors_exact"]
                        else "approximate_adamw_moments_from_replay")
        else:
            recovery = "adamw_reset_at_official_epoch1_weights"
            trainer.optimizer.state.clear()
            optimizer_offset = BATCHES
        replay["recovery"] = recovery
        g55.native.write_json(out/"replay_check.json", replay)
        for name in ("codec","forecaster"):
            # Preserve the previously evaluated native artifact byte-for-byte.
            dest = out/f"{name}.pt"
            shutil.copyfile(SOURCE/dest.name, dest.with_suffix(".new"))
            dest.with_suffix(".new").replace(dest)
        artifacts = {key:base[key] for key in ("codec_sha256","forecaster_sha256","codec_tensor_changes")}
    else:
        (out/"forecaster_pending.pt").unlink(missing_ok=True)
        artifacts = trainer.save(out, epoch*BATCHES)
        trainer.forecaster.train()
    atomic_save(trainer.optimizer.state_dict(), out/"optimizer.pt")
    expected_step = epoch*BATCHES
    used = adam_counters(trainer.optimizer)
    adam_step = expected_step-optimizer_offset
    if (adam_step == 0 and used) or (adam_step > 0 and (not used or min(used) != adam_step or max(used) != adam_step)):
        raise RuntimeError(f"Unexpected AdamW counters, expected {adam_step}")
    result = dict(**artifacts, epoch=epoch, lr_factor=factor, seed=order_seed, arm="joint", blind_used=False,
                  updates=BATCHES, cumulative_updates=expected_step, windows_seen=len(windows), counts=base["counts"],
                  window_order_sha256=order_hash, mean_loss={k:v/len(windows) for k,v in totals.items()},
                  last_loss=last, seconds=elapsed+monotonic()-start,
                  peak_gib=g55.native.read_json(out/"progress.json")["peak_gib"], replay=replay,
                  memory_schedule=schedule, initial_free_gib=free_gib,
                  optimizer_sha256=sha256_file(out/"optimizer.pt"), source_identity=identity,
                  optimizer_step=adam_step, optimizer_step_offset=optimizer_offset, optimizer_recovery=recovery,
                  training_modes={"forecaster":"train","codec":"eval with gradients"})
    g55.native.write_json(out/"completed.json", result)
    resume.unlink(missing_ok=True)
    print(f"Epoch {epoch} complete. Optimizer step {expected_step}.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--lr-factor", type=float, default=1.0)
    parser.add_argument("--memory-profile", choices=("auto","low","standard"), default="auto",
                        help="Auto selects a profiled joint training schedule using free VRAM; resume preserves the committed schedule")
    parser.add_argument("--finalize-only", action="store_true",
                        help="Finalize a fully computed last-update snapshot without performing training updates")
    args = parser.parse_args()
    if args.epoch < 1 or not math.isfinite(args.lr_factor) or args.lr_factor <= 0 or (args.epoch == 1 and args.lr_factor != 1.0):
        parser.error("Expected epoch >= 1 and a positive finite lr factor; epoch 1 must replay at factor 1.")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root/".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.epoch, args.lr_factor, args.finalize_only, args.memory_profile)
