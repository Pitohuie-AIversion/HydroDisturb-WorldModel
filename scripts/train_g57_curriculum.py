"""Paired frozen-G51 continuation from fixed_fm H4 with matched decoded CFD targets."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

import evaluate_stage2_improvements as native
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from flow3d.training.rollout_objective import rollout_objective
from scripts.train_g45_stop_sigma import TerminalCodec
from stage1.io.checkpoint import sha256_file, sha256_json


PARENT_SHA = "8561fd007986b34187951febf904a65dee7bdd1015eabe6e66040ec5563cac7d"
BATCH = 4
DEVICE = torch.device("cuda")


def plan_windows(data, args):
    generator = torch.Generator().manual_seed(args.seed)
    batches = []
    stages = [(4, args.warm_windows), *((h, args.phase_windows) for h in args.horizons)]
    for horizon, count in stages:
        windows = data.build_windows(horizon)
        if count > len(windows):
            raise ValueError(f"H{horizon} has {len(windows)} unique windows, requested {count}")
        order = torch.randperm(len(windows), generator=generator).tolist()[:count]
        chosen = [windows[i] for i in order]
        batches.extend((horizon, chosen[j:j + BATCH]) for j in range(0, len(chosen), BATCH))
    return batches


def fetch_targets(data, batch):
    horizon, rows = batch
    z, b, final, conditions, times = data.batch(rows, horizon, include_terminal_field=True)
    fields = {h: torch.from_numpy(np.stack([data.field[s][j + 3 + h] for s, j in rows])).pin_memory()
              for h in range(4, horizon, 4)}
    fields[horizon] = final
    return z, b, fields, conditions, times


def update(model, decoder, data, optimizer, batch, payload, seed, index, control):
    horizon, rows = batch
    z, b, fields, conditions, times = payload
    z, b = z.to(DEVICE, non_blocking=True), b.to(DEVICE, non_blocking=True)
    geo = data.geometry[[s for s, _ in rows]]
    labels = {h: native.physical_target(y.to(DEVICE, non_blocking=True), b[:, 3 + h], geo)
              for h, y in fields.items()}

    def decode(latent, background):
        return decoder.decode(latent, geo, b=background, spacing_zyx=data.spacing)["phys_fields"]

    supervised = torch.Generator(device=DEVICE).manual_seed(seed + 1000 + 2 * index)
    rollout = torch.Generator(device=DEVICE).manual_seed(seed + 1001 + 2 * index)
    drop = torch.rand(len(rows), device=DEVICE, generator=supervised) < model.history_regime_dropout
    terminal = labels.pop(horizon)
    loss = rollout_objective(
        model, z, b, conditions, times, horizon, supervised, rollout, arm="B",
        decode_si=decode, target_si=terminal, fluid_mask=geo[:, 0], context_noise=.003,
        supervised_leads=range(1, horizon + 1), near_wall_weight=2., wall_sdf_tau=.5,
        sdf_over_d=geo[:, 1:2], regime_drop_mask=drop, physical_weight=.05,
        intermediate_si_targets=labels, refresh_after=tuple(labels) if control else (),
    )
    if not torch.isfinite(loss.total):
        raise FloatingPointError(f"non-finite loss on update {index + 1}")
    optimizer.zero_grad(set_to_none=True)
    loss.total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(cfm=loss.cfm.detach().mean().item(), background=loss.background.detach().mean().item(),
                physical=loss.physical.detach().item(), total=loss.total.detach().item(),
                gradient_norm=norm.item())


def checkpoint(path, model, optimizer, records, protocol_sha):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(parameters=model.state_dict(), optimizer=optimizer.state_dict(), records=records,
                    protocol_sha256=protocol_sha), tmp)
    tmp.replace(path)


def train(args, directory):
    native_root = args.archive
    parent = native_root / "stage2_fixed_eval_v2/checkpoints/fixed_fm/epoch04/forecaster.pt"
    cache = native_root / "g52_stage2_full/cache"
    clip = native_root / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    if sha256_file(parent) != PARENT_SHA:
        raise ValueError("the registered frozen-codec H4 parent has changed")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    torch.manual_seed(args.seed)
    data = native.G52TrainInputs(cache, DEVICE)
    native.apply_precision_flags(data.manifest)
    cache_sha = sha256_file(cache / "manifest.json")
    if sha256_file(clip) != data.manifest["clip_weights_sha256"]:
        raise ValueError("the CLIP weights differ from the bound training cache")
    model, meta = load_flow_matching(parent, DEVICE)
    if (meta["codec_sha256"] != data.manifest["codec_sha256"] or meta["cache_manifest_sha256"] != cache_sha
            or meta["rollout_steps"] != 4 or model.history_length != 4 or model.history_clock_cap != 2):
        raise ValueError("the H4 parent does not match the frozen G51 cache or history protocol")
    batches = plan_windows(data, args)
    steps = sum(h * len(rows) for h, rows in batches)
    windows = sum(len(rows) for _, rows in batches)
    train_counts = Counter(native.TRAIN_CASES[s] for _, rows in batches for s, _ in rows)
    phase_windows = Counter()
    segments = Counter()
    for h, rows in batches:
        phase_windows[str(h)] += len(rows)
        length = 4 if args.arm == "control" else h
        segments[str(length)] += h // length * len(rows)
    schedule_sha = sha256_json(batches)
    contract = dict(
        format="flow3d.g57.curriculum.v1", arm=args.arm, parent_sha256=PARENT_SHA,
        parent=str(parent), cache_manifest_sha256=cache_sha, codec_sha256=meta["codec_sha256"],
        train_cases=list(native.TRAIN_CASES), training_window_counts_by_case=dict(train_counts),
        development_used=False, blind_used=False, global_batch=BATCH, warm_windows=args.warm_windows,
        phase_windows=dict(phase_windows), horizons=args.horizons, seed=args.seed, schedule_sha256=schedule_sha,
        history_length=4, history_clock_cap=2, ode_steps=model.ode_steps, source_sigma=model.source_sigma,
        history_secant=model.history_secant, history_regime_dropout=model.history_regime_dropout,
        optimizer_initialization="new AdamW for both arms; H4 parent has no archived optimizer state",
        learning_rate=2e-5, weight_decay=.001, gradient_clip=1., context_noise=.003,
        physical_weight=.05, near_wall_weight=2., wall_sdf_tau=.5,
        feedback_gradient="detached after every step, as in parent Stage B",
        si_targets="every fourth lead; equal average using the initial issue-frame CFD scales",
        history_refresh="each fourth lead except the endpoint" if args.arm == "control" else "none",
        supervised_leads="all physical leads", issue_windows=windows, physical_steps=steps,
        euler_evaluations=steps * model.ode_steps, cfm_evaluations=steps, decoded_targets=steps // 4,
        updates=len(batches), segments_by_horizon=dict(segments),
        trainer_sha256=sha256_file(__file__), objective_sha256=sha256_file(rollout_objective.__code__.co_filename),
    )
    protocol_sha = sha256_json(contract)
    registration = directory / "protocol.json"
    if registration.exists() and native.read_json(registration) != contract:
        raise ValueError(f"registered protocol differs in {directory}")
    native.write_json(registration, contract)
    summary_path, final_path = directory / "training.json", directory / "forecaster.pt"
    if summary_path.exists():
        summary = native.read_json(summary_path)
        if summary["protocol_sha256"] != protocol_sha or sha256_file(final_path) != summary["forecaster_sha256"]:
            raise ValueError("invalid previously completed run")
        print(f"Already complete: {directory}", flush=True)
        return

    codec, _ = native._load_stage1_codec(data.codec_path, DEVICE)
    codec.eval().requires_grad_(False)
    decoder = TerminalCodec(codec)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.001)
    records = []
    recovery = directory / "resume.pt"
    if recovery.exists():
        saved = torch.load(recovery, map_location="cpu", weights_only=True)
        if saved["protocol_sha256"] != protocol_sha:
            raise ValueError("resume checkpoint protocol mismatch")
        model.load_state_dict(saved["parameters"])
        optimizer.load_state_dict(saved["optimizer"])
        records = saved["records"]
        del saved
    torch.cuda.reset_peak_memory_stats()
    first = len(records)
    print(f"{args.arm} resuming at {first}/{len(batches)}, {windows} windows / {steps} physical steps", flush=True)
    with ThreadPoolExecutor(max_workers=1) as loader:
        pending = loader.submit(fetch_targets, data, batches[first]) if first < len(batches) else None
        for index in range(first, len(batches)):
            torch.cuda.synchronize()
            start = monotonic()
            h, rows = batches[index]
            payload = pending.result()
            if index + 1 < len(batches):
                pending = loader.submit(fetch_targets, data, batches[index + 1])
            metrics = update(model, decoder, data, optimizer, batches[index], payload,
                             args.seed, index, args.arm == "control")
            torch.cuda.synchronize()
            records.append(dict(update=index + 1, horizon=h, windows=rows, seconds=monotonic() - start,
                                peak_bytes=torch.cuda.max_memory_allocated(), **metrics))
            if (index + 1) % args.save_every == 0 or index + 1 == len(batches) or index + 1 == args.warm_updates:
                checkpoint(recovery, model, optimizer, records, protocol_sha)
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(batches):
                print(f"{args.arm} {index+1}/{len(batches)} H{h} loss={metrics['total']:.6g} "
                      f"seconds={records[-1]['seconds']:.2f}", flush=True)
    if any(p.grad is not None for p in codec.parameters()):
        raise RuntimeError("frozen codec received gradient")
    # Stage a complete serialisation so a retry after a partial finalisation is safe.
    with TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / "forecaster.pt"
        final_meta = dict(meta, name=f"g57_{args.arm}", stage="g57_paired_continuation",
                          parent_sha256=PARENT_SHA, protocol_sha256=protocol_sha,
                          optimizer_updates=meta["optimizer_updates"] + len(batches), g57_updates=len(batches),
                          rollout_steps=max(int(h) for h in segments), train_cases=list(native.TRAIN_CASES),
                          inference_codec_sha256=meta["codec_sha256"])
        save_flow_matching(model.eval(), staged, final_meta)
        staged.replace(final_path)
    native.write_json(summary_path, dict(**contract, records=records, protocol_sha256=protocol_sha,
                      forecaster_sha256=sha256_file(final_path), resume_sha256=sha256_file(recovery),
                      elapsed_training_seconds=sum(r["seconds"] for r in records),
                      peak_allocated_bytes=max(r["peak_bytes"] for r in records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("control", "curriculum"))
    parser.add_argument("--archive", type=Path, default=Path(os.getenv("FLOW3D_ARCHIVE_ROOT", "/root/autodl-tmp/model")))
    parser.add_argument("--output", type=Path, help="study root; each arm uses its own subdirectory")
    parser.add_argument("--warm-windows", type=int, default=32)
    parser.add_argument("--phase-windows", type=int, default=3230, help="native windows per long-horizon phase")
    parser.add_argument("--horizons", type=int, nargs="+", default=[8])
    parser.add_argument("--seed", type=int, default=57001)
    parser.add_argument("--save-every", type=int, default=32)
    args = parser.parse_args()
    if (args.warm_windows < 0 or args.phase_windows < 1 or args.save_every < 1
            or any(h < 8 or h % 4 for h in args.horizons) or args.horizons != sorted(set(args.horizons))):
        parser.error("use increasing horizons in multiples of four (>=8), and valid window/checkpoint counts")
    args.warm_updates = (args.warm_windows + BATCH - 1) // BATCH
    directory = (args.output or args.archive / "g57_curriculum") / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, directory)


if __name__ == "__main__":
    main()
