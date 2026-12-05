"""Train G52 on complete native train trajectories paired with the frozen G51 codec."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.data.latent_cache import _model_from_payload
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g21_stage2 import endpoint_loss
from scripts.train_g45_stop_sigma import TerminalCodec
from scripts.train_g48_source_supervision import h2_objective
from scripts.verify_candidate_resume import model_state_sha256


PROJECT = _PROJECT_ROOT
ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model"))
ROOT = ARCHIVE / "g52_stage2_full"
STUDY = ARCHIVE / "g30_stage2_training_seeds/study_design.json"
CLIP = ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
CASE_NAMES = ("re300k", "re3m")
FRAME_COUNTS = (1251, 2001)
WARM_UPDATES = 270
SEED = 42
SELECTED_CODEC_PARENT = "8251fd86ec395bca421cafb768f5a6bff1747d73aee82e8ad3d6094a84863a81"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def schedule(epoch, batch_size):
    """Epoch zero uses the separate two-window warm-up budget, all later epochs cover every start."""
    windows = [(slot, start) for slot, count in enumerate(FRAME_COUNTS) for start in range(count - 5)]
    rng = torch.Generator().manual_seed(52000 + epoch)
    indices = torch.randperm(len(windows), generator=rng).tolist()
    if epoch == 0:
        batch_size = 2
        indices = indices[:WARM_UPDATES * batch_size]
    return [[windows[i] for i in indices[j:j + batch_size]] for j in range(0, len(indices), batch_size)]


class Inputs:
    def __init__(self, root, device):
        self.manifest = read(root / "manifest.json")
        self.segments = read(root / "segments.json")
        files = self.manifest["files"]
        if (self.manifest["segments_sha256"] != sha256_file(root / "segments.json")
                or self.manifest["blind_used"] or self.manifest["stage2_ancestors"] != 2):
            raise ValueError("unexpected cache provenance")
        if len(self.segments) != 2 or len(files) != 2:
            raise ValueError("expected exactly the two complete train parents")
        self.z, self.b, self.field, geometry = [], [], [], []
        self.codec_path = Path(self.manifest["codec_path"])
        if (self.manifest["trained_checkpoint_sha256"] != SELECTED_CODEC_PARENT
                or sha256_file(self.codec_path) != self.manifest["codec_sha256"]):
            raise ValueError("frozen G51 codec digest mismatch")
        for slot, (seg, row) in enumerate(zip(self.segments, files, strict=True)):
            n = FRAME_COUNTS[slot]
            if (row["slot"] != slot or row["frames"] != n or seg["split"] != "train"
                    or round(seg["conditions"]["reynolds_number"]) != (300000, 3000000)[slot]):
                raise ValueError("unexpected training trajectory, split or length")
            if (seg["case_id"] != CASE_NAMES[slot] or row["codec"] != self.manifest["codec_sha256"]
                    or row["source_sha256"] != seg["full_file_sha256"]):
                raise ValueError("inconsistent codec or native source in per-case cache")
            for key, checksum in (("z", "sha256"), ("b", "b_sha256"), ("geometry", "geometry_sha256")):
                if sha256_file(row[key]) != row[checksum]:
                    raise ValueError(f"changed {key} cache for {CASE_NAMES[slot]}")
            np.testing.assert_array_equal(seg["step_indices"], np.arange(1, n + 1))
            times = np.asarray(seg["time_physical_s"])
            if len(times) != n or not np.all(np.diff(times) > 0):
                raise ValueError("invalid native timestamps")
            for key, arrays in (("z", self.z), ("b", self.b), ("fields", self.field)):
                a = np.load(row[key], mmap_mode="r")
                if len(a) != n or a.dtype != np.float32:
                    raise ValueError(f"invalid {key} cache for {CASE_NAMES[slot]}")
                arrays.append(a)
            geo = np.load(row["geometry"])
            if (self.z[-1].ndim != 5 or self.z[-1].shape[1] != 256
                    or self.b[-1].shape != (n, 6) or self.field[-1].shape[1:] != (4, *geo.shape[-3:])):
                raise ValueError("inconsistent cached tensor grid or channels")
            geometry.append(geo)
        self.geometry = torch.from_numpy(np.stack(geometry)).to(device)
        self.spacing = self.segments[0]["spacing_star"]
        np.testing.assert_array_equal(self.spacing, self.segments[1]["spacing_star"])

    def batch(self, windows, physical):
        # CPU worker prepares non-overlapping allocations while the preceding batch runs.
        def stack(rows):
            return torch.from_numpy(np.stack(rows)).pin_memory()
        z, b = [stack([arr[s][j:j + 6] for s, j in windows]) for arr in (self.z, self.b)]
        y = stack([self.field[s][j + 5] for s, j in windows]) if physical else None
        conditions = [self.segments[s]["conditions"] for s, j in windows]
        issue = [self.segments[s]["time_physical_s"][j + 3] for s, j in windows]
        return z, b, y, conditions, issue


def physical_target(normalized, stats, geometry):
    # Restore the native CFD frame to SI from its true stored per-frame normalisation.
    scale = stats[:, [4, 4, 4, 5], None, None, None]
    target = normalized * scale + stats[:, :4, None, None, None]
    return torch.where(geometry[:, :1] > 0.5, target, 0.0)


def bindings(args, data, study):
    code = [Path(__file__), PROJECT / "scripts/train_g21_stage2.py", PROJECT / "scripts/train_g48_source_supervision.py",
            PROJECT / "scripts/train_g45_stop_sigma.py", PROJECT / "src/flow3d/training/rollout_objective.py",
            PROJECT / "src/flow3d/models/flow_matching.py", PROJECT / "src/flow3d/models/conditions.py",
            PROJECT / "src/flow3d/models/dynamics.py"]
    return dict(trained_checkpoint_sha256=SELECTED_CODEC_PARENT, codec_sha256=data.manifest["codec_sha256"],
                target_si_source="native CFD per-frame normalized FP32 field inverted using its true FP32 statistics",
                cache_manifest_sha256=sha256_file(args.cache / "manifest.json"),
                segments_sha256=sha256_file(args.cache / "segments.json"), clip_weights_sha256=study["clip_weights_sha256"],
                source_code={p.name: sha256_file(p) for p in code}, study_sha256=sha256_file(STUDY),
                batch_size=args.batch_size, warm_batch_size=2, warm_updates=WARM_UPDATES, schedule_seed_base=52000,
                optimizer="AdamW", cold_initialization_seed=SEED, training_secant=False, history_clock_cap=2,
                training_arm="G41 detached H1/H2 warmup then G48 B_source", h2_source_weight=0.5,
                target_leads=[1, 2], history_length=4, member_seeds=study["member_seeds"],
                ode_steps=4, source_sigma=0.05, preserved_blind_split=True)


def save_checkpoint(root, model, opt, initial_hash, protocol, epoch, batches, rows, step, frozen_digest, seconds, peak):
    flat = [tuple(w) for r in rows for w in r["windows"]]
    expected = [w for batch in batches[:len(rows)] for w in batch]
    if flat != expected or len(set(flat)) != len(flat):
        raise ValueError("completed updates disagree with the registered unique-window schedule")
    coverage = Counter(CASE_NAMES[s] for s, j in flat)
    if epoch and len(rows) == len(batches) and tuple(coverage[name] for name in CASE_NAMES) != (1246, 1996):
        raise ValueError("full epoch did not cover every eligible native window")
    adam_steps = [int(state["step"]) for state in opt.state.values()]
    if len(adam_steps) != 67 or set(adam_steps) != {step}:
        raise ValueError("incomplete optimizer update")
    meta = dict(protocol, epoch=epoch, optimizer_updates=step, batch_in_epoch=len(rows),
                format="flow3d.g52.stage2.v1", epoch_complete=len(rows) == len(batches),
                learning_rate=opt.param_groups[0]["lr"], initial_parameter_sha256=initial_hash)
    path = root / "checkpoints" / f"update{step:08d}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "save"
        staging.mkdir()
        save_flow_matching(model, staging / "forecaster.pt", meta)
        torch.save(opt.state_dict(), staging / "optimizer.pt")
        torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), staging / "rng.pt")
        receipt = dict(metadata=meta, bindings_sha256=sha256_json(protocol), windows=len(flat),
                       per_case=dict(coverage), schedule_sha256=sha256_json(batches),
                       actual_prefix_sha256=sha256_json(flat), elapsed_epoch_seconds=seconds,
                       cuda_peak_allocated_bytes=peak, frozen_codec_state_sha256=frozen_digest,
                       parameter_sha256=model_state_sha256(dict(model.named_parameters())),
                       file_sha256={k: sha256_file(staging / k) for k in ("forecaster.pt", "optimizer.pt", "rng.pt")})
        with (staging / "batches.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        receipt["file_sha256"]["batches.jsonl"] = sha256_file(staging / "batches.jsonl")
        write(staging / "training_summary.json", receipt)
        staging.rename(path)
    if epoch and meta["epoch_complete"]:
        publish_final(root, path)
    print(f"checkpoint {path.name} epoch={epoch} batches={len(rows)}/{len(batches)} coverage={dict(coverage)} "
          f"loss={rows[-1]['total']:.6g} seconds={seconds:.1f}", flush=True)
    return path


def publish_final(root, path):
    link = root / f".final.{os.getpid()}"
    link.unlink(missing_ok=True)
    link.symlink_to(path.relative_to(root), target_is_directory=True)
    link.replace(root / "final")


def load_checkpoint(path, protocol, device, batches):
    receipt = read(path / "training_summary.json")
    if receipt["bindings_sha256"] != sha256_json(protocol):
        raise ValueError(f"resume requires the same model, data, code and batch schedule as {path}")
    for name, expected in receipt["file_sha256"].items():
        if sha256_file(path / name) != expected:
            raise ValueError(f"failed resume integrity check at {path / name}")
    model, meta = load_flow_matching(path / "forecaster.pt", device)
    if meta != receipt["metadata"] or any(meta[k] != v for k, v in protocol.items()):
        raise ValueError("forecaster metadata changed")
    rows = [json.loads(line) for line in (path / "batches.jsonl").read_text().splitlines()]
    if (len(rows) != meta["batch_in_epoch"] or receipt["schedule_sha256"] != sha256_json(batches)
            or [r["windows"] for r in rows] != [[list(w) for w in batch] for batch in batches[:len(rows)]]):
        raise ValueError("resume window schedule mismatch")
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location=device, weights_only=True))
    rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    return model, opt, receipt, rows


def optimize(model, optimizer, data, codec, windows, batch, step, phase, study):
    z, b, y, conditions, times = batch
    z, b = z.cuda(non_blocking=True), b.cuda(non_blocking=True)
    generators = [torch.Generator(device="cuda").manual_seed(SEED + offset + 2 * step) for offset in (1, 2)]
    optimizer.zero_grad(set_to_none=True)
    if phase == 0:
        cfm, bg = endpoint_loss(model, z, b, conditions, times, 2, *generators, context_noise=study["context_noise"])
        total = cfm.mean() + bg.mean()
        physics = {}
    else:
        geo = data.geometry[[s for s, j in windows]]
        target = physical_target(y.cuda(non_blocking=True), b[:, 5], geo)
        def decode(latent, background):
            return codec.decode(latent, geo, b=background, spacing_zyx=data.spacing)["phys_fields"]
        base, source, total = h2_objective(model, z, b, conditions, times, generators, decode_si=decode,
                                           target_si=target, mask=geo[:, 0], context_noise=study["context_noise"])
        cfm, bg = base.cfm, base.background
        physics = dict(source_cfm=source.item(), physical=base.physical.item(),
                       velocity_mse=base.velocity_mse.item(), pressure_mse=base.pressure_mse.item())
    if not torch.isfinite(total):
        raise ValueError(f"nonfinite objective at update {step + 1}")
    total.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), study["gradient_clip_norm"], error_if_nonfinite=True)
    if any(p.grad is not None for p in codec.parameters()):
        raise ValueError("gradient reached frozen G51 codec parameters")
    optimizer.step()
    return dict(update=step + 1, windows=windows, total=total.item(), gradient_norm=grad.item(),
                supervised_seed=SEED + 1 + 2 * step, rollout_seed=SEED + 2 + 2 * step,
                cfm=cfm.detach().tolist(), background=bg.detach().tolist(), **physics)


def new_model(study, seed):
    torch.manual_seed(seed)
    return FlowMatchingForecaster(256, 4, study["width"], study["num_heads"], .05, 4, candidate_conditions=True,
                                  structured_actions=True, history_secant=False, history_clock_cap=2)


def measure_batch(size, data, codec, study):
    # An isolated model and disjoint RNG/schedule namespace, including a discarded full optimizer update.
    model = new_model(study, 52042).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=study["learning_rate"], weight_decay=study["weight_decay"])
    starts = [w for batch in schedule(9001, size) for w in batch]
    batches = [starts[i:i + size] for i in range(0, (1 + max(4, 32 // size)) * size, size)]
    windows = [(i % 2, 0) for i in range(size)]
    optimize(model, opt, data, codec, windows, data.batch(windows, True), 100000, 1, study)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    with ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(data.batch, batches[0], True)
        for i, windows in enumerate(batches):
            batch = future.result()
            if i + 1 < len(batches):
                future = loader.submit(data.batch, batches[i + 1], True)
            optimize(model, opt, data, codec, windows, batch, 100001 + i, 1, study)
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    return dict(batch_size=size, timed_windows=sum(map(len, batches)), seconds=elapsed,
                windows_per_second=sum(map(len, batches)) / elapsed, peak_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def benchmark(args, data, codec, study):
    results = []
    for size in args.benchmark_batches:
        try:
            result = measure_batch(size, data, codec, study)
        except torch.OutOfMemoryError:
            result = dict(batch_size=size, error="CUDA out of memory")
        results.append(result)
        print("H2 throughput", result, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    successful = [r for r in results if "windows_per_second" in r]
    if not successful:
        raise ValueError("no requested H2 batch fit")
    report = dict(device=torch.cuda.get_device_name(), codec_sha256=data.manifest["codec_sha256"],
                  cache_manifest_sha256=sha256_file(args.cache / "manifest.json"), results=results,
                  fastest_batch_size=max(successful, key=lambda r: r["windows_per_second"])["batch_size"])
    tmp = args.output / ".benchmark.tmp.json"
    write(tmp, report)
    tmp.replace(args.output / "benchmark.json")


def train(args):
    study = read(STUDY)
    if sha256_file(CLIP) != study["clip_weights_sha256"]:
        raise ValueError("frozen CLIP weights do not match registration")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(CLIP)
    torch.set_num_threads(args.cpu_threads)
    flags = study["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    if not torch.cuda.is_bf16_supported():
        raise ValueError("the registered G52 training run requires CUDA BF16")
    device = torch.device("cuda")
    data = Inputs(args.cache, device)
    protocol = bindings(args, data, study)
    payload = CheckpointManager(data.codec_path.parent).verify_checkpoint(
        data.codec_path, expected_sha256=data.manifest["codec_sha256"]
    )
    codec = TerminalCodec(_model_from_payload(payload, device))
    del payload
    if args.benchmark_batches:
        benchmark(args, data, codec, study)
        return
    frozen_digest = model_state_sha256(codec.state_dict())
    expected_initial = study["per_seed"][str(SEED)]["initial_parameter_sha256"]
    runs = sorted((args.output / "checkpoints").glob("update*"))
    step = epoch = 0
    rows, seconds, peak = [], 0., 0
    if runs:
        saved = read(runs[-1] / "training_summary.json")
        epoch = saved["metadata"]["epoch"]
        model, optimizer, saved, rows = load_checkpoint(runs[-1], protocol, device, schedule(epoch, args.batch_size))
        meta = saved["metadata"]
        if saved["frozen_codec_state_sha256"] != frozen_digest or meta["initial_parameter_sha256"] != expected_initial:
            raise ValueError("model or codec binding changed")
        step = meta["optimizer_updates"]
        if meta["epoch_complete"]:
            if epoch:
                publish_final(args.output, runs[-1])
            epoch += 1
            rows = []
        else:
            seconds, peak = saved["elapsed_epoch_seconds"], saved["cuda_peak_allocated_bytes"]
            if args.next_epoch_lr is not None and args.next_epoch_lr != meta["learning_rate"]:
                raise ValueError("a changed learning rate applies only at a completed epoch boundary")
    else:
        model = new_model(study, SEED)
        if model_state_sha256(dict(model.named_parameters())) != expected_initial:
            raise ValueError("cold-start weights differ from the registered seed-42 initialization")
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=study["learning_rate"], weight_decay=study["weight_decay"])
    model.train()
    while epoch <= args.epochs:
        batches = schedule(epoch, args.batch_size)
        if epoch and not rows and args.next_epoch_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.next_epoch_lr
        print(f"start epoch={epoch} update={step} next_batch={len(rows)+1}/{len(batches)} "
              f"lr={optimizer.param_groups[0]['lr']}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        with ThreadPoolExecutor(max_workers=1) as loader:
            future = loader.submit(data.batch, batches[len(rows)], bool(epoch))
            for ci in range(len(rows), len(batches)):
                batch = future.result()
                if ci + 1 < len(batches):
                    future = loader.submit(data.batch, batches[ci + 1], bool(epoch))
                row = optimize(model, optimizer, data, codec, batches[ci], batch, step, epoch, study)
                rows.append(row)
                step += 1
                if ci % 25 == 0:
                    print(f"epoch={epoch} batch={ci+1}/{len(batches)} loss={row['total']:.6g} "
                          f"cuda_peak_gib={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
                if (ci + 1) % args.checkpoint_every == 0 or ci + 1 == len(batches):
                    if frozen_digest != model_state_sha256(codec.state_dict()):
                        raise ValueError("frozen G51 codec tensors changed")
                    peak = max(peak, torch.cuda.max_memory_allocated())
                    save_checkpoint(args.output, model, optimizer, expected_initial, protocol, epoch, batches,
                                    rows, step, frozen_digest, seconds + monotonic() - start, peak)
        rows, seconds, peak = [], 0., 0
        epoch += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=ROOT / "train")
    parser.add_argument("--epochs", type=int, default=1, help="total complete post-warmup epochs to reach")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--next-epoch-lr", type=float, help="set LR starting at the next complete epoch boundary")
    parser.add_argument("--benchmark-batches", nargs="+", type=int,
                        help="measure full G48 H2 training throughput with disposable models for these batch sizes")
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.cpu_threads, args.checkpoint_every, *(args.benchmark_batches or [])) < 1
            or args.next_epoch_lr is not None and not (np.isfinite(args.next_epoch_lr) and args.next_epoch_lr > 0)):
        parser.error("budgets, thread counts and learning rates must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
