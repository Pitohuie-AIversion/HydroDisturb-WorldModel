"""Train or benchmark matched dense 4/32-history forecasts on the developing Re300k wake."""
from __future__ import annotations

import argparse
import fcntl
import gc
import math
import os
from pathlib import Path
import signal
import statistics
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_stage2_improvements as native
from scripts.train_g45_stop_sigma import TerminalCodec
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.flow_matching import save_flow_matching
from flow3d.training.rollout_objective import _field_losses, rollout_objective
from stage1.io.checkpoint import sha256_file, sha256_json

HORIZON = 4
MAX_HISTORY = 32
DEVICE = torch.device("cuda")
ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", "/root/autodl-tmp/model"))
stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True
    print(f"Received signal {signum}; saving after the current optimizer update", flush=True)


def origins(start, stop):
    return list(range(start + MAX_HISTORY - 1, stop - HORIZON))


def chunks(sequence, size):
    for i in range(0, len(sequence), size):
        yield sequence[i:i + size]


def seeded(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


class Data:
    """Preload only the allowed Re300k training and validation frame intervals."""
    def __init__(self, args):
        root = args.archive / "g52_stage2_full/cache"
        self.manifest_sha = sha256_file(root / "manifest.json")
        manifest = native.read_json(root / "manifest.json")
        native.apply_precision_flags(manifest)
        if (manifest["trained_checkpoint_sha256"] != native.SELECTED_CODEC_PARENT
                or manifest["blind_used"] or manifest["segments_sha256"] != sha256_file(root / "segments.json")):
            raise ValueError("unexpected G52 cache provenance")
        row = manifest["files"][0]
        seg = native.read_json(root / "segments.json")[0]
        self.condition = seg["conditions"]
        if (row["case_id"] != seg["case_id"] or row["case_id"] != "re300k" or seg["split"] != "train"
                or self.condition["reynolds_number"] != 300000 or row["source_sha256"] != seg["full_file_sha256"]
                or row["codec"] != manifest["codec_sha256"] or row["frames"] != 1251):
            raise ValueError("expected the complete native Re300k training parent")
        self.codec_path = Path(manifest["codec_path"])
        self.codec_sha = manifest["codec_sha256"]
        self.clip_path = args.archive / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
        for filename, expected in [
            (self.codec_path, self.codec_sha), (self.clip_path, manifest["clip_weights_sha256"]),
            (row["z"], row["sha256"]), (row["b"], row["b_sha256"]), (row["geometry"], row["geometry_sha256"]),
        ]:
            if sha256_file(Path(filename)) != expected:
                raise ValueError(f"invalid bound G52 artifact: {filename}")
        os.environ["FLOW3D_CLIP_WEIGHTS"] = str(self.clip_path)
        np.testing.assert_array_equal(seg["step_indices"], np.arange(1, 1252))
        self.times = seg["time_physical_s"]
        self.spacing = seg["spacing_star"]
        self.geometry = torch.from_numpy(np.load(row["geometry"])).unsqueeze(0).to(DEVICE)
        self.blocks = {}
        arrays = {key: np.load(row[key], mmap_mode="r") for key in ("z", "b", "fields")}
        for key, shape in (("z", (1251, 256, 8, 12, 24)), ("b", (1251, 6)),
                           ("fields", (1251, 4, *self.geometry.shape[-3:]))):
            if arrays[key].shape != shape or arrays[key].dtype != np.float32:
                raise ValueError(f"unexpected {key} cache array")
        for name, start, stop in (("train", args.train_start, args.train_stop),
                                  ("val", args.val_start, args.val_stop)):
            dt = np.diff(self.times[start:stop])
            np.testing.assert_allclose(dt, self.condition["dt_phys_s"], rtol=2e-4, atol=2e-6)
            block = {}
            for key, arr in arrays.items():
                # Copy bounded blocks in small slices, without a second trajectory-sized temporary.
                on_host = key == "fields" and args.fields_device == "ram"
                store = torch.empty((stop - start, *arr.shape[1:]), dtype=torch.float32,
                                    device="cpu" if on_host else DEVICE)
                for i in range(0, stop - start, 16):
                    j = min(stop - start, i + 16)
                    store[i:j].copy_(torch.from_numpy(np.array(arr[start+i:start+j])))
                block[key] = store
            self.blocks[name] = (start, block)
        print(f"Loaded Re300k train/validation tensors; fields on {args.fields_device}", flush=True)

    def batch(self, split, issues, history):
        start, block = self.blocks[split]
        ids = torch.tensor(issues, dtype=torch.long, device=DEVICE) - start
        offsets = torch.arange(1 - history, HORIZON + 1, device=DEVICE)
        frames = ids[:, None] + offsets[None]
        z, b = block["z"][frames], block["b"][frames]
        geo = self.geometry.expand(len(issues), -1, -1, -1, -1)
        if block["fields"].is_cuda:
            frame = block["fields"][ids + HORIZON]
        else:
            cpu_ids = torch.tensor([i - start + HORIZON for i in issues])
            frame = block["fields"].index_select(0, cpu_ids).to(DEVICE)
        y = native.physical_target(frame, b[:, -1], geo)
        return z, b, geo, y, [self.condition] * len(issues), [self.times[i] for i in issues]


def make_model(history, seed):
    def construct(length):
        torch.manual_seed(seed)
        return FlowMatchingForecaster(
            256, length, width=64, num_heads=4, source_sigma=.015, ode_steps=4,
            candidate_conditions=True, structured_actions=True, history_secant=False,
            streamwise_conv=True, b_conditioned_delta=True, anti_shortcut=True,
            history_regime_dropout=.25, history_clock_cap=None,
        )
    shared = construct(4)
    if history == 4:
        return shared.to(DEVICE)
    model = construct(history)
    with torch.no_grad():
        for (name, short), (other, long) in zip(shared.named_parameters(), model.named_parameters(), strict=True):
            if name != other:
                raise ValueError(f"model parameter order mismatch at {name}")
            if short.shape == long.shape:
                long.copy_(short)
            elif name == "dynamics.time_pos":
                long[-4:].copy_(short)
            elif name == "dynamics.background_rate.0.weight":
                long[:, :model.width].copy_(short[:, :model.width])
                long[:, -24:].copy_(short[:, -24:])
            else:
                raise ValueError(f"unexpected history-dependent parameter {name}")
    return model.to(DEVICE)


def decoded(decoder, latent, background, geo, spacing, precision):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        return decoder.decode(latent, geo, b=background, spacing_zyx=spacing)["phys_fields"].float()


def check_precision(decoder, data, args):
    # The temporal model already uses its registered BF16 autocast. Test decoder BF16
    # against the native decoder on the same SI field and both input derivatives.
    issues = [origins(args.train_start, args.train_stop)[0]]
    z, b, geo, y, _, _ = data.batch("train", issues, 4)
    outputs = []
    for precision in ("native", "bf16"):
        latent = z[:, -1].detach().requires_grad_()
        background = b[:, -1].detach().requires_grad_()
        field = decoded(decoder, latent, background, geo, data.spacing, precision)
        su, sp = b[:, 3, 4:].unbind(-1)
        units = torch.stack((su, su, su, sp, su, sp), -1).clamp_min(1e-6)
        velocity, pressure = _field_losses(field, y, geo[:, 0], units, near_wall_weight=2.,
                                           sdf_over_d=geo[:, 1:2], wall_sdf_tau=.5)
        loss = (velocity + pressure) * .5
        dz, db = torch.autograd.grad(loss, (latent, background))
        outputs.append((field.detach(), dz, db, loss.detach()))
    errors = [(torch.linalg.vector_norm(x.float() - y.float()) /
               torch.linalg.vector_norm(x.float()).clamp_min(1e-20)).item() for x, y in zip(*outputs)]
    names = ("field", "latent_gradient", "background_gradient", "loss")
    passed = all(math.isfinite(v) and v <= limit for v, limit in zip(errors, (.025, .15, .15, .05)))
    return dict(passed=passed, relative_l2=dict(zip(names, errors)), tolerances=dict(zip(names, (.025, .15, .15, .05))))


def objective(model, decoder, data, issues, precision, seed):
    z, b, geo, y, conditions, times = data.batch("train", issues, model.history_length)
    def decode(latent, background):
        return decoded(decoder, latent, background, geo, data.spacing, precision)
    return rollout_objective(
        model, z, b, conditions, times, HORIZON, seeded(seed), seeded(seed+1), arm="B",
        decode_si=decode, target_si=y, fluid_mask=geo[:, 0], context_noise=.003,
        supervised_leads=(1, 2, 3, 4), near_wall_weight=2., wall_sdf_tau=.5,
        sdf_over_d=geo[:, 1:2], physical_weight=.05, clock_cap=False,
    )


@torch.inference_mode()
def validate(model, decoder, data, issues, microbatch):
    model.eval()
    results = torch.zeros(2, device=DEVICE)
    for group in chunks(issues, microbatch):
        z, b, geo, y, conditions, times = data.batch("val", group, model.history_length)
        z, b = z[:, :model.history_length], b[:, :model.history_length]
        su, sp = b[:, -1, 4:].unbind(-1)
        units = torch.stack((su, su, su, sp, su, sp), -1).clamp_min(1e-6)
        rngs = [seeded(9100 + i) for i in group]
        for lead in range(1, HORIZON + 1):
            nz, nb = model.sample_step(z, b, conditions, times, lead, rngs)
            if lead < HORIZON:
                z = torch.cat((z[:, 1:], nz[:, None]), 1)
                b = torch.cat((b[:, 1:], nb[:, None]), 1)
        pred = decoded(decoder, nz, nb, geo, data.spacing, "native")
        pair = _field_losses(pred, y, geo[:, 0], units, near_wall_weight=2., wall_sdf_tau=.5,
                             sdf_over_d=geo[:, 1:2])
        results += torch.stack(pair) * len(group)
    u, p = (results / len(issues)).tolist()
    if not all(math.isfinite(x) for x in (u, p)):
        raise FloatingPointError("non-finite free-rollout validation error")
    return dict(physical=(u+p)/2, velocity_mse=u, pressure_mse=p, windows=len(issues))


def benchmark(args, model, decoder, data, precision, precision_check):
    rows = []
    ids = origins(args.train_start, args.train_stop)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001, fused=True)
    report = dict(history_length=args.history, decoder_precision=precision, precision_check=precision_check,
                  training_frames=[args.train_start,args.train_stop], gpu=torch.cuda.get_device_name(),
                  results=rows, recommended_microbatch=None)
    for size in args.candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for k in range(args.bench_repeats + 1):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                started = monotonic()
                loss = objective(model, decoder, data, ids[:size], precision, args.seed+100+2*k)
                loss.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                if k:
                    times.append(monotonic() - started)
                if not torch.isfinite(loss.total):
                    raise FloatingPointError("non-finite benchmark objective")
                del loss
            seconds = statistics.median(times)
            row = dict(microbatch=size, seconds=seconds, samples_per_second=size/seconds,
                       peak_gib=native.gib(torch.cuda.max_memory_allocated()),
                       reserved_gib=native.gib(torch.cuda.max_memory_reserved()), status="ok")
        except torch.OutOfMemoryError:
            row = dict(microbatch=size, status="oom", peak_gib=native.gib(torch.cuda.max_memory_allocated()))
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        rows.append(row)
        ok = [r for r in rows if r["status"] == "ok"]
        if ok:
            report["recommended_microbatch"] = max(ok, key=lambda r:r["samples_per_second"])["microbatch"]
        native.write_json(args.output / "benchmark.json", report)
        print(row, flush=True)
        if row["status"] == "oom" or stop_requested:
            break
    if not ok:
        raise RuntimeError("no usable benchmark microbatch; retry with a smaller candidate")


def publish_forecaster(model, path, metadata):
    """Publish a replaceable checkpoint using the immutable artifact writer."""
    with TemporaryDirectory(dir=path.parent, prefix=".g58-publish-") as directory:
        staged = Path(directory) / path.name
        save_flow_matching(model, staged, metadata)
        os.replace(staged, path)


def save_resume(path, model, optimizer, contract_sha, epoch, offset, steps, history, running):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), contract_sha=contract_sha,
                    epoch=epoch, offset=offset, steps=steps, history=history, running=running), tmp)
    tmp.replace(path)


def train(args, model, decoder, data, precision):
    train_ids = origins(args.train_start, args.train_stop)
    val_ids = origins(args.val_start, args.val_stop)[::args.val_stride]
    contract = dict(format="flow3d.g58.paired.history.v1", history_length=args.history, history_clock_cap=None,
                    max_history_for_eligibility=MAX_HISTORY, train_cases=["re300k"], indexed_frames="zero_based_half_open",
                    train_frames=[args.train_start, args.train_stop], val_frames=[args.val_start, args.val_stop],
                    test_frames=[args.test_start,args.test_stop], train_windows=len(train_ids), val_origins=val_ids,
                    test_used_in_training=False, physical_dt_s=data.condition["dt_phys_s"],
                    physical_dt_ctu=data.condition["dt_ctu"], decoder_precision=precision, temporal_precision="bf16",
                    source_sigma=.015, ode_steps=4, rollout_steps=HORIZON, history_secant=False,
                    history_regime_dropout=.25, context_noise=.003, near_wall_weight=2., wall_sdf_tau=.5,
                    physical_weight=.05, arm="B", supervised_leads=[1,2,3,4], refresh_after=[],
                    optimizer="AdamW", learning_rate=args.lr, weight_decay=.001, gradient_clip=1.,
                    epochs=args.epochs, global_batch=args.global_batch, microbatch=args.microbatch, seed=args.seed,
                    initialization="scratch; all common parameters and latest four positions shared",
                    selection="minimum mean of near-wall weighted H4 free SI velocity and pressure MSE, issue-scale normalized",
                    validation_noise="per origin seed = 9100 + zero-based issue index", validation_decode="native",
                    trainer_sha256=sha256_file(__file__),
                    objective_sha256=sha256_file(rollout_objective.__code__.co_filename),
                    model_sha256=sha256_file(FlowMatchingForecaster.__init__.__code__.co_filename),
                    codec_sha256=data.codec_sha, cache_manifest_sha256=data.manifest_sha,
                    member_seeds=native.MEMBER_SEEDS)
    meta_path = args.output / "protocol.json"
    if meta_path.exists() and native.read_json(meta_path) != contract:
        raise ValueError(f"existing experiment protocol differs at {meta_path}")
    native.write_json(meta_path, contract)
    contract_sha = sha256_json(contract)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001, fused=True)
    history = []
    progress = args.output / "progress.json"
    recovery = args.output / "resume.pt"
    epoch = offset = steps = 0
    running = [0.] * 4
    if recovery.exists():
        previous = torch.load(recovery, map_location="cpu", weights_only=True)
        if previous["contract_sha"] != contract_sha:
            raise ValueError("resume checkpoint mismatch")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        epoch, offset, steps = (previous[k] for k in ("epoch", "offset", "steps"))
        history, running = previous["history"], previous["running"]
        del previous
    print(f"L{args.history} {len(train_ids)} train, {len(val_ids)} validation, "
          f"global={args.global_batch}, micro={args.microbatch}; starting at epoch {epoch+1}, offset {offset}", flush=True)
    while epoch < args.epochs:
        order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        issues = [train_ids[i] for i in order]
        model.train()
        while offset < len(issues):
            group = issues[offset:offset+args.global_batch]
            optimizer.zero_grad(set_to_none=True)
            metrics = torch.zeros(4, device=DEVICE)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = monotonic()
            for j, micro in enumerate(chunks(group, args.microbatch)):
                noise_seed = args.seed + 1_000_003 * steps + 2 * j + 512
                loss = objective(model, decoder, data, micro, precision, noise_seed)
                weight = len(micro) / len(group)
                (loss.total * weight).backward()
                vals = [loss.total, loss.cfm.mean(), loss.background.mean(), loss.physical]
                metrics += torch.stack([v.detach() for v in vals]) * weight
                del loss, vals
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True).item()
            batch_stats = metrics.tolist()
            if not all(math.isfinite(x) for x in batch_stats):
                raise FloatingPointError(f"non-finite training error at optimizer step {steps+1}")
            optimizer.step()
            torch.cuda.synchronize()
            steps += 1
            offset += len(group)
            running = [s + v * len(group) for s,v in zip(running, batch_stats)]
            elapsed = monotonic()-started
            report = dict(status="training", epoch=epoch+1, epoch_budget=args.epochs, optimizer_step=steps,
                          epoch_windows=offset, windows_per_epoch=len(issues), total_loss=batch_stats[0],
                          cfm=batch_stats[1], background=batch_stats[2], physical=batch_stats[3],
                          gradient_norm=norm, samples_per_second=len(group)/elapsed,
                          seconds=elapsed, peak_gib=native.gib(torch.cuda.max_memory_allocated()))
            native.write_json(progress, report)
            if steps == 1 or steps % args.log_every == 0:
                print(f"L{args.history} epoch={epoch+1}/{args.epochs} windows={offset}/{len(issues)} "
                      f"step={steps} loss={batch_stats[0]:.5g} speed={len(group)/elapsed:.2f} windows/s", flush=True)
            if steps == 1 or steps % args.save_every == 0 or stop_requested or offset == len(issues):
                save_resume(recovery, model, optimizer, contract_sha, epoch, offset, steps, history, running)
            if stop_requested:
                native.write_json(progress, dict(report,status="paused"))
                return
        score = validate(model, decoder, data, val_ids, args.microbatch)
        previous_best = min((r["validation"]["physical"] for r in history), default=math.inf)
        mean_train = dict(zip(("total","cfm","background","physical"), (x/len(issues) for x in running)))
        metadata = dict(contract, epoch=epoch+1, optimizer_updates=steps, protocol_sha256=contract_sha,
                        validation=score, inference_codec_sha256=data.codec_sha, name=f"g58_history_L{args.history}")
        publish_forecaster(model, args.output / "last.pt", metadata)
        if score["physical"] < previous_best:
            publish_forecaster(model, args.output / "best.pt", metadata)
        history.append(dict(epoch=epoch+1, optimizer_steps=steps, training=mean_train, validation=score))
        epoch += 1
        offset = 0
        running = [0.] * 4
        native.write_json(args.output / "epoch_history.json", history)
        save_resume(recovery, model, optimizer, contract_sha, epoch, offset, steps, history, running)
        print(f"L{args.history} epoch {epoch}/{args.epochs} training={mean_train['total']:.6g} "
              f"validation H4 SI={score['physical']:.6g}", flush=True)
        if stop_requested and epoch < args.epochs:
            native.write_json(progress, dict(status="paused", epoch=epoch, optimizer_step=steps))
            return
    best = min(history, key=lambda row:row["validation"]["physical"])
    native.write_json(progress, dict(status="complete", epochs=epoch, optimizer_steps=steps,
                      best_epoch=best["epoch"], best_validation=best["validation"],
                      best_sha256=sha256_file(args.output / "best.pt"), last_sha256=sha256_file(args.output / "last.pt")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train","benchmark"], required=True)
    parser.add_argument("--history", type=int, choices=[4,32], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--train-start", type=int, default=0)
    parser.add_argument("--train-stop", type=int, default=750)
    parser.add_argument("--val-start", type=int, default=750)
    parser.add_argument("--val-stop", type=int, default=984)
    parser.add_argument("--test-start", type=int, default=None, help="first held-out frame (default: val-stop)")
    parser.add_argument("--test-stop", type=int, default=1251)
    parser.add_argument("--val-stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--global-batch", type=int, default=24)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--candidates", type=int, nargs="+", default=[1,2,4,8,12,16,24])
    parser.add_argument("--bench-repeats", type=int, default=2)
    parser.add_argument("--decoder-precision", choices=["native","bf16"], default="native")
    parser.add_argument("--fields-device", choices=["gpu","ram"], default="gpu")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=2)
    args = parser.parse_args()
    if args.test_start is None:
        args.test_start = args.val_stop
    if (not 0 <= args.train_start < args.train_stop <= args.val_start < args.val_stop
            <= args.test_start < args.test_stop <= 1251
            or not origins(args.train_start, args.train_stop) or not origins(args.val_start, args.val_stop)):
        parser.error("require two disjoint pre-test blocks, each long enough for L32 and H4")
    if (min(args.global_batch, args.microbatch, args.threads, args.epochs, args.val_stride,
            args.log_every, args.save_every, args.bench_repeats, *args.candidates) < 1
            or not 0 < args.lr < 1 or args.microbatch > args.global_batch):
        parser.error("invalid numerical option")
    if args.mode == "benchmark" and (args.candidates != sorted(set(args.candidates))
            or max(args.candidates) > len(origins(args.train_start, args.train_stop))):
        parser.error("benchmark candidates must be ascending, unique, and fit the training interval")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    torch.set_num_threads(min(args.threads,len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"{args.mode} L{args.history} on {torch.cuda.get_device_name()}; loading Re300k cache", flush=True)
        data = Data(args)
        model = make_model(args.history,args.seed)
        codec, _ = native._load_stage1_codec(data.codec_path, DEVICE)
        decoder = TerminalCodec(codec.eval().requires_grad_(False))
        precision = args.decoder_precision
        check = None
        if precision == "bf16":
            check = check_precision(decoder,data,args)
            if not check["passed"]:
                precision = "native"
            print(f"BF16 decoder check {check}; using {precision}", flush=True)
        if args.mode == "benchmark":
            benchmark(args,model,decoder,data,precision,check)
        else:
            train(args,model,decoder,data,precision)


if __name__ == "__main__":
    main()
