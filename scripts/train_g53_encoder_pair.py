"""Paired forecast fine-tuning with a frozen codec or a trainable terminal encoder projection."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch

import evaluate_stage2_improvements as native
from flow3d.training.rollout_objective import rollout_objective
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from stage1.io.checkpoint import sha256_file
from train_g45_stop_sigma import TerminalCodec


ROOT = Path("/root/autodl-tmp/model/g53_encoder_pair")
DEVICE = torch.device("cuda")
TRAIN = ("re300k", "re3m")
PROJECTION = "encoder.to_latent."
HORIZON = 4
SEED = 8407


def init():
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(native.DEFAULT_CLIP)
    available = os.sched_getaffinity(0)
    local = sorted(available & set(range(52, 104)))[:16]
    if local:
        os.sched_setaffinity(0, local)
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    data = native.G52TrainInputs(native.DEFAULT_CACHE, DEVICE)
    native.apply_precision_flags(data.manifest)
    return data


def suffix(codec, features):
    projected = codec.encoder.to_latent(features)
    return codec.latent_norm(codec.spatial_transformer(projected))


def sync():
    torch.cuda.synchronize()


def prepare():
    data = init()
    codec, _ = native._load_stage1_codec(data.codec_path, DEVICE)
    dest = ROOT / "prefix"
    dest.mkdir(parents=True, exist_ok=True)
    captured = []
    hook = codec.encoder.to_latent.register_forward_pre_hook(lambda _, inp: captured.append(inp[0].detach()))
    def extract(slot, start, count):
        # The cache ends immediately before the only potentially trainable encoder layer.
        x = torch.from_numpy(np.array(data.field[slot][start:start + count], copy=True)).to(DEVICE)
        geom = data.geometry[slot:slot+1].expand(len(x), -1, -1, -1, -1)
        codec.encoder(x, geom)
        result, = captured
        captured.clear()
        return result, x, geom
    with torch.no_grad():
        timings = {}
        for batch in (4, 8, 16):
            try:
                extract(0, 0, batch)
                sync()
                samples = []
                for _ in range(3):
                    start = monotonic()
                    extract(0, batch, batch)
                    sync()
                    samples.append(monotonic() - start)
                timings[batch] = batch / np.median(samples)
            except torch.cuda.OutOfMemoryError:
                captured.clear()
                torch.cuda.empty_cache()
                break
        batch = max(timings, key=timings.get)
        print("prefix throughput", timings, "batch", batch, flush=True)
        evidence = {}
        for slot, name in enumerate(TRAIN):
            n = len(data.z[slot])
            path = dest / f"{name}.npy"
            shape = (n, *data.z[slot].shape[1:])
            disk = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
            for i in range(0, n, batch):
                features, x, geom = extract(slot, i, min(batch, n-i))
                if i in (0, (n//2//batch)*batch, ((n-1)//batch)*batch):
                    # Same-batch recomposition must reproduce the complete live encoder.
                    pred = suffix(codec, features)
                    other = codec.encode(x, geom)
                    captured.clear()
                    torch.testing.assert_close(pred, other, rtol=0, atol=0)
                    truth = torch.from_numpy(np.array(data.z[slot][i:i+len(x)], copy=True)).to(DEVICE)
                    delta = (pred-truth).square().mean().sqrt().item()
                    if delta > .003:
                        raise ValueError(f"native cached-target disagreement {name}:{i}={delta}")
                    evidence[f"{name}/{i}"] = delta
                disk[i:i+len(x)] = features.cpu().numpy()
            disk.flush()
            del disk
            print("prefix complete", name, monotonic(), flush=True)
    hook.remove()
    native.write_json(dest/"ready.json", dict(codec_sha256=data.manifest["codec_sha256"], precision="float32",
        batch=batch, throughput={str(k):float(v) for k,v in timings.items()}, agrees_with_full_live_encoder=True,
        sampled_native_cache_latent_rmse=evidence, cases=list(TRAIN), source_cache_manifest=sha256_file(native.DEFAULT_CACHE/"manifest.json")))


def tensor_digest(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class PairData:
    def __init__(self, data):
        self.data = data
        prefix = ROOT / "prefix"
        provenance = native.read_json(prefix / "ready.json")
        assert provenance["codec_sha256"] == data.manifest["codec_sha256"]
        self.starts = np.cumsum([0, *map(len, data.z[:-1])])
        self.tables = {}
        for label, arrays in (
            ("prefix", [np.load(prefix/f"{case}.npy", mmap_mode="r") for case in TRAIN]),
            ("target", data.z), ("b", data.b),
        ):
            shape = (sum(map(len, arrays)), *arrays[0].shape[1:])
            self.tables[label] = torch.empty(shape, dtype=torch.float32, device=DEVICE)
            for start, arr in zip(self.starts, arrays, strict=True):
                for t in range(0, len(arr), 32):
                    x = np.array(arr[t:t+32], copy=True)
                    self.tables[label][start+t:start+t+len(x)].copy_(torch.from_numpy(x))
        self.windows = np.asarray(data.build_windows(HORIZON), dtype=np.int64)
        generator = torch.Generator().manual_seed(SEED)
        self.windows = self.windows[torch.randperm(len(self.windows), generator=generator).numpy()]
        if len(self.windows) != 3238 or len(np.unique(self.windows, axis=0)) != len(self.windows):
            raise ValueError("Expected every H4 training window exactly once")

    def fetch(self, rows):
        terminal = torch.from_numpy(np.stack([self.data.field[s][i+3+HORIZON] for s,i in rows])).pin_memory()
        return terminal

    def assemble(self, rows, terminal, codec):
        slot, t = rows.T
        base = (self.starts[slot]+t)[:,None] + np.arange(4+HORIZON)[None,:]
        indices = torch.as_tensor(base, device=DEVICE)
        prefix = self.tables["prefix"][indices[:, :4]]
        observed = suffix(codec, prefix.flatten(0,1)).reshape(*prefix.shape)
        z, b = self.tables["target"][indices], self.tables["b"][indices]
        geo = self.data.geometry[torch.as_tensor(slot.copy(), device=DEVICE)]
        conditions = [self.data.segments[s]["conditions"] for s in slot]
        times = [float(self.data.segments[s]["time_physical_s"][i+3]) for s,i in rows]
        target_si = native.physical_target(terminal.to(DEVICE, non_blocking=True), b[:, -1], geo)
        return observed, z, b, geo, conditions, times, target_si


class PairTraining:
    def __init__(self, dataset, arm):
        self.inputs = dataset
        self.arm = arm
        self.codec, _ = native._load_stage1_codec(dataset.data.codec_path, DEVICE)
        self.model, self.meta = load_flow_matching(ROOT/"source/forecaster.pt", DEVICE)
        self.model.train()
        self.projection = self.codec.encoder.to_latent
        self.projection.requires_grad_(arm == "joint")
        self.spatial_params = list(self.projection.parameters())
        self.dynamics_params = [p for p in self.model.parameters() if p.requires_grad]
        groups = [{"params":self.dynamics_params}]
        if arm == "joint":
            groups.append({"params":self.spatial_params})
        self.optimizer = torch.optim.AdamW(groups, lr=2e-5, weight_decay=1e-3)
        self.decoder = TerminalCodec(self.codec)
        self.initial = {k:t.detach().cpu().clone() for k,t in self.projection.state_dict().items()}

    def step(self, rows, field, step, *, audit=False, bf16_decoder=False):
        observed,z,b,geo,conditions,times,target = self.inputs.assemble(rows, field, self.codec)
        sup = torch.Generator(device=DEVICE).manual_seed(SEED + 1000 + 2*step)
        roll = torch.Generator(device=DEVICE).manual_seed(SEED + 1001 + 2*step)
        regime_mask = torch.rand(len(z), generator=sup, device=DEVICE) < self.model.history_regime_dropout

        def decode(zp, bp):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_decoder):
                return self.decoder.decode(zp, geo, b=bp, spacing_zyx=self.inputs.data.spacing)["phys_fields"]

        loss = rollout_objective(self.model, z, b, conditions, times, HORIZON, sup, roll,
            arm="C", decode_si=decode, target_si=target, fluid_mask=geo[:,0], context_noise=.003,
            supervised_leads=(1,2,3,4), near_wall_weight=2., wall_sdf_tau=.5,
            sdf_over_d=geo[:,1:2], regime_drop_mask=regime_mask, physical_weight=.05,
            observed_history_z=observed)
        if not loss.total.isfinite().item():
            raise FloatingPointError("nonfinite training loss")
        grad = {}
        if audit and self.arm == "joint":
            physical_grads = torch.autograd.grad(loss.physical, self.spatial_params, retain_graph=True)
            grad["physical_only_projection_grad_l2"] = [v.norm().item() for v in physical_grads]
            if min(grad["physical_only_projection_grad_l2"]) <= 0:
                raise ValueError("physical terminal loss must reach the encoder projection")
        self.optimizer.zero_grad(set_to_none=True)
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(self.dynamics_params, 1., error_if_nonfinite=True)
        if self.arm == "joint":
            g = torch.nn.utils.clip_grad_norm_(self.spatial_params, 1., error_if_nonfinite=True)
            if audit:
                grad["total_projection_grad_l2_before_clip"] = g.item()
        if audit:
            grad["requires_grad_stage1"] = [n for n,p in self.codec.named_parameters() if p.requires_grad]
            grad["nonzero_grad_stage1"] = [n for n,p in self.codec.named_parameters() if p.grad is not None and p.grad.abs().max().item()>0]
            expected = ["encoder.to_latent.weight", "encoder.to_latent.bias"] if self.arm == "joint" else []
            assert grad["requires_grad_stage1"] == grad["nonzero_grad_stage1"] == expected
            grad["live_history_sha_first_update"] = tensor_digest(observed)
            grad["target_z_sha_first_update"] = tensor_digest(z[:,4:])
            grad["regime_mask_sha_first_update"] = tensor_digest(regime_mask)
        self.optimizer.step()
        stats = dict(total=loss.total.item(), physical=loss.physical.item(),
            cfm=loss.cfm.mean().item(), background=loss.background.mean().item())
        return stats, grad

    def save(self, destination, updates):
        src = self.inputs.data.codec_path
        if self.arm == "frozen":
            shutil.copyfile(src, destination/"codec.pt.tmp")
        else:
            p = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
            for k,v in self.projection.state_dict().items():
                p["model_state_dict"][PROJECTION+k] = v.detach().cpu()
            p["extra_state"] = {"source_frozen_codec_sha256":sha256_file(src),
                                "trainable_submodule":"encoder.to_latent", "paired_forecast_updates":updates}
            torch.save(p,destination/"codec.pt.tmp")
        (destination/"codec.pt.tmp").replace(destination/"codec.pt")
        codec_sha = sha256_file(destination/"codec.pt")
        meta = {**self.meta,"name":f"g53_{self.arm}","codec_sha256":codec_sha,
                "optimizer_updates":self.meta.get("optimizer_updates",0)+updates, "g53_updates":updates}
        save_flow_matching(self.model.eval(), destination/"forecaster_pending.pt", meta)
        (destination/"forecaster_pending.pt").replace(destination/"forecaster.pt")
        delta = {k:(v.cpu()-self.initial[k]).abs().max().item() for k,v in self.projection.state_dict().items()}
        if (self.arm == "joint") != (min(delta.values()) > 0):
            raise ValueError("unexpected encoder parameter update")
        return dict(codec_sha256=codec_sha, forecaster_sha256=sha256_file(destination/"forecaster.pt"),
                    encoder_projection_max_parameter_change=delta)


def profile(inputs):
    import gc
    trials = []
    # Same registered training windows, fixed time/noise draws, throw away every profile weight.
    for bf16 in (False, True):
        for n in (4, 8, 16, 24):
            state = None
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                state = PairTraining(inputs, "joint")
                rows = inputs.windows[:n]
                x = inputs.fetch(rows)
                torch.manual_seed(SEED)
                initial, _ = state.step(rows, x, 0, bf16_decoder=bf16)
                sync()
                start = monotonic()
                for step in (1,2):
                    state.step(rows, x, step, bf16_decoder=bf16)
                sync()
                trial = dict(batch=n, bf16_decoder=bf16, windows_per_second=2*n/(monotonic()-start),
                             peak_gib=torch.cuda.max_memory_allocated()/2**30, first_loss=initial)
                trials.append(trial)
                print("profile",trial, flush=True)
                if trial["peak_gib"] > 67:
                    break
            except torch.cuda.OutOfMemoryError:
                print("profile OOM at", n, bf16, flush=True)
                break
            finally:
                del state
                gc.collect()
                torch.cuda.empty_cache()
    fp32 = {t["batch"]:t for t in trials if not t["bf16_decoder"]}
    base_physical = fp32[min(fp32)]["first_loss"]["physical"]
    candidates = []
    for trial in trials:
        # Permit BF16 only for the decoder convolutions and only with a comparable FP32
        # loss at this exact batch and a margin for other jobs on the shared GPU.
        equivalent = True
        if trial["bf16_decoder"]:
            ref = fp32.get(trial["batch"])
            equivalent = ref is not None and abs(trial["first_loss"]["physical"] /
                         max(ref["first_loss"]["physical"],1e-12)-1) <= .03
        trial["passes_precision_check"] = equivalent
        if equivalent and trial["peak_gib"] < 80:
            candidates.append(trial)
    selected = max(candidates, key=lambda t:t["windows_per_second"])
    native.write_json(ROOT/"hardware.json",dict(trials=trials, selected=selected,
        device=torch.cuda.get_device_name(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_threads=torch.get_num_threads()))
    return selected


def run_arm(inputs, arm, schedule):
    directory = ROOT / arm
    directory.mkdir(exist_ok=True)
    if (directory/"completed.json").exists():
        return
    batch = schedule["batch"]
    bf16 = schedule["bf16_decoder"]
    state = PairTraining(inputs, arm)
    torch.manual_seed(SEED)
    averages = {key:0. for key in ("total","physical","cfm","background")}
    n_seen = 0
    windows = inputs.windows
    batches = [windows[i:i+batch] for i in range(0, len(windows), batch)]
    audit_data = None
    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=1) as t:
        pending = t.submit(inputs.fetch, batches[0])
        for step, rows in enumerate(batches):
            x = pending.result()
            if step+1 < len(batches):
                pending = t.submit(inputs.fetch, batches[step+1])
            result, grad = state.step(rows,x,step,audit=step==0,bf16_decoder=bf16)
            if step==0:
                audit_data = grad
                native.write_json(directory/"gradient.json",dict(**grad, first_loss=result))
                if arm == "joint":
                    paired = native.read_json(ROOT/"frozen/gradient.json")
                    for k in ("live_history_sha_first_update","target_z_sha_first_update","regime_mask_sha_first_update"):
                        assert paired[k] == grad[k]
                    for k,v in result.items():
                        np.testing.assert_allclose(v,paired["first_loss"][k],rtol=2e-6,atol=1e-8)
            for k in averages:
                averages[k]+=result[k]*len(rows)
            n_seen+=len(rows)
            if step%10==0 or step+1==len(batches):
                elapsed=monotonic()-start
                progress=dict(arm=arm,updates=step+1, windows_seen=n_seen, windows_planned=len(windows),
                              seconds=elapsed, windows_per_second=n_seen/elapsed,
                              peak_gib=torch.cuda.max_memory_allocated()/2**30, last_loss=result)
                native.write_json(directory/"progress.json",progress)
                print(arm,step+1,len(batches),round(elapsed,1),flush=True)
    output=state.save(directory,len(batches))
    native.write_json(directory/"completed.json",dict(**progress, **output,
        **{"mean_"+k:v/n_seen for k,v in averages.items()},gradient_audit=audit_data,
        counts={case:int((windows[:,0]==slot).sum()) for slot,case in enumerate(TRAIN)},
        window_order_sha256=tensor_digest(torch.from_numpy(windows))))


def train():
    source = native.read_json(ROOT/"source/identity.json")
    assert sha256_file(ROOT/"source/forecaster.pt") == source["source_checkpoint_sha256"]
    data = init()
    inputs = PairData(data)
    native.write_json(ROOT/"protocol.json",dict(train_cases=list(TRAIN),train_frames=list(native.TRAIN_FRAME_COUNTS),
        arms=["frozen","joint"],parent_forecaster_sha256=source["source_checkpoint_sha256"],
        parent_codec_sha256=data.manifest["codec_sha256"],horizon=HORIZON,windows_per_arm=len(inputs.windows),
        optimizer="same AdamW lr=2e-5, weight_decay=0.001, separate grad-norm clip 1 for temporal/encoder",
        objective="arm C; all four leads CFM and background; terminal SI weight 0.05; near wall factor 2; sigma gradient stopped",
        trainable_codec_joint="encoder.to_latent (weight and bias); frozen spatial transformer, decoder, normalization and probes",
        fixed_targets="native detached original G51 future z,b; normalized CFD converted to terminal SI",
        observed_history="current projection, spatial transformer, RMSNorm recomputed online on cached identical frozen prefix",
        seed=SEED,order_sha256=tensor_digest(torch.from_numpy(inputs.windows)),blind_used=False))
    hardware=ROOT/"hardware.json"
    schedule=native.read_json(hardware)["selected"] if hardware.exists() else profile(inputs)
    for arm in ("frozen","joint"):
        run_arm(inputs,arm,schedule)
        torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","train"))
    args=parser.parse_args()
    prepare() if args.action=="prepare" else train()
