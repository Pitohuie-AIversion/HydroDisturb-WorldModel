"""Matched frozen vs end-to-end G55 training with physical reconstruction and live future targets."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch

import evaluate_stage2_improvements as native
import train_g53_encoder_pair as prior
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from flow3d.training.probe import physics_probe_losses, physics_probe_targets
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import sha256_file


ROOT = Path("/root/autodl-tmp/model/g55_end_to_end")
TRAIN = prior.TRAIN
DEVICE = prior.DEVICE
HORIZON = 4
GLOBAL_BATCH = 24
SEED = prior.SEED
CODEC_LR = 2e-6
FORECAST_LR = 2e-5


def protocol():
    source = native.read_json(prior.ROOT / "source/identity.json")
    assert sha256_file(prior.ROOT / "source/forecaster.pt") == source["source_checkpoint_sha256"]
    settings = dict(
        source=source, train_cases=list(TRAIN), train_frames=[1251, 2001],
        eligible_windows=[1244, 1994], horizon=HORIZON, active_history=4,
        global_batch=GLOBAL_BATCH, steps=135, last_batch=22, seed=SEED,
        optimizer={"type": "AdamW", "betas": [0.9, 0.999], "weight_decay": .001,
                   "temporal_lr": FORECAST_LR, "end_to_end_codec_lr": CODEC_LR,
                   "clip_gradient_norm": "separate norm 1 for codec group and forecasting group"},
        loss={"cfm": 1., "background": 1., "forecast_terminal_si": .05,
              "same_frame_velocity_vector_squared_error": 1., "same_frame_pressure_squared_error": 1.,
              "same_frame_probe_log1p_enstrophy": .01, "same_frame_probe_log10_spectrum_16bin": .01},
        objective="All H1-H4 CFM/background. H4 free decoded SI via differentiable FIFO, velocity and "
                  "pressure normalized by issue scales with G53 near-wall weights (factor 2, tau=0.5). "
                  "Same-frame reconstruction uses fourth observed normalized CFD, same fluid-cell "
                  "sums as G51; supplied observed b is exact. G51 physics probe targets use the same "
                  "observed frame and official reference CFD functions, with 16 log-energy bins. "
                  "48-shell physical-field spectrum is evaluated, not a separate loss.",
        future_targets="Each step uses the arm's current encoder on future CFD under no_grad. "
                       "Future targets enter FM bridges only as labels and are held out from trajectory context.",
        random_protocol="Pair shares exact update order, masks, noise generators, dropout seeds, and optimizer settings.",
        checkpoint_selection="Both terminal weights after a single full pass. No use of development metrics for selection.",
        blind_used=False,
    )
    f = ROOT/"protocol.json"
    if f.exists():
        assert native.read_json(f) == settings
    else:
        native.write_json(f, settings)


def prepare_probe_labels():
    """Compute fixed normalized CFD labels while the GPU is occupied by the first experiment."""
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol()
    if (ROOT/"probe_labels.json").exists():
        return
    manifest = native.read_json(native.DEFAULT_CACHE/"manifest.json")
    segments = native.read_json(Path(manifest["segments_path"]))
    arrays = {}
    start = monotonic()
    for slot, row in enumerate(manifest["files"]):
        case = TRAIN[slot]
        assert case == row["case_id"] == segments[slot]["case_id"]
        assert segments[slot]["split"] == "train"
        spacing = segments[slot]["spacing_star"]
        field = np.load(row["fields"], mmap_mode="r")
        mask = torch.from_numpy(np.load(row["geometry"])[0])
        # For H4, the final observed index ranges from 3 through N-5 inclusive.
        labels = np.zeros((len(field), 17), dtype=np.float32)
        for i in range(3,len(field)-4,4):
            end = min(i+4,len(field)-4)
            x = torch.from_numpy(np.array(field[i:end], copy=True))
            probe = physics_probe_targets(x, mask.expand(len(x), -1,-1,-1), spacing, 16)
            labels[i:end] = torch.cat((probe["enstrophy_tilde"], probe["log_spectrum_tilde"]), 1).numpy()
        path = ROOT/f"{case}_probe_labels.npy"
        np.save(path, labels)
        arrays[case] = dict(path=str(path), sha256=sha256_file(path), n=len(field)-7,
                            source_cfd_sha256=row["source_sha256"], spacing=spacing)
        print("probe reference", case, len(field)-7, "frames", monotonic()-start, flush=True)
    native.write_json(ROOT/"probe_labels.json",dict(cases=arrays, seconds=monotonic()-start,
        code_sha256=sha256_file(Path(physics_probe_targets.__code__.co_filename)), device="cpu_fp64_then_fp32"))


class WindowInputs:
    def __init__(self, data):
        self.data = data
        self.windows = np.asarray(data.build_windows(HORIZON))
        order = torch.randperm(len(self.windows), generator=torch.Generator().manual_seed(SEED))
        self.windows = self.windows[order.numpy()]
        self.order_hash = prior.tensor_digest(torch.from_numpy(self.windows))
        registered = native.read_json(prior.ROOT/"protocol.json")
        assert registered["order_sha256"] == self.order_hash and len(self.windows) == 3238
        assert torch.equal(data.geometry[0], data.geometry[1])
        self.geo = data.geometry[:1]
        self.offsets = np.cumsum([0, *map(len, data.b[:-1])])
        self.bg = torch.from_numpy(np.concatenate(data.b, axis=0)).to(DEVICE)
        meta = native.read_json(ROOT/"probe_labels.json")
        labels = []
        for case, item in zip(TRAIN, data.manifest["files"], strict=True):
            spec = meta["cases"][case]
            assert sha256_file(spec["path"]) == spec["sha256"] and spec["source_cfd_sha256"] == item["source_sha256"]
            labels.append(np.load(spec["path"]))
        self.labels = torch.from_numpy(np.concatenate(labels)).to(DEVICE)

    def pack(self, rows, cached):
        # The frozen arm needs only the issue frame and the physical verification target.
        offsets = [3, 7] if cached else list(range(8))
        batch = torch.empty((len(rows),len(offsets),*self.data.field[0].shape[1:]),
                            dtype=torch.float32, pin_memory=True)
        view = batch.numpy()
        for dest,(slot,start) in zip(view, rows, strict=True):
            if cached:
                dest[0] = self.data.field[slot][start+3]
                dest[1] = self.data.field[slot][start+7]
            else:
                dest[:] = self.data.field[slot][start:start+8]
        return batch

    def items(self, rows):
        slot, start = rows.T
        tbl = torch.from_numpy((self.offsets[slot]+start)[:,None]+np.arange(8)).to(DEVICE)
        b = self.bg[tbl]
        labels = self.labels[tbl[:,3]]
        cond = [self.data.segments[s]["conditions"] for s in slot]
        times = [float(self.data.segments[s]["time_physical_s"][i+3]) for s,i in rows]
        return tbl, b, cond, times, {"enstrophy_tilde":labels[:,:1], "log_spectrum_tilde":labels[:,1:]}

    def geometry(self,n):
        return self.geo.expand(n,-1,-1,-1,-1)


def enc(codec, inputs, frames, chunk):
    from train_g54_full_encoder import encode_chunks
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
        return encode_chunks(codec, frames, inputs.geometry(len(frames)), chunk).float().detach()


def encoder_vjp(codec, inputs, frames, gradient, chunk):
    from train_g54_full_encoder import backprop_encoder
    with torch.autocast("cuda", dtype=torch.bfloat16):
        backprop_encoder(codec, frames, inputs.geometry(len(frames)), gradient, chunk)


def decoder_fields(codec, z, geo, b, spacing, key):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        decoded = codec.decode(z, geo, b=b, spacing_zyx=spacing)
    return decoded[key].float()


def recon_terms(norm, target, geo):
    mask = geo[:,:1] > .5
    diff = (norm.float() - target.detach().float()).square() * mask
    count = mask.sum().clamp_min(1)
    return diff[:, :3].sum()/count, diff[:, 3:].sum()/count


def joint_modules(codec):
    names = ("encoder", "spatial_transformer", "latent_norm", "decoder", "head", "readout", "probe")
    return {n:getattr(codec,n) for n in names}


class EndToEnd:
    def __init__(self, inputs, arm):
        self.inputs = inputs
        self.arm = arm
        self.joint = arm == "joint"
        self.codec, _ = native._load_stage1_codec(inputs.data.codec_path, DEVICE)
        self.codec.eval()  # No stochastic/stateful codec forwards, including the target branch and VJP replay.
        self.modules = joint_modules(self.codec)
        for module in self.modules.values():
            module.requires_grad_(self.joint)
        self.forecaster, self.meta = load_flow_matching(prior.ROOT/"source/forecaster.pt", DEVICE)
        self.forecaster.train()
        self.temporal = [p for p in self.forecaster.parameters() if p.requires_grad]
        self.spatial = [p for p in self.codec.parameters() if p.requires_grad]
        groups = [dict(params=self.temporal, lr=FORECAST_LR)]
        if self.joint:
            assert len(self.spatial) == len(list(self.codec.parameters()))
            groups.append(dict(params=self.spatial, lr=CODEC_LR))
        self.optimizer = torch.optim.AdamW(groups, weight_decay=.001)
        self.cache = None

    def frozen_cache(self, chunk):
        data = self.inputs.data
        self.cache = torch.empty((sum(map(len,data.b)), *data.z[0].shape[1:]),device=DEVICE)
        for slot, table in enumerate(data.field):
            for start in range(0,len(table),chunk):
                frames = torch.from_numpy(np.array(table[start:start+chunk],copy=True)).to(DEVICE)
                target = enc(self.codec,self.inputs,frames,chunk)
                lo = self.inputs.offsets[slot]+start
                self.cache[lo:lo+len(target)] = target
        print("frozen current-codec table prepared",flush=True)

    def audit_probe(self, one_frame, label):
        # Direct, real-CFD verification of every supervised scalar and its spatial gradient.
        codec, inputs = self.codec, self.inputs
        geo = inputs.geometry(1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z = codec.encode(one_frame, geo).float()
            pred = codec.probe(z)
        truth = physics_probe_targets(one_frame, geo[:,0], inputs.data.spacing, 16)
        for key in label:
            torch.testing.assert_close(label[key][:1],truth[key],rtol=2e-5,atol=3e-6)
        if not self.joint:
            assert all(not p.requires_grad for p in codec.parameters())
            return {"same_frame_probe_differentiable":False, "cpu_gpu_reference_matched":True}
        names=["enstrophy",*[f"log_spectrum_{i}" for i in range(16)]]
        terms=[(pred["enstrophy_tilde"].float().log1p()-truth["enstrophy_tilde"].log1p()).square().mean()]
        terms.extend(((pred["log_spectrum_tilde"].float()-truth["log_spectrum_tilde"]).square()[0]).unbind(0))
        audits={}
        for j,(name,loss) in enumerate(zip(names,terms,strict=True)):
            head=codec.probe.enstrophy_head if j==0 else codec.probe.spectrum_head
            grad = torch.autograd.grad(loss,(z,codec.encoder.stem_conv.weight,head.weight),retain_graph=j+1<len(terms))
            norms=[g.float().norm().item() for g in grad]
            if not np.isfinite(norms).all() or min(norms)<=0: raise ValueError((name,norms))
            audits[name]=dict(zip(("latent","encoder_stem","probe_head"),norms,strict=True))
        return {"cpu_gpu_reference_matched":True, "per_scalar_grad_l2":audits}

    def update(self, rows, packed, step, schedule, audit=False):
        from torch.utils.checkpoint import checkpoint
        x = packed.to(DEVICE, non_blocking=True)
        cached = self.cache is not None and not audit
        n = len(rows)
        tbl,b,conditions,times,labels = self.inputs.items(rows)
        geo = self.inputs.geometry(n)
        if cached:
            assert x.shape[1]==2
            full_z = self.cache[tbl]
            same,terminal = x[:,0],x[:,1]
        else:
            assert x.shape[1]==8
            shape=self.inputs.data.z[0].shape[1:]
            history_frames=x[:,:4].reshape(n*4,*x.shape[2:])
            past_z=enc(self.codec,self.inputs,history_frames,schedule["enc_backward"]).reshape(n,4,*shape)
            future_z=enc(self.codec,self.inputs,x[:,4:].reshape(n*4,*x.shape[2:]),schedule["enc_forward"]).reshape(n,4,*shape)
            full_z=torch.cat((past_z,future_z),dim=1)
            same,terminal = x[:,3],x[:,7]
        history = full_z[:,:4].detach().contiguous().requires_grad_(self.joint)
        si = native.physical_target(terminal,b[:,-1],geo)
        sup = torch.Generator(device=DEVICE).manual_seed(SEED+1000+2*step)
        roll = torch.Generator(device=DEVICE).manual_seed(SEED+1001+2*step)
        regime = torch.rand(n,generator=sup,device=DEVICE) < self.forecaster.history_regime_dropout
        self.optimizer.zero_grad(set_to_none=True)
        audit_data = {}
        if audit:
            audit_data.update(self.audit_probe(same[:1],labels))
            audit_data["history_sha256"] = prior.tensor_digest(history)
            audit_data["future_target_sha256"] = prior.tensor_digest(full_z[:,4:])
            audit_data["future_target_requires_grad"] = full_z.requires_grad
            audit_data["regime_mask_sha256"] = prior.tensor_digest(regime)
            if self.joint:
                n_replay=min(len(history_frames),schedule["enc_backward"])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    replay=self.codec.encode(history_frames[:n_replay],self.inputs.geometry(n_replay)).float()
                original=history.detach().reshape(-1,*history.shape[2:])[:n_replay]
                torch.testing.assert_close(replay.detach(),original,rtol=1e-5,atol=1e-5)
                audit_data["grad_enabled_replay_max_abs"]=(replay.detach()-original).abs().max().item()
                del replay
            elif self.cache is not None:
                # Cached frozen targets are constant across steps. Validate batched precomputation
                # against the exact first randomly grouped live-encoded training batch.
                cache_delta=(self.cache[tbl]-full_z).square().mean().sqrt().item()
                if cache_delta>.003: raise ValueError(("frozen cache failed numerical parity",cache_delta))
                audit_data["frozen_table_rms_delta"]=cache_delta

        def decode_terminal(zp,bp):
            from train_g45_stop_sigma import stop_velocity_scale_gradient
            output=[]
            for i in range(0,len(zp),schedule["decode"]):
                z = zp[i:i+schedule["decode"]]
                bg = stop_velocity_scale_gradient(bp[i:i+len(z)])
                view = self.inputs.geometry(len(z))
                def decode(z,b,view):
                    return decoder_fields(self.codec,z,view,b,self.inputs.data.spacing,"phys_fields")
                if schedule["checkpoint_decoder"]:
                    output.append(checkpoint(decode,z,bg,view,use_reentrant=False,preserve_rng_state=False))
                else:
                    output.append(decode(z,bg,view))
            return torch.cat(output)

        obj = rollout_objective(self.forecaster,full_z,b,conditions,times,HORIZON,sup,roll,
              arm="C",decode_si=decode_terminal,target_si=si,fluid_mask=geo[:,0],context_noise=.003,
              supervised_leads=(1,2,3,4),near_wall_weight=2.,wall_sdf_tau=.5,sdf_over_d=geo[:,1:2],
              regime_drop_mask=regime,physical_weight=.05,observed_history_z=history)
        if not obj.total.isfinite().item(): raise FloatingPointError("nonfinite forecast")
        if audit:
            inspected={"temporal_flow_state":self.forecaster.flow_state.weight}
            if self.joint:
                inspected.update(history=history,curl_head=self.codec.head.a_proj.weight,
                                 pressure_head=self.codec.head.p_proj.weight)
            gradients=torch.autograd.grad(obj.physical,list(inspected.values()),allow_unused=True,retain_graph=True)
            audit_data["terminal_physical_grad_l2"]={key:g.norm().item() if g is not None else 0.
                                                     for key,g in zip(inspected,gradients,strict=True)}
            if min(audit_data["terminal_physical_grad_l2"].values())<=0:
                raise ValueError(("physical gradient failed",audit_data))
        obj.total.backward()
        stats={"cfm":float(obj.cfm.detach().mean()),"background":float(obj.background.detach().mean()),
               "forecast_si":float(obj.physical.detach()),"forecast_total":float(obj.total.detach())}
        del obj,si
        recon_total = np.zeros(4,dtype=np.float64)
        for i in range(0,n,schedule["decode"]):
            sl=slice(i,min(n,i+schedule["decode"]))
            z=history[sl,3]
            g=geo[sl]
            with torch.set_grad_enabled(self.joint):
                norm=decoder_fields(self.codec,z,g,None,self.inputs.data.spacing,"norm_fields")
                vel,press=recon_terms(norm,same[sl],g)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    probe=self.codec.probe(z)
                en,spec=physics_probe_losses(probe,same[sl],g[:,0],self.inputs.data.spacing,
                                            cached_targets={k:v[sl] for k,v in labels.items()})
                same_loss=vel+press + .01*(en+spec)
                if not same_loss.isfinite().item(): raise FloatingPointError("nonfinite reconstruction")
                if self.joint:
                    if audit and i==0:
                        checked=torch.autograd.grad(vel+press,(z,self.codec.head.a_proj.weight,
                                                self.codec.head.p_proj.weight),retain_graph=True)
                        values=[t.norm().item() for t in checked]
                        if min(values)<=0: raise ValueError("same frame spatial derivative is zero")
                        audit_data["reconstruction_grad_l2"]=dict(zip(("latent","velocity_head","pressure_head"),values,strict=True))
                    (same_loss*(len(z)/n)).backward()
            recon_total+=np.array([v.detach().item() for v in (vel,press,en,spec)])*(len(z)/n)
        stats.update(zip(("recon_vel","recon_pressure","probe_enstrophy","probe_log_spectrum"),recon_total.tolist(),strict=True))
        stats["total"]=stats["forecast_total"]+recon_total[0]+recon_total[1]+.01*(recon_total[2]+recon_total[3])
        if self.joint:
            # Re-evaluate exactly the same observed frames before any parameter update.
            # The accumulated observable-latent cotangent contains rollout, reconstruction and probe terms.
            gradient=history.grad.detach().reshape(-1,*history.shape[2:])
            encoder_vjp(self.codec,self.inputs,history_frames,gradient,schedule["enc_backward"])
        if audit:
            norms={}
            for name,module in self.modules.items():
                weights=[p for p in module.parameters() if p.grad is not None]
                norms[name]=float(sum((p.grad.detach().float().square().sum() for p in weights),
                                      torch.tensor(0.,device=DEVICE)).sqrt())
            audit_data["total_codec_gradient_l2"]=norms
            for name in ("encoder","spatial_transformer","decoder","head","probe"):
                if (norms[name]>0)!=self.joint: raise ValueError((name,norms[name]))
        torch.nn.utils.clip_grad_norm_(self.temporal,1.,error_if_nonfinite=True)
        if self.joint: torch.nn.utils.clip_grad_norm_(self.spatial,1.,error_if_nonfinite=True)
        self.optimizer.step()
        return stats,audit_data

    def save(self,directory,updates):
        path = self.inputs.data.codec_path
        if self.joint:
            p = torch.load(path,map_location="cpu",mmap=True,weights_only=False)
            original=p["model_state_dict"]
            new={k:t.detach().cpu() for k,t in self.codec.state_dict().items()}
            assert original.keys()==new.keys()
            changed={key:[] for key in self.modules}
            sums={key:np.zeros(2) for key in self.modules}
            for name,t in new.items():
                module=name.split(".")[0]
                if torch.equal(t,original[name]): continue
                changed[module].append(name)
                sums[module]+=[(t-original[name]).double().square().sum().item(),original[name].double().square().sum().item()]
            for name in ("encoder","spatial_transformer","decoder","head","probe"):
                assert len(changed[name])>0,name
            del p["model_state_dict"]
            p["model_state_dict"]=new
            p["extra_state"]={"source_frozen_codec_sha256":sha256_file(path),"experiment":"G55 joint", "paired_forecast_updates":updates}
            torch.save(p,directory/"codec.tmp")
            weight_record={name:dict(changed_tensors=names,
                              changed_relative_norm=float(np.sqrt(sums[name][0]/max(sums[name][1],1e-30))))
                           for name,names in changed.items()}
        else:
            shutil.copyfile(path,directory/"codec.tmp")
            weight_record={"frozen_codec_bit_identical":True}
        (directory/"codec.tmp").replace(directory/"codec.pt")
        codec_sha=sha256_file(directory/"codec.pt")
        meta={**self.meta,"name":"g55_"+self.arm,"codec_sha256":codec_sha,
              "optimizer_updates":self.meta["optimizer_updates"]+updates,"g55_updates":updates}
        save_flow_matching(self.forecaster.eval(),directory/"forecaster_pending.pt",meta)
        (directory/"forecaster_pending.pt").replace(directory/"forecaster.pt")
        return {"codec_sha256":codec_sha,"forecaster_sha256":sha256_file(directory/"forecaster.pt"),
                "codec_tensor_changes":weight_record}


def profile(inputs):
    """Time each real training path on the first complete batch, restoring its starting weights."""
    trials = []
    rows = inputs.windows[:GLOBAL_BATCH]
    packed = inputs.pack(rows,cached=False)
    for forward,backward,decoder,recompute in [(16,6,6,True),(24,10,12,True),(24,16,24,False)]:
        spec = dict(enc_forward=forward,enc_backward=backward,decode=decoder,checkpoint_decoder=recompute)
        trainer = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            trainer=EndToEnd(inputs,"joint")
            torch.manual_seed(SEED)
            torch.cuda.synchronize()
            start=monotonic()
            stats,_=trainer.update(rows,packed,0,spec)
            torch.cuda.synchronize()
            sec=monotonic()-start
            trials.append(dict(**spec,seconds=sec,windows_per_second=len(rows)/sec,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                               first_loss=dict(stats),success=True))
            print("profile",spec, "seconds",round(sec,2), "peak",round(trials[-1]["peak_gib"],2), flush=True)
        except torch.cuda.OutOfMemoryError:
            trials.append(dict(**spec,success=False))
            print("profile OOM",spec,flush=True)
        finally:
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
    valid=[t for t in trials if t["success"]]
    if not valid: raise RuntimeError("All full-batch charts exceeded available device memory")
    selected=max(valid,key=lambda t:t["windows_per_second"])
    # Both limbs must train with exactly the same geometry, format, temporal precision and draws.
    schedule={k:selected[k] for k in ("enc_forward","enc_backward","decode","checkpoint_decoder")}
    native.write_json(ROOT/"hardware.json",dict(schedule=schedule,trials=trials,
        gpu=torch.cuda.get_device_name(),cpu_affinity=sorted(os.sched_getaffinity(0)),
        encoder_decoder_probe="BF16 convolution/attention autocast, public no-affine RMS normalization in decoder-native precision",
        latent_trajectory="FP32",label_prec="official CPU float64 CFD derivatives/spectrum returned as float32",
        threads=torch.get_num_threads()))
    return schedule


def run_arm(inputs, arm, schedule):
    out=ROOT/arm
    out.mkdir(exist_ok=True)
    if (out/"completed.json").exists():
        c=native.read_json(out/"completed.json")
        for file in ("codec","forecaster"):
            assert sha256_file(out/(file+".pt"))==c[file+"_sha256"]
        return
    trainer=EndToEnd(inputs,arm)
    first=0
    totals={}
    elapsed=0.
    run_sha=sha256_file(ROOT/"protocol.json")
    resume=out/"resume.pt"
    if resume.exists():
        saved=torch.load(resume,map_location="cpu",weights_only=False,mmap=True)
        assert saved["protocol_sha"]==run_sha and saved["schedule"]==schedule and saved["arm"]==arm
        trainer.forecaster.load_state_dict(saved["forecaster"])
        if trainer.joint:
            trainer.codec.load_state_dict(saved["codec"])
        trainer.optimizer.load_state_dict(saved["optimizer"])
        first,totals,elapsed=saved["steps"],saved["totals"],saved["seconds"]
        del saved
        print(arm,"resume at",first,flush=True)
    if not trainer.joint:
        trainer.frozen_cache(schedule["enc_forward"])
    batches=[inputs.windows[i:i+GLOBAL_BATCH] for i in range(0,len(inputs.windows),GLOBAL_BATCH)]
    assert len(batches)==135 and len(batches[-1])==22 and first<len(batches)
    torch.cuda.reset_peak_memory_stats()
    start=monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def prefetch(i):
            return pool.submit(inputs.pack,batches[i],trainer.cache is not None and i!=0)
        pending=prefetch(first)
        for i in range(first,len(batches)):
            rows=batches[i]
            packed=pending.result()
            if i+1<len(batches): pending=prefetch(i+1)
            torch.manual_seed(SEED+i)
            stats, audit=trainer.update(rows,packed,i,schedule,audit=i==0)
            del packed
            if i==0:
                native.write_json(out/"gradient.json",dict(**audit,first_loss=stats))
                if trainer.joint:
                    ref=native.read_json(ROOT/"frozen/gradient.json")
                    for key in ("history_sha256","future_target_sha256","regime_mask_sha256"):
                        assert ref[key]==audit[key],key
                    for k,v in stats.items(): np.testing.assert_allclose(v,ref["first_loss"][k],rtol=1e-5,atol=1e-8)
            seen=min((i+1)*GLOBAL_BATCH,len(inputs.windows))
            for k,v in stats.items(): totals[k]=totals.get(k,0.)+float(v)*len(rows)
            if i%5==0 or i+1==len(batches):
                sec=monotonic()-start+elapsed
                p=dict(arm=arm,updates=i+1,windows_seen=seen,windows_planned=len(inputs.windows),
                       seconds=sec,windows_per_second=seen/sec,peak_gib=torch.cuda.max_memory_allocated()/2**30,last_loss=stats)
                native.write_json(out/"progress.json",p)
                print(arm,i+1,"/",len(batches),f"{sec:.1f}s",f"{p['windows_per_second']:.2f} windows/s",flush=True)
            if (i+1)%20==0 and i+1<len(batches):
                snapshot=dict(protocol_sha=run_sha,schedule=schedule,arm=arm,forecaster=trainer.forecaster.state_dict(),
                    optimizer=trainer.optimizer.state_dict(), codec=trainer.codec.state_dict() if trainer.joint else None,
                    steps=i+1,totals=totals,seconds=elapsed+monotonic()-start)
                torch.save(snapshot,out/"resume.tmp")
                (out/"resume.tmp").replace(resume)
    artifacts=trainer.save(out,len(batches))
    result=dict(**p,**artifacts, mean_loss={k:v/len(inputs.windows) for k,v in totals.items()},
        gradient_audit=native.read_json(out/"gradient.json"),counts=dict(zip(TRAIN,[1244,1994],strict=True)),
        window_order_sha256=inputs.order_hash,protocol_sha256=run_sha,script_sha256=sha256_file(Path(__file__)),
        blind_used=False)
    native.write_json(out/"completed.json",result)
    resume.unlink(missing_ok=True)
    print(arm,"checkpoint ready",result["forecaster_sha256"],flush=True)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()


def train():
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/".train.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol()
        inputs=WindowInputs(prior.init())
        cache=ROOT/"hardware.json"
        schedule=native.read_json(cache)["schedule"] if cache.exists() else profile(inputs)
        for arm in ("frozen","joint"):
            run_arm(inputs,arm,schedule)
        source=native.read_json(prior.ROOT/"source/identity.json")
        frozen=native.read_json(ROOT/"frozen/completed.json")
        joint=native.read_json(ROOT/"joint/completed.json")
        for key in ("counts","window_order_sha256","updates","windows_seen","protocol_sha256"):
            assert frozen[key] == joint[key], key
        assert frozen["codec_sha256"] == source["stage1_sha256"] and joint["codec_sha256"] != frozen["codec_sha256"]
        base=torch.load(ROOT/"frozen/codec.pt",map_location="cpu",mmap=True,weights_only=False)
        changed=torch.load(ROOT/"joint/codec.pt",map_location="cpu",mmap=True,weights_only=False)
        assert base["contract"] == changed["contract"]
        initial, final = base["model_state_dict"], changed["model_state_dict"]
        assert initial.keys()==final.keys()
        different=[k for k,t in initial.items() if not torch.equal(t,final[k])]
        registered=[k for d in joint["codec_tensor_changes"].values() for k in d["changed_tensors"]]
        assert sorted(different)==sorted(registered)
        assert len(joint["gradient_audit"]["per_scalar_grad_l2"])==17
        native.write_json(ROOT/"pair_verification.json",dict(complete=True,blind_used=False,
            source=source,window_order_sha256=inputs.order_hash,updates_each=frozen["updates"],
            frozen_source_bit_identical=True,changed_codec_tensors=different,
            full_codec_state_tensors=len(initial),probe_terms_checked=17,
            joint_observed_replay_max_abs=joint["gradient_audit"]["grad_enabled_replay_max_abs"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("labels","train"))
    action=parser.parse_args().action
    prepare_probe_labels() if action=="labels" else train()
