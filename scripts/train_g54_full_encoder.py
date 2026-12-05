"""Matched G53 fine-tuning with the complete differentiable CFD-to-latent path trainable."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import train_g53_encoder_pair as g53
import evaluate_stage2_improvements as native
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import sha256_file
from train_g45_stop_sigma import TerminalCodec


ROOT = Path("/root/autodl-tmp/model/g54_full_encoder")
FULL = ROOT / "full"
ENCODING = ("encoder.", "spatial_transformer.", "latent_norm.")
D = torch.device("cuda")
BATCH = 24


def open_encoder(codec):
    for name in ("encoder", "spatial_transformer", "latent_norm"):
        getattr(codec, name).requires_grad_(True)
    return {n:p for n,p in codec.named_parameters() if p.requires_grad}


def geometry_chunk(geom, i, n):
    return geom.expand(n, -1, -1, -1, -1) if len(geom) == 1 else geom[i:i+n]


@torch.no_grad()
def encode_chunks(codec, frames, geom, chunk_size):
    parts = []
    for i in range(0, len(frames), chunk_size):
        x = frames[i:i+chunk_size]
        parts.append(codec.encode(x, geometry_chunk(geom, i, len(x))))
    return torch.cat(parts)


def backprop_encoder(codec, frames, geom, latent_grad, chunk_size):
    for i in range(0, len(frames), chunk_size):
        x = frames[i:i+chunk_size]
        live_z = codec.encode(x, geometry_chunk(geom, i, len(x)))
        live_z.backward(latent_grad[i:i+len(x)])


def profile(data, codec):
    trials = []
    torch.set_num_threads(16)
    n=24
    x = torch.from_numpy(np.array(data.field[0][:n], copy=True)).to(D)
    geom = data.geometry[:1]
    open_encoder(codec)
    for m in (2, 4, 8, 12, 16, 24):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            def trial():
                codec.zero_grad(set_to_none=True)
                z = encode_chunks(codec,x[:m],geom,m)
                backprop_encoder(codec,x[:m],geom,torch.ones_like(z)*1e-5,m)
                torch.cuda.synchronize()
            trial()
            start=monotonic()
            for _ in range(3):
                trial()
            rate=3*m/(monotonic()-start)
            peak=torch.cuda.max_memory_allocated()/2**30
            trials.append({"microbatch_frames":m,"fps_including_replay_backward":rate,"peak_gib":peak})
            print("hardware",trials[-1],flush=True)
            if peak > 72:
                break
        except torch.cuda.OutOfMemoryError:
            print("OOM profiling encoder; previous complete trials remain valid",m,flush=True)
            break
    codec.zero_grad(set_to_none=True)
    del x
    gc.collect()
    torch.cuda.empty_cache()
    selected=max((x for x in trials if x['peak_gib']<78),key=lambda t:t['fps_including_replay_backward'])
    native.write_json(ROOT/'hardware.json',dict(trials=trials, selected=selected,
        labels="FP32 online encode and replay full backward, same per-frame normalization and TF32 flags as G53",
        device=torch.cuda.get_device_name(),parent_batch=24))
    return selected


def profile_main():
    data=g53.init()
    codec,_=native._load_stage1_codec(data.codec_path,D)
    profile(data,codec)


class BatchData:
    """Pin only two physical minibatches; gather small labels directly from device-resident tables."""
    def __init__(self, data):
        self.data = data
        self.starts = np.cumsum([0, len(data.z[0])])
        self.z, self.b = [self.upload(parts) for parts in (data.z,data.b)]
        self.windows = np.asarray(data.build_windows(g53.HORIZON), dtype=np.int64)
        perm = torch.randperm(len(self.windows), generator=torch.Generator().manual_seed(g53.SEED))
        self.windows = self.windows[perm.numpy()]
        assert g53.tensor_digest(torch.from_numpy(self.windows)) == native.read_json(g53.ROOT/'protocol.json')['order_sha256']
        fieldshape = tuple(data.field[0].shape[1:])
        self.buffers = [torch.empty((BATCH,5,*fieldshape),dtype=torch.float32,pin_memory=True) for _ in range(2)]

    @staticmethod
    def upload(parts):
        dst=torch.empty((sum(map(len,parts)),*parts[0].shape[1:]),device=D)
        offset=0
        for a in parts:
            for i in range(0,len(a),32):
                x=torch.from_numpy(np.array(a[i:i+32],copy=True))
                dst[offset+i:offset+i+len(x)].copy_(x)
            offset += len(a)
        return dst

    def fetch(self, rows, index):
        host=self.buffers[index][:len(rows)]
        dst=host.numpy()
        for k,(s,i) in enumerate(rows):
            dst[k,:4]=self.data.field[s][i:i+4]
            dst[k,4]=self.data.field[s][i+7]
        return host

    def load_batch(self, rows, host):
        # Per-step synchronization precedes reuse of this pinned buffer.
        xs=host.to(D,non_blocking=True)
        slot,t=rows.T
        ids=torch.as_tensor((self.starts[slot]+t)[:,None]+np.arange(8)[None,:],device=D)
        z,b=self.z[ids],self.b[ids]
        geo=self.data.geometry[torch.as_tensor(slot.copy(),device=D)]
        conditions=[self.data.segments[s]['conditions'] for s in slot]
        times=[float(self.data.segments[s]['time_physical_s'][i+3]) for s,i in rows]
        y=native.physical_target(xs[:,4],b[:,-1],geo)
        # Both registered training cases share the exact same CFD voxel geometry.
        torch._assert_async(torch.eq(geo[:1],geo).all(),"unmatched G54 geometry")
        return xs[:,:4].flatten(0,1),geo,z,b,conditions,times,y


def calculate_objective(model, codec, observed, z, b, geo, cond, times, target, spacing, step):
    sup=torch.Generator(device=D).manual_seed(g53.SEED+1000+2*step)
    roll=torch.Generator(device=D).manual_seed(g53.SEED+1001+2*step)
    mask=torch.rand(len(observed),generator=sup,device=D)<model.history_regime_dropout
    decoder=TerminalCodec(codec)
    def decode(zp,bp):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            return decoder.decode(zp,geo,b=bp,spacing_zyx=spacing)['phys_fields']
    loss=rollout_objective(model,z,b,cond,times,g53.HORIZON,sup,roll,arm="C",decode_si=decode,
        target_si=target,fluid_mask=geo[:,0],context_noise=.003,supervised_leads=(1,2,3,4),
        near_wall_weight=2.,wall_sdf_tau=.5,sdf_over_d=geo[:,1:2],regime_drop_mask=mask,
        physical_weight=.05,observed_history_z=observed)
    return loss,mask


def audit_first(loss, history, xs, geo, codec, z, mask, chunk, vals):
    reference=native.read_json(g53.ROOT/'frozen/gradient.json')
    deltas={k:float(abs(v-reference['first_loss'][k])/max(reference['first_loss'][k],1e-12)) for k,v in vals.items()}
    for k in vals:
        np.testing.assert_allclose(vals[k],reference['first_loss'][k],rtol=.01,atol=1e-9,err_msg=k)
    assert g53.tensor_digest(z[:,4:])==reference['target_z_sha_first_update']
    assert g53.tensor_digest(mask)==reference['regime_mask_sha_first_update']
    phys_grad,=torch.autograd.grad(loss.physical,history,retain_graph=True)
    # Measure on one observed frame, with a genuine contribution to the same batch terminal loss.
    live=codec.encode(xs[:1],geo[:1])
    params=dict(codec.named_parameters())
    keys=['encoder.stem_conv.weight','encoder.to_latent.weight',
          next(k for k in params if k.startswith('spatial_transformer.') and params[k].ndim>1)]
    traced=torch.autograd.grad(live,[params[k] for k in keys],grad_outputs=phys_grad[0,:1])
    phys={k:v.norm().item() for k,v in zip(keys,traced,strict=True)}
    assert min(phys.values())>0 and all(np.isfinite(list(phys.values())))
    return dict(first_loss=vals,g53_first_loss=reference['first_loss'],relative_difference=deltas,
                target_z_sha_first_update=g53.tensor_digest(z[:,4:]),regime_mask_sha_first_update=g53.tensor_digest(mask),
                same_frame_label_cache_rms=(history.detach()-z[:,:4]).square().mean().sqrt().item(),
                live_history_sha_first_update=g53.tensor_digest(history),
                physical_vjp_one_observation=phys)


def checkpoint(codec, model, meta, data, initial_params):
    source = torch.load(data.codec_path,map_location='cpu',weights_only=False,mmap=True)
    changed=[]; delta={}
    for name,t in codec.state_dict().items():
        old=source['model_state_dict'][name]
        new=t.detach().cpu()
        if not torch.equal(old,new):
            if name not in initial_params:
                raise ValueError(f"unregistered codec tensor changed: {name}")
            source['model_state_dict'][name]=new
            changed.append(name)
            delta[name]=float((new-old).norm()/old.norm().clamp_min(1e-12))
    source['extra_state']=dict(source_frozen_codec_sha256=sha256_file(data.codec_path),trainable_scope='full CFD encoder and spatial transformer',paired_forecast_updates=135)
    torch.save(source,FULL/'codec.tmp')
    (FULL/'codec.tmp').replace(FULL/'codec.pt')
    csha=sha256_file(FULL/'codec.pt')
    meta={**meta,'name':'g54_full_encoder','codec_sha256':csha,'optimizer_updates':meta['optimizer_updates']+135,'g54_updates':135}
    save_flow_matching(model.eval(),FULL/'forecaster_tmp.pt',meta)
    (FULL/'forecaster_tmp.pt').replace(FULL/'forecaster.pt')
    fsha=sha256_file(FULL/'forecaster.pt')
    old=torch.load(g53.ROOT/'source/forecaster.pt',weights_only=False,map_location='cpu')
    new=torch.load(FULL/'forecaster.pt',weights_only=False,map_location='cpu')
    ndyn=sum(not torch.equal(w,new['state_dict'][k]) for k,w in old['state_dict'].items() if isinstance(w,torch.Tensor))
    actual=torch.load(FULL/'codec.pt',map_location='cpu',weights_only=False,mmap=True)['model_state_dict']
    original=torch.load(data.codec_path,map_location='cpu',weights_only=False,mmap=True)['model_state_dict']
    verified=[k for k in actual if not torch.equal(actual[k],original[k])]
    assert set(verified)==set(changed) and any(k.startswith('encoder.stem') for k in changed) and any(k.startswith('spatial_transformer.') for k in changed) and ndyn>0
    native.write_json(FULL/'weight_verification.json',dict(changed_codec_tensors=changed,trainable_codec_tensors=list(initial_params),
        relative_update_l2=delta,checked_codec_state_tensors=len(actual),forecaster_state_changes=ndyn,verified=True))
    return dict(codec_sha256=csha,forecaster_sha256=fsha,changed_codec_tensor_count=len(changed),forecaster_state_changes=ndyn)


def train():
    if (FULL/'completed.json').exists():
        raise FileExistsError(FULL/'completed.json')
    data=g53.init()
    inputs=BatchData(data)
    codec,_=native._load_stage1_codec(data.codec_path,D)
    model,meta=load_flow_matching(g53.ROOT/'source/forecaster.pt',D)
    assert sha256_file(g53.ROOT/'source/forecaster.pt')==native.read_json(g53.ROOT/'source/identity.json')['source_checkpoint_sha256']
    model.train()
    named=open_encoder(codec)
    dyn=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':dyn},{'params':list(named.values())}],lr=2e-5,weight_decay=.001)
    chunk=native.read_json(ROOT/'hardware.json')['selected']['microbatch_frames']
    batches=[inputs.windows[i:i+BATCH] for i in range(0,len(inputs.windows),BATCH)]
    assert len(batches)==135 and len(inputs.windows)==3238
    protocol={**native.read_json(g53.ROOT/'protocol.json'),'arms':['full'],'arm':'full',
        'trainable_codec_full':list(named),'trainable_count':sum(p.numel() for p in named.values()),
        'trainable_codec_joint':'all encoding-path parameters; decoder, probe and heads frozen',
        'observed_history':'all encoder and spatial transformer layers recomputed on four physical history frames per sample, every optimizer step',
        'gradient_replay':'leaf VJP from unmodified 24-sample rollout; current live encoder backward in physical frame chunks before a single AdamW step',
        'microbatch_encoder_frames':chunk,'global_batch':BATCH,'reference':str(g53.ROOT/'protocol.json'),'blind_used':False}
    native.write_json(ROOT/'protocol.json',protocol)
    torch.manual_seed(g53.SEED)
    sums={k:0. for k in ('cfm','physical','total','background')}
    elapsed0=monotonic()
    n=0
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(inputs.fetch,batches[0],0)
        for step,rows in enumerate(batches):
            x=pending.result()
            if step+1<len(batches):
                pending=pool.submit(inputs.fetch,batches[step+1],(step+1)%2)
            xs,geo,z,b,cond,times,target=inputs.load_batch(rows,x)
            observed=encode_chunks(codec,xs,geo[:1],chunk).reshape(len(rows),4,*z.shape[2:]).detach().requires_grad_()
            loss,regime=calculate_objective(model,codec,observed,z,b,geo,cond,times,target,data.spacing,step)
            vals=dict(total=loss.total.item(),physical=loss.physical.item(),background=loss.background.mean().item(),cfm=loss.cfm.mean().item())
            if not np.isfinite(list(vals.values())).all():
                raise FloatingPointError(vals)
            if step==0:
                audit=audit_first(loss,observed,xs,geo,codec,z,regime,chunk,vals)
            optimizer.zero_grad(set_to_none=True)
            loss.total.backward()
            grad=observed.grad.flatten(0,1)
            del loss,observed
            backprop_encoder(codec,xs,geo[:1],grad,chunk)
            gd=torch.nn.utils.clip_grad_norm_(dyn,1.,error_if_nonfinite=True)
            gcod=torch.nn.utils.clip_grad_norm_(named.values(),1.,error_if_nonfinite=True)
            if step==0:
                norms={k:p.grad.norm().item() for k,p in named.items() if p.grad is not None}
                assert norms and all(p.grad is None for name,p in codec.named_parameters() if name not in named)
                audit.update(requires_grad_stage1=list(named),nonzero_grad_stage1=[k for k,v in norms.items() if v>0],encoder_grad_l2_before_clip=gcod.item(),forecaster_grad_l2_before_clip=gd.item(),gradient_norms_after_clip=norms)
                native.write_json(FULL/'gradient.json',audit)
            optimizer.step()
            del grad,xs,z,b,target
            n+=len(rows)
            for k,v in vals.items(): sums[k]+=v*len(rows)
            if step%5==0 or step+1==len(batches):
                torch.cuda.synchronize()
                elapsed=monotonic()-elapsed0
                prog=dict(arm='full',updates=step+1,windows_seen=n,windows_planned=len(inputs.windows),
                    seconds=elapsed,windows_per_second=n/elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30,last_loss=vals)
                native.write_json(FULL/'progress.json',prog)
                print(f"full step {step+1}/{len(batches)} {n} windows {elapsed:.1f}s {prog['windows_per_second']:.3f} windows/s",flush=True)
    saved=checkpoint(codec,model,meta,data,named)
    native.write_json(FULL/'completed.json',dict(**prog,**saved,
        **{'mean_'+k:v/n for k,v in sums.items()},gradient_audit=audit,
        counts={name:int((inputs.windows[:,0]==i).sum()) for i,name in enumerate(g53.TRAIN)},
        window_order_sha256=g53.tensor_digest(torch.from_numpy(inputs.windows)),
        global_batch=BATCH,microbatch_encoder_frames=chunk,blind_used=False))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('action',choices=['profile','train'])
    ns=arg.parse_args()
    ROOT.mkdir(exist_ok=True);FULL.mkdir(exist_ok=True)
    if ns.action=='profile': profile_main()
    else: train()
