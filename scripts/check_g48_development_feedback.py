"""Measure H2, H10, H45 and H100 corrections on each model's own development FIFO."""
from contextlib import ExitStack
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.check_g48_directions import diagnostic
from scripts.diagnose_g47_euler_paths import profile_euler
from scripts.evaluate_g43_rollout import DEVICE, digest, encode_history, frame, read, save
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.trace_g46_native import SEEDS, case_geometry, centered_metrics
from scripts.train_g48_source_supervision import ARM, CONTROL, OLD, ROOT, setup

LEADS = (2,10,45,100)


def score_origin(model,codec,case,issue,h5,geom,binding,truth,histories,arm):
    hz0,hb0 = histories
    mask=torch.as_tensor(geom[0]>.5,device=DEVICE)
    geometry=torch.as_tensor(geom[None],device=DEVICE)
    conditions=binding["conditions"]
    assert not conditions["action_schedule"]
    origin_s=float(h5["time_physical_s"][issue-1])
    cap=(hz0.new_tensor([conditions["dt_ctu"]])[:,None]*torch.arange(-2,2,device=DEVICE))[...,None]
    sums={h:torch.zeros_like(truth[h]["normalized_velocity"]) for h in LEADS}
    scored={h:[] for h in LEADS}
    for seed in SEEDS:
        rng=torch.Generator(device=DEVICE).manual_seed(seed)
        z,b=hz0,hb0
        with ExitStack() as stack:
            for lead in range(1,101):
                if lead==3:
                    stack.enter_context(model.history_clock.register_forward_pre_hook(lambda m,a:(cap,)))
                ctx=model.context(z,b,[conditions],[origin_s],lead)
                assert not model.history_secant
                noise=torch.randn(ctx.last.shape[1:],device=DEVICE,dtype=ctx.last.dtype,generator=rng)
                source=ctx.last+model.source_sigma*noise[None]
                if lead in truth:
                    data=truth[lead]
                    next_z,_,profiles=profile_euler(model,ctx,source,data["target"],data["previous"])
                    metrics=diagnostic(profiles[0])
                    decoded=codec.decode(next_z,geometry,spacing_zyx=binding["spacing_star"])["norm_fields"]
                    sums[lead]+=decoded[0,:3][:,mask]
                    scored[lead].append(dict(seed=seed,z_hash=digest(next_z[0].cpu().numpy()),
                                          b_hash=digest(ctx.next_b[0].cpu().numpy()),**metrics))
                else:
                    next_z=model.integrate(ctx,source)
                z=torch.cat((z[:,1:],next_z[:,None]),1)
                b=torch.cat((b[:,1:],ctx.next_b[:,None]),1)
    per_lead={}
    for h in LEADS:
        r=scored[h]
        d={k:float(np.mean([x[k] for x in r])) for k in metrics}
        d.update(tau0_positive=sum(x["tau0_cosine"]>0 for x in r),
                 recovery_positive=sum(x["history_projection"]>0 for x in r),
                 improved_over_source=sum(x["delta_mse"]<0 for x in r))
        shape=centered_metrics(sums[h]/len(SEEDS),truth[h]["normalized_velocity"])
        per_lead[h]=dict(directions=d,shape=shape, members=r, target_hash=truth[h]["digest"])
    return dict(arm=arm,case=case,issue=issue,leads=per_lead)


@torch.inference_mode()
def run():
    base,_=setup()
    torch.set_num_threads(2)
    codec=load_codec(base).eval().requires_grad_(False)
    codec_path=resolve_repo_path(base["sources"]["codec"]["path"])
    contract=CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path,expected_sha256=base["sources"]["codec"]["sha256"]
    )["contract"]
    train=read(ROOT/"train/verification.json")
    models={}
    for arm,folder,key in ((OLD,CONTROL,"control_checkpoint_sha256"),(ARM,ROOT,"checkpoint_sha256")):
        path=folder/f"train/{arm}/update540/forecaster.pt"
        assert sha256_file(path)==train[key]
        models[arm],meta=load_flow_matching(path,DEVICE)
        assert meta["codec_sha256"]==base["sources"]["codec"]["sha256"]
    for case,issues in base["development"]["origins"].items():
        geom,binding=case_geometry(case)
        mask=torch.as_tensor(geom[0]>.5,device=DEVICE)
        with h5py.File(resolve_repo_path(base["sources"]["re3m_full_h5"]["path"]).with_name(case+"_wm_full_trajectory.h5")) as h5:
            for issue in issues:
                row=read(CONTROL/f"eval/{OLD}/{case}/issue{issue}/row.json")
                cache=ROOT.parent/"g41_full_trajectory/paired/development_latents"/base["sources"]["codec"]["sha256"]/f"{case}_{issue}.npz"
                assert sha256_file(cache)==row["history_cache_sha256"]
                with np.load(cache,allow_pickle=False) as hist:
                    assert hist["input_sha"].tolist()==[digest(frame(h5,t,geom)) for t in range(issue-3,issue+1)]
                    histories=tuple(torch.as_tensor(hist[k][None],device=DEVICE) for k in ("z","b"))
                truth={}
                for h in LEADS:
                    subset=[frame(h5,issue+h-1,geom),frame(h5,issue+h,geom)]
                    endpoint_hash=digest(subset[1])
                    assert endpoint_hash==row["target_sha256"][str(h)]
                    y=torch.as_tensor(subset[1][:3],device=DEVICE)[:,mask].double()
                    center=y-y.mean(1,keepdim=True)
                    packet=dict(geometry=geom,fields=subset)
                    encode_history(codec,contract,packet,DEVICE)
                    truth[h]=dict(digest=endpoint_hash,previous=packet["z_clean"][:1],target=packet["z_clean"][1:],
                                  normalized_velocity=center/center.square().sum(0).mean().sqrt())
                for arm,model in models.items():
                    result=score_origin(model,codec,case,issue,h5,geom,binding,truth,histories,arm)
                    result["code_sha256"]=sha256_file(__file__)
                    save(ROOT/f"audit/feedback/{arm}/{case}/issue{issue}.json",result)
                print(case,issue,flush=True)


if __name__=="__main__":
    run()
