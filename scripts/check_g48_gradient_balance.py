"""Measure whether the added H2 loss and original objective give aligned parameter gradients."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_g43_rollout import read, save
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import sha256_file
from train_g43_rollout import TrainingInputs
from train_g48_source_supervision import ARM, CONTROL, OLD, ROOT, WEIGHT, TerminalCodec, _EulerSource, setup


def flatten(grads,params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().ravel().double()
                      for g,p in zip(grads,params,strict=True)])


def comparison(base,extra):
    b,e=base.norm(),extra.norm()
    return dict(original_norm=b.item(),weighted_aux_norm=e.item(),ratio=(e/b).item(),
                cosine=(torch.dot(base,extra)/(b*e)).item(),
                total_to_original_cosine=(torch.dot(base,base+extra)/(b*(base+extra).norm())).item())


def run():
    cfg,ref=setup()
    torch.set_num_threads(2)
    paths={k:Path(s["path"]) for k,s in cfg["sources"].items()}
    codec=_model_from_payload(torch.load(paths["codec"],map_location="cpu",mmap=True,weights_only=False),"cuda")
    codec.head.p_proj.load_state_dict(torch.load(paths["pressure_head"],map_location="cpu",weights_only=True))
    wrapped=TerminalCodec(codec)
    train=read(ROOT/"train/verification.json")
    directions=read(ROOT/"audit/directions.json")
    rows=[]
    with ExitStack() as stack:
        data=TrainingInputs(cfg,paths,stack,"cuda")
        stack.callback(data.close)
        for arm,root,key in [(OLD,CONTROL,"control_checkpoint_sha256"),(ARM,ROOT,"checkpoint_sha256")]:
            path=root/f"train/{arm}/update540/forecaster.pt"
            assert sha256_file(path)==train[key]
            model,_=load_flow_matching(path,"cuda")
            model.train()
            params=[p for p in model.parameters() if p.requires_grad]
            for n in sorted({r["batch"] for r in directions["rows"]}):
                r=ref["history"][n-1]; windows=r["windows"]
                z,b,si,hashes=data.batch(windows,2,True)
                assert hashes==r["terminal_target_si_sha256"]
                z,b,si=z.cuda(),b.cuda(),si.cuda()
                geo=data.geo_device[[s for s,i,h in windows]]
                times=[data.segments[s]["time_physical_s"][i+3] for s,i,h in windows]
                cond=[data.segments[s]["conditions"] for s,i,h in windows]
                rng=[torch.Generator(device="cuda").manual_seed(r[k]) for k in ("supervised_seed","rollout_seed")]
                capture=_EulerSource(model)
                def decode(zp,bp):
                    return wrapped.decode(zp,geo,b=bp,spacing_zyx=data.spacing)["phys_fields"]
                base=rollout_objective(capture,z,b,cond,times,2,*rng,arm="B",target_si=si,fluid_mask=geo[:,0],
                                       decode_si=decode,context_noise=cfg["fine_tuning"]["context_noise"])
                aux=F.mse_loss(capture.initial_velocity,(z[:,5]-capture.source).detach())
                obs=[s["tau0_cfm"] for s in directions["rows"] if (s["batch"],s["history"],s["network"])==(n,arm,arm)]
                np.testing.assert_allclose(aux.item(),np.mean(obs),rtol=3e-7)
                nodes=[*params,capture.initial_velocity]
                old_grad=torch.autograd.grad(base.total,nodes,allow_unused=True,retain_graph=True)
                add_grad=torch.autograd.grad(WEIGHT*aux,nodes,allow_unused=True)
                param=comparison(flatten(old_grad[:-1],params),flatten(add_grad[:-1],params))
                at_output=comparison(old_grad[-1].detach().ravel().double(),add_grad[-1].detach().ravel().double())
                rows.append(dict(arm=arm,batch=n,parameters=param,source_velocity=at_output))
    summary={}
    for arm in (OLD,ARM):
        s=[r for r in rows if r["arm"]==arm]
        summary[arm]={}
        for loc in ("parameters","source_velocity"):
            summary[arm][loc]={k:float(np.mean([r[loc][k] for r in s])) for k in s[0][loc]}
            summary[arm][loc]["opposing_batches"]=sum(r[loc]["cosine"]<0 for r in s)
    save(ROOT/"audit/gradient_balance.json",dict(summary=summary,batches=rows,weight=WEIGHT,script_sha256=sha256_file(__file__),
         checkpoint_sha256=train["checkpoint_sha256"],pairing="same 12 batches; each frozen checkpoint uses its own H1 feedback",
         scope="gradients before clipping and AdamW. source_velocity refers to the direct gradient on H2's first Euler evaluation."))
    print(summary,flush=True)


if __name__=="__main__":
    run()
