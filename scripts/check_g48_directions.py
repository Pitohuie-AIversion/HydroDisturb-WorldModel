"""Compare two frozen velocity networks on both sets of H2 histories from the same G47 batches."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.diagnose_g47_euler_paths import profile_euler
from scripts.evaluate_g43_rollout import DEFAULT, read, save
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import sha256_file
from scripts.train_g43_rollout import TrainingInputs
from scripts.train_g48_source_supervision import ARM, CONTROL, OLD, ROOT, setup


def diagnostic(profile):
    first = profile["stages"][0]["euler"]
    split = profile["initial_projection_parts"]
    end = profile["endpoint"]
    return dict(tau0_cosine=first["cosine"],tau0_projection=first["projection"],tau0_cfm=first["velocity_mse"],
                history_projection=split["history"],denoising_projection=split["denoising"],cfd_projection=split["cfd_motion"],
                history_rms=split["history_rms"],source_mse=end["source_mse"],final_mse=end["final_mse"],
                delta_mse=end["final_mse"]-end["source_mse"],integrated_cosine=end["cosine"])


@torch.no_grad()
def run():
    cfg, control = setup()
    torch.set_num_threads(2)
    paths={k:Path(s["path"]) for k,s in cfg["sources"].items()}
    for k in ("segments","train_latents"):
        assert sha256_file(paths[k]) == cfg["sources"][k]["sha256"]
    reference_path=ROOT.parent/"g47_euler_direction/train_reference/rows.json"
    g47=read(reference_path)
    assert sha256_file(reference_path) == read(ROOT.parent/"g47_euler_direction/audit/summary.json")["receipts"][str(reference_path)]
    past={(r["batch"],tuple(r["window"])):r for r in g47["records"] if r["h"]==2}
    models={}
    train=read(ROOT/"train/verification.json")
    for arm,root,key in [(OLD,CONTROL,"control_checkpoint_sha256"),(ARM,ROOT,"checkpoint_sha256")]:
        path=root/"train"/arm/"update540/forecaster.pt"
        assert sha256_file(path)==train[key]
        model,meta=load_flow_matching(path,"cuda")
        assert not model.history_secant and meta["training_arm"]==arm and meta["optimizer_updates"]==540
        models[arm]=model.train().requires_grad_(False)
    rows=[]
    with ExitStack() as stack:
        data=TrainingInputs(cfg,paths,stack,"cuda")
        stack.callback(data.close)
        for n in sorted({r[0] for r in past}):
            record=control["history"][n-1]
            windows=record["windows"]
            z,b,_,hashes=data.batch(windows,2,True)
            assert hashes==record["terminal_target_si_sha256"]
            z,b=z.cuda(),b.cuda()
            zh,bh=z[:,:4],b[:,:4]
            cond=[data.segments[s]["conditions"] for s,j,issue in windows]
            times=[data.segments[s]["time_physical_s"][j+3] for s,j,issue in windows]
            sup,roll=(torch.Generator(device="cuda").manual_seed(record[k]) for k in ("supervised_seed","rollout_seed"))
            def draw(shape,rng):
                return torch.randn(shape,device="cuda",dtype=z.dtype,generator=rng)
            clean1=zh+cfg["fine_tuning"]["context_noise"]*draw(zh.shape,sup)
            draw(zh[:,-1].shape,sup)
            torch.rand(len(z),device="cuda",generator=sup)
            h1_eps=draw(zh[:,-1].shape,roll)
            clean2_noise=cfg["fine_tuning"]["context_noise"]*draw(zh.shape,sup)
            h2_eps=draw(zh[:,-1].shape,sup)
            for from_arm,from_model in models.items():
                h1=from_model.context(zh,bh,cond,times,1,clean_input=clean1)
                predicted=from_model.integrate(h1,h1.last+from_model.source_sigma*h1_eps)
                zh2=torch.cat((zh[:,1:],predicted[:,None]),1)
                bh2=torch.cat((bh[:,1:],h1.next_b[:,None]),1)
                for arm,model in models.items():
                    ctx=model.context(zh2,bh2,cond,times,2,clean_input=zh2+clean2_noise)
                    src=ctx.last+model.source_sigma*h2_eps
                    _,_,profiles=profile_euler(model,ctx,src,z[:,5],z[:,4])
                    for window,profile in zip(windows,profiles,strict=True):
                        result=diagnostic(profile)
                        if from_arm==arm==OLD:
                            ref=diagnostic(past[(n,tuple(window))]["profile"])
                            np.testing.assert_allclose(list(result.values()),list(ref.values()),rtol=1e-11,atol=1e-14)
                        rows.append(dict(batch=n,window=window,history=from_arm,network=arm,**result))
    summary={}
    for history in models:
        summary[history]={}
        for arm in models:
            selected=[r for r in rows if (r["history"],r["network"])==(history,arm)]
            assert len(selected)==24
            summary[history][arm]={k:float(np.mean([r[k] for r in selected])) for k in result}
            summary[history][arm].update(n=24,tau0_positive=sum(r["tau0_cosine"]>0 for r in selected),
                       history_recovery_positive=sum(r["history_projection"]>0 for r in selected),
                       final_better_than_source=sum(r["delta_mse"]<0 for r in selected))
    for a in models:
        for k in ("source_mse","history_rms"):
            assert summary[a][OLD][k]==summary[a][ARM][k]
    save(ROOT/"audit/directions.json",dict(summary=summary,rows=rows,matched_control_windows=24,
         training_ancestors=[300000,3000000],g47_train_reference_sha256=sha256_file(reference_path),
         checkpoint_sha256=train["checkpoint_sha256"],script_sha256=sha256_file(__file__),blind_used=False))
    print(summary,flush=True)


if __name__=="__main__":
    run()
