"""Check every replayed endpoint and pool the G48 matched physical and latent diagnostics."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path

import numpy as np

from scripts.check_g48_development_feedback import LEADS
from scripts.evaluate_g43_rollout import digest, read, save, summarize
from stage1.io.checkpoint import sha256_file
from scripts.trace_g46_native import SEEDS
from scripts.train_g48_source_supervision import ARM, CONTROL, DESIGN, OLD, ROOT


def main():
    trained = read(ROOT/"train/verification.json")
    evaluated = read(ROOT/"eval/verification.json")
    directions = read(ROOT/"audit/directions.json")
    gradients = read(ROOT/"audit/gradient_balance.json")
    for artifact in (evaluated,directions,gradients):
        assert artifact["checkpoint_sha256"] == trained["checkpoint_sha256"]
    assert trained["design_sha256"] == evaluated["design_sha256"] == sha256_file(DESIGN)
    assert trained["complete"] and evaluated["complete"] and not evaluated["blind_used"]
    assert sha256_file(ROOT/f"train/{ARM}/update540/forecaster.pt") == trained["checkpoint_sha256"]
    assert sha256_file(CONTROL/f"train/{OLD}/update540/forecaster.pt") == trained["control_checkpoint_sha256"]
    hist = {a:read(root/f"train/{a}/update540/training_summary.json") for a,root in ((ARM,ROOT),(OLD,CONTROL))}
    training_rows = directions["rows"]
    assert len(training_rows)==96
    for model in (ARM,OLD):
        for history in (ARM,OLD):
            part=[r for r in training_rows if (r["history"],r["network"])==(history,model)]
            assert len({tuple(r["window"]) for r in part})==24
            for r in part:
                assert r["window"] in hist[model]["history"][r["batch"]-1]["windows"]
            assert len(part)==directions["summary"][history][model]["n"]
    assert len(gradients["batches"])==24
    previous = read(ROOT.parent/"g47_euler_direction/audit/summary.json")
    shape45 = read(CONTROL/"audit/normalized_velocity.json")
    shape_ref = {(r["case"],r["issue"]):r["by_lead"] for r in shape45["rows"] if r["arm"]==OLD}
    cfg=read(ROOT/"eval/protocol.json")
    metrics, receipts={},{}
    script=Path(__file__).with_name("check_g48_development_feedback.py")
    for case,issues in cfg["development"]["origins"].items():
        metrics[case]={}
        for arm,folder in ((OLD,CONTROL),(ARM,ROOT)):
            rows, feedback = [], []
            for issue in issues:
                base=folder/f"eval/{arm}/{case}/issue{issue}"
                row=read(base/"row.json")
                assert row["seeds"]==list(SEEDS) and not row["blind_used"]
                path=ROOT/f"audit/feedback/{arm}/{case}/issue{issue}.json"
                pkt=read(path)
                assert (pkt["arm"],pkt["case"],pkt["issue"])==(arm,case,issue)
                assert pkt["code_sha256"]==sha256_file(script)
                assert sha256_file(base/"endpoints.npz")==row["endpoints_sha256"]
                with np.load(base/"endpoints.npz",allow_pickle=False) as ep:
                    for h in LEADS:
                        key=str(h)
                        v=pkt["leads"][key]
                        assert v["target_hash"]==row["target_sha256"][key]
                        assert [m["seed"] for m in v["members"]]==ep["seeds"].tolist()==list(SEEDS)
                        assert [m["z_hash"] for m in v["members"]]==[digest(z) for z in ep["z"+key]]
                        assert [m["b_hash"] for m in v["members"]]==[digest(b) for b in ep["b"+key]]
                        d=v["directions"]
                        for k in ("final_mse","delta_mse","tau0_projection","history_projection"):
                            np.testing.assert_allclose(d[k],np.mean([m[k] for m in v["members"]]),rtol=1e-12)
                        np.testing.assert_allclose(d["tau0_projection"],sum(d[k] for k in
                            ("history_projection","denoising_projection","cfd_projection")),rtol=1e-10,atol=1e-14)
                        if arm==OLD and key in ("10","45","100"):
                            ref=shape_ref[(case,issue)][key]
                            np.testing.assert_allclose([v["shape"]["amplitude_ratio"],v["shape"]["cosine"]],
                                [ref["rms_fluctuation_ratio"],ref["cosine_spatial"]],rtol=1e-9,atol=1e-12)
                rows.append(row)
                feedback.append(pkt)
                receipts[str(path)]=sha256_file(path)
            scores=summarize(rows)
            assert scores==read(folder/f"eval/{arm}/summary.json")["cases"][case]
            by_lead={}
            for h in LEADS:
                key=str(h)
                group=[r["leads"][key] for r in feedback]
                ds=[v["directions"] for v in group]
                pooled={k:float(np.mean([v[k] for v in ds])) for k in ds[0]}
                for k in ("tau0_positive","recovery_positive","improved_over_source"):
                    pooled[k]=sum(v[k] for v in ds)
                shape={k:float(np.mean([v["shape"][k] for v in group])) for k in group[0]["shape"]}
                if arm==OLD and key in ("10","45"):
                    ref=previous["cases"][case][key]["native"]
                    np.testing.assert_allclose(pooled["tau0_cosine"],ref["stages"][0]["euler"]["cosine"],rtol=1e-11)
                by_lead[key]=dict(directions=pooled,shape=shape,physical=scores["metrics"][key],
                                  sigma=scores["sigma"][key],latent=scores["latent"][key])
            metrics[case][arm]=by_lead
    paired={}
    for case in metrics:
        paired[case]={}
        for h in ("2","45","100"):
            a,b=(metrics[case][m][h]["physical"]["forecast"] for m in (OLD,ARM))
            paired[case][h]={k:100*(b[k]/a[k]-1) for k in a}
    paths=[ROOT/"train/verification.json",ROOT/"eval/verification.json",ROOT/"audit/directions.json",ROOT/"audit/gradient_balance.json"]
    receipts.update({str(p):sha256_file(p) for p in paths})
    save(ROOT/"audit/comparison.json",dict(cases=metrics,development_percent_changes=paired,paired_origins=6,
         members_per_origin=16,verified_native_z_b_endpoints=2*6*16*len(LEADS),training_updates=270,source_weight=.5,
         receipts=receipts,original_gates=evaluated["original_gates"],blind_used=False,source_sha256=sha256_file(__file__)))
    print("Verified 768 z/b member endpoints and G45/G47 references",flush=True)


if __name__=="__main__":
    main()
