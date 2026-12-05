"""Attribute selected G52 H100 errors by crossing predicted and observed terminal z/b at decode time."""
import argparse
import fcntl
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import scripts.evaluate_g52_stage2 as panel
from scripts.evaluate_g21_stage2 import scores
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import _model_from_payload
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file


RUN = panel.RUN
OUT = RUN / "eval/cross_decode_h100"
PP = "pred_z_pred_b"
PT = "pred_z_true_b"
TP = "true_z_pred_b"
TT = "true_z_true_b"
ARMS = (PP,PT,TP,TT)


def crossed_fields(decoder, zp, bp, zt, bt, mask, measure):
    n = len(zp)
    if n != len(bp) or zt.shape != zp[:1].shape or bt.shape != bp[:1].shape:
        raise ValueError("Expected paired member forecasts and exactly one observed terminal state")
    results = {}
    for name, zs, bs in ((PP,zp,bp), (PT,zp,bt.expand_as(bp)), (TP,zt.expand_as(zp),bp), (TT,zt,bt)):
        fields = torch.stack([decoder(z[None],b[None]) for z,b in zip(zs,bs,strict=True)])
        # The true/true state is identical for every member. Its single decode has multiplicity n.
        mean = fields.mean(0,dtype=torch.float64)
        results[name] = dict(metrics=measure(mean), mean_field_energy=panel.energy(mean,mask,None),
                             mean_member_energy=panel.average([panel.energy(f,mask,None) for f in fields]))
    return results


def mean_square_attribution(results):
    differences = {}
    for metric in results[PP]["metrics"]:
        pp,pt,tp,tt = (results[k]["metrics"][metric]**2 for k in ARMS)
        z = .5*((pp-tp)+(pt-tt))
        b = .5*((pp-pt)+(tp-tt))
        np.testing.assert_allclose(z+b,pp-tt,rtol=1e-9,atol=1e-12)
        differences[metric] = dict(same_frame_mse=tt, forecast_mse=pp, excess_mse=pp-tt,
            z_mean_marginal_mse=z, b_mean_marginal_mse=b, interaction_contrast_mse=pp-pt-tp+tt)
    return differences


def inspect(case,issue,src,identity,model,codec,contract):
    ref_path = RUN/"eval"/case/f"issue{issue}.json"
    ref = panel.native.read(ref_path)
    assert ref["identity"] == identity and ref["seeds"] == list(range(9100,9116))
    history, geom, origin = panel.history_at(src,case,issue)
    binding = panel.development_binding(case)
    cond = binding["conditions"]
    assert not cond["action_schedule"] and ref["history_sha256"] == list(map(panel.native.digest,history))
    segment = dict(geometry=geom, fields=history)
    encode_history(codec,contract,segment,panel.DEVICE)
    history_z = segment["z_clean"][None]
    history_b = torch.as_tensor(segment["b"][None],device=panel.DEVICE)
    ends, evidence = panel.endpoint_latents(model,history_z,history_b,cond,origin,[100],ref["seeds"])
    # All 16 member z digests, six backgrounds and 100-step counts must reproduce the formal forecast exactly.
    assert evidence == ref["rollout_evidence"]
    zp,bp = ends[100]
    # First access to any post-issue field. No future field or statistic is supplied to endpoint_latents.
    target = panel.native.frame(src,issue+100,geom)
    assert panel.native.digest(target) == ref["target_sha256"]["100"]
    target_state = dict(geometry=geom,fields=[target])
    encode_history(codec,contract,target_state,panel.DEVICE)
    zt,bt = target_state["z_clean"],torch.as_tensor(target_state["b"],device=panel.DEVICE)
    geo = torch.as_tensor(geom[None],device=panel.DEVICE)
    mask = geo[0,0] > .5
    wall = prepare_cylinder_wall(*geom,binding["spacing_m"],cond["diameter_m"])
    shell = first_fluid_shell_mask(geom[0])

    def decode(z,b):
        return codec.decode(z,geo,b=b,spacing_zyx=binding["spacing_star"])["phys_fields"][0]

    def measure(f):
        return scores(f.cpu().numpy(),target,geom[0],shell,wall)

    results = crossed_fields(decode,zp,bp,zt,bt,mask,measure)
    for arm, reference in ((PP,"forecast"),(TT,"same_frame_g51")):
        panel.check_scores(results[arm]["metrics"],ref["metrics"]["100"][reference])
        for typ,key in (("mean_field_energy","mean_field"),("mean_member_energy","mean_members")):
            ref_energy = ref["energy"]["100"][reference+"_"+key if arm==PP else reference]
            panel.check_scores(results[arm][typ],ref_energy)
    controls = {k:ref["energy"]["100"][k] for k in ("hold","truth")}
    return dict(case=case,issue=issue,formal_row_sha256=sha256_file(ref_path),target_sha256=panel.native.digest(target),
                horizon=100,seeds=ref["seeds"],rollout_evidence=evidence,observed_terminal_b=bt[0].tolist(),
                observed_terminal_z_sha256=panel.native.digest(zt[0].cpu().numpy()), crossed=results,
                controls=dict(hold=ref["metrics"]["100"]["hold"],
                              energy={k:{m:v[m] for m in ("kinetic_m2_s2","fluctuation_m2_s2")} for k,v in controls.items()}),
                attribution=mean_square_attribution(results))


@torch.inference_mode()
def run():
    selected = panel.native.read(RUN/"convergence/state.json")
    assert selected["stopped"] and selected["best"] == min(selected["history"],key=lambda r:r["score"])
    summary_path = RUN/"eval/summary.json"
    summary = panel.native.read(summary_path)
    identity = summary["identity"]
    best = selected["best"]
    checkpoint = Path(best["checkpoint"])
    assert identity["mode"] == "final" and summary["complete"] and summary["blind_used"] is False
    assert identity["model_sha256"] == sha256_file(checkpoint) == best["sha256"]
    assert Path(identity["model"]).resolve() == checkpoint.resolve()
    assert identity["script_sha256"] == sha256_file(panel.__file__)
    assert identity["rollout_sha256"] == sha256_file(panel.native.__file__)
    cache = panel.native.read(RUN/"cache/manifest.json")
    flags = cache["codec_precision"]
    assert identity["codec_sha256"] == cache["codec_sha256"] == sha256_file(identity["codec"])
    assert identity["cache_manifest_sha256"] == sha256_file(RUN/"cache/manifest.json")
    assert flags["torch"] == torch.__version__
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    clip = panel.ARCHIVE/"g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert identity["clip_sha256"] == sha256_file(clip)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    model, meta = load_flow_matching(checkpoint,panel.DEVICE)
    assert meta["codec_sha256"] == identity["codec_sha256"] and model.ode_steps == 4 and not model.history_secant
    model.requires_grad_(False)
    codec_path = Path(identity["codec"])
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=identity["codec_sha256"]
    )
    codec = _model_from_payload(payload, panel.DEVICE)
    contract = payload["contract"]
    del payload
    provenance = dict(selected_epoch=best["epoch"],checkpoint_sha256=identity["model_sha256"],
                      codec_sha256=identity["codec_sha256"],formal_summary_sha256=sha256_file(summary_path),
                      source_sha256=sha256_file(__file__),blind_used=False)
    cases = {}
    for case, issues in panel.FINAL.items():
        entries = []
        assert issues == summary["cases"][case]["origins"]
        with h5py.File(panel.DATA/f"{case}_wm_full_trajectory.h5","r") as src:
            for issue in issues:
                dst = OUT/case/f"issue{issue}.json"
                if dst.exists():
                    row = panel.native.read(dst)
                    assert row["provenance"] == provenance
                    assert row["formal_row_sha256"] == sha256_file(RUN/"eval"/case/f"issue{issue}.json")
                else:
                    row = inspect(case,issue,src,identity,model,codec,contract)
                    row["provenance"] = provenance
                    panel.native.save(dst,row)
                entries.append(row)
                print(case,issue,"verified all 16 matched endpoints",flush=True)
        aggregate = {a:dict(metrics=panel.native.mean_rms([r["crossed"][a]["metrics"] for r in entries]),
                            mean_field_energy=panel.average([r["crossed"][a]["mean_field_energy"] for r in entries]),
                            mean_member_energy=panel.average([r["crossed"][a]["mean_member_energy"] for r in entries]))
                     for a in ARMS}
        cases[case] = dict(issues=issues,crossed=aggregate,attribution=mean_square_attribution(aggregate),
                           hold=panel.native.mean_rms([r["controls"]["hold"] for r in entries]),
                           cfd_energy=panel.average([r["controls"]["energy"]["truth"] for r in entries]))
    panel.native.save(OUT/"summary.json",dict(complete=True,provenance=provenance,cases=cases,
        diagnostics="Terminal truth z is G51.encode(CFD normalized with that frame's b); terminal truth b is "
                    "the six-component CFD statistic. Both are introduced after the fixed free rollout. "
                    "Each member is decoded in SI before field averaging. RMSE is pooled over the three origins "
                    "per case; energies follow the formal panel's per-frame, fluid-domain spatial centering.",
        attribution="Square pooled SI RMSE. Marginals average the two orders of fixing z/b and sum to forecast MSE "
                    "minus same-frame reconstruction MSE. The interaction contrast is reported separately; "
                    "effects can be signed because the terminal components and decoder interact."))
    print(OUT/"summary.json",flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
