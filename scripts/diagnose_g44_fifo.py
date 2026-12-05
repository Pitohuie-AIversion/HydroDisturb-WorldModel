"""Reinsert one observed CFD state component into the newest FIFO slot of frozen G43-B."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g43_rollout import (
    DEFAULT, DEVICE, archived_re500k_inputs, average_dict, digest, encode_history, frame, mean_rms,
    read, save, scores, sha256_file,
)
from flow3d.data.latent_cache import _model_from_payload
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager

LEADS = (2, 10, 45)
MEMBERS = tuple(range(9100, 9116))
LABELS = ("native", *(f"H{h}_{component}" for h in LEADS for component in ("z", "b")))
ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
OLD = ARCHIVE / "g43_rollout_design"
OUT = ARCHIVE / "g44_stage2_feedback/interventions"


def replace_newest(history, value):
    updated = torch.cat((history[:, :-1], value[:, None]), dim=1)
    assert torch.equal(updated[:, :-1], history[:, :-1]) and torch.equal(updated[:, -1], value)
    return updated


def run_member(model, hz, hb, conditions, origin_s, targets: Mapping, seed):
    """The native path shares its exact prefix and all its per-lead innovations with each branch."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    noises = [torch.randn(hz.shape[2:], dtype=hz.dtype, device=DEVICE, generator=generator) for _ in range(100)]
    clock_cap = (hz.new_tensor([conditions["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    def advance(lead, z_hist, b_hist):
        ctx = model.context(z_hist, b_hist, [conditions], [origin_s], lead)
        ctx = ctx._replace(last_increment=torch.zeros_like(ctx.last_increment))
        z = model.integrate(ctx, ctx.last + model.source_sigma * noises[lead-1][None])
        return torch.cat((z_hist[:, 1:], z[:, None]), 1), torch.cat((b_hist[:, 1:], ctx.next_b[:, None]), 1)

    prefixes = {}
    for lead in (1, 2):
        hz, hb = advance(lead, hz, hb)
    prefixes[2] = (hz, hb)
    with model.history_clock.register_forward_pre_hook(lambda _module, _args: (clock_cap,)):
        for lead in range(3, 101):
            hz, hb = advance(lead, hz, hb)
            if lead in LEADS:
                prefixes[lead] = hz, hb
        outputs = {"native": (hz[:, -1], hb[:, -1])}
        for start in LEADS:
            for component in ("z", "b"):
                hz, hb = prefixes[start]
                if component == "z":
                    hz = replace_newest(hz, targets[start][0])
                else:
                    hb = replace_newest(hb, targets[start][1])
                for lead in range(start+1, 101):
                    hz, hb = advance(lead, hz, hb)
                outputs[f"H{start}_{component}"] = (hz[:, -1], hb[:, -1])
    return outputs


def compare_forecast(values, reference):
    for key, value in values.items():
        np.testing.assert_allclose(value, reference[key], rtol=2e-9, atol=1e-12, err_msg=key)


def inspect(case, issue, cfg, model, codec, contract, geom, binding, h5, model_sha, out):
    folder = out / case / f"issue{issue}"
    old = OLD / "eval/B" / case / f"issue{issue}"
    baseline = read(old/"row.json")
    cache = ARCHIVE/"g41_full_trajectory/paired/development_latents"/cfg["sources"]["codec"]["sha256"]/f"{case}_{issue}.npz"
    assert (baseline["arm"],baseline["case"],baseline["issue"]) == ("B",case,issue)
    assert baseline["identity"]["model_sha256"] == model_sha and baseline["identity"]["config_sha256"] == sha256_file(DEFAULT)
    assert baseline["identity"]["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert baseline["identity"]["pressure_head_sha256"] == cfg["sources"]["pressure_head"]["sha256"]
    assert baseline["seeds"] == list(MEMBERS) and not baseline["blind_used"]
    assert sha256_file(cache) == baseline["history_cache_sha256"]
    assert sha256_file(old/"endpoints.npz") == baseline["endpoints_sha256"]
    with np.load(old/"endpoints.npz") as packet:
        old_z, old_b = packet["z100"], packet["b100"]
        np.testing.assert_array_equal(packet["seeds"], MEMBERS)
    with np.load(cache) as hist:
        assert hist["geometry_sha"].item() == digest(geom)
        assert hist["input_sha"].tolist() == [digest(frame(h5,t,geom)) for t in range(issue-3,issue+1)]
        hz, hb = (torch.as_tensor(hist[k][None],device=DEVICE) for k in ("z","b"))
    origin_s = float(h5["time_physical_s"][issue-1])
    conditions = binding["conditions"]
    assert not conditions["action_schedule"]
    encoding = {}
    target_hashes = {}
    for h in (*LEADS,100):
        truth = frame(h5,issue+h,geom)
        target_hashes[str(h)] = digest(truth)
        if str(h) in baseline["target_sha256"]:
            assert target_hashes[str(h)] == baseline["target_sha256"][str(h)]
        np.testing.assert_allclose(float(h5["time_physical_s"][issue+h-1]), origin_s+h*conditions["dt_phys_s"], rtol=1e-6)
        new = dict(geometry=geom, fields=[truth])
        encode_history(codec, contract, new, DEVICE)
        encoding[h] = new["z_clean"], torch.as_tensor(new["b"],device=DEVICE)
    # Keep the H100 encoded state strictly outside the rollouts.
    terminal_z, terminal_b = encoding.pop(100)
    ident = dict(model_sha256=model_sha, source_sha256=sha256_file(__file__), config_sha256=sha256_file(DEFAULT),
                 calibrated_head_sha256=cfg["sources"]["pressure_head"]["sha256"], history_sha256=sha256_file(cache),
                 codec_sha256=cfg["sources"]["codec"]["sha256"], target_sha256=target_hashes,
                 original_endpoint_sha256=baseline["endpoints_sha256"], case=case,issue=issue)
    geo = torch.as_tensor(geom[None],device=DEVICE)
    shell = first_fluid_shell_mask(geom[0])
    wall = prepare_cylinder_wall(*geom, binding["spacing_m"], conditions["diameter_m"])
    for i,seed in enumerate(MEMBERS):
        packet = folder/f"seed{seed}.npz"
        receipt = packet.with_suffix(".json")
        if receipt.exists():
            previous = read(receipt)
            assert previous["identity"] == ident and previous["seed"] == seed and previous["sha256"] == sha256_file(packet)
            continue
        results = run_member(model,hz,hb,conditions,origin_s,encoding,seed)
        assert tuple(results) == LABELS
        zs = torch.cat([z for z,b in results.values()]).cpu().numpy()
        bs = torch.cat([b for z,b in results.values()]).cpu().numpy()
        # Identical precision, native (unbatched) path, hashes and all SI components.
        np.testing.assert_array_equal(zs[0],old_z[i])
        assert digest(zs[0]) == baseline["h100_member_z_sha256"][i]
        np.testing.assert_array_equal(bs[0],old_b[i])
        save(packet,dict(z=zs,b=bs,labels=np.asarray(LABELS),seed=seed,issue=issue))
        save(receipt,dict(identity=ident,seed=seed,sha256=sha256_file(packet),native_z_b_bitwise=True))
        print(case,issue,"seed",seed,flush=True)
    sums = {k:torch.zeros((4,*geom.shape[1:]),device=DEVICE,dtype=torch.float64) for k in LABELS}
    z_sums = {k:torch.zeros_like(terminal_z,dtype=torch.float64) for k in LABELS}
    b_sums = {k:torch.zeros_like(terminal_b,dtype=torch.float64) for k in LABELS}
    for i,seed in enumerate(MEMBERS):
        with np.load(folder/f"seed{seed}.npz", allow_pickle=False) as q:
            assert tuple(q["labels"].tolist()) == LABELS and int(q["seed"]) == seed
            saved_z,saved_b=q["z"],q["b"]
        np.testing.assert_array_equal(saved_z[0],old_z[i])
        np.testing.assert_array_equal(saved_b[0],old_b[i])
        for k,zz,bb in zip(LABELS,saved_z,saved_b,strict=True):
            z=torch.from_numpy(zz[None]).to(DEVICE)
            b=torch.from_numpy(bb[None]).to(DEVICE)
            field = codec.decode(z,geo,b=b,spacing_zyx=binding["spacing_star"])["phys_fields"][0]
            sums[k].add_(field); z_sums[k].add_(z); b_sums[k].add_(b)
    metrics, diagnostics = {}, {}
    origin_z=hz[0,-1].cpu().numpy()
    true_dz = (terminal_z[0].cpu().numpy().astype(np.float64)-origin_z).ravel()
    for k in LABELS:
        mean_field = (sums[k]/len(MEMBERS)).cpu().numpy()
        metrics[k] = scores(mean_field,truth,geom[0],shell,wall)
        dz = ((z_sums[k][0]/len(MEMBERS)).cpu().numpy()-origin_z).ravel()
        b_pred = (b_sums[k][0]/len(MEMBERS)).cpu().numpy()
        diagnostics[k] = dict(sigma_u_m_s=float(b_pred[4]),sigma_u_truth_m_s=float(terminal_b[0,4]),
                            sigma_u_ratio=float(b_pred[4]/float(terminal_b[0,4])),
                            sigma_p_ratio=float(b_pred[5]/float(terminal_b[0,5])),
                            mu_p_bias_pa=float(b_pred[3]-float(terminal_b[0,3])),
                            latent_delta_rms=float(np.sqrt(np.mean(dz**2))),
                            true_delta_rms=float(np.sqrt(np.mean(true_dz**2))),
                            latent_rmse=float(np.sqrt(np.mean((dz-true_dz)**2))),
                            cosine=float(np.dot(dz,true_dz)/(np.linalg.norm(dz)*np.linalg.norm(true_dz))))
    compare_forecast(metrics["native"],baseline["metrics"]["100"]["forecast"])
    compare_forecast(dict(prediction=diagnostics["native"]["sigma_u_m_s"]),baseline["sigma"]["100"])
    compare_forecast(dict(rms_change_predicted=diagnostics["native"]["latent_delta_rms"],
                          rms_error_mean_z=diagnostics["native"]["latent_rmse"]), baseline["latent"]["100"])
    result = dict(identity=ident,metrics=metrics,diagnostics=diagnostics,seeds=MEMBERS,
                injected_steps=[issue+h for h in LEADS], terminal_scoring_step=issue+100, blind_used=False)
    save(folder/"row.json",result)
    return result


@torch.inference_mode()
def run(out):
    cfg = yaml.safe_load(DEFAULT.read_bytes())
    sources = cfg["sources"]
    flags=read(ARCHIVE/"g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__==flags["torch"] and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32=flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark=flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic=flags["cudnn_deterministic"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(ARCHIVE/"g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    ckpt=OLD/"train/B/update540/forecaster.pt"
    model_sha=sha256_file(ckpt)
    assert read(ckpt.with_name("training_summary.json"))["checkpoint_sha256"]==model_sha
    model,meta=load_flow_matching(ckpt,DEVICE); model.eval().requires_grad_(False)
    assert meta["optimizer_updates"]==540 and model.ode_steps==4 and model.candidate_conditions
    for key in ("codec","pressure_head"):
        assert sha256_file(resolve_repo_path(sources[key]["path"])) == sources[key]["sha256"]
    assert meta["codec_sha256"] == sources["codec"]["sha256"]
    codec_path = resolve_repo_path(sources["codec"]["path"])
    payload=CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=sources["codec"]["sha256"]
    )
    codec=_model_from_payload(payload,DEVICE)
    codec.head.p_proj.load_state_dict(torch.load(resolve_repo_path(sources["pressure_head"]["path"]),map_location="cpu",weights_only=True))
    cases={}
    registered={"re40k":[752,776,801],"re500k":[1052,1076,1101]}
    assert cfg["development"]["origins"]==registered
    for case,issues in registered.items():
        if case=="re500k":
            _,_,fields,geom,binding=archived_re500k_inputs(ARCHIVE); del fields
        else:
            base=ARCHIVE/"g37_speed_scale/cases_truth"/case
            binding=read(base/"manifest.json"); geom=np.load(base/"geometry.npy")
            assert digest(geom)==binding["geometry_sha256"]
        rows=[]
        with h5py.File(resolve_repo_path(sources["re3m_full_h5"]["path"]).parent/f"{case}_wm_full_trajectory.h5","r") as h5:
            for issue in issues:
                rows.append(inspect(case,issue,cfg,model,codec,payload["contract"],geom,binding,h5,model_sha,out))
        cases[case]=dict(issues=issues,metrics={k:mean_rms([r["metrics"][k] for r in rows]) for k in LABELS},
                         diagnostics={k:average_dict([r["diagnostics"][k] for r in rows]) for k in LABELS})
        print(case, "complete",flush=True)
    save(out/"summary.json",dict(cases=cases,model_sha256=model_sha,source_sha256=sha256_file(__file__),
         leads=LEADS,terminal=100,seeds=MEMBERS,only_newest_fifo_slot=True,common_member_per_lead_noises=True,
         native_endpoint_bitwise_matches=6*len(MEMBERS),blinded_case_used=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    run(parser.parse_args().output)
