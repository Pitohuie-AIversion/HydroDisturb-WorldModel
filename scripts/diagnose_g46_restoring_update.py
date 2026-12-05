"""Measure the G45 one-step FM correction against true CFD and paired latest-slot errors."""
from __future__ import annotations

import os
import sys
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.diagnose_g46_history import LEADS, ORIGINS, step
from scripts.evaluate_g43_rollout import DEVICE, average_dict, digest, encode_history, frame, read, save
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.trace_g46_native import ARCHIVE, ARM, CHECKPOINT_SHA, G45, SEEDS, case_geometry

OUT = ARCHIVE / "g46_latent_amplification/restore"


def alignment(source, final, truth):
    delta = final - source
    ideal = truth - source
    dd = delta.square().mean()
    ii = ideal.square().mean()
    dot = (delta * ideal).mean()
    after = (final - truth).square().mean()
    torch.testing.assert_close(after - ii, dd - 2 * dot, atol=2e-15, rtol=2e-10)
    return dict(source_mse=ii.item(), final_mse=after.item(), delta_mse=(after - ii).item(),
                required_mean_square=ii.item(), update_mean_square=dd.item(), dot_mean=dot.item(),
                flattened_dot=(dot * ideal.numel()).item(), cosine=(dot / (dd * ii).sqrt()).item(),
                fraction_of_ideal_along_ideal=(dot / ii).item(), squared_error_reduced=int(after < ii))


def restoring(pred_last, true_last, pred_source, obs_source, pred_final, obs_final):
    e = pred_last - true_last
    matched_change = (pred_final - pred_source) - (obs_final - obs_source)
    ee = e.square().mean()
    g = -(matched_change * e).mean() / ee
    rho = ((pred_final - obs_final).square().mean() / ee).sqrt()
    equivalent = ((e + matched_change).square().mean() / ee).sqrt()
    # Identical FP32 innovations added to different FP32 centers can round differently.
    torch.testing.assert_close(equivalent, rho, rtol=2e-7, atol=2e-8)
    return dict(restoring_projection=g.item(), separation_ratio=rho.item(), contracting=int(rho < 1),
                restoring_direction=int(g > 0), incoming_error_mean_square=ee.item())


def origin(case, issue, model, codec, contract, h5, geom, binding, cfg):
    directory = G45 / "eval" / ARM / case / f"issue{issue}"
    receipt = read(directory / "row.json")
    assert receipt["identity"]["model_sha256"] == CHECKPOINT_SHA and receipt["seeds"] == list(SEEDS)
    cache = ARCHIVE / "g41_full_trajectory/paired/development_latents" / cfg["sources"]["codec"]["sha256"] / f"{case}_{issue}.npz"
    assert sha256_file(cache) == receipt["history_cache_sha256"]
    assert sha256_file(directory / "endpoints.npz") == receipt["endpoints_sha256"]
    with np.load(cache) as hist:
        assert hist["geometry_sha"].item() == digest(geom) and hist["codec"].item() == cfg["sources"]["codec"]["sha256"]
        assert hist["input_sha"].tolist() == [digest(frame(h5, s, geom)) for s in range(issue-3, issue+1)]
        hz0, hb0 = (torch.as_tensor(hist[k][None], device=DEVICE) for k in ("z", "b"))
    with np.load(directory / "endpoints.npz") as packet:
        np.testing.assert_array_equal(packet["seeds"], SEEDS)
        reference = {h: (packet[f"z{h}"], packet[f"b{h}"]) for h in (10, 45)}
    c = binding["conditions"]
    assert not c["action_schedule"]
    t0 = float(h5["time_physical_s"][issue-1])
    cap = (hz0.new_tensor([c["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    truth, inputs = {}, {}
    for h in LEADS:
        steps = [issue+h-1, issue+h]
        fs = [frame(h5, s, geom) for s in steps]
        inputs[str(h)] = dict(steps=steps, hashes=[digest(f) for f in fs])
        if str(h) in receipt["target_sha256"]:
            assert digest(fs[-1]) == receipt["target_sha256"][str(h)]
        obs = dict(fields=fs, geometry=geom)
        encode_history(codec, contract, obs, DEVICE)
        truth[h] = obs["z_clean"][0:1], obs["z_clean"][1:2].double()
    members = {str(h): [] for h in LEADS}
    for i, seed in enumerate(SEEDS):
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        hz, hb = hz0, hb0
        with ExitStack() as stack:
            for h in range(1, max(LEADS)+1):
                if h == 3:
                    stack.enter_context(model.history_clock.register_forward_pre_hook(lambda _m, _args: (cap,)))
                noise = torch.randn(hz.shape[2:], dtype=hz.dtype, device=DEVICE, generator=rng)
                final, b = step(model, hz, hb, c, t0, h, noise)
                if h in reference:
                    np.testing.assert_array_equal(final[0].cpu().numpy(), reference[h][0][i])
                    np.testing.assert_array_equal(b[0].cpu().numpy(), reference[h][1][i])
                if h in truth:
                    true_last, target = truth[h]
                    latest_z = torch.cat((hz[:, :-1], true_last[:, None]), dim=1)
                    alternate, _ = step(model, latest_z, hb, c, t0, h, noise)
                    pred_source, obs_source = ((v + model.source_sigma * noise[None]).double()
                                               for v in (hz[:, -1], true_last))
                    delta = restoring(hz[:, -1].double(), true_last.double(), pred_source, obs_source,
                                      final.double(), alternate.double())
                    members[str(h)].append(dict(seed=seed, native=alignment(pred_source, final.double(), target),
                                                latest_z=alignment(obs_source, alternate.double(), target), paired=delta))
                hz = torch.cat((hz[:, 1:], final[:, None]), dim=1)
                hb = torch.cat((hb[:, 1:], b[:, None]), dim=1)
    summary = {h: {k: average_dict([r[k] for r in group]) for k in ("native", "latest_z", "paired")}
               for h, group in members.items()}
    return dict(case=case, issue=issue, by_lead=summary, per_member=members, truth_steps_and_hashes=inputs,
                native_bitwise_matched_leads=[10, 45], archived_packet_sha256=receipt["endpoints_sha256"],
                script_sha256=sha256_file(__file__))


@torch.inference_mode()
def run():
    cfg = read(G45 / "eval/protocol.json")
    assert cfg["development"]["origins"] == ORIGINS
    flags = read(ARCHIVE / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.set_num_threads(2)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    path = G45 / "train" / ARM / "update540/forecaster.pt"
    assert sha256_file(path) == CHECKPOINT_SHA
    model, meta = load_flow_matching(path, DEVICE)
    model.eval().requires_grad_(False)
    assert meta["optimizer_updates"] == 540 and meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert model.ode_steps == 4 and model.source_sigma == .05 and model.candidate_conditions
    codec = load_codec(cfg).eval().requires_grad_(False)
    codec_path = resolve_repo_path(cfg["sources"]["codec"]["path"])
    contract = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=cfg["sources"]["codec"]["sha256"]
    )["contract"]
    cases, receipts = {}, []
    for case, issues in ORIGINS.items():
        geom, binding = case_geometry(case)
        path = resolve_repo_path(cfg["sources"]["re3m_full_h5"]["path"]).with_name(case + "_wm_full_trajectory.h5")
        rows = []
        with h5py.File(path) as h5:
            for issue in issues:
                row_path = OUT / case / f"issue{issue}.json"
                row = origin(case, issue, model, codec, contract, h5, geom, binding, cfg)
                save(row_path, row)
                receipts.append(dict(path=str(row_path), sha256=sha256_file(row_path)))
                rows.append(row["by_lead"])
                print(case, issue, "H45", row["by_lead"]["45"], flush=True)
        cases[case] = {h: {k: average_dict([r[h][k] for r in rows]) for k in ("native", "latest_z", "paired")}
                       for h in map(str, LEADS)}
    save(OUT / "summary.json", dict(cases=cases, receipts=receipts, seeds=SEEDS, leads=LEADS,
         model_sha256=CHECKPOINT_SHA, script_sha256=sha256_file(__file__),
         step_helper_sha256=sha256_file(Path(__file__).with_name("diagnose_g46_history.py")),
         matched_native_z_b_states_per_lead=len(SEEDS)*sum(map(len, ORIGINS.values())), anchor_leads=[10, 45],
         aggregation="Mean each native-shaped member metric over seeds, then equally over 3 origins of one case.",
         truth_use="Only z_true[h-1] replaces the newest z at the scored one-step fork. z_true[h] only scores outputs.",
         blind_used=False))


if __name__ == "__main__":
    run()
