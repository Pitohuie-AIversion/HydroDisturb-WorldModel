"""Fork each archived H10 rollout and independently enable source noise and FM through H45."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import os
import time
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.evaluate_g43_rollout import DEVICE, average_dict, digest, frame, read, save
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import sha256_file
from scripts.trace_g46_native import ARCHIVE, ARM, CHECKPOINT_SHA, G45, SEEDS, case_geometry, centered_metrics

OUT = ARCHIVE / "g46_latent_amplification/forks"
FORK = 10
LEADS = (20, 30, 45)
SWITCHES = {
    "native": (True, True),
    "no_noise": (False, True),
    "no_fm": (True, False),
    "hold": (False, False),
}


def member_rollouts(model, hz, hb, conditions, origin_s, seed):
    """Use a single random draw per absolute lead for all four recursive continuations."""
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    shape = hz.shape[2:]
    cap = (hz.new_tensor([conditions["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    histories = {"native": (hz, hb)}
    with ExitStack() as stack:
        for lead in range(1, LEADS[-1] + 1):
            if lead == 3:
                stack.enter_context(model.history_clock.register_forward_pre_hook(lambda _m, _a: (cap,)))
            noise = torch.randn(shape, dtype=hz.dtype, device=DEVICE, generator=rng)
            updated = {}
            for label, (zh, bh) in histories.items():
                noise_on, flow_on = SWITCHES[label]
                ctx = model.context(zh, bh, [conditions], [origin_s], lead)
                ctx = ctx._replace(last_increment=torch.zeros_like(ctx.last_increment))
                source = ctx.last + model.source_sigma * noise[None] if noise_on else ctx.last
                z = model.integrate(ctx, source) if flow_on else source
                b = ctx.next_b
                updated[label] = (torch.cat((zh[:, 1:], z[:, None]), 1), torch.cat((bh[:, 1:], b[:, None]), 1))
                if lead == FORK or lead in LEADS:
                    yield lead, label, z[0], b[0]
            if lead == FORK:
                # Both context arrays are advanced by concatenation. No branch mutates its input prefix.
                updated = dict.fromkeys(SWITCHES, updated["native"])
            histories = updated


def origin(model, codec, cfg, h5, geom, binding, case, issue, archived_shape):
    g45 = G45 / f"eval/{ARM}/{case}/issue{issue}"
    receipt = read(g45 / "row.json")
    endpoints = g45 / "endpoints.npz"
    codec_sha = cfg["sources"]["codec"]["sha256"]
    cache = ARCHIVE / "g41_full_trajectory/paired/development_latents" / codec_sha / f"{case}_{issue}.npz"
    assert receipt["identity"]["model_sha256"] == CHECKPOINT_SHA
    assert receipt["identity"]["codec_sha256"] == codec_sha
    assert receipt["identity"]["pressure_head_sha256"] == cfg["sources"]["pressure_head"]["sha256"]
    assert receipt["identity"]["config_sha256"] == sha256_file(G45 / "eval/protocol.json")
    assert receipt["seeds"] == list(SEEDS) and not receipt["blind_used"]
    assert sha256_file(cache) == receipt["history_cache_sha256"] and sha256_file(endpoints) == receipt["endpoints_sha256"]
    with np.load(cache, allow_pickle=False) as hist:
        assert hist["geometry_sha"].item() == digest(geom) and hist["codec"].item() == codec_sha
        assert hist["input_sha"].tolist() == [digest(frame(h5, t, geom)) for t in range(issue-3, issue+1)]
        hz, hb = (torch.as_tensor(hist[key][None], device=DEVICE) for key in ("z", "b"))
    with np.load(endpoints, allow_pickle=False) as packet:
        assert packet["seeds"].tolist() == list(SEEDS)
        anchors = {lead: (packet[f"z{lead}"], packet[f"b{lead}"]) for lead in (FORK, LEADS[-1])}
    geo = torch.as_tensor(geom[None], device=DEVICE)
    mask = geo[0, 0] > .5
    conditions = binding["conditions"]
    assert not conditions["action_schedule"]
    origin_time = float(h5["time_physical_s"][issue-1])
    normalized, raw, targets = {}, {}, {}
    for lead in (FORK, *LEADS):
        si = frame(h5, issue+lead, geom)
        tag = digest(si)
        if str(lead) in receipt["target_sha256"]:
            assert receipt["target_sha256"][str(lead)] == tag
        native_time = float(h5["time_physical_s"][issue+lead-1])
        np.testing.assert_allclose(native_time, origin_time+lead*conditions["dt_phys_s"], rtol=1e-6)
        raw[lead] = torch.as_tensor(si[:3], device=DEVICE)[:, mask].double()
        centered = raw[lead] - raw[lead].mean(1, keepdim=True)
        sigma = centered.square().sum(0).mean().sqrt()
        normalized[lead] = centered / sigma
        targets[str(lead)] = dict(step=issue+lead, time_physical_s=native_time, elapsed_s=native_time-origin_time,
                                  elapsed_ctu=lead*conditions["dt_ctu"], sigma_velocity_m_s=sigma.item(), sha256=tag)
    sums = {(h, label): (torch.zeros_like(raw[h]), torch.zeros_like(raw[h]))
            for h in (FORK, *LEADS) for label in (("native",) if h == FORK else SWITCHES)}
    confirmations = {str(h): [] for h in anchors}
    for member, seed in enumerate(SEEDS):
        held = None
        for lead, label, z, b in member_rollouts(model, hz, hb, conditions, origin_time, seed):
            if label == "native" and lead in anchors:
                ref_z, ref_b = anchors[lead]
                z_sha, b_sha = digest(z.cpu().numpy()), digest(b.cpu().numpy())
                assert z_sha == digest(ref_z[member]) and b_sha == digest(ref_b[member])
                confirmations[str(lead)].append(dict(seed=seed, z_sha256=z_sha, b_sha256=b_sha))
            if lead == FORK:
                held = z
            if label == "hold":
                assert torch.equal(z, held)
            decoded = codec.decode(z[None], geo, b=b[None], spacing_zyx=binding["spacing_star"])
            norm_sum, si_sum = sums[lead, label]
            norm_sum.add_(decoded["norm_fields"][0, :3][:, mask])
            si_sum.add_(decoded["phys_fields"][0, :3][:, mask])
    scores = {}
    for (h, label), (norm_sum, si_sum) in sums.items():
        metric = centered_metrics(norm_sum / len(SEEDS), normalized[h])
        rmse_si = (si_sum / len(SEEDS) - raw[h]).square().sum(0).mean().sqrt().item()
        score = dict(rms_fluctuation_ratio=metric["amplitude_ratio"], cosine_spatial=metric["cosine"],
                     centered_energy=metric["energy"], velocity_vector_rmse_m_s=rmse_si)
        if label == "native" and h in anchors:
            for key in ("rms_fluctuation_ratio", "cosine_spatial"):
                np.testing.assert_allclose(score[key], archived_shape[str(h)][key], rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(rmse_si, receipt["metrics"][str(h)]["forecast"]["velocity_vector_rmse_m_s"],
                                       rtol=1e-9, atol=1e-12)
        scores.setdefault(str(h), {})[label] = score
    return dict(case=case, issue=issue, by_lead=scores, native_confirmed=confirmations, seeds=SEEDS,
                targets=targets, history_sha256=receipt["history_cache_sha256"],
                g45_packet_sha256=receipt["endpoints_sha256"], identity=receipt["identity"],
                source_sha256=sha256_file(__file__), blind_used=False)


@torch.inference_mode()
def run():
    flags = read(ARCHIVE / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    cfg = read(G45 / "eval/protocol.json")
    checkpoint = G45 / f"train/{ARM}/update540/forecaster.pt"
    assert sha256_file(checkpoint) == CHECKPOINT_SHA
    assert read(checkpoint.with_name("training_summary.json"))["checkpoint_sha256"] == CHECKPOINT_SHA
    model, metadata = load_flow_matching(checkpoint, DEVICE)
    model.eval().requires_grad_(False)
    assert metadata["optimizer_updates"] == 540 and metadata["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert model.ode_steps == 4 and model.source_sigma == .05 and model.candidate_conditions
    codec = load_codec(cfg).eval().requires_grad_(False)
    archived = {(r["case"], r["issue"]): r["by_lead"] for r in read(G45/"audit/normalized_velocity.json")["rows"]
                if r["arm"] == ARM}
    cases = {}
    origins = cfg["development"]["origins"]
    assert origins == {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
    for case, issues in origins.items():
        geom, binding = case_geometry(case)
        data_path = Path(cfg["sources"]["re3m_full_h5"]["path"]).with_name(f"{case}_wm_full_trajectory.h5")
        rows = []
        with h5py.File(data_path, "r") as h5:
            for issue in issues:
                dest = OUT / case / f"issue{issue}.json"
                started = time.monotonic()
                if dest.is_file():
                    row = read(dest)
                    assert row["source_sha256"] == sha256_file(__file__) and row["identity"]["model_sha256"] == CHECKPOINT_SHA
                else:
                    row = origin(model, codec, cfg, h5, geom, binding, case, issue, archived[case, issue])
                    save(dest, row)
                rows.append(row)
                print(case, issue, f"{time.monotonic()-started:.1f}s", row["by_lead"]["45"], flush=True)
        by_lead = {}
        for lead, labels in rows[0]["by_lead"].items():
            by_lead[lead] = {}
            for label in labels:
                results = [row["by_lead"][lead][label] for row in rows]
                aggregate = average_dict(results)
                aggregate["velocity_vector_rmse_m_s"] = float(np.sqrt(np.mean([x["velocity_vector_rmse_m_s"]**2 for x in results])))
                by_lead[lead][label] = aggregate
        cases[case] = dict(issues=issues, by_lead=by_lead)
    save(OUT / "summary.json", dict(cases=cases, checkpoint_sha256=CHECKPOINT_SHA, script_sha256=sha256_file(__file__),
         native_trace_helper_sha256=sha256_file(Path(__file__).with_name("trace_g46_native.py")), seeds=SEEDS, fork_after=FORK,
         switches_noise_then_fm=SWITCHES, scored_leads=LEADS, intact_background_feedback_all_branches=True,
         native_z_b_matched_members_per_anchor=sum(map(len, origins.values()))*len(SEEDS), matched_anchors=[10,45],
         note="Removing noise or integration affects future conditioning in each branch. Each noise-on branch sees the same native random draw per member and lead.",
         blind_used=False))


if __name__ == "__main__":
    run()
