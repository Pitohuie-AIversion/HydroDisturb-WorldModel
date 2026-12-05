"""Trace the realized history, noisy source and integrated endpoint of frozen G45 rollouts."""

from __future__ import annotations

import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_g43_rollout import DEVICE, archived_re500k_inputs, digest, frame, read, save
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import sha256_file

ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
G45 = ARCHIVE / "g45_velocity_scale_gradient"
OUT = ARCHIVE / "g46_latent_amplification/trace"
ARM = "B_stop_sigma"
SEEDS = tuple(range(9100, 9116))
STAGES = ("previous", "source", "final")
CHECKPOINT_SHA = "d80d2fa98a4666ac2260de3eb4cb7931c77da73503b8ef792506a38cd3b1217e"
HORIZON = 45


def case_geometry(case):
    if case == "re500k":
        _, _, _, geom, binding = archived_re500k_inputs(ARCHIVE)
    elif case == "re40k":
        folder = ARCHIVE / "g37_speed_scale/cases_truth/re40k"
        binding = read(folder / "manifest.json")
        geom = np.load(folder / "geometry.npy")
        assert digest(geom) == binding["geometry_sha256"]
    else:
        raise ValueError(case)
    return geom, binding


def centered_metrics(v, standardized_truth):
    centered = v - v.mean(1, keepdim=True)
    xx = centered.square().sum(0).mean()
    yy = standardized_truth.square().sum(0).mean()
    xy = (centered * standardized_truth).sum(0).mean()
    return dict(
        energy=xx.item(),
        rms=xx.sqrt().item(),
        amplitude_ratio=(xx / yy).sqrt().item(),
        cosine=(xy / (xx * yy).sqrt()).item(),
    )


def run_origin(case, issue, model, codec, geom, binding, h5, protocol, shape_check):
    receipt_dir = G45 / f"eval/{ARM}/{case}/issue{issue}"
    receipt = read(receipt_dir / "row.json")
    packet_path = receipt_dir / "endpoints.npz"
    codec_sha = protocol["sources"]["codec"]["sha256"]
    cache = ARCHIVE / "g41_full_trajectory/paired/development_latents" / codec_sha / f"{case}_{issue}.npz"
    assert receipt["identity"]["model_sha256"] == CHECKPOINT_SHA
    assert receipt["identity"]["codec_sha256"] == codec_sha
    assert receipt["identity"]["pressure_head_sha256"] == protocol["sources"]["pressure_head"]["sha256"]
    assert receipt["seeds"] == list(SEEDS) and not receipt["blind_used"]
    assert sha256_file(packet_path) == receipt["endpoints_sha256"]
    assert sha256_file(cache) == receipt["history_cache_sha256"]
    with np.load(cache, allow_pickle=False) as hist:
        assert hist["codec"].item() == codec_sha and hist["geometry_sha"].item() == digest(geom)
        assert hist["input_sha"].tolist() == [digest(frame(h5, s, geom)) for s in range(issue - 3, issue + 1)]
        initial_z = torch.as_tensor(hist["z"][None], device=DEVICE)
        initial_b = torch.as_tensor(hist["b"][None], device=DEVICE)
    with np.load(packet_path, allow_pickle=False) as packet:
        assert packet["seeds"].tolist() == list(SEEDS)
        anchors = {lead: (packet[f"z{lead}"], packet[f"b{lead}"]) for lead in (10, 45)}
    conditions = binding["conditions"]
    assert not conditions["action_schedule"]
    geo = torch.as_tensor(geom[None], device=DEVICE)
    mask = geo[0, 0] > 0.5
    origin_time = float(h5["time_physical_s"][issue - 1])
    generators = [torch.Generator(device=DEVICE).manual_seed(seed) for seed in SEEDS]
    histories = [(initial_z, initial_b) for _ in SEEDS]
    cap = (initial_z.new_tensor([conditions["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]

    def decode(z):
        # norm_fields is computed before multiplying by b. Omit the redundant SI readout.
        return codec.decode(z, geo, spacing_zyx=binding["spacing_star"])["norm_fields"][0, :3][:, mask]

    previous = decode(initial_z[:, -1]).double()
    rows, confirmations = [], {}
    with ExitStack() as stack:
        for lead in range(1, HORIZON + 1):
            if lead == 3:
                stack.enter_context(model.history_clock.register_forward_pre_hook(lambda _module, _args: (cap,)))
            target_si = frame(h5, issue + lead, geom)
            target_sha = digest(target_si)
            if str(lead) in receipt["target_sha256"]:
                assert target_sha == receipt["target_sha256"][str(lead)]
            truth = torch.as_tensor(target_si[:3], device=DEVICE)[:, mask].double()
            truth -= truth.mean(1, keepdim=True)
            sigma = truth.square().sum(0).mean().sqrt()
            truth /= sigma
            source_mean = torch.zeros_like(previous)
            final_mean = torch.zeros_like(previous)
            latent_stats = torch.zeros(5, device=DEVICE, dtype=torch.float64)
            if lead in anchors:
                confirmations[str(lead)] = []
            for member, generator in enumerate(generators):
                hz, hb = histories[member]
                ctx = model.context(hz, hb, [conditions], [origin_time], lead)
                ctx = ctx._replace(last_increment=torch.zeros_like(ctx.last_increment))
                noise = torch.randn(ctx.last.shape[1:], dtype=ctx.last.dtype, device=DEVICE, generator=generator)
                source = ctx.last + model.source_sigma * noise[None]
                final = model.integrate(ctx, source)
                source_mean.add_(decode(source))
                final_mean.add_(decode(final))
                old64, source64, final64 = (z.double() for z in (ctx.last, source, final))
                latent_stats += torch.stack([
                    z.square().mean() for z in (old64, source64, final64, source64 - old64, final64 - source64)
                ])
                histories[member] = (
                    torch.cat((hz[:, 1:], final[:, None]), 1),
                    torch.cat((hb[:, 1:], ctx.next_b[:, None]), 1),
                )
                if lead in anchors:
                    z, b = final[0].cpu().numpy(), ctx.next_b[0].cpu().numpy()
                    z_sha, b_sha = digest(z), digest(b)
                    assert z_sha == digest(anchors[lead][0][member]) and b_sha == digest(anchors[lead][1][member])
                    confirmations[str(lead)].append(dict(seed=SEEDS[member], z_sha256=z_sha, b_sha256=b_sha))
            source_mean.div_(len(SEEDS))
            final_mean.div_(len(SEEDS))
            scores = {
                name: centered_metrics(v, truth)
                for name, v in zip(STAGES, (previous, source_mean, final_mean), strict=True)
            }
            if str(lead) in shape_check:
                for metric, reference in (("amplitude_ratio", "rms_fluctuation_ratio"), ("cosine", "cosine_spatial")):
                    np.testing.assert_allclose(
                        scores["final"][metric], shape_check[str(lead)][reference], rtol=1e-9, atol=1e-12
                    )
            if rows:
                assert rows[-1]["final"]["energy"] == scores["previous"]["energy"]
            rows.append(dict(
                lead=lead,
                target_step=issue + lead,
                truth_sha256=target_sha,
                truth_sigma_m_s=sigma.item(),
                **scores,
                member_latent_mean_square=dict(zip(
                    ("previous", "source", "final", "source_minus_previous", "final_minus_source"),
                    (latent_stats / len(SEEDS)).tolist(), strict=True,
                )),
            ))
            previous = final_mean
    return dict(
        case=case, issue=issue, seeds=SEEDS, rows=rows, confirmed_native_hashes=confirmations,
        history_sha256=receipt["history_cache_sha256"], g45_packet_sha256=receipt["endpoints_sha256"],
        identity=receipt["identity"], script_sha256=sha256_file(__file__), dt_ctu=conditions["dt_ctu"], blind_used=False,
    )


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
    orig = cfg["development"]["origins"]
    assert orig == {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
    checkpoint = G45 / f"train/{ARM}/update540/forecaster.pt"
    assert sha256_file(checkpoint) == CHECKPOINT_SHA
    model, meta = load_flow_matching(checkpoint, DEVICE)
    model.eval().requires_grad_(False)
    assert meta["optimizer_updates"] == 540 and meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert model.ode_steps == 4 and model.source_sigma == 0.05 and model.candidate_conditions
    codec = load_codec(cfg).eval().requires_grad_(False)
    shape_checks = {
        (r["case"], r["issue"]): r["by_lead"]
        for r in read(G45 / "audit/normalized_velocity.json")["rows"] if r["arm"] == ARM
    }
    cases = {}
    for case, issues in orig.items():
        geom, binding = case_geometry(case)
        data = Path(cfg["sources"]["re3m_full_h5"]["path"]).parent / f"{case}_wm_full_trajectory.h5"
        results = []
        with h5py.File(data, "r") as h5:
            for issue in issues:
                start = time.monotonic()
                dest = OUT / case / f"issue{issue}.json"
                if dest.is_file():
                    result = read(dest)
                    assert result["script_sha256"] == sha256_file(__file__)
                    assert (result["case"], result["issue"]) == (case, issue)
                else:
                    result = run_origin(case, issue, model, codec, geom, binding, h5, cfg, shape_checks[case, issue])
                    save(dest, result)
                results.append(result["rows"])
                print(f"{case} {issue}: {time.monotonic() - start:.1f}s; H45 {result['rows'][-1]['final']}", flush=True)
        cases[case] = {
            "issues": issues,
            "rows": [
                dict(lead=h, **{
                    stage: {
                        key: float(np.mean([rows[h-1][stage][key] for rows in results]))
                        for key in results[0][h-1][stage]
                    } for stage in (*STAGES, "member_latent_mean_square")
                }) for h in range(1, HORIZON + 1)
            ],
        }
    save(OUT / "summary.json", dict(
        cases=cases, seeds=SEEDS, native_z_b_matched_issued_members_per_lead=6*len(SEEDS),
        matched_leads=[10, 45], g45_velocity_shape_matched_leads=[1, 10, 45],
        shape_metric="16 individually decoded normalized fields, averaged; remove each channel's fluid-cell mean. Energy is mean squared centered vector magnitude; CFD is normalized by its own true velocity fluctuation RMS.",
        script_sha256=sha256_file(__file__), checkpoint_sha256=CHECKPOINT_SHA, blind_used=False,
    ))


if __name__ == "__main__":
    run()
