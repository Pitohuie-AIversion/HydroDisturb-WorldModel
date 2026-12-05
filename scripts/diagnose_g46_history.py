"""Paired one-step G46 FIFO substitutions on the frozen G45 development forecasts."""
from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g43_rollout import DEFAULT, DEVICE, archived_re500k_inputs, digest, encode_history, frame, read, save
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file

ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
G45 = ARCHIVE / "g45_velocity_scale_gradient"
OUTPUT = ARCHIVE / "g46_latent_amplification/history"
ARM = "B_stop_sigma"
MODEL_SHA = "d80d2fa98a4666ac2260de3eb4cb7931c77da73503b8ef792506a38cd3b1217e"
LEADS = (10, 20, 30, 45)
SEEDS = tuple(range(9100, 9116))
ARMS = ("native", "latest_z", "older_three_z", "all_z", "all_b", "all_zb")
ORIGINS = {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}


def substituted_histories(z, b, observed_z, observed_b):
    # Each control is a fresh one-step fork off the identical native FIFO.
    return (
        ("native", z, b),
        ("latest_z", torch.cat((z[:, :-1], observed_z[:, -1:]), dim=1), b),
        ("older_three_z", torch.cat((observed_z[:, :-1], z[:, -1:]), dim=1), b),
        ("all_z", observed_z, b),
        ("all_b", z, observed_b),
        ("all_zb", observed_z, observed_b),
    )


def step(model, z, b, conditions, origin, lead, noise):
    ctx = model.context(z, b, [conditions], [origin], lead)
    ctx = ctx._replace(last_increment=torch.zeros_like(ctx.last_increment))
    return model.integrate(ctx, ctx.last + model.source_sigma * noise[None]), ctx.next_b


def score(norm_total, phys_total, truth):
    norm = norm_total / len(SEEDS)
    pred = norm - norm.mean(1, keepdim=True)
    centered = truth - truth.mean(1, keepdim=True)
    sigma = centered.square().sum(0).mean().sqrt()
    target = centered / sigma
    xx = pred.square().sum(0).mean()
    tt = target.square().sum(0).mean()
    cross = (pred * target).sum(0).mean()
    return {
        "amplitude_ratio": (xx / tt).sqrt().item(),
        "cosine": (cross / (xx * tt).sqrt()).item(),
        "centered_mse": (pred - target).square().sum(0).mean().item(),
        "velocity_rmse_m_s": (phys_total / len(SEEDS) - truth).square().sum(0).mean().sqrt().item(),
    }


def inspect(case, issue, model, codec, contract, cfg, h5, geom, binding, reference_rows):
    folder = G45 / "eval" / ARM / case / f"issue{issue}"
    receipt = read(folder / "row.json")
    cache = (ARCHIVE / "g41_full_trajectory/paired/development_latents" /
             cfg["sources"]["codec"]["sha256"] / f"{case}_{issue}.npz")
    assert receipt["arm"] == ARM and (receipt["case"], receipt["issue"]) == (case, issue)
    assert not receipt["blind_used"] and receipt["identity"]["model_sha256"] == MODEL_SHA
    assert receipt["identity"]["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert receipt["identity"]["pressure_head_sha256"] == cfg["sources"]["pressure_head"]["sha256"]
    assert receipt["history_cache_sha256"] == sha256_file(cache)
    assert receipt["endpoints_sha256"] == sha256_file(folder / "endpoints.npz")
    with np.load(cache, allow_pickle=False) as initial:
        assert initial["geometry_sha"].item() == digest(geom)
        assert initial["input_sha"].tolist() == [digest(frame(h5, t, geom)) for t in range(issue-3, issue+1)]
        hz, hb = (torch.as_tensor(initial[k][None], device=DEVICE) for k in ("z", "b"))
    with np.load(folder / "endpoints.npz", allow_pickle=False) as packet:
        np.testing.assert_array_equal(packet["seeds"], SEEDS)
        archived = {h: (packet[f"z{h}"], packet[f"b{h}"]) for h in LEADS if f"z{h}" in packet}
    assert {10, 45} <= set(archived)
    conditions = binding["conditions"]
    assert not conditions["action_schedule"]
    origin = float(h5["time_physical_s"][issue-1])
    cap = (hz.new_tensor([conditions["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    geo = torch.as_tensor(geom[None], device=DEVICE)
    mask = geo[0, 0] > .5
    states = [(hz, hb) for _ in SEEDS]
    rngs = [torch.Generator(device=DEVICE).manual_seed(seed) for seed in SEEDS]
    by_lead, truth_inputs, target_hashes = {}, {}, {}
    for h in range(1, max(LEADS)+1):
        if h in LEADS:
            source_steps = list(range(issue+h-4, issue+h))
            assert max(source_steps) < issue+h and min(source_steps) > issue
            fields = [frame(h5, t, geom) for t in source_steps]
            truth_inputs[str(h)] = {"steps": source_steps, "sha256": [digest(f) for f in fields]}
            observed = {"fields": fields, "geometry": geom}
            encode_history(codec, contract, observed, DEVICE)
            oz = observed["z_clean"][None]
            ob = torch.as_tensor(observed["b"][None], device=DEVICE)
            target_field = frame(h5, issue+h, geom)
            target_hashes[str(h)] = digest(target_field)
            if str(h) in receipt["target_sha256"]:
                assert target_hashes[str(h)] == receipt["target_sha256"][str(h)]
            np.testing.assert_allclose(float(h5["time_physical_s"][issue+h-1]), origin+h*conditions["dt_phys_s"], rtol=1e-6)
            target = torch.as_tensor(target_field[:3], device=DEVICE)[:, mask].double()
            totals = {arm: (torch.zeros_like(target), torch.zeros_like(target)) for arm in ARMS}
        with model.history_clock.register_forward_pre_hook(lambda _m, _args: (cap,)) if h >= 3 else nullcontext():
            for i, rng in enumerate(rngs):
                z, b = states[i]
                # One native-shape draw per absolute lead and member, shared by every sibling.
                noise = torch.randn(z.shape[2:], dtype=z.dtype, device=DEVICE, generator=rng)
                histories = substituted_histories(z, b, oz, ob) if h in LEADS else (("native", z, b),)
                for arm, hz_branch, hb_branch in histories:
                    next_z, next_b = step(model, hz_branch, hb_branch, conditions, origin, h, noise)
                    if arm == "native":
                        states[i] = (
                            torch.cat((z[:, 1:], next_z[:, None]), dim=1),
                            torch.cat((b[:, 1:], next_b[:, None]), dim=1),
                        )
                        if h in archived:
                            np.testing.assert_array_equal(next_z[0].cpu().numpy(), archived[h][0][i])
                            np.testing.assert_array_equal(next_b[0].cpu().numpy(), archived[h][1][i])
                    if h in LEADS:
                        fields = codec.decode(next_z, geo, b=next_b, spacing_zyx=binding["spacing_star"])
                        totals[arm][0].add_(fields["norm_fields"][0, :3][:, mask])
                        totals[arm][1].add_(fields["phys_fields"][0, :3][:, mask])
        if h in LEADS:
            metrics = {arm: score(*totals[arm], target) for arm in ARMS}
            by_lead[str(h)] = metrics
            if h in archived:
                np.testing.assert_allclose(metrics["native"]["velocity_rmse_m_s"],
                                           receipt["metrics"][str(h)]["forecast"]["velocity_vector_rmse_m_s"], rtol=1e-7)
            if str(h) in reference_rows:
                old = reference_rows[str(h)]
                np.testing.assert_allclose([metrics["native"]["amplitude_ratio"], metrics["native"]["cosine"]],
                                           [old["rms_fluctuation_ratio"], old["cosine_spatial"]], rtol=1e-7)
            print(case, issue, "H", h, "native/latest_z/all_zb", [round(metrics[k]["amplitude_ratio"], 4)
                  for k in ("native", "latest_z", "all_zb")], flush=True)
            del totals, target, target_field, observed
    return dict(case=case, issue=issue, by_lead=by_lead, input_steps_sha256=truth_inputs, target_sha256=target_hashes,
                native_g45_bitwise_leads=sorted(archived), members_checked_per_lead=len(SEEDS),
                initial_fifo_sha256=receipt["history_cache_sha256"], archived_endpoint_sha256=receipt["endpoints_sha256"],
                model_sha256=MODEL_SHA, script_sha256=sha256_file(__file__), blind_used=False)


@torch.inference_mode()
def run(out):
    cfg = yaml.safe_load(DEFAULT.read_bytes())
    assert cfg["development"]["origins"] == ORIGINS
    cfg45 = yaml.safe_load((DEFAULT.parent / "g45_velocity_scale_gradient.yaml").read_bytes())
    assert cfg45["reference_sha256"] == sha256_file(DEFAULT)
    flags = read(ARCHIVE / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    path = G45 / "train" / ARM / "update540/forecaster.pt"
    assert sha256_file(path) == MODEL_SHA == read(path.with_name("training_summary.json"))["checkpoint_sha256"]
    model, metadata = load_flow_matching(path, DEVICE)
    assert metadata["optimizer_updates"] == 540 and metadata["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert model.ode_steps == 4 and model.candidate_conditions and model.history_length == 4
    model.eval().requires_grad_(False)
    codec = load_codec(cfg).eval().requires_grad_(False)
    codec_path = resolve_repo_path(cfg["sources"]["codec"]["path"])
    contract = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=cfg["sources"]["codec"]["sha256"]
    )["contract"]
    reference = read(G45 / "audit/normalized_velocity.json")
    rows, cases = [], {}
    for case, issues in ORIGINS.items():
        if case == "re500k":
            _, _, archived_fields, geom, binding = archived_re500k_inputs(ARCHIVE)
            del archived_fields
        else:
            base = ARCHIVE / "g37_speed_scale/cases_truth" / case
            geom = np.load(base / "geometry.npy")
            binding = read(base / "manifest.json")
            assert digest(geom) == binding["geometry_sha256"]
        path = resolve_repo_path(cfg["sources"]["re3m_full_h5"]["path"]).with_name(case + "_wm_full_trajectory.h5")
        case_rows = []
        with h5py.File(path) as native:
            for issue in issues:
                destination = out / case / f"issue{issue}" / "row.json"
                if destination.exists():
                    row = read(destination)
                    assert row["model_sha256"] == MODEL_SHA and row["script_sha256"] == sha256_file(__file__)
                else:
                    began = time.monotonic()
                    previous, = (r["by_lead"] for r in reference["rows"] if
                                 (r["case"], r["arm"], r["issue"]) == (case, ARM, issue))
                    row = inspect(case, issue, model, codec, contract, cfg, native, geom, binding, previous)
                    save(destination, row)
                    print("issue complete", case, issue, round(time.monotonic()-began, 1), flush=True)
                case_rows.append(row)
                rows.append({"case": case, "issue": issue, "path": str(destination), "sha256": sha256_file(destination)})
        cases[case] = {}
        for h in map(str, LEADS):
            cases[case][h] = {}
            for arm in ARMS:
                values = [row["by_lead"][h][arm] for row in case_rows]
                pooled = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
                pooled["velocity_rmse_m_s"] = float(np.sqrt(np.mean([v["velocity_rmse_m_s"]**2 for v in values])))
                cases[case][h][arm] = pooled
    save(out / "summary.json", dict(cases=cases, rows=rows, seeds=SEEDS, leads=LEADS, arms=ARMS, origins=ORIGINS,
         model_sha256=MODEL_SHA, arch_config_sha256=sha256_file(DEFAULT), codec_sha256=cfg["sources"]["codec"]["sha256"],
         calibrated_head_sha256=cfg["sources"]["pressure_head"]["sha256"], script_sha256=sha256_file(__file__),
         interventions="Single transition at original absolute lead using native history clock and matching member noise; "
         "only specified FIFO components replaced from observed past. Other entries retained, native rollout continues.",
         aggregation="Decode members independently then average fields, evaluate centered norm-field amplitude/cosine "
         "against target standardized with its own fluid vector RMS. Mean over origins; SI RMSE pools squared errors.",
         blind_used=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
