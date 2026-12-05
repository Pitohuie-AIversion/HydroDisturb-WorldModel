"""Query the frozen FM velocity at paired Euler and straight training-bridge states."""
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.diagnose_g46_history import LEADS, ORIGINS, step
from scripts.evaluate_g43_rollout import DEVICE, PROJECT, digest, encode_history, frame, read, save
from flow3d.models.flow_matching import straight_bridge
from flow3d.training.flow_matching import load_flow_matching
from scripts.score_g43_ensemble import load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.trace_g46_native import ARCHIVE, ARM, CHECKPOINT_SHA, G45, SEEDS, case_geometry

DESIGN = PROJECT / "configs/flow3d/g47_euler_direction.yaml"
G46 = ARCHIVE / "g46_latent_amplification/restore"
OUT = ARCHIVE / "g47_euler_direction"
TAUS = (0., .25, .5, .75)


def mean_coordinates(x):
    return x.flatten(1).mean(1)


def inner(x, y):
    return mean_coordinates(x * y)


def vector_metrics(velocity, chord, remaining):
    vv, cc, rr = (inner(x, x) for x in (velocity, chord, remaining))
    vc = inner(velocity, chord)
    return {
        "cosine": vc / (vv * cc).sqrt(),
        "projection": vc / cc,
        "velocity_mse": mean_coordinates((velocity - chord).square()),
        "velocity_rms": vv.sqrt(),
        "remaining_cosine": inner(velocity, remaining) / (vv * rr).sqrt(),
    }


def unpack_scalars(metrics):
    keys = list(metrics)
    rows = torch.stack([metrics[k] for k in keys], dim=1).tolist()
    return [dict(zip(keys, values, strict=True)) for values in rows]


def initial_direction(velocity, center, source, previous_truth, target):
    """Split the first velocity's signed projection onto the chord into three terms."""
    chord = target - source
    norm = inner(chord, chord)
    components = dict(history=previous_truth-center, cfd_motion=target-previous_truth, denoising=center-source)
    out = {key: inner(velocity, vector)/norm for key, vector in components.items()}
    torch.testing.assert_close(sum(out.values()), inner(velocity, chord)/norm, rtol=1e-11, atol=1e-14)
    for name, vector in components.items():
        out[name+"_rms"] = inner(vector, vector).sqrt()
    return unpack_scalars(out)


def profile_euler(model, ctx, source, target, previous_truth):
    """Reproduce integrate() in FP32. Double precision here is for diagnostics only."""
    assert model.ode_steps == len(TAUS) and source.dtype == target.dtype == torch.float32
    x = source
    start, goal = source.double(), target.double()
    chord = goal - start
    chord_ms = inner(chord, chord)
    samples = [dict(stages=[]) for _ in source]
    bridge_quadrature = torch.zeros_like(start)
    for k, tau in enumerate(TAUS):
        tau_tensor = source.new_full((len(source),), tau)
        bridge, _ = straight_bridge(source, target, tau_tensor)
        v = model.velocity(ctx, x, tau_tensor)
        w = model.velocity(ctx, bridge, tau_tensor)
        if k == 0:
            assert torch.equal(bridge, x) and torch.equal(v, w)
            initial_velocity = v
        nxt = x + v / model.ode_steps
        x64, br64, v64, w64 = (a.double() for a in (x, bridge, v, w))
        deployed = vector_metrics(v64, chord, goal - x64)
        oracle = vector_metrics(w64, chord, goal - br64)
        deployed["error_change"] = mean_coordinates((nxt.double()-goal).square()) - mean_coordinates((x64-goal).square())
        difference = {
            "state_distance_over_chord": (mean_coordinates((x64-br64).square()) / chord_ms).sqrt(),
            "velocity_difference_rms": mean_coordinates((v64-w64).square()).sqrt(),
            "velocity_cosine": inner(v64, w64) / (inner(v64, v64)*inner(w64, w64)).sqrt(),
        }
        for r, a, b, d in zip(samples, unpack_scalars(deployed), unpack_scalars(oracle), unpack_scalars(difference), strict=True):
            r["stages"].append(dict(tau=tau, euler=a, bridge=b, paired=d))
        x = nxt
        bridge_quadrature += w64 / model.ode_steps
    delta = x.double() - start
    endpoints = unpack_scalars(dict(source_mse=chord_ms, final_mse=mean_coordinates((x.double()-goal).square()),
                                    cosine=inner(delta, chord)/(inner(delta, delta)*chord_ms).sqrt(),
                                    projection=inner(delta, chord)/chord_ms,
                                    bridge_quadrature_mse=mean_coordinates((bridge_quadrature-chord).square())))
    parts = initial_direction(initial_velocity.double(), ctx.last.double(), start, previous_truth.double(), goal)
    for row, end, split in zip(samples, endpoints, parts, strict=True):
        row["endpoint"] = end
        row["initial_projection_parts"] = split
        np.testing.assert_allclose(sum(s["euler"]["error_change"] for s in row["stages"]),
                                   end["final_mse"]-end["source_mse"], atol=2e-14, rtol=1e-8)
    return x, initial_velocity, samples


def load_frozen():
    config = yaml.safe_load(DESIGN.read_bytes())
    assert resolve_repo_path(config["output"]) == OUT
    assert sha256_file(PROJECT / config["reference"]) == config["reference_sha256"]
    assert sha256_file(G46 / "summary.json") == config["g46_restore_summary_sha256"]
    assert config["development"]["origins"] == ORIGINS and tuple(config["flow"]["taus"]) == TAUS
    assert tuple(config["development"]["leads"]) == LEADS
    assert config["development"]["seeds_inclusive"] == [SEEDS[0], SEEDS[-1]]
    flags = read(ARCHIVE / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    checkpoint = G45 / "train" / ARM / "update540/forecaster.pt"
    assert sha256_file(checkpoint) == CHECKPOINT_SHA == config["checkpoint_sha256"]
    model, meta = load_flow_matching(checkpoint, DEVICE)
    cfg = read(G45 / "eval/protocol.json")
    assert meta["optimizer_updates"] == 540 and meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert model.candidate_conditions and not model.history_secant and model.source_sigma == .05 and model.ode_steps == 4
    return model.eval().requires_grad_(False), cfg


def contexts(model, z, b, observed_z, observed_b, conditions, origin, h):
    def build(zh, bh):
        return model.context(zh, bh, [conditions], [origin], h)
    native = build(z, b)
    recent = build(torch.cat((z[:, :-1], observed_z[:, -1:]), 1), b)
    # ctx.last centers both the noisy source and the relative coordinates in velocity().
    return dict(native=native, latest_z=recent, all_true=build(observed_z, observed_b),
                true_center_only=native._replace(last=recent.last),
                latest_features_only=recent._replace(last=native.last))


def origin(case, issue, model, codec, contract, h5, geom, binding, cfg):
    base = G45 / f"eval/{ARM}/{case}/issue{issue}"
    receipt = read(base / "row.json")
    assert receipt["identity"]["model_sha256"] == CHECKPOINT_SHA and not receipt["blind_used"]
    packet = base / "endpoints.npz"
    assert sha256_file(packet) == receipt["endpoints_sha256"]
    with np.load(packet, allow_pickle=False) as p:
        assert p["seeds"].tolist() == list(SEEDS)
        anchors = {h: (p[f"z{h}"], p[f"b{h}"]) for h in (10, 45)}
    codec_sha = cfg["sources"]["codec"]["sha256"]
    cache = ARCHIVE / "g41_full_trajectory/paired/development_latents" / codec_sha / f"{case}_{issue}.npz"
    assert sha256_file(cache) == receipt["history_cache_sha256"]
    with np.load(cache, allow_pickle=False) as buf:
        assert buf["codec"].item() == codec_sha and buf["geometry_sha"].item() == digest(geom)
        assert buf["input_sha"].tolist() == [digest(frame(h5,t,geom)) for t in range(issue-3,issue+1)]
        hz0, hb0 = (torch.as_tensor(buf[k][None], device=DEVICE) for k in ("z", "b"))
    truth, bindings = {}, {}
    past_run = read(G46 / case / f"issue{issue}.json")
    assert past_run["archived_packet_sha256"] == receipt["endpoints_sha256"]
    cond = binding["conditions"]
    assert not cond["action_schedule"]
    t0 = float(h5["time_physical_s"][issue-1])
    for h in LEADS:
        steps = list(range(issue+h-4, issue+h+1))
        fields = [frame(h5, s, geom) for s in steps]
        hashes = [digest(f) for f in fields]
        assert hashes[-2:] == past_run["truth_steps_and_hashes"][str(h)]["hashes"]
        np.testing.assert_allclose(float(h5["time_physical_s"][issue+h-1]), t0+h*cond["dt_phys_s"], rtol=1e-6)
        buf = dict(fields=fields, geometry=geom)
        encode_history(codec, contract, buf, DEVICE)
        truth[h] = buf["z_clean"][None, :4], torch.as_tensor(buf["b"][None, :4], device=DEVICE), buf["z_clean"][4:5]
        bindings[h] = dict(steps=steps, field_sha256=hashes)
    caps = (hz0.new_tensor([cond["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    rows = {h: [] for h in LEADS}
    for i, seed in enumerate(SEEDS):
        z, b = hz0, hb0
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        with ExitStack() as stack:
            for h in range(1, max(LEADS)+1):
                if h == 3:
                    stack.enter_context(model.history_clock.register_forward_pre_hook(lambda _m, _a: (caps,)))
                noise = torch.randn(z.shape[2:], device=DEVICE, dtype=z.dtype, generator=rng)
                if h in truth:
                    oz, ob, target = truth[h]
                    row = dict(seed=seed, contexts={})
                    for label, ctx in contexts(model, z, b, oz, ob, cond, t0, h).items():
                        assert torch.count_nonzero(ctx.last_increment) == 0
                        source = ctx.last + model.source_sigma * noise[None]
                        end, v0, scored = profile_euler(model, ctx, source, target, oz[:, -1])
                        if label == "native":
                            next_z, next_b, native_rate = end, ctx.next_b, v0.double()
                        scored[0]["tau0_velocity_relative_to_native_rms"] = (v0.double()-native_rate).square().mean().sqrt().item()
                        if label in ("native", "latest_z"):
                            reference = past_run["per_member"][str(h)][i]
                            assert reference["seed"] == seed
                            for key in ("source_mse", "final_mse", "cosine"):
                                np.testing.assert_allclose(scored[0]["endpoint"][key], reference[label][key], rtol=2e-10, atol=2e-13)
                        row["contexts"][label] = scored[0]
                    if h in anchors:
                        np.testing.assert_array_equal(next_z[0].cpu().numpy(), anchors[h][0][i])
                        np.testing.assert_array_equal(next_b[0].cpu().numpy(), anchors[h][1][i])
                    rows[h].append(row)
                else:
                    next_z, next_b = step(model, z, b, cond, t0, h, noise)
                z = torch.cat((z[:, 1:], next_z[:, None]), dim=1)
                b = torch.cat((b[:, 1:], next_b[:, None]), dim=1)
    return dict(case=case, issue=issue, rows=rows, truth=bindings, g45_packet_sha256=receipt["endpoints_sha256"],
                g46_restore_sha256=sha256_file(G46 / case / f"issue{issue}.json"), native_bitwise_leads=[10,45],
                script_sha256=sha256_file(__file__), design_sha256=sha256_file(DESIGN), model_sha256=CHECKPOINT_SHA)


@torch.inference_mode()
def run():
    model, cfg = load_frozen()
    codec = load_codec(cfg).eval().requires_grad_(False)
    codec_path = resolve_repo_path(cfg["sources"]["codec"]["path"])
    contract = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=cfg["sources"]["codec"]["sha256"]
    )["contract"]
    for case, issues in ORIGINS.items():
        geom, binding = case_geometry(case)
        h5path = resolve_repo_path(cfg["sources"]["re3m_full_h5"]["path"]).with_name(case + "_wm_full_trajectory.h5")
        with h5py.File(h5path) as h5:
            for issue in issues:
                row = origin(case, issue, model, codec, contract, h5, geom, binding, cfg)
                save(OUT / "development" / case / f"issue{issue}.json", row)
                print(case, issue, "H45 native member 9100 cosines",
                      [round(s["euler"]["cosine"], 3) for s in row["rows"][45][0]["contexts"]["native"]["stages"]], flush=True)


if __name__ == "__main__":
    run()
