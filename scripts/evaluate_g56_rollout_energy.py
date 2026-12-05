"""Paired G52/G56 development scores for free forecast fields, energies and 3-D spectra."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from time import monotonic

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_g52_stage2 as g52
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file

OUT = g52.ARCHIVE / "v132_repair/g56_energy/evaluation"
ARMS = ("g52", "control", "energy")
PROTOCOL_SHA256 = "925eda81bf9e3d58920633b40a930e11a485f3e98d86786f6246f63a153e4843"


def load_arm(arm, protocol):
    cache_path = g52.RUN / "cache/manifest.json"
    cache = g52.native.read(cache_path)
    assert sha256_file(cache_path) == protocol["g52_cache_manifest_sha256"]
    flags = cache["codec_precision"]
    assert flags["torch"] == torch.__version__
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    clip = g52.ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == cache["clip_weights_sha256"] == protocol["clip_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    path = (g52.RUN / "convergence/epoch0001" if arm == "g52" else OUT.parent / arm) / "forecaster.pt"
    digest = sha256_file(path)
    if arm == "g52":
        assert digest == protocol["g52_sha256"]
    model, meta = load_flow_matching(path, g52.DEVICE)
    assert model.history_clock_cap == 2 and not model.history_secant
    assert model.candidate_conditions and model.history_length == 4 and model.ode_steps == 4 and model.source_sigma == .05
    assert meta["cache_manifest_sha256"] == protocol["g52_cache_manifest_sha256"]
    assert meta["codec_sha256"] == cache["codec_sha256"] == protocol["frozen_g51_sha256"]
    assert meta["clip_weights_sha256"] == protocol["clip_sha256"]
    codec_path = Path(cache["codec_path"])
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(codec_path, cache["codec_sha256"])
    codec = _model_from_payload(payload, g52.DEVICE).eval().requires_grad_(False)
    identity = dict(arm=arm, checkpoint=str(path), checkpoint_sha256=digest,
                    codec_sha256=cache["codec_sha256"], clip_sha256=protocol["clip_sha256"],
                    protocol_sha256=PROTOCOL_SHA256, script_sha256=sha256_file(__file__),
                    optimizer_updates=meta.get("optimizer_updates"))
    return model.eval().requires_grad_(False), codec, payload["contract"], identity


def sample(model, z, b, conditions, issue_time, leads, seeds):
    states = {h: [] for h in leads}
    for seed in seeds:
        for h, zp, bp in g52.native.rollout(model, z, b, conditions, issue_time, max(leads), seed):
            if h in states:
                states[h].append((zp, bp))
        assert h == max(leads)
    return states


def compare(actual, expected):
    for name, val in actual.items():
        ref = expected[name]
        if isinstance(val, dict):
            compare(val, ref)
        else:
            np.testing.assert_allclose(val, ref, rtol=2e-6, atol=1e-11, err_msg=name)


def archive_entry(ref, h):
    energy = ref["energy"][h]
    return dict(metrics=ref["metrics"][h]["forecast"], hold_metrics=ref["metrics"][h]["hold"],
                truth=energy["truth"], hold=energy["hold"], mean_field=energy["forecast_mean_field"],
                mean_members=energy["forecast_mean_members"])


def score_members(states, codec, geo, spacing, mask, spectrum, measure):
    # Decode directly into SI in member order. Only a running aggregate and one member occupy GPU memory.
    total = None
    energies = []
    for z, b in states:
        field = codec.decode(z, geo, b=b, spacing_zyx=spacing)["phys_fields"][0]
        total = field.double() if total is None else total.add_(field)
        energies.append(g52.energy(field, mask, spectrum))
    mean = total.div_(len(states))
    return dict(mean_field=g52.energy(mean, mask, spectrum), mean_members=g52.average(energies),
                metrics=measure(mean))


def evaluate_origin(arm, case, issue, model, codec, contract, protocol, ref):
    binding = g52.development_binding(case)
    assert not binding["conditions"]["action_schedule"]
    with h5py.File(ref["source"], "r") as src:
        history, geometry, issue_time = g52.history_at(src, case, issue)
        assert [g52.native.digest(f) for f in history] == ref["history_sha256"]
        hold = torch.as_tensor(history[-1], device=g52.DEVICE)
        segment = dict(fields=history, geometry=geometry)
        encode_history(codec, contract, segment, g52.DEVICE)
        geo = torch.as_tensor(geometry[None], device=g52.DEVICE)
        mask = geo[0, 0] > .5
        spectrum = g52.Spectrum(mask, binding["spacing_m"])
        shell = g52.first_fluid_shell_mask(geometry[0])
        wall = g52.prepare_cylinder_wall(*geometry, binding["spacing_m"], binding["conditions"]["diameter_m"])
        seeds = protocol["ensemble_seeds"]
        assert ref["seeds"] == seeds
        leads = protocol["native_leads"]
        # Reference-only: replay H1 and missing archived leads. Existing H100 already has verified member digests.
        live = [h for h in leads if arm != "g52" or h == 1 or str(h) not in ref["energy"]]
        states = sample(model, segment["z_clean"][None], torch.as_tensor(segment["b"][None], device=g52.DEVICE),
                        binding["conditions"], issue_time, live, seeds)
        row = dict(case=case, issue=issue, dt_s=ref["dt_s"], dt_ctu=ref["dt_ctu"],
                   history_sha256=ref["history_sha256"], source=ref["source"],
                   k_edges_rad_m=spectrum.edges.tolist(), replayed_leads=live, leads={})
        hold_e = g52.energy(hold, mask, spectrum)
        for h in leads:
            key = str(h)
            truth = g52.native.frame(src, issue+h, geometry)
            target_hash = g52.native.digest(truth)
            expected = archive_entry(ref, key) if key in ref["energy"] else None
            if expected is not None:
                assert ref["target_sha256"][key] == target_hash
            def measure(field):
                return g52.si_scores(field.cpu().numpy(), truth, geometry[0], shell, wall)
            if h in states:
                scores = score_members(states[h], codec, geo, binding["spacing_star"], mask, spectrum, measure)
                scores.update(hold_metrics=measure(hold), truth=g52.energy(
                    torch.as_tensor(truth, device=g52.DEVICE), mask, spectrum), hold=hold_e)
                if expected is not None:
                    compare(scores if arm == "g52" else {k:scores[k] for k in ("hold_metrics","truth","hold")}, expected)
            else:
                scores = expected.copy()
            row["leads"][key] = dict(target_sha256=target_hash, **scores)
        return row


def summarize():
    protocol = g52.native.read(OUT / "protocol.json")
    pooled = {}
    for arm in ARMS:
        pooled[arm] = {}
        for case, origins in protocol["origins"].items():
            paths = [OUT / arm / case / f"issue{i}.json" for i in origins]
            if not all(p.is_file() for p in paths):
                return
            rows = [g52.native.read(p) for p in paths]
            assert all(r["identity"] == rows[0]["identity"] for r in rows)
            leads = {}
            for h in protocol["native_leads"]:
                snapshots = [r["leads"][str(h)] for r in rows]
                scores = {key:g52.native.mean_rms([s[key] for s in snapshots]) for key in ("metrics","hold_metrics")}
                scores.update({key:g52.average([s[key] for s in snapshots]) for key in ("truth","hold","mean_field","mean_members")})
                scores["mean_absolute_log_fluctuation_ratio"] = {
                    key:float(np.mean([abs(np.log(s[key]["fluctuation_m2_s2"]/s["truth"]["fluctuation_m2_s2"])) for s in snapshots]))
                    for key in ("mean_field","mean_members")}
                for kind in ("mean_field","mean_members","hold"):
                    ms = np.asarray(scores[kind]["shell_energy_m2_s2"])
                    truth = np.asarray(scores["truth"]["shell_energy_m2_s2"])
                    scores[kind]["relative_shell_l1_error"] = float(np.abs(ms-truth).sum()/truth.sum())
                leads[str(h)] = scores
            pooled[arm][case] = dict(identity=rows[0]["identity"], origins=origins, leads=leads,
                                     k_edges_rad_m=rows[0]["k_edges_rad_m"], dt_s=rows[0]["dt_s"])
    primary = {
        arm:{kind:float(np.mean([case["leads"]["100"]["mean_absolute_log_fluctuation_ratio"][kind]
                                 for case in pooled[arm].values()])) for kind in ("mean_field", "mean_members")}
        for arm in ARMS}
    g52.native.save(OUT / "summary.json", dict(cases=pooled, h100_primary=primary, blind_used=False,
                                                protocol_sha256=PROTOCOL_SHA256))


@torch.inference_mode()
def run(arm):
    assert sha256_file(OUT / "protocol.json") == PROTOCOL_SHA256
    protocol = g52.native.read(OUT / "protocol.json")
    assert protocol["origins"] == g52.FINAL
    verified = g52.native.read(g52.RUN / "eval/verification.json")
    model, codec, contract, identity = load_arm(arm, protocol)
    # Interleave regimes so partial progress has matched origins from both flow conditions.
    for round_issues in zip(*protocol["origins"].values(), strict=True):
        for case, issue in zip(protocol["origins"], round_issues, strict=True):
            path = OUT / arm / case / f"issue{issue}.json"
            if path.is_file():
                assert g52.native.read(path)["identity"] == identity
                continue
            start = monotonic()
            original = g52.RUN / "eval" / case / f"issue{issue}.json"
            assert sha256_file(original) == verified["row_sha256"][f"{case}/{issue}"]
            torch.cuda.reset_peak_memory_stats()
            row = evaluate_origin(arm, case, issue, model, codec, contract, protocol, g52.native.read(original))
            row.update(identity=identity, elapsed_seconds=monotonic()-start,
                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, reference_sha256=sha256_file(original))
            g52.native.save(path, row)
            print(arm,case,issue,round(row["elapsed_seconds"],1),"s",round(row["peak_allocated_gib"],2),"GiB",flush=True)
    summarize()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    arm = p.parse_args().arm
    torch.set_num_threads(2)
    with (OUT / f".{arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(arm)
