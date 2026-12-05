"""Exercise the V1.3.4 deterministic rollout, ablation and diagnostic paths on the G13 local archive."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.evaluate_g13_si_blend import checked_path, read_json, score
from flow3d.cli.forecast import forecast_latents
from flow3d.data.latent_cache import load_latent_cache
from flow3d.physics.wall_layers import fluid_layer_faces
from flow3d.training.forecast import load_forecaster
from stage1.io.manifest import sha256_file


TRAIN = {"re300k_wm_50steps", "re3m_wm_50steps"}
DEV = {"re40k_wm_50steps", "re500k_wm_50steps"}
ORIGIN = 3
LEADS = (10, 20)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def background_loss(stats, targets, last):
    u, p = last[:, 4:].clamp_min(1e-6).unbind(-1)
    scale = torch.stack([u, u, u, p, u, p], -1)
    return ((stats - targets) / scale[:, None]).square().mean()


def conditions(seq, empty):
    return {**seq["conditions"], "text_prompt": ""} if empty else seq["conditions"]


def check_feedback(model, z, b, cond, origins):
    """Only the second lead is scored. Capture the actual first dynamics outputs before FIFO re-entry."""
    comparison, norms = None, {}
    for detach in (False, True):
        values = []
        hook = model.dynamics.register_forward_hook(lambda module, args, output: values.append(output))
        try:
            pred, stats = model(z[:, :4], b[:, :4], cond, origins, 2, detach_feedback=detach)
        finally:
            hook.remove()
        loss = F.mse_loss(pred[:, 1], z[:, 5]) + background_loss(stats[:, 1:], b[:, 5:6], b[:, 3])
        grads = torch.autograd.grad(loss, values[0], allow_unused=True)
        norm = [0. if grad is None else float(grad.norm()) for grad in grads]
        if not all(np.isfinite(norm)) or any((v != 0 if detach else v <= 0) for v in norm):
            raise RuntimeError(f"unexpected first-lead gradient for detach={detach}: {norm}")
        current = (pred.detach(), stats.detach())
        if comparison is None:
            comparison = current
        elif not all(torch.equal(a, v) for a, v in zip(comparison, current)):
            raise RuntimeError("detaching gradients changed a forecast value")
        norms["detached" if detach else "connected"] = {"z": norm[0], "b": norm[1], "second_step_loss": float(loss.detach())}
    return norms


def train_arms(base, sequences, device):
    batch = lambda key: torch.as_tensor(np.stack([row[key][:8] for row in sequences]), device=device)
    z, b = batch("z_clean"), batch("b")
    origins = [float(s["time_physical_s"][ORIGIN]) for s in sequences]
    template = [conditions(s, False) for s in sequences]
    gradients = check_feedback(base, z, b, template, origins)
    models, report = {}, {}
    for name, horizon, empty in (("h2_template", 2, False), ("h4_template", 4, False), ("h2_empty", 2, True)):
        model = deepcopy(base).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
        cond = [conditions(row, empty) for row in sequences]
        synchronize(device)
        started = perf_counter()
        pred, stats = model(z[:, :4], b[:, :4], cond, origins, horizon, mixed_precision=device.type == "cuda")
        loss = F.mse_loss(pred, z[:, 4:4+horizon]) + background_loss(stats, b[:, 4:4+horizon], b[:, 3])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        synchronize(device)
        weight_delta = float((model.dynamics.latent_rate[-1].weight - base.dynamics.latent_rate[-1].weight).detach().norm())
        if not np.isfinite(weight_delta) or weight_delta <= 0:
            raise RuntimeError("paired training step did not update the temporal weights")
        models[name] = model.eval()
        report[name] = {"updates": 1, "supervised_leads": list(range(1, horizon+1)), "training_loss": float(loss.detach()),
                        "preclip_grad_norm": float(grad_norm), "latent_rate_weight_delta_l2": weight_delta,
                        "updates_seconds": perf_counter() - started, "prompts": [c["text_prompt"] for c in cond]}
    return models, report, gradients


@torch.inference_mode()
def score_case(base, arms, decoder, cache, seq, dataset, device, old):
    origin = ORIGIN
    geom = torch.as_tensor(seq["geometry"][None], device=device)
    mask = geom[0, 0] > .5
    layers, faces = fluid_layer_faces(seq["geometry"][0], 3)
    layers = [torch.as_tensor(x, device=device) for x in layers]
    faces = [tuple(torch.as_tensor(x, device=device) for x in f) for f in faces]

    def decode(z, b):
        return decoder.decode(z[None], geom, b=b[None], spacing_zyx=seq["spacing_star"])["phys_fields"][0].float()

    def history(start, empty=False):
        d = {k: seq[k][start:start+4] for k in ("z_clean", "b", "time_physical_s")}
        d["conditions"] = conditions(seq, empty)
        return d

    predictions, costs = {}, {}
    for name, net in {"G13": base, "alpha1": base, "delta_z": base, **arms}.items():
        opts = {"increment_factor": 1.} if name == "alpha1" else {"baseline": True} if name == "delta_z" else {}
        synchronize(device)
        begin = perf_counter()
        zh, bh = forecast_latents(net, history(0, name == "h2_empty"), 0, 4, max(LEADS), device, **opts)
        predictions[name] = {h: (zh[h-1], bh[h-1], decode(zh[h-1], bh[h-1])) for h in LEADS}
        synchronize(device)
        costs[name] = perf_counter() - begin

    # Only these offline diagnostics use later observations. All candidate free rollouts already exist.
    indices = [origin-1, origin, *(origin+h for h in LEADS)]
    observations = cache.targets_si(seq, dataset, frame_indices=indices)
    prev, last, *truths = torch.as_tensor(observations, device=device).double().unbind(0)
    results = []
    for h, truth in zip(LEADS, truths, strict=True):
        ti = origin + h
        z_true = torch.as_tensor(seq["z_clean"][ti], device=device)
        b_true = torch.as_tensor(seq["b"][ti], device=device)
        z_hat, b_hat, field = predictions["G13"][h]
        refreshed = history(ti-4)
        z1, b1 = forecast_latents(base, refreshed, 0, 4, 1, device)
        fields = {k: bylead[h][2] for k, bylead in predictions.items()}
        fields.update(persistence=last, si_linear=last+h*(last-prev), si_damped=last+((1-.75**h)/.25)*(last-prev))
        metrics = lambda x: score(x, truth, mask.flatten(), layers, faces)
        scores = {k: metrics(v) for k,v in fields.items()}
        cross = {"pred_z_pred_b": scores["G13"], "true_z_pred_b": metrics(decode(z_true, b_hat)),
                 "pred_z_true_b": metrics(decode(z_hat, b_true)), "true_z_true_b": metrics(decode(z_true, b_true))}
        archived = old[seq["trajectory_id"], origin, h]
        check = {}
        for name, key in (("G13","G9_alpha075"), ("alpha1","G9_alpha1"), ("delta_z","delta_z"),
                          ("persistence","persistence"), ("si_linear","si_linear"), ("si_damped","si_damped")):
            errors = {}
            for metric in ("velocity_m_s","pressure_pa","shell_velocity_m_s"):
                reference = archived["scores"][key][metric]
                np.testing.assert_allclose(scores[name][metric], reference, rtol=2e-6, atol=1e-8)
                errors[metric] = abs(scores[name][metric] - reference)
            check[name] = errors
        results.append({"horizon": h, "target_step": int(seq["step_indices"][ti]), "operational_scores": scores,
                        "offline_cross_decode": cross, "offline_refreshed_one_step": metrics(decode(z1[0], b1[0])),
                        "refreshed_history_solver_steps": seq["step_indices"][ti-4:ti], "g13_replay_abs_diff": check})
    return {"ancestor": seq["ancestor_id"], "origin_step": seq["step_indices"][origin],
            "forecast_history_solver_steps": seq["step_indices"][:4], "endpoints": results,
            "latents_and_two_endpoint_decodes_seconds": costs}


def run(archive, device):
    g13 = archive / "g13_forecast_lock"
    lock = read_json(g13/"lock.json")
    reference = read_json(g13/"comparison.json")
    split_ref = reference["inputs"]["split"]
    split = checked_path(split_ref["path"], split_ref["sha256"])
    dataset = Path(read_json(split)["dataset_dir"])
    manifest = checked_path(lock["cache_manifest"]["path"], lock["cache_manifest"]["sha256"])
    cache = load_latent_cache(manifest, source_dir=dataset)
    source = {(r["split"], r["trajectory_id"]): r["ancestor_id"] for r in cache.segments}
    if (set(source) != {*(("train", c) for c in TRAIN), *(("val", c) for c in DEV)}
            or len(set(source.values())) != 4 or cache.downstream_split_sha256 != sha256_file(split)):
        raise ValueError("expected exactly the four independent G13 training/development trajectories")
    path = checked_path(g13/"bundle/forecaster.pt", lock["bundle_sha256"]["bundle/forecaster.pt"])
    base, meta = load_forecaster(path, device=device)
    if meta["cache_manifest_sha256"] != sha256_file(manifest) or base.increment_factor != .75:
        raise ValueError("G13 forecaster/cache mismatch")
    base.eval()
    decoder = cache.load_model(device).eval().requires_grad_(False)
    train_sequences = list(cache.sequences("train"))
    arms, training, gradients = train_arms(base, train_sequences, device)
    examples = [{"case": s["trajectory_id"], "ancestor": s["ancestor_id"], "steps": s["step_indices"][:8]}
                for s in train_sequences]
    del train_sequences
    old = {(r["case"],r["issue"],r["lead"]):r for r in reference["rows"]}
    dev = {s["trajectory_id"]: score_case(base, arms, decoder, cache, s, dataset, device, old) for s in cache.sequences("val")}
    wall = archive / "g14_wall_gradient"
    protocol = read_json(wall/"protocol.json")
    if set(protocol["train_cases"]) != TRAIN or set(protocol["dev_cases"]) != DEV:
        raise ValueError("G14 supervised wall trial uses a different split")
    wall_runs = {}
    for sub in (wall, wall/"repeat"):
        scores = read_json(sub/"validation.json")
        if set(scores["summary"]) != DEV or not scores["rows"] or sha256_file(sub/"protocol.json") != scores["protocol_sha256"]:
            raise ValueError("invalid G14 paired wall trial evidence")
        wall_runs[sub.name] = {"archive": str(sub), "training_sha256": sha256_file(sub/"training.json"),
                               "validation_sha256": sha256_file(sub/"validation.json")}
    return {"scope": "one training update per ablation and one development origin per case; verification only",
            "training": training, "train_windows": examples, "first_prediction_gradient_from_second_step_only": gradients,
            "development": dev, "archived_paired_wall_supervision": wall_runs, "split_sha256": sha256_file(split),
            "locked_model_sha256": sha256_file(path), "cache_manifest_sha256": sha256_file(manifest),
            "script_sha256": sha256_file(Path(__file__)),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else 0.}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(16)
    torch.manual_seed(42)
    result = run(args.archive_root, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
