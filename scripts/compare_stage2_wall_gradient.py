"""Replay the G11 continuation and test an additional signed cross-layer velocity loss.

Requires the existing G10/G11 training archives and their referenced A854 cache.
Example: python scripts/compare_stage2_wall_gradient.py --archive-root /path/to/model --output /path/to/results
"""

import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from flow3d.cli.forecast import forecast_latents
from flow3d.physics import wall_layers
from flow3d.physics.wall_layers import fluid_layer_faces, velocity_jump
from flow3d.training.forecast import load_forecaster, save_forecaster
from stage1.io.manifest import sha256_file


DEVICE = torch.device("cuda:0")
WEIGHT = 0.1
LEADS = (10, 20)
CASES = ("re40k_wm_50steps", "re500k_wm_50steps")
ARMS = ("wall", "wall_jump")


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def training_targets(cache, rows, source):
    """Keep compact face targets in memory; decode only on sparse auxiliary steps."""
    for row in rows:
        cells, faces = fluid_layer_faces(row["geometry"][0], 2)
        np.testing.assert_array_equal(cells[0], row["shell_index"].numpy())
        row["geo"] = torch.from_numpy(row["geometry"]).to(DEVICE)
        row["indices_gpu"] = row["shell_index"].to(DEVICE)
        row["jump_faces"] = tuple(torch.from_numpy(idx).to(DEVICE) for idx in faces[0])
        observed = cache.targets_si(row, source)
        velocity = observed[:, :3].reshape(len(observed), 3, -1)
        target = np.ascontiguousarray(velocity_jump(velocity, faces[0]))
        assert np.isfinite(target).all()
        row["jump_target"] = torch.from_numpy(target)


def sparse_objectives(decoder, z, stats, selected, rows, sigma, with_jump):
    geometry = torch.stack([rows[s]["geo"] for s, _ in selected])
    spacing = rows[selected[0][0]]["spacing_star"]
    assert all(np.array_equal(spacing, rows[s]["spacing_star"]) for s, _ in selected)
    decoded = decoder.decode(z, b=stats, geometry=geometry, spacing_zyx=spacing)["phys_fields"]
    shells, jumps = [], []
    for item, (seq, start) in enumerate(selected):
        row = rows[seq]
        target_step = start + 4 + 2 - 1
        velocity = decoded[item, :3].flatten(1).float()
        target = row["wall_si"][target_step].to(DEVICE)
        error = velocity.index_select(1, row["indices_gpu"]) - target
        shells.append(error.square().sum(0).mean() / sigma[item].square())
        if with_jump:
            diff = velocity_jump(velocity, row["jump_faces"]) - row["jump_target"][target_step].to(DEVICE)
            jumps.append(diff.square().sum(0).mean() / sigma[item].square())
    shell_loss = torch.stack(shells).mean()
    return shell_loss, torch.stack(jumps).mean() if jumps else None


def train_pair(g11, base, cache, rows, windows, info, output):
    data = [(torch.from_numpy(r["z_clean"]), torch.from_numpy(r["b"])) for r in rows]
    reference = g11.g9.load(g11.ROOT / "stage2/wall/training_state.pt")
    reference_draws = reference["epoch_draws"][-g11.EPOCHS:]
    assert (g11.LENGTH, g11.HORIZON, g11.BATCH, g11.INTERVAL, g11.WALL_WEIGHT) == (4, 2, 2, 4, WEIGHT)
    reports = {}
    for arm in ARMS:
        net, meta = load_forecaster(g11.PARENT / "forecaster.pt", device=DEVICE)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-3)
        decoder = cache.load_model(DEVICE).eval().requires_grad_(False)
        sampler = torch.Generator()
        g11.ready_to_train(net, opt, base, sampler)
        local, auxiliary = 0, []
        torch.cuda.reset_peak_memory_stats()
        for reference_epoch in reference_draws:
            draws = list(g11.g10.epoch_batches(windows, sampler))
            assert g11.g9.digest(draws) == reference_epoch["batch_order_suffix_sha256"]
            for (selected, active), checks in zip(draws, reference_epoch["checks"], strict=True):
                local += 1
                z = torch.stack([data[s][0][i:i+6] for s, i in selected]).to(DEVICE)
                b = torch.stack([data[s][1][i:i+6] for s, i in selected]).to(DEVICE)
                issue = [float(rows[s]["time_physical_s"][i+3]) for s, i in selected]
                suffix = slice(4-active, 4)
                noise = 0.01 * torch.randn_like(z[:, suffix])
                assert g11.g9.tensor_hash(noise) == checks["noise_sha256"]
                pred, stats = net(z[:, suffix]+noise, b[:, suffix], [rows[s]["conditions"] for s, _ in selected],
                                  issue, 2, mixed_precision=True)
                if local == 1:
                    assert [g11.g9.tensor_hash(t) for t in (pred, stats)] == reference_epoch["first_predictions_sha256"]
                su, sp = b[:, 3, 4:6].clamp_min(1e-6).unbind(-1)
                scale = torch.stack((su, su, su, sp, su, sp), dim=-1)
                total = F.mse_loss(pred, z[:, 4:]) + ((stats-b[:, 4:])/scale[:, None]).square().mean()
                opt.zero_grad(set_to_none=True)
                if (local-1) % g11.INTERVAL == 0:
                    z_last, b_last = pred[:, -1], stats[:, -1]
                    z_last.retain_grad()
                    b_last.retain_grad()
                    shell, jump = sparse_objectives(decoder, z_last, b_last, selected, rows, su, arm=="wall_jump")
                    total = total + WEIGHT * shell
                    record = {"update": local, "shell": float(shell.detach())}
                    if local == 1:
                        shell_grad, = torch.autograd.grad(WEIGHT*shell, net.dynamics.latent_rate[-1].weight, retain_graph=True)
                        record["shell_stage2_weight_grad_norm"] = float(shell_grad.norm())
                        z_last.grad = b_last.grad = None
                    if jump is not None:
                        total = total + WEIGHT * jump
                        record["jump"] = float(jump.detach())
                        if local == 1:
                            grad, = torch.autograd.grad(WEIGHT*jump, net.dynamics.latent_rate[-1].weight, retain_graph=True)
                            record["jump_stage2_weight_grad_norm"] = float(grad.norm())
                            assert np.isfinite(record["jump_stage2_weight_grad_norm"]) and record["jump_stage2_weight_grad_norm"] > 0
                    auxiliary.append(record)
                total.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        assert local == info["additional_updates"] == 86 and len(auxiliary) == 22
        assert all(int(v["step"]) == base["updates"]+local for v in opt.state_dict()["state"].values())
        assert not any(p.grad is not None for p in decoder.parameters())
        matched = g11.g9.compare_nested(net.state_dict(), reference["model"])
        delta_from_archive = max(float((t.detach().cpu()-reference["model"][k]).abs().max())
                                 for k, t in net.state_dict().items())
        if arm == "wall_jump":
            assert not matched
        state = {"forecaster": net.state_dict(), "optimizer": opt.state_dict(), "updates": base["updates"]+local,
                 "sampler_rng": sampler.get_state(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
        tmp = output / f"{arm}_state.pt.tmp"
        torch.save(state, tmp)
        tmp.replace(output / f"{arm}_state.pt")
        assert torch.equal(state["sampler_rng"], reference["sampler_rng"])
        assert torch.equal(state["cuda_rng"], reference["cuda_rng"]) and torch.equal(state["cpu_rng"], reference["cpu_rng"])
        weights = output / f"{arm}.pt"
        save_forecaster(net.eval(), weights, metadata={**meta, "run": "g14_wall_gradient", "arm": arm,
                        "shell_weight": WEIGHT, "jump_weight": WEIGHT if arm=="wall_jump" else 0.,
                        "updates": state["updates"], "parent_weights_sha256": info["parent_weights_sha256"],
                        "protocol_sha256": sha256_file(output/"protocol.json")})
        replayed, _ = load_forecaster(weights, device=DEVICE)
        assert g11.g9.compare_nested(net.state_dict(), replayed.state_dict())
        reports[arm] = {"sha256": sha256_file(weights), "state_sha256": sha256_file(output / f"{arm}_state.pt"),
                        "updates": local, "auxiliary": auxiliary, "equals_g11_wall": matched, "max_abs_weight_diff_vs_g11_wall": delta_from_archive,
                        "peak_mib": torch.cuda.max_memory_allocated()/2**20}
        print(arm, "complete", local, "updates", flush=True)
    write_json(output/"training.json", reports)


@torch.inference_mode()
def evaluate(g11, cache, source, output):
    g9_score = load_module(g11.G10.parent / "g9_stage1_stage2_continuation/dense/evaluate.py").scores
    archived = g11.g9.read(g11.ROOT / "trained_validation.json")
    reference = {(r["case"], r["issue"], r["lead"]): r["scores"]["wall/direct"] for r in archived["rows"]}
    archived_base = g11.g9.read(g11.ROOT / "readout_validation.json")
    base_scores = {(r["case"], r["issue"], r["lead"]): r["scores"] for r in archived_base["rows"]}
    decoder = cache.load_model(DEVICE).eval()
    nets = {a: load_forecaster(output / f"{a}.pt", device=DEVICE)[0] for a in ARMS}
    # A separately archived weight provides a reference for numerical replay drift on CUDA.
    nets["archived_g11_wall"] = load_forecaster(g11.ROOT / "stage2/wall/forecaster.pt", device=DEVICE)[0]
    results, geometry = [], {}
    maximum_archive_diff = 0.
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        assert case in CASES and case not in geometry
        obs = cache.targets_si(seq, source)
        fmask = seq["geometry"][0] > .5
        layers, faces = fluid_layer_faces(fmask, 3)
        geo = torch.as_tensor(seq["geometry"], device=DEVICE)[None]
        fluid = torch.as_tensor(fmask, device=DEVICE)
        shell = torch.zeros_like(fluid).flatten()
        shell[torch.as_tensor(layers[0], device=DEVICE)] = True
        shell = shell.reshape_as(fluid)
        middle = torch.as_tensor(layers[1], device=DEVICE)
        geometry[case] = {"cells": [len(x) for x in layers], "faces": [len(a) for a, _ in faces],
                          "ancestor": seq["ancestor_id"]}
        face_tensors = [tuple(torch.as_tensor(i, device=DEVICE) for i in pair) for pair in faces]
        for issue in range(3, len(obs)-min(LEADS)):
            leads = [h for h in LEADS if issue+h < len(obs)]
            history = {k: seq[k][issue-3:issue+1] for k in ("z_clean", "b", "time_physical_s")}
            history["conditions"] = seq["conditions"]
            trajectories = {a: forecast_latents(net, history, 0, 4, max(leads), DEVICE) for a, net in nets.items()}
            last = torch.as_tensor(obs[issue], device=DEVICE, dtype=torch.float64)
            delta = last - torch.as_tensor(obs[issue-1], device=DEVICE, dtype=torch.float64)
            for lead in leads:
                ti = issue+lead
                truth = torch.as_tensor(obs[ti], device=DEVICE)
                fields = {"persistence": last, "si_linear": last+lead*delta}
                for arm, (zs, bs) in trajectories.items():
                    fields[arm] = decoder.decode(zs[lead-1:lead], b=bs[lead-1:lead], geometry=geo,
                                                 spacing_zyx=seq["spacing_star"])["phys_fields"][0]
                scores = {}
                for method, field in fields.items():
                    out = g9_score(field, truth, fluid, shell, seq["b"][ti, 4:6])
                    err = (field[:3].double()-truth[:3].double()).flatten(1)
                    out["second_shell_velocity_m_s"] = float(err[:, middle].square().sum(0).mean().sqrt())
                    for label, pair in zip(("interface_jump_m_s", "second_to_third_jump_m_s"), face_tensors, strict=True):
                        out[label] = float(velocity_jump(err, pair).square().sum(0).mean().sqrt())
                    assert all(np.isfinite(list(out.values())))
                    key = (case, issue, lead)
                    if method in ("archived_g11_wall", "si_linear", "persistence"):
                        old = reference[key] if method == "archived_g11_wall" else base_scores[key][method]
                        for name, value in old.items():
                            maximum_archive_diff = max(maximum_archive_diff, abs(out[name]-value))
                            np.testing.assert_allclose(out[name], value, rtol=2e-6, atol=1e-8)
                    scores[method] = out
                records = {"case": case, "issue": issue, "lead": lead, "target_step": int(seq["step_indices"][ti]),
                           "lead_s": float(seq["time_physical_s"][ti]-seq["time_physical_s"][issue]),
                           "lead_ctu": float(seq["time_nondim_ctu"][ti]-seq["time_nondim_ctu"][issue]), "scores": scores}
                results.append(records)
        print(case, "validated", flush=True)
    assert len(geometry) == len({x["ancestor"] for x in geometry.values()}) == 2
    summary = {}
    for case in CASES:
        summary[case] = {}
        for lead in LEADS:
            rows = [r["scores"] for r in results if r["case"] == case and r["lead"] == lead]
            assert len(rows) == 47-lead
            summary[case][lead] = {m: {k: mean(r[m][k] for r in rows) for k in keys} for m, keys in rows[0].items()}
    write_json(output/"validation.json", {"protocol_sha256": sha256_file(output/"protocol.json"), "geometry": geometry,
                                         "max_g11_metric_diff": maximum_archive_diff, "summary": summary, "rows": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    g11 = load_module(args.archive_root.resolve() / "g11_near_wall_readout/train_wall.py")
    torch.set_num_threads(16)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base, cache, rows, windows, info = g11.inputs()
        src = g11.g9.read(g11.ROOT/"protocol.json")["source"]
        source = Path(g11.g9.read(Path(src["split"]["path"]))["dataset_dir"])
        protocol = {"parent_weights": info["parent_weights_sha256"], "parent_state": info["parent_training_state_sha256"],
                    "cache": info["cache_manifest_sha256"], "split": info["downstream_split_sha256"],
                    "script_sha256": sha256_file(Path(__file__)), "layers_sha256": sha256_file(Path(wall_layers.__file__)),
                    "g11_script_sha256": info["script_sha256"], "g11_protocol_sha256": info["protocol_sha256"],
                    "schedule": info["parent_sampler_schedule_sha256"], "train_cases": info["train_cases"],
                    "dev_cases": list(CASES), "leads": list(LEADS), "batch": g11.BATCH, "threads": 16,
                    "temporal_bf16": True, "decoder_precision": "fp32", "updates": info["additional_updates"],
                    "loss": "both arms retain G11 shell MSE; wall_jump adds weighted signed 3-vector SI jump MSE on every first-to-second fluid face, scaled by the same squared issue velocity scale",
                    "jump_weight": WEIGHT, "auxiliary_interval": g11.INTERVAL, "training_lead": g11.HORIZON}
        record = output/"protocol.json"
        if record.exists():
            if json.loads(record.read_text()) != protocol:
                raise ValueError("output belongs to a different protocol; choose a new experiment directory")
        else:
            write_json(record, protocol)
        training_targets(cache, rows, source)
        train_pair(g11, base, cache, rows, windows, info, output)
        evaluate(g11, cache, source, output)


if __name__ == "__main__":
    main()
