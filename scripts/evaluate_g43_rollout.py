"""Evaluate the registered G43 forecasters on the six development windows, in native SI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g21_stage2 import scores
from scripts.evaluate_g26_long_rollout import inputs as archived_re500k_inputs

from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import (
    convert_h5_6channel_to_field_and_geometry,
    denormalize_star_to_si,
)
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file

PROJECT = _PROJECT_ROOT
DEFAULT = PROJECT / "configs/flow3d/g43_rollout_design.yaml"
DEVICE = torch.device("cuda")
PROBE = (1, 32, 48, 67)
TEACHER = "teacher_H100"


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".npz":
        with temp.open("wb") as out:
            np.savez(out, **data)
    else:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def frame(h5, step, geom):
    if h5["step_indices"][step - 1] != step:
        raise ValueError("non-native CFD step")
    star, geometry = convert_h5_6channel_to_field_and_geometry(h5["flow_fields"][step - 1], sdf_clip=8.0)
    np.testing.assert_array_equal(geom, geometry)
    field = denormalize_star_to_si(
        star, h5.attrs["u0_m_s"], h5.attrs["density_kg_m3"], h5.attrs.get("p_inf_pa", 0.0)
    )
    field[:, geom[0] < 0.5] = 0.0
    return field


def true_scales(path, h5, geom, origins, contract):
    # Identical conversion and FP32 serialization to the codec's native b targets.
    stat = os.stat(h5.filename)
    key = [str(h5.filename), stat.st_mtime_ns, stat.st_size, digest(geom)]
    required = sorted({s for issue in origins for s in range(issue, issue + 101)})
    if path.exists():
        previous = read(path)
        if previous["key"] != key or previous["steps"] != required:
            raise ValueError("cached development sigma binding differs")
        return dict(zip(required, previous["sigma"], strict=True))
    normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    values = [float(normalizer.fit_frame(frame(h5, step, geom), geom[0]).as_array()[4]) for step in required]
    save(path, {"key": key, "steps": required, "sigma": values})
    return dict(zip(required, values, strict=True))


def rollout(model, hz, hb, conditions, origin_time, horizon, seed):
    cap = (hz.new_tensor([conditions["dt_ctu"]])[:, None] * torch.arange(-2, 2, device=DEVICE))[..., None]
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    hook = None
    try:
        for lead in range(1, horizon + 1):
            if lead == 3 and getattr(model, "history_clock_cap", None) is None:
                hook = model.history_clock.register_forward_pre_hook(lambda _module, _args: (cap,))
            ctx = model.context(hz, hb, [conditions], [origin_time], lead)
            # G41 training used the secant, while G42/G43 deployment disables it in every Euler call.
            ctx = ctx._replace(last_increment=torch.zeros_like(ctx.last_increment))
            noise = torch.randn(ctx.last.shape[1:], dtype=ctx.last.dtype, device=DEVICE, generator=rng)
            z = model.integrate(ctx, ctx.last + model.source_sigma * noise[None])
            b = ctx.next_b
            hz = torch.cat((hz[:, 1:], z[:, None]), 1)
            hb = torch.cat((hb[:, 1:], b[:, None]), 1)
            yield lead, z, b
    finally:
        if hook is not None:
            hook.remove()


def kinetic(field, mask):
    return float(0.5 * np.square(field[:3, mask], dtype=np.float64).sum(axis=0).mean())


def inspect(
    arm, case, issue, folder, model, codec, contract, geom, binding, h5, sigmas, cfg, archive, identity
):
    dev = cfg["development"]
    cond = binding["conditions"]
    leads = sorted({*dev["native_leads"], dev["equal_physical_lead"][case + "_steps"]})
    labels = {str(h): h for h in leads} | {TEACHER: 100}
    seeds = range(dev["fm_member_seeds_inclusive"][0], dev["fm_member_seeds_inclusive"][1] + 1)
    assert len(seeds) == 16 and (not cond["action_schedule"]) and model.ode_steps == 4
    mask = geom[0] > 0.5
    shell = first_fluid_shell_mask(geom[0])
    wall = prepare_cylinder_wall(*geom, binding["spacing_m"], cond["diameter_m"])
    geo = torch.as_tensor(geom[None], device=DEVICE)
    issue_time = float(h5["time_physical_s"][issue - 1])
    teacher_time = float(h5["time_physical_s"][issue + 98])
    old = read(archive / f"g41_full_trajectory/paired/evaluation/update270/{case}/issue{issue}.json")
    cache = (
        archive
        / "g41_full_trajectory/paired/development_latents"
        / identity["codec_sha256"]
        / f"{case}_{issue}.npz"
    )
    assert sha256_file(cache) == old["history_cache_sha256"]
    history = [frame(h5, s, geom) for s in range(issue - 3, issue + 1)]
    with np.load(cache, allow_pickle=False) as saved:
        assert saved["codec"].item() == identity["codec_sha256"] and saved["geometry_sha"].item() == digest(
            geom
        )
        assert saved["input_sha"].tolist() == [digest(v) for v in history]
        hz = torch.tensor(saved["z"][None], device=DEVICE)
        hb = torch.tensor(saved["b"][None], device=DEVICE)
    assert sigmas[issue] == hb[0, -1, 4].item()
    target = {h: frame(h5, issue + h, geom) for h in leads}
    assert digest(target[100]) == old["target_sha256"]
    recent = [frame(h5, s, geom) for s in range(issue + 96, issue + 100)]
    teacher = {"fields": recent.copy(), "geometry": geom}
    encode_history(codec, contract, teacher, DEVICE)
    tz = teacher["z_clean"][None]
    tb = torch.as_tensor(teacher["b"][None], device=DEVICE)
    assert teacher_time > issue_time and sigmas[issue + 99] == tb[0, -1, 4].item()
    exact_z, exact_b, metrics, truth_sha = {}, {}, {}, {}
    energy = {}
    field_totals = {}
    ends = {}
    shape = tuple(hz.shape[2:])

    def decode(z, b):
        return codec.decode(z, geo, b=b, spacing_zyx=binding["spacing_star"])["phys_fields"][0]

    def measure(f, h):
        return scores(f, target[h], geom[0], shell, wall)

    for h in leads:
        observation = {"fields": [target[h]], "geometry": geom}
        encode_history(codec, contract, observation, DEVICE)
        exact_z[h] = observation["z_clean"][0].cpu().numpy()
        exact_b[h] = np.asarray(observation["b"])[0]
        assert exact_b[h][4] == sigmas[issue + h]
        truth_sha[str(h)] = digest(target[h])
    for label, h in labels.items():
        start, previous = (recent[-1], recent[-2]) if label == TEACHER else (history[-1], history[-2])
        factor = 2 * (1 - 0.5 ** (1 if label == TEACHER else h))
        damped = start.astype(np.float64) + factor * np.subtract(start, previous, dtype=np.float64)
        oracle = (
            decode(
                torch.as_tensor(exact_z[h][None], device=DEVICE),
                torch.as_tensor(exact_b[h][None], device=DEVICE),
            )
            .cpu()
            .numpy()
        )
        metrics[label] = {
            "hold": measure(start, h),
            "damped": measure(damped, h),
            "same_frame": measure(oracle, h),
        }
        energy[label] = {
            "truth": kinetic(target[h], mask),
            "hold": kinetic(start, mask),
            "damped": kinetic(damped, mask),
            "same_frame": kinetic(oracle, mask),
        }
        field_totals[label] = torch.zeros((4, *geom.shape[1:]), device=DEVICE, dtype=torch.float64)
        ends["z" + label] = np.empty((len(seeds), *shape), dtype=np.float32)
        ends["b" + label] = np.empty((len(seeds), 6), dtype=np.float32)

    probe = torch.empty((len(seeds), 100), dtype=hz.dtype, device=DEVICE)
    predicted_sigmas = torch.empty_like(probe)
    # The historical parent uses exactly the archived member forecast waveforms; five
    # calibrated readouts per member below must reproduce their single-voxel values.
    if arm == "parent":
        wave_path = archive / "g42_representation_dynamics_paired/eval" / f"phase_g41_fm_{case}_{issue}.npz"
        with np.load(wave_path) as saved:
            assert saved["seeds"].tolist() == list(seeds)
            probe.copy_(torch.as_tensor(saved["v_m_s"], device=DEVICE))
    for i, seed in enumerate(seeds):

        def endpoint(label, z, b, f, member_index):
            field_totals[label].add_(f)
            ends["z" + label][member_index] = z[0].cpu().numpy()
            ends["b" + label][member_index] = b[0].cpu().numpy()
            if member_index == 0:
                field = f.cpu().numpy()
                metrics[label]["single"] = measure(field, labels[label])
                energy[label]["single"] = kinetic(field, mask)

        for h, z, b in rollout(model, hz, hb, cond, issue_time, 100, seed):
            predicted_sigmas[i, h - 1] = b[0, 4]
            if h in leads or arm != "parent":
                f = decode(z, b)
                if arm == "parent":
                    assert torch.equal(probe[i, h - 1], f[PROBE])
                else:
                    probe[i, h - 1] = f[PROBE]
                if h in leads:
                    endpoint(str(h), z, b, f, i)
        for _, z, b in rollout(model, tz, tb, cond, teacher_time, 1, seed):
            endpoint(TEACHER, z, b, decode(z, b), i)
    assert torch.isfinite(probe).all() and torch.isfinite(predicted_sigmas).all()
    seeds_array = np.asarray(seeds)
    sigma = predicted_sigmas.cpu().numpy()
    true_sigma = np.asarray([sigmas[issue + i] for i in range(101)])
    pred_series = np.r_[true_sigma[0], sigma.mean(axis=0, dtype=np.float64)]
    true_fall = np.diff(true_sigma) < 0
    pred_fall = np.diff(pred_series) < 0
    fall_count = int(true_fall.sum())
    fall_correct = int(np.sum(true_fall & pred_fall))
    latent, sigma_scores = {}, {}
    for label, h in labels.items():
        mean_field = (field_totals[label] / len(seeds)).cpu().numpy()
        metrics[label]["forecast"] = measure(mean_field, h)
        energy[label]["forecast"] = kinetic(mean_field, mask)
        mean_z = ends["z" + label].mean(axis=0, dtype=np.float64)
        origin_z = (tz if label == TEACHER else hz)[0, -1].cpu().numpy()
        dzp = (mean_z - origin_z).reshape(-1)
        dzt = (exact_z[h].astype(np.float64) - origin_z).reshape(-1)
        latent[label] = {
            "rms_change_predicted": float(np.sqrt(np.mean(dzp**2))),
            "rms_change_true": float(np.sqrt(np.mean(dzt**2))),
            "rms_error_mean_z": float(np.sqrt(np.mean((dzp - dzt) ** 2))),
            "cosine_increment": float(np.dot(dzp, dzt) / (np.linalg.norm(dzp) * np.linalg.norm(dzt))),
        }
        sigma_pred = float(ends["b" + label][:, 4].mean(dtype=np.float64))
        sigma_scores[label] = {
            "prediction": sigma_pred,
            "truth": float(exact_b[h][4]),
            "relative_error": sigma_pred / float(exact_b[h][4]) - 1.0,
        }
    if arm == "parent":
        assert [digest(z) for z in ends["z100"]] == old["member_z_sha256"]
        calib = read(archive / f"g42_representation_dynamics_paired/audit/calibration_g41_{case}_{issue}.json")[
            "fm"
        ]
        for key, val in metrics["100"]["forecast"].items():
            expected = calib["calibrated"] if key == "pressure_rmse_pa" else old["candidate"][key]
            np.testing.assert_allclose(val, expected, rtol=1e-12, atol=1e-14)
    save(folder / "endpoints.npz", dict(**ends, seeds=seeds_array, target_sha100=truth_sha["100"]))
    save(
        folder / "waveform.npz",
        {
            "seeds": seeds_array,
            "v_m_s": probe.cpu().numpy(),
            "predicted_sigma": sigma,
            "true_sigma": true_sigma,
        },
    )
    row = {
        "arm": arm,
        "case": case,
        "issue": issue,
        "identity": identity,
        "seeds": list(seeds),
        "metrics": metrics,
        "latent": latent,
        "energy_of_field_m2_s2": energy,
        "sigma": sigma_scores,
        "sigma_decrease": {
            "true_falls": fall_count,
            "detected_falls": fall_correct,
            "forecast_falls": int(pred_fall.sum()),
            "native_intervals": 100,
        },
        "history_cache_sha256": old["history_cache_sha256"],
        "target_sha256": truth_sha,
        "waveform_sha256": sha256_file(folder / "waveform.npz"),
        "endpoints_sha256": sha256_file(folder / "endpoints.npz"),
        "h100_member_z_sha256": [digest(z) for z in ends["z100"]],
        "blind_used": False,
    }
    save(folder / "row.json", row)
    return row


def average_dict(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def mean_rms(rows):
    return {k: math.sqrt(math.fsum(r[k] ** 2 for r in rows) / len(rows)) for k in rows[0]}


def summarize(rows):
    table = {}
    for label, methods in rows[0]["metrics"].items():
        table[label] = {method: mean_rms([r["metrics"][label][method] for r in rows]) for method in methods}
    results = {"issues": [r["issue"] for r in rows], "metrics": table}
    for name in ("latent", "sigma", "energy_of_field_m2_s2"):
        results[name] = {label: average_dict([r[name][label] for r in rows]) for label in table}
    falls = {k: sum(r["sigma_decrease"][k] for r in rows) for k in rows[0]["sigma_decrease"]}
    falls["recall"] = falls["detected_falls"] / falls["true_falls"] if falls["true_falls"] else None
    results["sigma_decrease"] = falls
    return results


@torch.inference_mode()
def run(arm, config_path, folder):
    cfg = yaml.safe_load(config_path.read_bytes())
    paths = {}
    for key in ("codec", "pressure_head", "forecaster", "calibrated_pressure_archive"):
        s = cfg["sources"][key]
        paths[key] = resolve_repo_path(s["path"])
        assert sha256_file(paths[key]) == s["sha256"]
    archive = paths["codec"].parents[3]
    data = resolve_repo_path(cfg["sources"]["re3m_full_h5"]["path"]).parent
    flags = read(archive / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(archive / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    update = 270 if arm == "parent" else 810 if arm in ("C_K2", "C_K4") else 540
    model_path = (
        paths["forecaster"] if arm == "parent" else folder / "train" / arm / f"update{update}" / "forecaster.pt"
    )
    receipt = read(model_path.with_name("training_summary.json"))
    model, meta = load_flow_matching(model_path, DEVICE)
    assert meta["optimizer_updates"] == update and meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    assert receipt["checkpoint_sha256"] == sha256_file(model_path)
    model.eval().requires_grad_(False)
    p = CheckpointManager(paths["codec"].parent).verify_checkpoint(
        paths["codec"], expected_sha256=cfg["sources"]["codec"]["sha256"]
    )
    codec = _model_from_payload(p, DEVICE)
    codec.head.p_proj.load_state_dict(torch.load(paths["pressure_head"], weights_only=True, map_location="cpu"))
    ident = {
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "updates": update,
        "config_sha256": sha256_file(config_path),
        "codec_sha256": cfg["sources"]["codec"]["sha256"],
        "pressure_head_sha256": cfg["sources"]["pressure_head"]["sha256"],
        "source_sha256": sha256_file(__file__),
    }
    origins = cfg["development"]["origins"]
    assert origins == {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
    cases = {}
    for case, issues in origins.items():
        if case == "re500k":
            _, _, fields, geom, binding = archived_re500k_inputs(archive)
            del fields
        else:
            frozen = archive / "g37_speed_scale/cases_truth" / case
            binding = read(frozen / "manifest.json")
            geom = np.load(frozen / "geometry.npy")
            assert binding["geometry_sha256"] == digest(geom)
        rows = []
        with h5py.File(data / f"{case}_wm_full_trajectory.h5", "r") as h5:
            sigmas = true_scales(folder / "eval/truth" / f"{case}_sigma.json", h5, geom, issues, p["contract"])
            for issue in issues:
                out = folder / "eval" / arm / case / f"issue{issue}"
                if (out / "row.json").exists():
                    row = read(out / "row.json")
                    assert row["identity"] == ident
                    assert row["endpoints_sha256"] == sha256_file(out / "endpoints.npz")
                    assert row["waveform_sha256"] == sha256_file(out / "waveform.npz")
                else:
                    began = time.monotonic()
                    row = inspect(
                        arm,
                        case,
                        issue,
                        out,
                        model,
                        codec,
                        p["contract"],
                        geom,
                        binding,
                        h5,
                        sigmas,
                        cfg,
                        archive,
                        ident,
                    )
                    print(
                        arm,
                        case,
                        issue,
                        round(time.monotonic() - began, 1),
                        row["metrics"]["100"]["forecast"],
                        flush=True,
                    )
                rows.append(row)
        cases[case] = summarize(rows)
    save(
        folder / "eval" / arm / "summary.json",
        {"arm": arm, "identity": ident, "cases": cases, "blind_used": False},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("parent", "A", "B", "C", "C_K2", "C_K4"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    default_folder = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model")) / "g43_rollout_design"
    parser.add_argument("--folder", type=Path, default=default_folder)
    args = parser.parse_args()
    run(args.arm, args.config, args.folder)
