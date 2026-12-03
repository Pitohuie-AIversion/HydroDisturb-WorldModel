"""Replay five fixed SI readouts on the two G13 development trajectories."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from flow3d.cli.forecast import forecast_latents
from flow3d.contracts import condition_cadence
from flow3d.data.latent_cache import load_latent_cache
from flow3d.physics.readout import mix_si_linear
from flow3d.physics.wall_layers import fluid_layer_faces, velocity_jump
from flow3d.training.forecast import load_forecaster
from stage1.io.manifest import sha256_file

CASES = ("re40k_wm_50steps", "re500k_wm_50steps")
LEADS = (10, 20)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
HISTORY = 4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_path(path, digest):
    path = Path(path)
    if sha256_file(path) != digest:
        raise ValueError(f"archive digest mismatch: {path}")
    return path


def score(prediction, target, fluid, layers, faces):
    error = (prediction.double() - target.double()).flatten(1)
    squared = error.square()
    speed_sq = squared[:3].sum(0)
    first_face, second_face = (velocity_jump(error[:3], face) for face in faces)
    return {
        "velocity_m_s": speed_sq[fluid].mean().sqrt().item(),
        "pressure_pa": squared[3, fluid].mean().sqrt().item(),
        "shell_velocity_m_s": speed_sq[layers[0]].mean().sqrt().item(),
        "second_shell_velocity_m_s": speed_sq[layers[1]].mean().sqrt().item(),
        "interface_jump_m_s": first_face.square().sum(0).mean().sqrt().item(),
        "second_to_third_jump_m_s": second_face.square().sum(0).mean().sqrt().item(),
    }


def summarize(rows):
    means = {}
    for case in CASES:
        by_lead = {}
        for lead in LEADS:
            selected = [r for r in rows if r["case"] == case and r["lead"] == lead]
            if [r["issue"] for r in selected] != list(range(HISTORY - 1, 50 - lead)):
                raise ValueError(f"incomplete set of development origins for {case} lead {lead}")
            by_lead[lead] = {
                "count": len(selected),
                "methods": {
                    method: {k: fmean(r["scores"][method][k] for r in selected) for k in metrics}
                    for method, metrics in selected[0]["scores"].items()
                },
            }
        means[case] = by_lead
    return means


@torch.inference_mode()
def evaluate(g13_dir, device):
    lock = read_json(g13_dir / "lock.json")
    if tuple(lock["development_ancestors"]) != CASES:
        raise ValueError("expected the two original G13 development ancestors")
    reference_file = g13_dir / "comparison.json"
    reference = read_json(reference_file)
    split_ref = reference["inputs"]["split"]
    split = checked_path(split_ref["path"], split_ref["sha256"])
    dataset = Path(read_json(split)["dataset_dir"])
    manifest = checked_path(lock["cache_manifest"]["path"], lock["cache_manifest"]["sha256"])
    cache = load_latent_cache(manifest, source_dir=dataset)
    if cache.downstream_split_sha256 != sha256_file(split) or cache.weight_source != "ema":
        raise ValueError("development cache differs from G13")
    val_cases = sorted(row["trajectory_id"] for row in cache.segments if row["split"] == "val")
    if val_cases != sorted(CASES) or any(row["split"] == "test" for row in cache.segments):
        raise ValueError("expected only the original train/development cache")
    decoder = cache.load_model(device).eval()
    model_path = checked_path(g13_dir / "bundle/forecaster.pt", lock["bundle_sha256"]["bundle/forecaster.pt"])
    model, metadata = load_forecaster(model_path, device=device)
    model.eval()
    if (metadata["cache_manifest_sha256"] != sha256_file(manifest)
            or model.increment_factor != 0.75 or model.history_length != HISTORY):
        raise ValueError("expected locked G13 model, A854 cache and four-frame history")
    archive = {(r["case"], r["issue"], r["lead"]): r for r in reference["rows"]}
    if len(archive) != len(reference["rows"]):
        raise ValueError("duplicate development reference origin")
    archive_deltas = {}
    origins, provenance = [], {}
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        fields = cache.targets_si(seq, dataset)
        steps = seq["step_indices"]
        dt_s = condition_cadence(seq["conditions"], "dt_phys_s", required=True)
        dt_ctu = condition_cadence(seq["conditions"], "dt_ctu", required=True)
        if len(steps) != len(fields) or len(steps) != 50 or not np.all(np.diff(steps) == 1):
            raise ValueError("expected 50 consecutive development frames")
        np.testing.assert_allclose(np.diff(seq["time_physical_s"]), dt_s, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(np.diff(seq["time_nondim_ctu"]), dt_ctu, rtol=1e-4, atol=1e-5)
        geometry = torch.as_tensor(seq["geometry"], device=device)[None]
        mask = geometry[0, 0] > 0.5
        layers, faces = fluid_layer_faces(seq["geometry"][0], 3)
        layers = [torch.as_tensor(ids, device=device) for ids in layers]
        faces = [tuple(torch.as_tensor(ids, device=device) for ids in face) for face in faces]
        provenance[case] = {"ancestor": seq["ancestor_id"], "sha256": cache.split_identity["files"][seq["file_name"]],
                            "dt_s": dt_s, "dt_ctu": dt_ctu}
        for issue in range(HISTORY - 1, len(steps) - min(LEADS)):
            start = issue - HISTORY + 1
            leads = [lead for lead in LEADS if issue + lead < len(steps)]
            history = {key: seq[key][start:issue + 1] for key in ("z_clean", "b", "time_physical_s")}
            history["conditions"] = seq["conditions"]
            zs, bs = forecast_latents(model, history, 0, HISTORY, max(leads), device)
            previous = torch.as_tensor(fields[issue - 1], device=device)
            latest = torch.as_tensor(fields[issue], device=device)
            for lead in leads:
                target_index = issue + lead
                direct = decoder.decode(zs[lead - 1:lead], geometry, b=bs[lead - 1:lead],
                                        spacing_zyx=seq["spacing_star"])["phys_fields"][0].float()
                target = torch.as_tensor(fields[target_index], device=device)
                scores = {"persistence": score(latest, target, mask.flatten(), layers, faces)}
                for w in WEIGHTS:
                    field = mix_si_linear(direct, previous, latest, elapsed_over_last_dt=float(lead),
                                          model_weight=w, fluid_mask=mask)
                    scores[str(w)] = score(field, target, mask.flatten(), layers, faces)
                old = archive[case, issue, lead]
                if ((old["ancestor"], old["solver_origin"], old["target_step"])
                        != (seq["ancestor_id"], steps[issue], steps[target_index])):
                    raise ValueError("misaligned G13 reference")
                for method, old_name in (("persistence", "persistence"), ("0.0", "si_linear"), ("1.0", "G9_alpha075")):
                    for key, expected in old["scores"][old_name].items():
                        if key not in scores[method]:
                            continue
                        actual = scores[method][key]
                        # G13 archived its SI extrapolator in float64; deployment writes float32 fields.
                        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-8,
                                                   err_msg=f"{case}/{issue}/{lead}/{method}/{key}")
                        delta = archive_deltas.setdefault(method, {})
                        delta[key] = max(delta.get(key, 0.0), abs(actual - expected))
                origins.append({"case": case, "issue": issue, "start": start, "origin_step": steps[issue],
                                "target_step": steps[target_index], "lead": lead, "lead_s": lead * dt_s,
                                "lead_ctu": lead * dt_ctu, "scores": scores})
        del fields
        print(f"{case}: completed all H10 and H20 origins", flush=True)
    if len(origins) != len(archive) or len({v["ancestor"] for v in provenance.values()}) != len(CASES):
        raise ValueError("mismatched development cohort")
    return {
        "scope": "two original development ancestors, overlapping origins, fixed weights, no fitting or selection",
        "weights": WEIGHTS, "history_length": HISTORY, "g13_lock_sha256": sha256_file(g13_dir / "lock.json"),
        "model_sha256": sha256_file(model_path), "cache_manifest_sha256": sha256_file(manifest),
        "split_sha256": sha256_file(split), "reference_sha256": sha256_file(reference_file),
        "script_sha256": sha256_file(Path(__file__)), "sources": provenance,
        "summary": summarize(origins), "endpoint_max_abs_diff": archive_deltas, "rows": origins,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g13-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(16)
    result = evaluate(args.g13_dir, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
