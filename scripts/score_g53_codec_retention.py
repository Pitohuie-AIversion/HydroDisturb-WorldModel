"""Measure G53 encoder retention on the two native 149-frame G51 development windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from evaluate_g21_stage2 import scores
from evaluate_g43_rollout import frame, read, save
from evaluate_g52_stage2 import average, energy
from evaluate_stage2_improvements import apply_precision_flags
from flow3d.data.adapters import _grid_spacing
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from score_g43_ensemble import field
from score_g49_spatial_energy import BANDS, Spectrum
from stage1.io.checkpoint import sha256_file


MODELS = Path("/root/autodl-tmp/model")
DATA = Path("/root/autodl-tmp/datasets/world_model")
TRAIN = MODELS / "g53_encoder_pair"
CACHE = MODELS / "g52_stage2_full/cache/manifest.json"
FROZEN_SHA = "7e03256e74f59c4892a4dc57262ee509dd8716be33ad2719175e55412c926e15"
TRAINED_SHA = "8251fd86ec395bca421cafb768f5a6bff1747d73aee82e8ad3d6094a84863a81"
BASELINE = MODELS / "g50_stage1_full3/eval" / TRAINED_SHA
WINDOWS = {"re40k": (753, 901), "re500k": (1053, 1201)}
TERMINAL_WEIGHTS = {"encoder.to_latent.weight", "encoder.to_latent.bias"}


def load_codec(path, base, arm):
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert base["contract"] == payload["contract"]
    initial, current = base["model_state_dict"], payload["model_state_dict"]
    assert initial.keys() == current.keys()
    changed = {k for k, value in current.items() if not torch.equal(value, initial[k])}
    assert changed == (TERMINAL_WEIGHTS if arm == "joint" else set()), (arm, changed)
    return _model_from_payload(payload, "cuda")


def archived_errors(row):
    return {
        "velocity_vector_rmse_m_s": float(np.sqrt(np.sum(row["mse"][:3]))),
        "pressure_rmse_pa": float(np.sqrt(row["mse"][3])),
        "first_shell_velocity_vector_rmse_m_s": float(np.sqrt(row["shell_mse"])),
        "wall_normal_velocity_rmse_m_s": float(np.sqrt(row["wall_mse"])),
    }


def archived_energy(arm):
    return {"kinetic_m2_s2": arm["kinetic_m2_s2"], "fluctuation_m2_s2": arm["fluctuation_m2_s2"],
            "shell_energy_m2_s2": arm["shell_energy_m2_s2"],
            "band_energy_m2_s2": [arm["band_energy_m2_s2"][name] for name in BANDS]}


def ratios(prediction, truth):
    return {"kinetic_m2_s2": prediction["kinetic_m2_s2"] / truth["kinetic_m2_s2"],
            "fluctuation_m2_s2": prediction["fluctuation_m2_s2"] / truth["fluctuation_m2_s2"],
            "lambda_le_4_cells": prediction["band_energy_m2_s2"][-1] / truth["band_energy_m2_s2"][-1]}


def pooled_errors(rows):
    return {k: float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in rows[0]}


def close_energy(computed, reference):
    for name in reference:
        # High-wavenumber bins can be smaller than one double precision summation ULP.
        np.testing.assert_allclose(computed[name], reference[name], rtol=2e-6, atol=2e-14, err_msg=name)


def original_snapshots(case):
    start, end = WINDOWS[case]
    score = read(BASELINE / "energy" / f"case_{case}.json")
    assert score["steps"] == [start, end] and score["frames"] == end - start + 1 == 149
    original = read(BASELINE / "development/g50" / f"{case}_per_frame.json")
    assert [r["step"] for r in original] == list(range(start, end + 1))
    truth = archived_energy(score["arms"]["cfd"])
    rec = archived_energy(score["arms"]["g50"])
    with np.load(BASELINE / "energy" / f"per_frame_{case}.npz") as data:
        assert data["steps"].tolist() == list(range(start, end + 1))
        energies = {k: data[k] for k in data.files if k.startswith(("cfd__", "g50__"))}
    frozen = {"rmse_si": pooled_errors([archived_errors(r) for r in original]),
              "energy": rec, "energy_ratios_to_cfd": ratios(rec, truth)}
    return score, original, energies, truth, frozen


def reference_energy(energies, tag, idx):
    return {
        "kinetic_m2_s2": float(energies[tag + "__kinetic_by_component_m2_s2"][idx].sum()),
        "fluctuation_m2_s2": float(energies[tag + "__fluctuation_by_component_m2_s2"][idx].sum()),
        "shell_energy_m2_s2": energies[tag + "__shell_energy_m2_s2"][idx],
        "band_energy_m2_s2": energies[tag + "__band_energy_m2_s2"][idx],
    }


@torch.inference_mode()
def measure(case, codec, norm, arm, out, identity):
    start, end = WINDOWS[case]
    steps = [start, (start + end) // 2, end] if arm == "frozen" else range(start, end + 1)
    archived, old_rows, archived_values, truth, frozen = original_snapshots(case)
    rows = []
    with h5py.File(DATA / f"{case}_wm_full_trajectory.h5", "r") as raw, ThreadPoolExecutor(1) as io:
        _, geom = field(raw, start)
        diameter = float(raw.attrs["cylinder_diameter_m"])
        spacing = np.asarray(_grid_spacing(raw, raw["flow_fields"].shape, diameter))
        np.testing.assert_allclose(spacing, archived["spacing_zyx_m"])
        spacing_star = (spacing / diameter).tolist()
        geometry = torch.as_tensor(geom[None], device="cuda")
        mask = geometry[0, 0] > .5
        shell = first_fluid_shell_mask(geom[0])
        wall = prepare_cylinder_wall(*geom, spacing, diameter)
        assert not wall.reason
        spectrum = Spectrum(mask, spacing)
        np.testing.assert_allclose(spectrum.edges.tolist(), archived["k_edges_rad_m"])

        def prepare(step):
            si = frame(raw, step, geom)
            x, b = norm.normalize_frame(si, geom[0])
            return si, x, b.as_array()

        pending = io.submit(prepare, steps[0])
        for idx, step in enumerate(steps):
            si, x, b = pending.result()
            if idx + 1 < len(steps):
                pending = io.submit(prepare, steps[idx + 1])
            latent = codec.encode(torch.as_tensor(x[None], device="cuda"), geometry).float()
            pred = codec.decode(latent, geometry, b=torch.as_tensor(b[None], device="cuda"),
                                spacing_zyx=spacing_star)["phys_fields"][0]
            errors = scores(pred.cpu().numpy(), si, geom[0], shell, wall)
            measured = energy(pred, mask, spectrum)
            truth_frame = energy(torch.as_tensor(si, device="cuda"), mask, spectrum)
            close_energy(truth_frame, reference_energy(archived_values, "cfd", step - start))
            if arm == "frozen":
                expected = archived_errors(old_rows[step - start])
                for key in expected:
                    np.testing.assert_allclose(errors[key], expected[key], rtol=2e-5, atol=1e-8, err_msg=key)
                close_energy(measured, reference_energy(archived_values, "g50", step - start))
            rows.append({"step": step, "errors": errors, "energy": measured})
            if (idx + 1) % 50 == 0:
                print(arm, case, idx + 1, "/", len(steps), flush=True)
    prediction = average([r["energy"] for r in rows])
    result = frozen if arm == "frozen" else {
        "rmse_si": pooled_errors([r["errors"] for r in rows]), "energy": prediction,
        "energy_ratios_to_cfd": ratios(prediction, truth),
    }
    result.update({"frames": 149, "rescored_steps": list(steps)})
    save(out / arm / f"{case}.json", dict(identity=identity, case=case, arm=arm,
        frozen_archive_sha256=sha256_file(BASELINE / "energy" / f"case_{case}.json"),
        rows=rows, result=result, truth_energy=truth, k_edges_rad_m=archived["k_edges_rad_m"]))
    print(arm, case, result["rmse_si"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=TRAIN)
    parser.add_argument("--frozen-check", action="store_true", help="Check the reference G51 before training finishes.")
    args = parser.parse_args()
    out = args.run / "spatial"
    cache = read(CACHE)
    assert cache["codec_sha256"] == FROZEN_SHA == sha256_file(cache["codec_path"])
    assert cache["trained_checkpoint_sha256"] == TRAINED_SHA
    archived = read(BASELINE / "development/g50/score.json")
    assert not archived["blind_used"] and archived["checkpoint_sha256"] == TRAINED_SHA
    assert cache["codec_precision"] == archived["precision"]
    apply_precision_flags(cache)
    torch.set_num_threads(2)
    base = torch.load(cache["codec_path"], map_location="cpu", mmap=True, weights_only=False)
    contract = base["contract"]
    normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    program_sha = sha256_file(__file__)
    cases = {}
    for arm in ("frozen",) if args.frozen_check else ("frozen", "joint"):
        path = Path(cache["codec_path"]) if args.frozen_check else args.run / arm / "codec.pt"
        model = load_codec(path, base, arm)
        fingerprint = {"program_sha256": program_sha, "base_artifact_sha256": FROZEN_SHA,
                       "state_source_sha256": FROZEN_SHA if arm == "frozen" else sha256_file(path)}
        for case, steps in WINDOWS.items():
            scored = out / arm / f"{case}.json"
            if not scored.exists() or read(scored)["identity"] != fingerprint:
                measure(case, model, normalizer, arm, out, fingerprint)
            item = read(scored)
            row = cases.setdefault(case, {"steps": list(steps), "k_edges_rad_m": item["k_edges_rad_m"],
                                          "truth_energy": item["truth_energy"]})
            row[arm] = item["result"]
        del model
    if not args.frozen_check:
        save(out / "summary.json", dict(cases=cases, complete=True, blind_used=False,
            arms={arm: sha256_file(args.run / arm / "codec.pt") for arm in ("frozen", "joint")},
            script_sha256=program_sha, original_evaluation=str(BASELINE),
            energy_definitions=read(BASELINE / "comparison.json")["energy_definitions"],
            precision=archived["precision"],
            interpretation="Native SI; observed same-frame b. Equal-weight pooling across 149 distinct frames "
            "per trajectory. Frozen weights match G51 bitwise; its 149-frame archive is rechecked on first, "
            "middle and last snapshots. Joint codec is scored on all 298 frames. Energy is specific kinetic "
            "energy; fluctuations are about each frame's own spatial fluid means. The 48-shell 3D velocity "
            "spectrum uses fluid masking, a Hann taper and window-energy correction."))


if __name__ == "__main__":
    main()
