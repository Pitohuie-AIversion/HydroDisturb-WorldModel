"""Compare G53 frozen / late-encoder tuning at matched native development origins."""

import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import h5py
import numpy as np
import torch

import evaluate_g52_stage2 as official
import evaluate_stage2_improvements as v2
from flow3d.physics.readout import apply_decode_residual_anchoring
from score_g43_ensemble import scores as distribution_scores
from score_g49_spatial_energy import Spectrum


RUN = Path("/root/autodl-tmp/model/g53_encoder_pair")
ARCHIVE = v2.ARCHIVE_ROOT / "g52_stage2_full/eval"
GAMMA = 0.95


def energy_ratios(energies):
    truth = energies["truth"]
    ratios = {}
    for arm in ("hold", "mean_field", "mean_members"):
        row = energies[arm]
        true_spectrum = np.asarray(truth["shell_energy_m2_s2"])
        ratios[arm] = {
            "kinetic": row["kinetic_m2_s2"] / truth["kinetic_m2_s2"],
            "fluctuation": row["fluctuation_m2_s2"] / truth["fluctuation_m2_s2"],
            "short_band": row["band_energy_m2_s2"][-1] / truth["band_energy_m2_s2"][-1],
            "relative_spectral_l1": float(
                np.abs(np.asarray(row["shell_energy_m2_s2"]) - true_spectrum).sum() / true_spectrum.sum()
            ),
        }
    return ratios


@torch.inference_mode()
def measure_members(codec, geo, spacing, spectrum, mask, zs, bs, residual, lead, target, context):
    mean_sum = None
    fields = []
    energies = []
    # Four at a time replicates the batched v2 physical-space readout exactly.
    for start in range(0, len(zs), 4):
        z = zs[start:start + 4]
        decoded = codec.decode(
            z, geo.expand(len(z), *geo.shape[1:]), b=bs[start:start + 4], spacing_zyx=spacing,
        )["phys_fields"].double()
        chunk_sum = decoded.sum(0)
        mean_sum = chunk_sum if mean_sum is None else mean_sum + chunk_sum
        for member in decoded:
            field = apply_decode_residual_anchoring(member, residual, lead, GAMMA, fluid_mask=mask)
            fields.append(field[:, mask])
            energies.append(official.energy(field, mask, spectrum))
    raw_mean = mean_sum / len(zs)
    # v2 applies the same observed-origin correction to the ensemble mean.
    mean = apply_decode_residual_anchoring(raw_mean, residual, lead, GAMMA, fluid_mask=mask)
    fluid_members = torch.stack(fields)
    torch.testing.assert_close(mean[:, mask], fluid_members.mean(0), rtol=1e-12, atol=1e-10)
    scores = v2._score_si_prediction(mean.cpu().numpy(), target, context)
    unanchored = v2._score_si_prediction(raw_mean.cpu().numpy(), target, context)
    truth = torch.as_tensor(target, device=mean.device)
    probability = distribution_scores(fluid_members, truth[:, mask])
    np.testing.assert_allclose(probability["ensemble_mean_pressure_rmse_pa"], scores["pressure_rmse_pa"], rtol=1e-8)
    return {
        "scores": scores,
        "unanchored_scores": unanchored,
        "energy": {
            "mean_field": official.energy(mean, mask, spectrum),
            "mean_members": official.average(energies),
            "truth": official.energy(truth, mask, spectrum),
        },
        "probability": probability,
    }


@torch.inference_mode()
def evaluate_issue(src, case, issue, codec, contract, model, identity, archived, leads):
    started = monotonic()
    device = next(model.parameters()).device
    binding = official.development_binding(case)
    cond = binding["conditions"]
    assert not cond["action_schedule"]
    history, geom, issue_time_s = official.history_at(src, case, issue)
    hashes = [official.native.digest(frame) for frame in history]
    assert hashes == archived["history_sha256"] and archived["seeds"] == identity["seeds"]
    context = {
        "conditions": cond,
        "geom_np": geom,
        "mask_np": geom[0],
        "wall": v2.prepare_cylinder_wall(*geom, binding["spacing_m"], cond["diameter_m"]),
    }
    segment = dict(geometry=geom, fields=history, spacing_star=binding["spacing_star"])
    correction = v2.encode_history(codec, contract, segment, device, return_decode_residual=True)
    residual = torch.as_tensor(correction, device=device)
    b = torch.as_tensor(segment["b"], device=device, dtype=torch.float32)
    ends = v2.rollout_batched_members(
        model, segment["z_clean"], b, cond, issue_time_s, leads, identity["seeds"], device, clock_cap=False,
    )
    geo = torch.as_tensor(geom[None], device=device)
    mask = geo[0, 0] > .5
    spectrum = Spectrum(mask, binding["spacing_m"])
    record = {
        "identity": identity,
        "case": case,
        "issue": issue,
        "history_steps": list(range(issue - 3, issue + 1)),
        "history_sha256": hashes,
        "target_sha256": {},
        "k_edges_rad_m": spectrum.edges.tolist(),
        "dt_s": cond["dt_phys_s"],
        "dt_ctu": cond["dt_ctu"],
        "leads": {},
    }
    np.testing.assert_allclose(spectrum.edges.tolist(), archived["k_edges_rad_m"], rtol=1e-12)
    # Target data enter only the physical scoring after all 100 free forecast steps.
    for lead, (zs, bs) in ends.items():
        label = str(lead)
        target = official.native.frame(src, issue + lead, geom)
        target_hash = official.native.digest(target)
        assert target_hash == archived["target_sha256"][label]
        record["target_sha256"][label] = target_hash
        row = measure_members(codec, geo, binding["spacing_star"], spectrum, mask, zs, bs, residual,
                              lead, target, context)
        for metric, value in row["energy"]["truth"].items():
            np.testing.assert_allclose(value, archived["energy"][label]["truth"][metric], rtol=1e-8, atol=1e-15)
        row["energy"]["hold"] = archived["energy"][label]["hold"]
        row["hold"] = archived["metrics"][label]["hold"]
        row["damped"] = archived["metrics"][label]["damped"]
        record["leads"][label] = row
    record["seconds"] = monotonic() - started
    return record


def summarize(rows, leads, source, case, arm):
    pooled = {}
    for lead in leads:
        label = str(lead)
        items = [r["leads"][label] for r in rows]
        result = {group: v2.pool_origin_scores([item[group] for item in items])
                  for group in ("scores", "unanchored_scores", "hold", "damped")}
        result["energy"] = {group: official.average([item["energy"][group] for item in items])
                            for group in ("truth", "hold", "mean_field", "mean_members")}
        result["energy_ratios_to_cfd"] = energy_ratios(result["energy"])
        result["probability"] = official.average([i["probability"] for i in items])
        # Ensemble-mean RMSE is a pooled root-mean-square metric, unlike the proper scores.
        result["probability"]["ensemble_mean_pressure_rmse_pa"] = result["scores"]["pressure_rmse_pa"]
        pooled[label] = result
        if lead in v2.DEV_LEADS[case]:
            methods = [("hold", "hold"), ("damped", "damped")]
            if arm == "parent":
                methods += [("scores", "fixed_fm"), ("unanchored_scores", "fixed_fm_unanchored")]
            for group, expected_method in methods:
                expected = source["evaluation"][expected_method]["cases"][case][label]
                for key, val in result[group].items():
                    if val is not None and expected.get(key) is not None:
                        np.testing.assert_allclose(val, expected[key], atol=1e-8, rtol=2e-5,
                                                   err_msg=f"{arm}/{case}/H{lead}/{group}/{key}")
    return {
        "origins": [r["issue"] for r in rows],
        "dt_s": rows[0]["dt_s"],
        "dt_ctu": rows[0]["dt_ctu"],
        "k_edges_rad_m": rows[0]["k_edges_rad_m"],
        "pooled": pooled,
    }


@torch.inference_mode()
def run(root, arm):
    source_dir = root / "source"
    archive = v2.read_json(ARCHIVE / "verification.json")
    meta = v2.read_json(source_dir / "identity.json")
    source = v2.read_json(source_dir / "report.json")
    assert not source["blind_used"] and not meta["blind_used"] and not archive["blind_used"]
    assert v2.sha256_file(source_dir / "report.json") == meta["report_sha256"]
    assert source["member_seeds"] == v2.MEMBER_SEEDS == list(range(9100, 9116))
    assert source["dev_origins"] == official.FINAL == v2.DEV_ORIGINS and source["anchor_residual_gamma_default"] == GAMMA
    cache = v2.read_json(v2.DEFAULT_CACHE / "manifest.json")
    assert v2.sha256_file(v2.DEFAULT_CLIP) == cache["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(v2.DEFAULT_CLIP)
    v2.apply_precision_flags(cache)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    device = torch.device("cuda")
    parent = arm == "parent"
    codec_path = Path(source["codec_path"]) if parent else root / arm / "codec.pt"
    model_path = source_dir / "forecaster.pt" if parent else root / arm / "forecaster.pt"
    codec_sha = v2.sha256_file(codec_path)
    model_sha = v2.sha256_file(model_path)
    if parent:
        assert model_sha == meta["source_checkpoint_sha256"]
        assert codec_sha == source["codec_sha256"] == meta["stage1_sha256"]
    codec, contract = v2._load_stage1_codec(codec_path, device)
    model, _ = v2.load_flow_matching(model_path, device)
    model.eval()
    assert model.history_clock_cap == 2 and model.ode_steps == 4 and model.history_length == 4
    assert not codec.training and all(not p.requires_grad for p in codec.parameters())
    out = root / "eval" / arm
    leads_by_case = {case: sorted({1, 2, *leads}) for case, leads in v2.DEV_LEADS.items()}
    identity = {
        "arm": arm, "codec": str(codec_path), "codec_sha256": codec_sha, "model": str(model_path),
        "model_sha256": model_sha, "source_report_sha256": meta["report_sha256"],
        "program_sha256": v2.sha256_file(__file__), "v2_entrypoint_sha256": v2.sha256_file(v2.__file__),
        "g52_ledger_sha256": v2.sha256_file(ARCHIVE / "verification.json"),
        "gamma": GAMMA, "history_clock_cap": 2, "ode_steps": 4, "leads": leads_by_case,
        "seeds": list(v2.MEMBER_SEEDS), "blind_used": False,
    }
    report = {"identity": identity, "cases": {}, "definitions": {
        "scores": "Mean SI fields after member-wise decoding and gamma=0.95 anchoring against the last observed frame. Pooled root-mean-square across origins.",
        "energy": "Fluid-domain specific energy; fluctuation is centered by each frame's own spatial component means. 3-D Hann, window-power corrected, 48 radial shells and three bands. Each case/lead averages 3 target snapshots.",
        "member_energy": "Computed per member after the same SI anchor before averaging; separately report energy of the ensemble mean field.",
        "probability": "Empirical and fair 16-member velocity energy score / pressure CRPS on fluid voxels, averaged over origins.",
        "controls": "Hold and damped come from the registered G52 ledger, verified against v2 on overlapping scalar metrics and identical per-origin target hashes.",
    }}
    for case, origins in v2.DEV_ORIGINS.items():
        rows = []
        leads = leads_by_case[case]
        with h5py.File(v2.DEFAULT_DATA / f"{case}_wm_full_trajectory.h5", "r") as src:
            for issue in origins:
                path = out / case / f"issue{issue}.json"
                if path.exists():
                    row = v2.read_json(path)
                    if row["identity"] != identity:
                        raise ValueError(f"Identity mismatch for previously scored {path}")
                else:
                    reference = ARCHIVE / case / f"issue{issue}.json"
                    assert v2.sha256_file(reference) == archive["row_sha256"][f"{case}/{issue}"]
                    row = evaluate_issue(src, case, issue, codec, contract, model, identity, v2.read_json(reference), leads)
                    v2.write_json(path, row)
                rows.append(row)
                print(f"{arm} {case} {issue}: H100 pressure {row['leads']['100']['scores']['pressure_rmse_pa']:.6f} Pa", flush=True)
        report["cases"][case] = summarize(rows, leads, source, case, arm)
    report["completed"] = True
    v2.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("parent", "frozen", "joint"))
    parser.add_argument("--root", type=Path, default=RUN)
    args = parser.parse_args()
    folder = args.root / "eval" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.arm)
