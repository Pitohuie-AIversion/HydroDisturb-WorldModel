"""Cross-check the three G46 interventions and account for growth on each native trajectory."""
from pathlib import Path
import sys

import numpy as np
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g43_rollout import PROJECT, read, save
from stage1.io.checkpoint import sha256_file

DESIGN = PROJECT / "configs/flow3d/g46_latent_amplification.yaml"


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-12)


def ledger(rows, start, stop):
    steps = rows[start:stop]
    noise = sum(r["source"]["energy"] - r["previous"]["energy"] for r in steps)
    flow = sum(r["final"]["energy"] - r["source"]["energy"] for r in steps)
    initial, final = rows[start-1]["final"]["energy"], rows[stop-1]["final"]["energy"]
    close(initial + noise + flow, final)
    return {"initial": initial, "final": final, "source_noise": noise, "learned_update": flow,
            "n_positive_flow": sum(r["final"]["energy"] > r["source"]["energy"] for r in steps)}


def latent_step(row):
    e = row["member_latent_mean_square"]
    output = {}
    for label, previous, new, increment in [
        ("fm", "source", "final", "final_minus_source"),
        ("noise", "previous", "source", "source_minus_previous"),
    ]:
        inner = (e[new] - e[previous] - e[increment]) / 2
        output[f"{label}_increment_rms"] = np.sqrt(e[increment])
        output[f"{label}_cosine_to_input"] = inner / np.sqrt(e[previous] * e[increment])
    return output


def means(records):
    return {key: float(np.mean([r[key] for r in records])) for key in records[0]}


def verify():
    design = yaml.safe_load(DESIGN.read_bytes())
    root, archive = resolve_repo_path(design["output"]), resolve_repo_path(design["archive"])
    assert sha256_file(PROJECT / design["reference"]) == design["reference_sha256"]
    assert sha256_file(archive / "audit/normalized_velocity.json") == design["g45_normalized_velocity_sha256"]
    latent = read(root / "audit/latent_displacement.json")
    assert latent["design_sha256"] == sha256_file(DESIGN)
    assert latent["code_sha256"] == sha256_file(PROJECT / "scripts/check_g46_latent_displacement.py")
    scripts = dict(trace="trace_g46_native.py", history="diagnose_g46_history.py",
                   forks="diagnose_g46_forks.py", restore="diagnose_g46_restoring_update.py")
    paths = {name: root / name / "summary.json" for name in scripts}
    summaries = {name: read(path) for name, path in paths.items()}
    for name, summary in summaries.items():
        assert summary["script_sha256"] == sha256_file(PROJECT / "scripts" / scripts[name])
        assert not summary["blind_used"] and summary["seeds"] == list(range(9100, 9116))
    registered = design["development"]["histories"]
    assert all(set(s["cases"]) == set(registered) for s in summaries.values())
    intervals = [(10, 20), (20, 30), (30, 45), (10, 45)]
    cases = {}
    origins = []
    for case, issues in registered.items():
        for issue in issues:
            tr = read(root / "trace" / case / f"issue{issue}.json")
            hist = read(root / "history" / case / f"issue{issue}" / "row.json")
            forks = read(root / "forks" / case / f"issue{issue}.json")
            restore = read(root / "restore" / case / f"issue{issue}.json")
            assert all((r["case"], r["issue"]) == (case, issue) for r in (tr, hist, forks, restore))
            assert tr["confirmed_native_hashes"] == forks["native_confirmed"]
            assert restore["archived_packet_sha256"] == tr["g45_packet_sha256"]
            assert hist["members_checked_per_lead"] == 16 and {10, 45} <= set(hist["native_g45_bitwise_leads"])
            for members in tr["confirmed_native_hashes"].values():
                assert [m["seed"] for m in members] == list(range(9100, 9116))
            g45 = read(archive / "eval" / design["arm"] / case / f"issue{issue}" / "row.json")
            assert g45["endpoints_sha256"] == tr["g45_packet_sha256"] == hist["archived_endpoint_sha256"] == forks["g45_packet_sha256"]
            rows = tr["rows"]
            assert [r["lead"] for r in rows] == list(range(1, 46))
            restoring_counts = dict(native_improved=0, latest_z_improved=0, pair_contracted=0, member_steps=0)
            for lead in design["history_interventions"]["leads"]:
                key = str(lead)
                native = rows[lead - 1]
                assert hist["target_sha256"][key] == forks["targets"][key]["sha256"] == native["truth_sha256"]
                observed = hist["input_steps_sha256"][key]
                assert observed["steps"] == list(range(issue + lead - 4, issue + lead))
                assert observed["sha256"] == [rows[t - issue - 1]["truth_sha256"] for t in observed["steps"]]
                bound = restore["truth_steps_and_hashes"][key]
                assert bound["steps"] == [issue + lead - 1, issue + lead]
                assert bound["hashes"] == [rows[lead-2]["truth_sha256"], native["truth_sha256"]]
                members = restore["per_member"][key]
                assert [m["seed"] for m in members] == list(range(9100, 9116))
                close(np.mean([m["native"]["update_mean_square"] for m in members]),
                      native["member_latent_mean_square"]["final_minus_source"])
                for m in members:
                    for label in ("native", "latest_z"):
                        a = m[label]
                        close(a["final_mse"] - a["source_mse"], a["update_mean_square"] - 2 * a["dot_mean"])
                        restoring_counts[f"{label}_improved"] += int(a["final_mse"] < a["source_mse"])
                    restoring_counts["pair_contracted"] += int(m["paired"]["separation_ratio"] < 1)
                    restoring_counts["member_steps"] += 1
                for metric, fork_metric in (("amplitude_ratio", "rms_fluctuation_ratio"), ("cosine", "cosine_spatial")):
                    close(native["final"][metric], hist["by_lead"][key]["native"][metric])
                    close(native["final"][metric], forks["by_lead"][key]["native"][fork_metric])
            thresholds = {
                f"amp_gt_{threshold}": next(r["lead"] for r in rows if r["final"]["amplitude_ratio"] > threshold)
                for threshold in (1.25, 1.5, 2)
            }
            thresholds["cos_below_0.5"] = next(r["lead"] for r in rows if r["final"]["cosine"] < .5)
            energies = {f"{a}-{b}": ledger(rows, a, b) for a, b in intervals}
            step_metrics = {str(h): latent_step(rows[h-1]) for h in (10, 20, 30, 45)}
            latent_origin, = (o for o in latent["origins"] if (o["case"], o["issue"]) == (case, issue))
            for h in (10, 45):
                raw = latent_origin["projection"][str(h)]["native"]
                for metric in ("amplitude_ratio", "cosine"):
                    close(raw[metric], rows[h-1]["final"][metric])
            at_45 = forks["by_lead"]["45"]
            contrasts = {}
            for metric in ("rms_fluctuation_ratio", "centered_energy", "cosine_spatial"):
                value = {arm: scores[metric] for arm, scores in at_45.items()}
                contrasts[metric] = dict(
                    noise_effect_with_fm=value["native"] - value["no_noise"],
                    noise_effect_without_fm=value["no_fm"] - value["hold"],
                    fm_effect_with_noise=value["native"] - value["no_fm"],
                    fm_effect_without_noise=value["no_noise"] - value["hold"],
                    interaction=value["native"] - value["no_noise"] - value["no_fm"] + value["hold"],
                )
            persistence = g45["metrics"]["45"]["hold"]["velocity_vector_rmse_m_s"]
            same_frame = g45["metrics"]["45"]["same_frame"]["velocity_vector_rmse_m_s"]
            origins.append(dict(case=case, issue=issue, energy=energies, first_crossing=thresholds,
                                last_observed_velocity_rmse_m_s_H45=persistence,
                                same_frame_codec_rmse_m_s_H45=same_frame,
                                restoring_counts=restoring_counts,
                                latent_step=step_metrics, suffix_contrasts_H45=contrasts))
        local = [r for r in origins if r["case"] == case]
        shape = [r["reconstruction"] for r in latent["origins"] if r["case"] == case]
        projections = [r["projection"] for r in latent["origins"] if r["case"] == case]
        pooled_projection = {}
        for h in ("10", "45"):
            projected = [p[h]["unit_token_rms"] for p in projections]
            pooled_projection[h] = means(projected)
            pooled_projection[h]["velocity_rmse_m_s"] = np.sqrt(np.mean([r["velocity_rmse_m_s"]**2 for r in projected]))
        cases[case] = dict(
            energy={k: means([r["energy"][k] for r in local]) for k in energies},
            latent_step={h: means([r["latent_step"][h] for r in local]) for h in step_metrics},
            first_crossing_ranges={k: [min(r["first_crossing"][k] for r in local),
                                       max(r["first_crossing"][k] for r in local)] for k in thresholds},
            restoring_counts={k: sum(r["restoring_counts"][k] for r in local) for k in restoring_counts},
            reconstruction={k: means([s[k] for s in shape]) for k in shape[0]},
            endpoint_unit_token_rms=pooled_projection,
            last_observed_velocity_rmse_m_s_H45=np.sqrt(np.mean([r["last_observed_velocity_rmse_m_s_H45"]**2 for r in local])),
            same_frame_codec_rmse_m_s_H45=np.sqrt(np.mean([r["same_frame_codec_rmse_m_s_H45"]**2 for r in local])),
            suffix_contrasts_H45={k: means([r["suffix_contrasts_H45"][k] for r in local]) for k in contrasts},
        )
    save(root / "audit/accounting.json", dict(cases=cases, origins=origins, paired_member_leads=6*16*2,
         steps_scored=len(origins)*45, summaries_sha256={k: sha256_file(p) for k, p in paths.items()},
         design_sha256=sha256_file(DESIGN), source_sha256=sha256_file(__file__)))


if __name__ == "__main__":
    verify()
