"""Check G47 member identities, projection and error ledgers, and aggregate paired samples."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from scripts.diagnose_g47_euler_paths import ARM, CHECKPOINT_SHA, DESIGN, G45, G46, LEADS, ORIGINS, OUT, SEEDS, TAUS
from scripts.evaluate_g43_rollout import read, save
from stage1.io.checkpoint import sha256_file


def averages(values):
    return {k: float(np.mean([s[k] for s in values])) for k in values[0]}


def verify_profile(p):
    assert [r["tau"] for r in p["stages"]] == list(TAUS)
    zero = p["stages"][0]
    assert all(zero["euler"][k] == v for k, v in zero["bridge"].items())
    assert zero["paired"]["state_distance_over_chord"] == zero["paired"]["velocity_difference_rms"] == 0.
    end = p["endpoint"]
    split = p["initial_projection_parts"]
    np.testing.assert_allclose(sum(split[k] for k in ("history", "cfd_motion", "denoising")),
                               zero["euler"]["projection"], rtol=1e-10, atol=2e-13)
    # The native integrator rounds each state addition in FP32.
    np.testing.assert_allclose(np.mean([r["euler"]["projection"] for r in p["stages"]]), end["projection"],
                               atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(sum(r["euler"]["error_change"] for r in p["stages"]),
                               end["final_mse"] - end["source_mse"], atol=2e-13, rtol=2e-10)


def pool(profiles):
    stages = []
    for k, tau in enumerate(TAUS):
        s = [p["stages"][k] for p in profiles]
        stages.append(dict(tau=tau, **{m: averages([r[m] for r in s]) for m in ("euler","bridge","paired")},
                           euler_negative=sum(r["euler"]["cosine"] < 0 for r in s),
                           bridge_negative=sum(r["bridge"]["cosine"] < 0 for r in s),
                           native_mse_increased=sum(r["euler"]["error_change"] > 0 for r in s)))
    out = dict(sample_count=len(profiles), stages=stages, endpoint=averages([p["endpoint"] for p in profiles]),
               tau0_parts=averages([p["initial_projection_parts"] for p in profiles]))
    if "tau0_velocity_relative_to_native_rms" in profiles[0]:
        out["tau0_velocity_relative_to_native_rms"] = float(np.mean([p["tau0_velocity_relative_to_native_rms"] for p in profiles]))
    return out


def verify():
    spec = yaml.safe_load(DESIGN.read_bytes())
    arms = spec["development"]["contexts"]
    dev_code = sha256_file(Path(__file__).with_name("diagnose_g47_euler_paths.py"))
    restore = read(G46 / "summary.json")
    old_hash = {r["path"]: r["sha256"] for r in restore["receipts"]}
    origins, cases, receipts = {}, {}, {}
    counts = Counter()
    for case, issues in ORIGINS.items():
        samples = {h: {a: [] for a in arms} for h in LEADS}
        for issue in issues:
            path = OUT / "development" / case / f"issue{issue}.json"
            refpath = G46 / case / f"issue{issue}.json"
            old = read(refpath)
            row = read(path)
            assert row["script_sha256"] == dev_code and row["design_sha256"] == sha256_file(DESIGN)
            assert row["model_sha256"] == CHECKPOINT_SHA and (row["case"], row["issue"]) == (case, issue)
            assert row["g46_restore_sha256"] == old_hash[str(refpath)] == sha256_file(refpath)
            assert row["g45_packet_sha256"] == old["archived_packet_sha256"] and row["native_bitwise_leads"] == [10,45]
            assert row["g45_packet_sha256"] == sha256_file(G45 / f"eval/{ARM}/{case}/issue{issue}/endpoints.npz")
            receipts[str(path)] = sha256_file(path)
            origins[f"{case}/{issue}"] = {}
            for h in LEADS:
                key = str(h)
                assert row["truth"][key]["steps"] == list(range(issue+h-4,issue+h+1))
                assert row["truth"][key]["field_sha256"][-2:] == old["truth_steps_and_hashes"][key]["hashes"]
                group = row["rows"][key]
                assert [r["seed"] for r in group] == list(SEEDS)
                for i, member in enumerate(group):
                    assert set(member["contexts"]) == set(arms)
                    for name, p in member["contexts"].items():
                        verify_profile(p)
                        samples[h][name].append(p)
                        if name in ("native","latest_z"):
                            ref = old["per_member"][key][i][name]
                            np.testing.assert_allclose(p["endpoint"]["projection"], ref["fraction_of_ideal_along_ideal"],
                                                       atol=1e-13, rtol=1e-10)
                    n = member["contexts"]["native"]["stages"]
                    counts["native_samples"] += 1
                    counts["tau0_negative"] += int(n[0]["euler"]["cosine"] < 0)
                    counts["euler_negative"] += sum(s["euler"]["cosine"] < 0 for s in n)
                    counts["later_euler_negative_bridge_positive"] += sum(s["euler"]["cosine"] < 0 < s["bridge"]["cosine"] for s in n[1:])
                    counts["euler_substeps_error_increased"] += sum(s["euler"]["error_change"] > 0 for s in n)
                origins[f"{case}/{issue}"][h] = pool([r["contexts"]["native"] for r in group])
        cases[case] = {h: {a: pool(x) for a,x in groups.items()} for h,groups in samples.items()}
    training_path = OUT / "train_reference/rows.json"
    tr = read(training_path)
    assert tr["profile_sha256"] == dev_code and tr["checkpoint_sha256"] == CHECKPOINT_SHA
    assert tr["source_sha256"] == sha256_file(Path(__file__).with_name("check_g47_training_paths.py"))
    assert tr["design_sha256"] == sha256_file(DESIGN)
    original = read(G45 / "audit/gradient_B_stop_sigma.json")
    assert len(tr["records"]) == 48 and len({tuple(r["window"]) for r in tr["records"]}) == 24
    counts["training_batch_leads_reproduced"] = 0
    for batch in original["batches"]:
        for h in (1, 2):
            group = [r for r in tr["records"] if (r["batch"],r["h"]) == (batch["phase1_batch_1based"],h)]
            assert len(group) == 2
            for r in group:
                assert r["archived_state_sha256"] == batch["z_b_states_sha256"][h-1]
                assert r["original_batch_cfm"] == batch["outputs"]["cfm"][h-1]
                verify_profile(r["profile"])
                if h == 2:
                    verify_profile(r["true_center_only"])
            counts["training_batch_leads_reproduced"] += 1
    train = {h: pool([r["profile"] for r in tr["records"] if r["h"] == h]) for h in (1,2)}
    by_re = {re: {h: pool([r["profile"] for r in tr["records"] if r["h"] == h and r["reynolds"] == re])
                  for h in (1,2)} for re in sorted({r["reynolds"] for r in tr["records"]})}
    receipts[str(training_path)] = sha256_file(training_path)
    recentered = pool([r["true_center_only"] for r in tr["records"] if r["h"] == 2])
    save(OUT / "audit/summary.json", dict(cases=cases, training=train, training_by_re=by_re, origins=origins,
         training_H2_with_true_center=recentered,
         counts=counts, receipts=receipts, design_sha256=sha256_file(DESIGN), verifier_sha256=sha256_file(__file__),
         checkpoint_sha256=CHECKPOINT_SHA, aggregation="Mean scalar diagnostics by member with 16 seeds per issue and 3 equal-size origins per development case."))
    print(dict(counts), flush=True)


if __name__ == "__main__":
    verify()
