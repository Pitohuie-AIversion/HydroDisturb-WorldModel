"""Evaluate the H2 source loss with the registered G45 SI and wake protocols."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import fcntl
import importlib.util

import numpy as np

import scripts.evaluate_g43_rollout as native
from scripts.evaluate_g44_feedback import SEEDS, PRESSURE, WALL
from stage1.io.checkpoint import sha256_file
from scripts.train_g48_source_supervision import ARM, CONTROL, DESIGN, OLD, ROOT, SPEC

VELOCITY = "velocity_vector_rmse_m_s"


def phase_scores(cfg, config_path):
    old = native.read(CONTROL / f"phase/{OLD}.json")
    path = ROOT.parent / "g43_rollout_design/phase/score.py"
    assert sha256_file(path) == old["score_sha256"]
    spec = importlib.util.spec_from_file_location("g48_phase_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE, module.SITE, module.CONFIG = ROOT/"phase", ROOT, config_path
    phase = module.score_arm(cfg,module.load_source(),ARM,native.read(module.AUX/"truth.json"),native.read(module.AUX/"results.json"))
    assert phase["complete"] and phase["reference"] == old["reference"]
    for case, issues in cfg["development"]["origins"].items():
        for issue in map(str,issues):
            for key in ("truth_sha256","hold","damped","same_frame"):
                assert phase["issues"][case][issue][key] == old["issues"][case][issue][key]
    return phase


def evaluate():
    src = CONTROL/"eval/protocol.json"
    cfg = native.read(src)
    spec = SPEC["control"]
    assert sha256_file(CONTROL/f"phase/{OLD}.json") == spec["phase_sha256"]
    assert sha256_file(CONTROL/f"eval/{OLD}/summary.json") == spec["development_summary_sha256"]
    assert sha256_file(native.__file__) == cfg["g43_evaluator_sha256"]
    cfgpath = ROOT/"eval/protocol.json"
    native.save(cfgpath, cfg)
    assert sha256_file(cfgpath) == sha256_file(src)
    assert list(cfg["development"]["origins"]) == ["re40k","re500k"]
    train = native.read(ROOT/"train/verification.json")
    assert train["complete"] and not train["blind_used"]
    for case in cfg["development"]["origins"]:
        rel = f"eval/truth/{case}_sigma.json"
        native.save(ROOT/rel,native.read(CONTROL/rel))
    native.run(ARM,cfgpath,ROOT)
    dest = ROOT/"eval"/ARM
    recorded = native.read(dest/"summary.json")
    assert not recorded["blind_used"] and recorded["identity"]["model_sha256"] == train["checkpoint_sha256"]
    ctrl = native.read(CONTROL/f"eval/{OLD}/summary.json")
    cases, packets = {}, {}
    for case, issues in cfg["development"]["origins"].items():
        rows, paired = [], []
        for issue in issues:
            source = dest/case/f"issue{issue}"
            row = native.read(source/"row.json")
            old = native.read(CONTROL/f"eval/{OLD}/{case}/issue{issue}/row.json")
            assert row["identity"] == recorded["identity"] and row["seeds"] == old["seeds"] == SEEDS
            assert row["target_sha256"] == old["target_sha256"] and row["history_cache_sha256"] == old["history_cache_sha256"]
            for kind in ("endpoints","waveform"):
                assert sha256_file(source/f"{kind}.npz") == row[f"{kind}_sha256"]
            with np.load(source/"endpoints.npz",allow_pickle=False) as p:
                assert p["seeds"].tolist() == SEEDS and [native.digest(z) for z in p["z100"]] == row["h100_member_z_sha256"]
            for h in row["metrics"]:
                for k in ("hold","damped","same_frame"):
                    assert row["metrics"][h][k] == old["metrics"][h][k]
            paired.append(dict(issue=issue, by_lead={h:{method:(old if method==OLD else row)["metrics"][h][label] for method,label in
                    ((OLD,"forecast"),(ARM,"forecast"),("hold","hold"),("damped","damped"))} for h in ("2","45","100")}))
            rows.append(row)
            packets[f"{case}/{issue}"] = row["endpoints_sha256"]
        assert native.summarize(rows) == recorded["cases"][case]
        cases[case] = dict(origins=paired, metrics={h:{method:(ctrl if method==OLD else recorded)["cases"][case]["metrics"][h][label]
                for method,label in ((OLD,"forecast"),(ARM,"forecast"),("hold","hold"),("damped","damped"))} for h in ("2","45","100")})
    phase = phase_scores(cfg,cfgpath)
    reference = native.read(CONTROL/"eval/verification.json")["scores"]
    gates = cfg["development"]["gates"]["final_development_target"]
    pressure = cases["re500k"]["metrics"]["100"][ARM][PRESSURE]
    wall = cases["re40k"]["metrics"]["100"][ARM][WALL]
    ph = phase["summary"]["re500k"]["ensemble"]
    passed = dict(pressure=pressure < gates["pressure_re500k_H100_pa_strictly_below"],
                  phase=ph["n_aligned_45deg"] >= gates["min_re500k_identifiable_and_aligned_origins_out_of_three"],
                  wall=wall <= reference["G43_A"]["re40k_wall_m_s"])
    native.save(ROOT/"eval/verification.json",dict(complete=True, checkpoint_sha256=train["checkpoint_sha256"], paired_cases=cases,
           phase_re500k=ph, original_gates=passed, all_original_gates_passed=all(passed.values()), packets=packets,
           pressure_threshold_pa=gates["pressure_re500k_H100_pa_strictly_below"], wall_threshold_m_s=reference["G43_A"]["re40k_wall_m_s"],
           phase_sha256=sha256_file(ROOT/f"phase/{ARM}.json"), protocol_sha256=sha256_file(cfgpath),
           design_sha256=sha256_file(DESIGN), script_sha256=sha256_file(__file__), blind_used=False))
    print("paired development complete",passed,flush=True)


if __name__ == "__main__":
    dest = ROOT/"eval"/ARM
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate()
