"""Select the matched Stage 2 checkpoint using the registered development panel."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

PROJECT = _PROJECT_ROOT
RUN = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model")) / "g52_stage2_full"
ERRORS = ("velocity_vector_rmse_m_s", "pressure_rmse_pa", "wall_normal_velocity_rmse_m_s")


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evaluate_score(summary, protocol):
    logs = {key: [] for key in (*ERRORS, "fluctuation_energy_mismatch_factor")}
    for case in protocol["monitor_origins"]:
        row = summary["cases"][case]
        for horizon in protocol["selection_horizons"]:
            key = str(horizon)
            values = row["metrics"][key]
            for metric in ERRORS:
                ref = values["hold"][metric]
                if not ref > 0:
                    raise ValueError(f"Invalid persistence error for {case} at H{key}: {metric}")
                logs[metric].append(math.log(max(values["forecast"][metric] / ref, 1e-12)))
            energy = row["energy"][key]
            actual = max(float(energy["truth"]["fluctuation_m2_s2"]), 1e-12)
            predicted = max(float(energy["forecast_mean_field"]["fluctuation_m2_s2"]), 1e-12)
            logs["fluctuation_energy_mismatch_factor"].append(abs(math.log(max(predicted / actual, 1e-12))))
    components = {key: math.exp(statistics.mean(values)) for key, values in logs.items()}
    score = math.exp(statistics.mean(map(math.log, components.values())))
    if not math.isfinite(score):
        raise ValueError("Nonfinite development score")
    return score, components


def run_script(name, *args):
    cmd = [sys.executable, "-u", str(PROJECT / "scripts" / name), *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT, check=True)


def run(batch):
    protocol_file = RUN / "convergence_protocol.json"
    protocol = load(protocol_file)
    rates = protocol["learning_rates"]
    work = RUN / "convergence"
    work.mkdir(exist_ok=True)
    state_file = work / "state.json"
    if state_file.exists():
        state = load(state_file)
    else:
        state = dict(phase=0, phase_start=1, significant_median=None, stale=0, history=[],
                     global_batch=batch, protocol_sha256=sha(protocol_file), stopped=False)
    if state["protocol_sha256"] != sha(protocol_file) or state["global_batch"] != batch:
        raise ValueError("Registered convergence protocol or batch changed")
    while not state["stopped"]:
        epoch = len(state["history"]) + 1
        folder = work / f"epoch{epoch:04d}"
        folder.mkdir(exist_ok=True)
        weights = folder / "forecaster.pt"
        lr = rates[state["phase"]]
        if not weights.exists():
            run_script("train_g52_stage2.py", "--epochs", epoch, "--batch-size", batch, "--next-epoch-lr", lr)
            trained = RUN / "train/final/forecaster.pt"
            tmp = folder / "forecaster.tmp"
            shutil.copyfile(trained, tmp)
            os.replace(tmp, weights)
        result = folder / "evaluation/summary.json"
        if not result.exists():
            run_script("evaluate_g52_stage2.py", "--monitor", "--forecaster", weights, "--output", result.parent)
        score, components = evaluate_score(load(result), protocol)
        row = dict(epoch=epoch, lr=lr, score=score, components=components, checkpoint=str(weights),
                   sha256=sha(weights), summary=str(result))
        state["history"].append(row)
        phase = state["history"][state["phase_start"] - 1:]
        if len(phase) >= 3:
            value = statistics.median(x["score"] for x in phase[-3:])
            ref = state["significant_median"]
            if ref is None or value < 0.98 * ref:
                state.update(stale=0, significant_median=value)
            else:
                state["stale"] += 1
        if state["stale"] >= 4:
            if state["phase"] + 1 < len(rates):
                state.update(phase=state["phase"]+1, phase_start=epoch+1, significant_median=None, stale=0)
            else:
                state["stopped"] = True
                a, b = phase[-6:-3], phase[-3:]
                def window(rows):
                    return dict(score_median=statistics.median(x["score"] for x in rows),
                                score_range=[min(x["score"] for x in rows), max(x["score"] for x in rows)],
                                component_medians={key:statistics.median(x["components"][key] for x in rows)
                                                   for key in components})
                first, last = window(a), window(b)
                state.update(previous_window=first, last_window=last,
                             plateau_within_5pct=abs(last["score_median"]/first["score_median"]-1) <= 0.05)
        state["best"] = min(state["history"], key=lambda item: item["score"])
        save(state_file, state)
        print(json.dumps({k:row[k] for k in ("epoch","lr","score","components")}), flush=True)
    final = RUN / "eval"
    if not (final / "summary.json").exists():
        run_script("evaluate_g52_stage2.py", "--forecaster", state["best"]["checkpoint"], "--output", final)
    save(work / "completed.json", dict(selected=state["best"], epochs=len(state["history"]),
                                       final_summary=str(final / "summary.json"), protocol_sha256=sha(protocol_file)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()
    with (RUN / ".convergence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.batch_size)
