"""Continue the joint G55 run and select a paired checkpoint on fixed development windows."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path("/root/autodl-tmp/model/g55_joint_convergence")
CASES = ("re40k", "re500k")
LEADS = (45, 100)
VELOCITY = "velocity_vector_rmse_m_s"
PRESSURE = "pressure_rmse_pa"
SHELL = "first_shell_velocity_vector_rmse_m_s"
WALL = "wall_normal_velocity_rmse_m_s"
FAMILIES = ("field", "near_wall", "energy", "spectrum", "probability", "spatial")
FACTORS = (1.0, 0.3, 0.1, 0.03, 0.01)
PROTOCOL = {
    "source": "/root/autodl-tmp/model/g55_end_to_end/joint",
    "goal": "Operational plateau on fixed case-held-out development trajectories under joint fine-tuning.",
    "train": "All 3238 G55 windows every epoch. Identical model, loss, global batch 24, base rates 2e-5 (temporal) / 2e-6 (spatial). Recover AdamW at the native epoch 1 via replay. New reproducible ordering and draws after epoch 1.",
    "monitor": {"origins": {"re40k": 641, "re500k": 941}, "member_seeds": list(range(9100, 9116)),
                "selection_leads": list(LEADS), "diagnostic_lead": 10, "reconstruction_offsets": [0, 45, 100]},
    "confirmation": {"origins": {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]},
                     "spatial_frames": 298, "blind_used": False},
    "comparison": "At each arm use its own native codec and forecaster. Compare each family to epoch 1 on identical targets and seeds. The parent (epoch 0) is a comparator, excluded from selection.",
    "selection": {
        "field": "Geometric mean of velocity-vector and pressure RMSE.",
        "near_wall": "Geometric mean of first-shell velocity and cylinder-side normal velocity RMSE.",
        "energy": "Geometric mean of exp(abs(log(prediction/CFD))) for total and spatial-fluctuation specific kinetic energy on the ensemble mean field and separately the individual-member energies averaged.",
        "spectrum": "Equal weight to 1 + relative 48-shell spectral L1 and symmetrical shortest-band energy mismatch factor, each for mean-field and member-average spectrum.",
        "probability": "Geometric mean of fair pressure CRPS and fair velocity energy score.",
        "spatial": "Same-frame velocity, pressure, first-shell and wall-normal RMSE, geometric mean across cases.",
        "score": "Geometric mean of six equally weighted relative family values; each family is normalized to its epoch-1 value. Cases and selection horizons carry equal weight. Minimum individual-epoch score selects joint checkpoint, ties earliest."
    },
    "stopping": {
        "lr_factors": list(FACTORS), "significant_relative_improvement": 0.02,
        "median_window": 3, "stale_checks_to_reduce": 4, "test_plateau_from_factor": 0.1,
        "plateau": "At 0.1x or lower, after four rolling medians without 2% improvement, require two disjoint groups of 3 same-rate epochs. Relative change in their composite medians <=5%, in each family median <=10%, and latest three composite max/min <=1.08. If unstable, use next smaller registered rate, or continue at final rate until stable.",
    },
    "scope": "Two development cases with one trajectory each. Confirmation windows are temporally disjoint from epoch selection, on the same cases, and were used in prior studies. Re=100000 remains sealed."
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def register(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.exists():
        if read(path) != PROTOCOL:
            raise ValueError("Existing selection protocol differs from the registered settings")
    else:
        write(path, PROTOCOL)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive_log(x):
    if x <= 0 or not math.isfinite(x):
        raise ValueError(f"Expected a positive finite development metric, got {x}")
    return math.log(x)


def families(summary):
    values = {name: [] for name in FAMILIES}
    for case in CASES:
        for horizon in LEADS:
            cell = summary["cases"][case]["pooled"][str(horizon)]
            scores, ratios, prob = cell["scores"], cell["energy_ratios_to_cfd"], cell["probability"]
            values["field"].extend(positive_log(scores[key]) for key in (VELOCITY, PRESSURE))
            values["near_wall"].extend(positive_log(scores[key]) for key in (SHELL, WALL))
            for arm in ("mean_field", "mean_members"):
                row = ratios[arm]
                values["energy"].extend(abs(positive_log(row[key])) for key in ("kinetic", "fluctuation"))
                values["spectrum"].extend((positive_log(1 + row["relative_spectral_l1"]), abs(positive_log(row["short_band"]))))
            values["probability"].extend(positive_log(prob[key]) for key in ("fair_pressure_crps_pa", "fair_velocity_energy_m_s"))
        space = summary["spatial"][case]["metrics"]["rmse_si"]
        values["spatial"].extend(positive_log(space[key]) for key in (VELOCITY, PRESSURE, SHELL, WALL))
    return {k: statistics.mean(v) for k, v in values.items()}


def select(rows):
    phase = [row for row in rows if row["lr_factor"] == rows[-1]["lr_factor"]]
    best_median, stale = None, 0
    for end in range(3, len(phase) + 1):
        median = statistics.median(r["score"] for r in phase[end-3:end])
        if best_median is None or median < .98 * best_median:
            best_median, stale = median, 0
        else:
            stale += 1
    factor = phase[-1]["lr_factor"]
    rule = dict(next_factor=factor, stale_checks=stale, best_phase_median=best_median, stable_plateau=False)
    if stale < 4:
        return rule
    if len(phase) >= 6 and factor <= .1:
        halves = (phase[-6:-3], phase[-3:])
        changes = {}
        for key in ("score", *FAMILIES):
            medians = [statistics.median(r["score"] if key == "score" else r["components"][key] for r in h) for h in halves]
            changes[key] = medians[1]/medians[0] - 1
        latest = [r["score"] for r in halves[1]]
        span = max(latest)/min(latest) - 1
        rule.update(median_relative_changes=changes, latest_score_span=span,
                    stable_plateau=abs(changes["score"]) <= .05 and
                    all(abs(changes[k]) <= .10 for k in FAMILIES) and span <= .08)
    if not rule["stable_plateau"]:
        rule["next_factor"] = FACTORS[min(FACTORS.index(factor)+1, len(FACTORS)-1)]
    return rule


def run_step(root, script, epoch, *options):
    cmd = [sys.executable, "-u", str(PROJECT / "scripts" / script), "--root", str(root), "--epoch", str(epoch), *options]
    env = os.environ.copy()
    env.setdefault("FLOW3D_ARCHIVE_ROOT", "/root/autodl-tmp/model")
    env.setdefault("FLOW3D_DATASET_DIR", "/root/autodl-tmp/datasets/world_model")
    train = script == "continue_g55_joint.py"
    # The smallest measured joint profile peaks at 24.4 GiB; leave allocator headroom.
    required_mib = (63 if epoch == 1 else 33) * 1024 if train else 12 * 1024
    attempt = 0
    while True:
        free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits", "-i", "0"], text=True).strip())
        if free < required_mib:
            print(time.strftime("%F %T"), f"Waiting for GPU memory ({free} MiB free, {required_mib} needed).", flush=True)
            time.sleep(45)
            continue
        attempt += 1
        print(time.strftime("%F %T"), " ".join(cmd), flush=True)
        oom = False
        with subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "CUDA out of memory" in line or "torch.OutOfMemoryError" in line:
                    oom = True
            status = proc.wait()
        if status == 0:
            return
        if not oom:
            raise subprocess.CalledProcessError(status, cmd)
        print(time.strftime("%F %T"), f"GPU occupancy changed on attempt {attempt}; retain saved optimizer progress and retry.", flush=True)
        time.sleep(50)


def evaluate(root, epoch, panel):
    path = root / panel / f"epoch{epoch:04d}" / "summary.json"
    if not path.is_file():
        run_step(root, "score_g55_convergence.py", epoch, "--panel", panel)
    summary = read(path)
    if not summary["completed"] or summary["identity"]["blind_used"]:
        raise ValueError(f"Incomplete or incorrect panel {path}")
    return summary


def run(root):
    digest = register(root)
    path = root / "history.json"
    history = read(path) if path.is_file() else dict(protocol_sha256=digest, rows=[])
    if history["protocol_sha256"] != digest:
        raise ValueError("History and protocol digest differ")
    rows = history["rows"]
    while not rows or not rows[-1]["rule"]["stable_plateau"]:
        epoch = len(rows)+1
        factor = rows[-1]["rule"]["next_factor"] if rows else FACTORS[0]
        folder = root / f"epoch{epoch:04d}" / "joint"
        if not (folder / "completed.json").is_file():
            run_step(root, "continue_g55_joint.py", epoch, "--lr-factor", str(factor))
        training = read(folder / "completed.json")
        if training["lr_factor"] != factor or training["windows_seen"] != 3238 or training["cumulative_updates"] != epoch*135:
            raise ValueError(f"Training schedule/coverage mismatch in {folder}")
        summary = evaluate(root, epoch, "monitor")
        if any(summary["identity"][k] != training[t] for k,t in (("codec_sha256","codec_sha256"),("model_sha256","forecaster_sha256"))):
            raise ValueError("Monitoring scores use a different checkpoint")
        values = families(summary)
        base = rows[0]["log_family_values"] if rows else values
        components = {k: math.exp(val-base[k]) for k,val in values.items()}
        score = statistics.geometric_mean(components.values())
        row = dict(epoch=epoch, lr_factor=factor, score=score, components=components,
                   log_family_values=values, mean_train_loss=training["mean_loss"]["total"],
                   train_losses=training["mean_loss"], checkpoint_dir=str(folder))
        rows.append(row)
        row["rule"] = select(rows)
        write(path, history)
        print(time.strftime("%F %T"), json.dumps(row, ensure_ascii=False), flush=True)
    best = min(rows, key=lambda r: r["score"])
    for epoch in dict.fromkeys((0, 1, best["epoch"], rows[-1]["epoch"])):
        evaluate(root, epoch, "confirm")
    receipt = dict(selected_epoch=best["epoch"], last_epoch=rows[-1]["epoch"], stable_plateau=True,
                   stop_reason="固定开发面板综合指标与六项分指标达到预登记平台条件",
                   selected_checkpoint=best["checkpoint_dir"], score=best["score"], protocol_sha256=digest,
                   blind_used=False, last_rule=rows[-1]["rule"])
    write(root / "completed.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    subprocess.run([sys.executable, str(PROJECT / "scripts/report_g55_convergence.py"), "--root", str(root)],
                   cwd=PROJECT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.register_only:
        print(register(args.root))
    else:
        with (args.root / ".controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.root)
