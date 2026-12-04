"""Predeclared validation plateau and learning-rate rule for the full-trajectory Stage 1 run."""
import math
from statistics import median


RATES = (5e-5, 1.5e-5, 5e-6)
PATIENCE = 6
SIGNIFICANT_GAIN = 0.01
WINDOW = 4
# Compare two adjacent four-pass medians. All errors are computed on the fixed internal validation panel.
TOLERANCE = {"train_loss": 0.03, "val_loss": 0.02, "velocity": 0.03, "pressure": 0.03,
             "wall": 0.03, "energy": 0.05}


def initial_state():
    return dict(phase=0, phase_start_epoch=5, current_lr=RATES[0], reference_loss=None,
                stale=0, stable_checks=0, last_epoch=4, transition=None)


def metrics(row):
    return {key: float(row[key] if key in ("train_loss", "val_loss") else row["physics"][key])
            for key in TOLERANCE}


def update_policy(history, state):
    row = history[-1]
    epoch = row["epoch"]
    if epoch != state["last_epoch"] + 1 or not math.isclose(row["learning_rate"], state["current_lr"]):
        raise ValueError("Convergence decisions must follow consecutive complete epochs at the recorded LR")
    current = metrics(row)
    if any(not math.isfinite(v) or v < 0 for v in current.values()):
        raise FloatingPointError("Nonfinite or negative convergence metric")
    state = dict(state, last_epoch=epoch, transition=None)
    phase_rows = [r for r in history if r["epoch"] >= state["phase_start_epoch"]]
    if len(phase_rows) >= 3:
        smooth = median(r["val_loss"] for r in phase_rows[-3:])
        anchor = state["reference_loss"]
        if anchor is None or smooth < anchor * (1 - SIGNIFICANT_GAIN):
            state.update(reference_loss=smooth, stale=0)
        else:
            state["stale"] += 1
    if state["stale"] >= PATIENCE and state["phase"] < len(RATES)-1:
        phase = state["phase"] + 1
        state.update(phase=phase, phase_start_epoch=epoch+1, current_lr=RATES[phase], reference_loss=None,
                     stale=0, stable_checks=0, transition="lower_lr_after_plateau")
        return state, state["current_lr"], False

    if state["phase"] == len(RATES)-1 and len(phase_rows) >= 2*WINDOW:
        first = list(map(metrics, phase_rows[-2*WINDOW:-WINDOW]))
        second = list(map(metrics, phase_rows[-WINDOW:]))
        before = {key: median(r[key] for r in first) for key in TOLERANCE}
        after = {key: median(r[key] for r in second) for key in TOLERANCE}
        changes = {key: (after[key] - before[key])/max(before[key], 1e-12) for key in TOLERANCE}
        flat = all(abs(changes[key]) <= limit for key, limit in TOLERANCE.items())
        state.update(window_before=before, window_after=after, relative_changes=changes)
        state["stable_checks"] = state["stable_checks"]+1 if flat and state["stale"] >= PATIENCE else 0
    stop = state["stable_checks"] >= 2
    if stop:
        state["transition"] = "confirmed_internal_plateau"
    return state, state["current_lr"], stop
