"""Audit full-frame coverage, replay the registered stopping rule and chart the completed passes."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import RandomSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.verify_candidate_resume import model_state_sha256

MODEL_ROOT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
RUN = MODEL_ROOT / "g51_stage1_convergence"
DATA = MODEL_ROOT / "g50_stage1_full3/data"
EVAL = MODEL_ROOT / "g50_stage1_full3/eval"
ORIGIN = MODEL_ROOT / "g50_hardware/pass1"
CASES = {"re200k": 656, "re350k": 1231, "re1m": 1481}
MODEL = "dcae3d_rms_b"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def row_metrics(row, names):
    values = {k: row[k] if k in ("train_loss", "val_loss") else row["physics"][k] for k in names}
    require(all(math.isfinite(v) and v >= 0 for v in values.values()), "Invalid monitored metric")
    return values


def replay(history, spec):
    """Derive every cut, qualifying window and stopping epoch from metrics and protocol alone."""
    rates = spec["lr_phases"]
    phase, start, anchor, stale, stable = 0, spec["start_epoch"] + 1, None, 0, 0
    tolerance, w = spec["maximum_relative_change"], spec["adjacent_median_window"]
    cuts, checks = [], []
    for offset, row in enumerate(history):
        epoch = row["epoch"]
        require(epoch == spec["start_epoch"] + offset + 1 and row["learning_rate"] == rates[phase],
                f"Inconsistent epoch or learning rate at {epoch}")
        transition = None
        row_metrics(row, tolerance)
        phase_rows = history[start - spec["start_epoch"] - 1:offset+1]
        if len(phase_rows) >= 3:
            smooth = median(q["val_loss"] for q in phase_rows[-3:])
            if anchor is None or smooth < anchor * (1 - spec["minimum_relative_validation_gain"]):
                anchor, stale = smooth, 0
            else:
                stale += 1
        patience = spec["reduce_after_epochs_without_gain"]
        if phase < len(rates) - 1 and stale >= patience:
            cuts.append({"after_epoch": epoch, "from_lr": rates[phase], "to_lr": rates[phase+1]})
            phase, start, anchor, stale, stable = phase+1, epoch+1, None, 0, 0
            transition = "lower_lr_after_plateau"
        elif phase == len(rates)-1 and len(phase_rows) >= 2*w:
            first = [row_metrics(q, tolerance) for q in phase_rows[-2*w:-w]]
            second = [row_metrics(q, tolerance) for q in phase_rows[-w:]]
            before = {k: median(q[k] for q in first) for k in tolerance}
            after = {k: median(q[k] for q in second) for k in tolerance}
            relative = {k: (after[k]-before[k]) / max(before[k], 1e-12) for k in tolerance}
            hit = stale >= patience and all(abs(v) <= tolerance[k] for k, v in relative.items())
            stable = stable+1 if hit else 0
            checks.append(dict(epoch=epoch, stable_count=stable, stale=stale, before=before, after=after,
                               relative_changes=relative, windows=[[epoch-2*w+1, epoch-w], [epoch-w+1, epoch]]))
            for key, value in (("window_before", before), ("window_after", after), ("relative_changes", relative)):
                require(row["policy_state"].get(key) == value, f"Stored {key} differs at epoch {epoch}")
        if stable >= spec["stable_consecutive_checks"]:
            transition = "confirmed_internal_plateau"
            require(offset == len(history)-1, "Training continued after the stopping rule fired")
        expected = dict(phase=phase, phase_start_epoch=start, current_lr=rates[phase], reference_loss=anchor,
                        stale=stale, stable_checks=stable, last_epoch=epoch, transition=transition)
        require(all(row["policy_state"].get(k) == v for k, v in expected.items())
                and row["next_learning_rate"] == rates[phase], f"Stored decision differs at epoch {epoch}")
    return cuts, checks


def check_coverage(history, parent, identity):
    keys = [(case, step) for _, case, step in identity["splits"]["train"]]
    require(set(keys) == {(case, step) for case,n in CASES.items() for step in range(1, n+1)}
            and len(keys) == sum(CASES.values()), "Unexpected train split")
    val = {(case, step) for _,case,step in identity["splits"]["val"]}
    require(len(val) == 18 and not val.intersection(keys), "Unexpected validation split")
    generator = torch.Generator().set_state(parent["sampler_state"])
    for i, row in enumerate(history, 1):
        order = list(RandomSampler(keys, generator=generator))
        batches = [order[j:j+24] for j in range(0,len(order),24)]
        cov = read(RUN / f"coverage/epoch_{row['epoch']:06d}.json")
        wanted = parent["global_step"] + i*len(batches)
        require(cov["global_step"] == row["global_step"] == wanted and cov["epoch"] == row["epoch"]
                and len(batches) == 141 and len(batches[-1]) == 8, "Optimizer/batch coverage mismatch")
        require(cov["frames"] == len(keys) and cov["frames_by_case"] == CASES
                and [tuple(r) for r in cov["order"]] == [keys[j] for j in order]
                and cov["schedule_sha256"] == sha256_json(batches), f"Frame order differs at epoch {row['epoch']}")
        cases = row["physics"]["per_case"]
        require(set(cases) == set(CASES) and all(len(case["steps"]) == 6 for case in cases.values())
                and {(c, s) for c, case in cases.items() for s in case["steps"]} == val, "Validation identities differ")
    return generator.get_state()


def chart(history, parent_row, cuts, best, dest):
    epochs = [r["epoch"] for r in history]
    x = [parent_row["epoch"], *epochs]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, constrained_layout=True)
    panels = [("val_loss", "Internal validation loss"), ("train_loss", "Training loss"),
              ("velocity", "Velocity error"), ("pressure", "Pressure error"),
              ("wall", "Cylinder-wall normal velocity error"), ("energy", "Physical energy error")]
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        if key in ("val_loss", "train_loss"):
            ax.plot(x, [parent_row[key], *(r[key] for r in history)], marker=".", lw=1.4)
        else:
            ax.plot(epochs, [r["physics"][key] for r in history], marker=".", lw=1.4)
        for i,cut in enumerate(cuts):
            ax.axvline(cut["after_epoch"]+0.5, color="#ca7b19", linestyle=":", lw=1.3,
                       label="LR reduction" if i == 0 else None)
        ax.axvline(best["epoch"], color="#198066", linestyle="--", lw=1.15, label="Best validation epoch")
        ax.set_title(title)
        ax.set_ylabel("Loss" if key.endswith("loss") else "Dimensionless error")
        ax.grid(alpha=.2)
        ax.ticklabel_format(useOffset=False, axis="y")
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Completed full-data epoch")
    fig.suptitle("G51 Stage 1 convergence on the fixed 18-frame internal validation panel")
    tmp = dest.with_suffix(".pending.png")
    fig.savefig(tmp, dpi=150)
    plt.close(fig)
    tmp.replace(dest)


def final_checks(receipt, parent, parent_report, history, best, rng, protocol, checks):
    require(receipt["stop_reason"] == history[-1].get("stop_reason") == "CONVERGED" and not receipt["blind_used"],
            "Run has no terminal convergence certificate")
    count = protocol["stable_consecutive_checks"]
    require(len(checks) >= count and [x["stable_count"] for x in checks[-count:]] == list(range(1,count+1)),
            "Missing consecutive qualifying windows")
    require(receipt["terminal_record"] == history[-1] and receipt["policy_state"] == history[-1]["policy_state"]
            and receipt["new_epochs"] == len(history) and receipt["new_updates"] == len(history)*141
            and receipt["total_new_frame_exposures"] == len(history)*sum(CASES.values()), "Terminal receipt mismatch")
    require(receipt["best_epoch"] == best["epoch"] and receipt["best_global_step"] == best["global_step"]
            and receipt["best_val_loss"] == best["val_loss"], "Best validation selection differs")
    manager = CheckpointManager(RUN, MODEL)
    terminal = manager.verify_checkpoint(receipt["terminal"], receipt["terminal_sha256"], parent["contract"])
    require(torch.equal(terminal["sampler_state"], rng) and terminal["metrics"] == history[-1],
            "Terminal checkpoint RNG or metrics mismatch")
    require(all(int(s["step"]) == terminal["global_step"] for s in terminal["optimizer_state_dict"]["state"].values()),
            "Terminal optimizer is incomplete")
    best_sha = receipt["best_sha256"]
    selected = manager.verify_checkpoint(receipt["best"], best_sha, parent["contract"])
    pointer = read(manager.best_pointer_path)
    require(Path(receipt["best"]).name == pointer["checkpoint"] and best_sha == pointer["sha256"]
            and (selected["epoch"], selected["global_step"]) == (best["epoch"],best["global_step"])
            and selected["metrics"] == best, "Selected checkpoint differs from registered best")
    probe = read(RUN / "probe_selected.json")
    state_sha = model_state_sha256(selected["model_state_dict"])
    require(probe["checkpoint_sha256"] == best_sha and probe["model_state_sha256"] == state_sha
            and probe["checkpoint_global_step"] == best["global_step"]
            and probe["successful_term_frame_checks"] == 34 and probe["terms_per_frame"] == 17,
            "Probe receipt does not bind to selected weights")
    require([(f["case"], f["step"]) for f in probe["frames"]] == [("re200k",320),("re200k",656)], "Probe frame mismatch")
    for frame in probe["frames"]:
        require([t["term"] for t in frame["terms"]] == ["enstrophy", *(f"spectrum_{i}" for i in range(16))],
                "Probe term coverage mismatch")
        for term in frame["terms"]:
            require(term["field_decoder_gradient_absent"] and set(term["gradient_l2"]) == {"latent","encoder_stem","probe_head"}
                    and all(math.isfinite(v) and v > 0 for v in term["gradient_l2"].values()), "Probe gradient mismatch")
    pair = [parent_report["checkpoint_sha256"], best_sha]
    metrics = [read(EVAL / sha / "comparison.json") for sha in pair]
    panels = [read(EVAL / sha / "development/g50/score.json") for sha in pair]
    for sha, m, panel in zip(pair, metrics, panels, strict=True):
        require(m["sha256"] == panel["checkpoint_sha256"] == sha and m["internal_frames"] == 18
                and m["development_frames"] == 298 and not m["blind_used"] and not panel["blind_used"],
                "Development frame count or weight identity differs")
        require({c:(r["frames"], r["first_step"],r["last_step"]) for c,r in panel["cases"].items()}
                == {"re40k":(149,753,901),"re500k":(149,1053,1201)}, "Development time ranges differ")
    for k in ("precision","code_sha256","spectral_program_sha256","pressure_readout"):
        require(panels[0][k] == panels[1][k], f"Development reference differs for {k}")
    require(metrics[0]["energy_definitions"] == metrics[1]["energy_definitions"] and
            metrics[0]["count_by_case"] == metrics[1]["count_by_case"], "Metric definitions differ")
    def compare(a,b):
        require(set(a) == set(b), "Metric inventories differ")
        return {k: dict(parent=a[k], selected=b[k],
                        change=np.subtract(b[k], a[k]).tolist()) for k in a}
    cases = {}
    for c in ("re40k", "re500k"):
        cases[c] = {}
        for section in ("fields", "energy_ratios_to_cfd"):
            old, new = ({k:v["g50"] for k,v in m[section][c].items()} for m in metrics)
            cases[c][section] = compare(old,new)
        old, new = (read(EVAL / sha / f"energy/case_{c}.json") for sha in pair)
        for key in ("steps", "frames", "shape_zyx", "spacing_zyx_m", "fluid_cells", "k_edges_rad_m", "k_centers_rad_m"):
            require(old[key] == new[key], f"Development spectrum geometry or panel differs for {c}/{key}")
        obs, ref, candidate = (arm["shell_energy_m2_s2"] for arm in
                               (new["arms"]["cfd"], old["arms"]["g50"], new["arms"]["g50"]))
        np.testing.assert_allclose(obs, old["arms"]["cfd"]["shell_energy_m2_s2"], rtol=1e-8, atol=1e-12)
        require(all(len(v) == 48 and all(math.isfinite(e) and e >= 0 for e in v)
                    for v in (obs,ref,candidate)), "Invalid 3-D shell energy")
        cases[c]["spectrum_3d"] = dict(k_centers_rad_m=new["k_centers_rad_m"],
              cfd_shell_energy_m2_s2=obs, parent_shell_energy_m2_s2=ref, selected_shell_energy_m2_s2=candidate)
    internal = compare(*(m["internal_relative_rmse"]["g50"] for m in metrics))
    return dict(best_checkpoint=receipt["best"], best_sha256=best_sha, parameter_sha256=state_sha,
                count_model_state_values=sum(t.numel() for t in selected["model_state_dict"].values()),
                terminal_checkpoint=receipt["terminal"], terminal_sha256=receipt["terminal_sha256"],
                probe_terms_verified=34, internal_18_frame_metrics=internal,
                development_298_frame_metrics=cases, energy_definitions=metrics[0]["energy_definitions"],
                evaluation_reports=[str(EVAL / sha / "comparison.json") for sha in pair])


def main(progress):
    spec = read(RUN / "protocol.json")
    for name,digest in spec["source_sha256"].items():
        require(sha256_file(Path(__file__).with_name(name)) == digest, f"Registered source changed: {name}")
    receipt = None if progress else read(RUN / "completed.json")
    history = read(RUN / "history.json")
    require(bool(history), "No full G51 epoch is available")
    origin = read(ORIGIN / "completed.json")
    require(origin["checkpoint_sha256"] == spec["parent_sha256"], "Wrong G50 parent")
    parent = CheckpointManager(ORIGIN,MODEL).verify_checkpoint(origin["checkpoint"], spec["parent_sha256"])
    require(parent["epoch"] == spec["start_epoch"] and parent["global_step"] == spec["parent_step"], "Wrong starting step")
    cuts, checks = replay(history, spec)
    rng = check_coverage(history, parent, read(DATA / "stage1_identity.json"))
    rows = [parent["metrics"], *history]
    best = min(rows, key=lambda r:r["val_loss"])
    output = dict(mode="progress" if progress else "terminal", first_epoch=history[0]["epoch"], last_epoch=history[-1]["epoch"],
                  parent_sha256=spec["parent_sha256"], parent_val_loss=rows[0]["val_loss"],
                  best_epoch=best["epoch"], best_val_loss=best["val_loss"], updates_verified=141*len(history),
                  frames_per_epoch=CASES, frame_orders_verified=len(history), lr_reductions=cuts,
                  last_checks=checks[-spec["stable_consecutive_checks"]:], tolerance=spec["maximum_relative_change"],
                  internal_validation_frames=18, blind_used=False)
    if not progress:
        output.update(final_checks(receipt,parent,origin,history,best,rng,spec,checks))
    dest = RUN / ("progress_audit" if progress else "")
    dest.mkdir(exist_ok=True)
    chart(history, parent["metrics"], cuts, best, dest/"convergence.png")
    target = dest / "verification.json"
    temp = target.with_suffix(".pending")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    temp.replace(target)
    print(target, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--progress", action="store_true", help="audit published epochs without a terminal certificate")
    main(cli.parse_args().progress)
