"""Score the matched G57 checkpoints on six four-frame CFD development origins."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts import evaluate_g56_rollout_energy as g56
from scripts.evaluate_g56_rollout_energy import g52
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file

ARMS = ("control", "curriculum")
PARENT = g52.ARCHIVE / "stage2_fixed_eval_v2/checkpoints/fixed_fm/epoch04/forecaster.pt"
PARENT_SHA = "8561fd007986b34187951febf904a65dee7bdd1015eabe6e66040ec5563cac7d"
PANEL = PROJECT / "configs/flow3d/g56_energy_development.json"
ENERGIES = ("mean_field", "mean_members")


def identity_for(arm, checkpoint, protocol):
    # The G56 panel specifies origins, seeds and metrics. Noise belongs to the G57 model.
    return dict(arm=arm, checkpoint_sha256=sha256_file(checkpoint),
                codec_sha256=protocol["frozen_g51_sha256"], panel_sha256=g56.PROTOCOL_SHA256,
                script_sha256=sha256_file(__file__), scoring_sha256=sha256_file(g56.__file__),
                evaluator_sha256=sha256_file(g52.__file__), rollout_sha256=sha256_file(g52.native.__file__))


def load_models(checkpoint, protocol):
    cache_path = g52.RUN / "cache/manifest.json"
    if sha256_file(cache_path) != protocol["g52_cache_manifest_sha256"]:
        raise ValueError("G52 latent cache manifest differs from the registered panel")
    cache = g52.native.read(cache_path)
    clip = g52.ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    if sha256_file(clip) != cache["clip_weights_sha256"] or cache["clip_weights_sha256"] != protocol["clip_sha256"]:
        raise ValueError("unexpected CLIP weights for the frozen G51 codec")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    flags = cache["codec_precision"]
    if torch.__version__ != flags["torch"]:
        raise ValueError(f"G51 reference precision was registered with torch {flags['torch']}")
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    model, meta = load_flow_matching(checkpoint, g52.DEVICE)
    if (meta["codec_sha256"] != cache["codec_sha256"] or cache["codec_sha256"] != protocol["frozen_g51_sha256"]
            or meta["cache_manifest_sha256"] != protocol["g52_cache_manifest_sha256"]):
        raise ValueError("forecaster and evaluation codec/cache do not match")
    if (model.history_length != 4 or model.history_clock_cap != 2 or model.history_secant
            or model.ode_steps != 4 or not model.candidate_conditions
            or meta["member_seeds"] != protocol["ensemble_seeds"]):
        raise ValueError("checkpoint incompatible with the registered four-frame sampler")
    codec_path = cache_path.parent / "codec" / Path(cache["codec_path"]).name
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(codec_path, cache["codec_sha256"])
    codec = _model_from_payload(payload, g52.DEVICE).eval().requires_grad_(False)
    return model, codec, payload["contract"], meta


def validate_row(row, case, issue, identity, protocol):
    if (row["identity"] != identity or row["case"] != case or row["issue"] != issue
            or row["ensemble_seeds"] != protocol["ensemble_seeds"]
            or row["replayed_leads"] != protocol["native_leads"]
            or set(row["leads"]) != set(map(str, protocol["native_leads"]))):
        raise ValueError(f"existing row {case}/{issue} belongs to another run or panel")


@torch.inference_mode()
def evaluate_arm(arm, checkpoint, output, protocol, selected_case=None):
    identity = identity_for(arm, checkpoint, protocol)
    verified = g52.native.read(g52.RUN / "eval/verification.json")
    model, codec, contract, meta = load_models(checkpoint, protocol)
    if arm == "parent":
        if identity["checkpoint_sha256"] != PARENT_SHA:
            raise ValueError("the parent must be the registered H4 checkpoint")
    elif meta.get("name") != f"g57_{arm}" or meta.get("parent_sha256") != PARENT_SHA:
        raise ValueError(f"checkpoint is not the requested {arm} arm")
    if model.source_sigma != .015:
        raise ValueError("unexpected G57 sampler noise scale")
    for issues in zip(*protocol["origins"].values(), strict=True):
        for case, issue in zip(protocol["origins"], issues, strict=True):
            if selected_case is not None and case != selected_case:
                continue
            row_path = output / arm / case / f"issue{issue}.json"
            original = g52.RUN / "eval" / case / f"issue{issue}.json"
            ref_hash = sha256_file(original)
            if ref_hash != verified["row_sha256"][f"{case}/{issue}"]:
                raise ValueError(f"G52 reference row changed for {case}/{issue}")
            if row_path.exists():
                row = g52.native.read(row_path)
                validate_row(row, case, issue, identity, protocol)
                if row["reference_sha256"] != ref_hash:
                    raise ValueError(f"reference changed for {row_path}")
                continue
            ref = g52.native.read(original)
            if "FLOW3D_DATASET_DIR" in os.environ:
                ref["source"] = str(g52.DATA / Path(ref["source"]).name)
            torch.cuda.reset_peak_memory_stats()
            start = monotonic()
            row = g56.evaluate_origin(arm, case, issue, model, codec, contract, protocol, ref)
            row.update(identity=identity, reference_sha256=ref_hash, ensemble_seeds=protocol["ensemble_seeds"],
                       source_sigma=model.source_sigma, optimizer_updates=meta.get("optimizer_updates"),
                       elapsed_seconds=monotonic() - start, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
            validate_row(row, case, issue, identity, protocol)
            g52.native.save(row_path, row)
            print(arm, case, issue, "H100", row["leads"]["100"]["metrics"], flush=True)


def aggregate(snapshots):
    pooled = {key: g52.native.mean_rms([s[key] for s in snapshots]) for key in ("metrics", "hold_metrics")}
    for kind in ("truth", "hold", *ENERGIES):
        pooled[kind] = g52.average([s[kind] for s in snapshots])
    truth_spectrum = np.asarray(pooled["truth"]["shell_energy_m2_s2"])
    for kind in ("hold", *ENERGIES):
        shell = np.asarray(pooled[kind]["shell_energy_m2_s2"])
        pooled[kind]["relative_shell_l1_error"] = float(np.abs(shell - truth_spectrum).sum() / truth_spectrum.sum())
    pooled["mean_absolute_log_fluctuation_ratio"] = {
        kind: float(np.mean([abs(np.log(s[kind]["fluctuation_m2_s2"] / s["truth"]["fluctuation_m2_s2"]))
                             for s in snapshots])) for kind in ENERGIES}
    return pooled


def summarize(checkpoints, output, protocol):
    identities = {arm: identity_for(arm, path, protocol) for arm, path in checkpoints.items()}
    cases, differences = {arm: {} for arm in checkpoints}, {}
    for case, issues in protocol["origins"].items():
        rows = {arm: [] for arm in checkpoints}
        for issue in issues:
            for arm in checkpoints:
                row = g52.native.read(output / arm / case / f"issue{issue}.json")
                validate_row(row, case, issue, identities[arm], protocol)
                rows[arm].append(row)
            reference = rows["control"][-1]
            for arm in checkpoints:
                row = rows[arm][-1]
                for key in ("history_sha256", "reference_sha256", "source_sigma", "k_edges_rad_m", "dt_s", "dt_ctu"):
                    if row[key] != reference[key]:
                        raise ValueError(f"unpaired {key} for {case}/{issue}")
                for lead in reference["leads"]:
                    if row["leads"][lead]["target_sha256"] != reference["leads"][lead]["target_sha256"]:
                        raise ValueError(f"unpaired target for {case}/{issue} H{lead}")
        for arm in checkpoints:
            first = rows[arm][0]
            leads = {str(h): aggregate([r["leads"][str(h)] for r in rows[arm]]) for h in protocol["native_leads"]}
            cases[arm][case] = dict(origins=issues, dt_s=first["dt_s"], dt_ctu=first["dt_ctu"],
                                    k_edges_rad_m=first["k_edges_rad_m"], leads=leads,
                                    source_sigma=first["source_sigma"], optimizer_updates=first["optimizer_updates"])
        differences[case] = {}
        for h in map(str, protocol["native_leads"]):
            control, curriculum = (cases[arm][case]["leads"][h] for arm in ARMS)
            delta = {key: {k: curriculum[key][k] - v for k, v in control[key].items()}
                     for key in ("metrics", "mean_absolute_log_fluctuation_ratio")}
            delta["relative_shell_l1_error"] = {k: curriculum[k]["relative_shell_l1_error"] - control[k]["relative_shell_l1_error"]
                                                for k in ENERGIES}
            differences[case][h] = delta
    result = dict(format="flow3d.g57.paired-development.v1", blind_used=False, identities=identities,
                  native_leads=protocol["native_leads"], ensemble_seeds=protocol["ensemble_seeds"],
                  decoding="Direct per-member SI decode; score ensemble mean without blending or correction.",
                  cases=cases, curriculum_minus_control=differences)
    g52.native.save(output / "summary.json", result)
    print(output / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=(*ARMS, "parent", "both", "summarize"), default="both")
    p.add_argument("--run-dir", type=Path, default=g52.ARCHIVE / "g57_curriculum")
    for arm in ARMS:
        p.add_argument(f"--{arm}", type=Path, help=f"Path to the {arm} forecaster.pt")
    p.add_argument("--output", type=Path, help="Evaluation directory (defaults to RUN_DIR/evaluation)")
    p.add_argument("--case", choices=tuple(g52.FINAL), help="Evaluate one development trajectory")
    p.add_argument("--include-parent", action="store_true", help="Include the matched parent rows in the summary")
    args = p.parse_args()
    if args.case and args.arm in ("summarize", "both"):
        p.error("--case is only valid for a single arm")
    protocol = g52.native.read(PANEL)
    if sha256_file(PANEL) != g56.PROTOCOL_SHA256 or protocol["origins"] != g52.FINAL:
        raise ValueError("G56 reference development panel changed")
    checkpoints = {arm: getattr(args, arm) or args.run_dir / arm / "forecaster.pt" for arm in ARMS}
    if args.include_parent or args.arm == "parent":
        checkpoints["parent"] = PARENT
    output = args.output or args.run_dir / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if args.arm != "summarize":
        for arm in checkpoints if args.arm == "both" else (args.arm,):
            with (output / f".{arm}.{args.case or 'all'}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                evaluate_arm(arm, checkpoints[arm], output, protocol, args.case)
    if args.arm in ("both", "summarize"):
        summarize(checkpoints, output, protocol)


if __name__ == "__main__":
    main()
