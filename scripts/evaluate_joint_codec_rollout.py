"""Evaluate G54/G55 native CFD rollouts against the locked G53 development panel."""
import argparse
import fcntl
import os
from pathlib import Path

import h5py
import torch

import evaluate_g53_encoder_pair as previous


ROOTS = {
    "g54": (Path("/root/autodl-tmp/model/g54_full_encoder"), ("full",)),
    "g55": (Path("/root/autodl-tmp/model/g55_end_to_end"), ("frozen", "joint")),
}
REFERENCE = previous.RUN
v2 = previous.v2


@torch.inference_mode()
def run(experiment, root, arm):
    source_file = REFERENCE / "source/report.json"
    tolerance_panel = v2.read_json(REFERENCE / "eval/frozen/summary.json")
    source = v2.read_json(source_file)
    locked = tolerance_panel["identity"]
    ledger_path = previous.ARCHIVE / "verification.json"
    ledger = v2.read_json(ledger_path)
    assert not ledger["blind_used"] and not source["blind_used"] and not locked["blind_used"]
    assert v2.sha256_file(source_file) == locked["source_report_sha256"]
    assert v2.sha256_file(ledger_path) == locked["g52_ledger_sha256"]
    assert v2.sha256_file(previous.__file__) == locked["program_sha256"]
    assert v2.sha256_file(v2.__file__) == locked["v2_entrypoint_sha256"]
    assert previous.official.FINAL == v2.DEV_ORIGINS == source["dev_origins"]
    assert previous.GAMMA == source["anchor_residual_gamma_default"] == locked["gamma"]
    assert source["member_seeds"] == v2.MEMBER_SEEDS == locked["seeds"]

    model_dir = root / arm
    training_path = model_dir / "completed.json"
    training = v2.read_json(training_path)
    model_path, codec_path = model_dir / "forecaster.pt", model_dir / "codec.pt"
    codec_sha, model_sha = v2.sha256_file(codec_path), v2.sha256_file(model_path)
    assert codec_sha == training["codec_sha256"] and model_sha == training["forecaster_sha256"]
    assert training["updates"] == 135 and training["windows_seen"] == 3238
    manifest = v2.read_json(v2.DEFAULT_CACHE / "manifest.json")
    assert v2.sha256_file(v2.DEFAULT_CLIP) == manifest["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(v2.DEFAULT_CLIP)
    v2.apply_precision_flags(manifest)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    device = torch.device("cuda")
    codec, contract = v2._load_stage1_codec(codec_path, device)
    model, metadata = v2.load_flow_matching(model_path, device)
    model.eval()
    assert metadata["codec_sha256"] == codec_sha
    assert model.history_clock_cap == locked["history_clock_cap"] == 2
    assert model.ode_steps == locked["ode_steps"] == 4 and model.history_length == 4
    assert not codec.training and all(not p.requires_grad for p in codec.parameters())
    identity = {
        **locked, "arm": arm, "experiment": experiment,
        "codec": str(codec_path), "codec_sha256": codec_sha,
        "model": str(model_path), "model_sha256": model_sha,
        "training_report_sha256": v2.sha256_file(training_path),
        "wrapper_sha256": v2.sha256_file(__file__),
    }
    report = {"identity": identity, "cases": {}, "definitions": tolerance_panel["definitions"]}
    out = root / "eval" / arm
    for case, origins in v2.DEV_ORIGINS.items():
        leads = locked["leads"][case]
        assert set(leads) == {1, 2, *v2.DEV_LEADS[case]} and max(leads) == 100
        rows = []
        with h5py.File(v2.DEFAULT_DATA / f"{case}_wm_full_trajectory.h5", "r") as src:
            for issue in origins:
                row_path = out / case / f"issue{issue}.json"
                archive_path = previous.ARCHIVE / case / row_path.name
                assert v2.sha256_file(archive_path) == ledger["row_sha256"][f"{case}/{issue}"]
                archived = v2.read_json(archive_path)
                if row_path.exists():
                    row = v2.read_json(row_path)
                    if row["identity"] != identity:
                        raise ValueError(f"Stored rollout belongs to another model or scorer: {row_path}")
                else:
                    row = previous.evaluate_issue(src, case, issue, codec, contract, model, identity, archived, leads)
                    v2.write_json(row_path, row)
                matched = v2.read_json(REFERENCE / "eval/frozen" / case / row_path.name)
                assert row["history_sha256"] == matched["history_sha256"]
                assert row["target_sha256"] == matched["target_sha256"]
                assert row["k_edges_rad_m"] == matched["k_edges_rad_m"]
                rows.append(row)
                p = row["leads"]["100"]["scores"]["pressure_rmse_pa"]
                print(experiment, arm, case, issue, f"H100 pressure {p:.6f} Pa", flush=True)
        report["cases"][case] = previous.summarize(rows, leads, source, case, arm)
    report["completed"] = True
    v2.write_json(out / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=ROOTS)
    parser.add_argument("arm", choices=("full", "frozen", "joint"))
    args = parser.parse_args()
    root, allowed = ROOTS[args.experiment]
    if args.arm not in allowed:
        parser.error(f"{args.experiment} supports {allowed}")
    output = root / "eval" / args.arm
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.experiment, root, args.arm)
