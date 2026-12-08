"""Register and train the noisy-source Mode-FM on an existing frozen development cache."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from flow3d.data.latent_cache import load_latent_cache
from flow3d.models import conditions, dynamics
from flow3d.models import flow_matching as architecture
from flow3d.training import flow_matching as training
from stage1.io.manifest import sha256_file


def publish(path, record):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        name = Path(f.name)
        try:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(name, path)
        finally:
            name.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--fixed-history", action="store_true", help="retain all four historical frames during training")
    parser.add_argument("--gpu-memory-gib", type=float, default=12)
    parser.add_argument("--candidate-conditions", action="store_true",
                        help="use per-frame condition tokens, convective time positions and a conditioned background head")
    parser.add_argument("--structured-actions", action="store_true",
                        help="encode declared action direction, frequency and scheduled lead time in candidate models")
    args = parser.parse_args(argv)
    if args.structured_actions and not args.candidate_conditions:
        parser.error("--structured-actions requires --candidate-conditions")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.gpu_memory_gib * 2**30 / total), device)
    fingerprint = sha256_file(args.cache_manifest)
    if fingerprint != args.expected_cache_sha256:
        raise ValueError("development cache differs from its registered hash")
    cache = load_latent_cache(args.cache_manifest)
    if (cache.downstream_split_sha256 is None or not cache.segments
            or any(r["split"] not in {"train", "val"} for r in cache.segments)):
        raise ValueError("Mode-FM training requires a frozen train/validation development cache")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "forecaster.pt").exists() or (out / "training_summary.json").exists():
            raise FileExistsError(f"Mode-FM outputs already exist: {out}")
        settings = dict(epochs=args.epochs, seed=42, batch_size=2, learning_rate=2e-4, width=64, num_heads=4,
                        history_length=4, ode_steps=4, source_sigma=0.05, context_noise=0.01)
        if cache.contract.get("codec") == "maisi":
            settings["patch_size"] = 2
        if args.fixed_history:
            settings["fixed_history"] = True
        if args.candidate_conditions:
            settings["candidate_conditions"] = True
        if args.structured_actions:
            settings["structured_actions"] = True
        metadata = {**settings, "format": training.FORMAT, "cache_manifest_sha256": fingerprint,
                    "stage1_original_checkpoint_sha256": cache.contract["original_checkpoint_sha256"],
                    "downstream_split_sha256": cache.downstream_split_sha256, "ode_solver": "explicit_euler",
                    "member_seeds": list(training.MEMBER_SEEDS), "history_dropout": [4] if args.fixed_history else [1, 2, 4],
                    "rollout_train_steps": 2, "rollout_policy": "second CFM lead uses a detached history-only ODE sample",
                    "flow_path": "source=z_last+sigma*eps; x_tau=(1-tau)*source+tau*z_target; velocity target=z_target-source",
                    "initialization": "independent seed 42; observed secant plus learned state- and flow-time-dependent velocity",
                    "optimizer": "AdamW", "weight_decay": 1e-3, "clip_grad_norm": 1.0, "noise_rng_seed": 43,
                    "loss": "equal per-lead mean of CFM velocity MSE and background MSE scaled by last observed SI scales",
                    "training_precision": "bf16 attention/MLP and FP32 source, integration and loss" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "FP32",
                    "train_files": [r["file_name"] for r in cache.segments if r["split"] == "train"],
                    "score_test": False, "checkpoint_rule": "fixed final epoch",
                    "sources_sha256": {"cli/train_flow_matching.py": sha256_file(__file__),
                                       "models/flow_matching.py": sha256_file(architecture.__file__),
                                       "models/dynamics.py": sha256_file(dynamics.__file__),
                                       "models/conditions.py": sha256_file(conditions.__file__),
                                       "training/flow_matching.py": sha256_file(training.__file__)}}
        protocol = out / "protocol.json"
        if protocol.exists():
            existing = json.loads(protocol.read_text())
            if existing["settings"] != metadata:
                raise ValueError("existing Mode-FM registration differs from requested run")
        else:
            publish(protocol, {"registered_at_utc": datetime.now(timezone.utc).isoformat(), "settings": metadata})
        print(f"Registered Mode-FM protocol {sha256_file(protocol)}", flush=True)
        model, summary = training.train_flow_matching(cache.sequences("train"), device=device, **settings)
        metadata["protocol_sha256"] = sha256_file(protocol)
        training.save_flow_matching(model, out / "forecaster.pt", metadata)
        training.load_flow_matching(out / "forecaster.pt")
        summary.update({"metadata": metadata, "checkpoint_sha256": sha256_file(out / "forecaster.pt"),
                        "completed_at_utc": datetime.now(timezone.utc).isoformat()})
        publish(out / "training_summary.json", summary)
        print(f"Frozen Mode-FM {summary['checkpoint_sha256']}", flush=True)


if __name__ == "__main__":
    main()
