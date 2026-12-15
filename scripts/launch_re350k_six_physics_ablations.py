"""Print or explicitly launch the six- or ten-experiment Re350k Stage 2 ablation suite."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from flow3d.training.decoded_physics_losses import DECODED_OBSERVABLE_TERMS, HEAD_REGULARIZER_TERMS, resolve_physics_weight


def build_experiments(args):
    commands = []
    variants = [(term, args.stage1_checkpoint, ["--physics-term", term]) for term in DECODED_OBSERVABLE_TERMS]
    if args.suite == "ten":
        head_b_checkpoint = args.head_b_stage1_checkpoint or args.stage1_checkpoint
        variants = [
            ("velocity", args.stage1_checkpoint, ["--no-velocity-loss"]),
            ("pressure", args.stage1_checkpoint, ["--no-pressure-loss"]),
            *variants,
            ("coulomb", head_b_checkpoint, ["--no-potential-branch", "--physics-term", "coulomb"]),
            ("harmonic", head_b_checkpoint, ["--potential-branch", "--physics-term", "harmonic"]),
        ]
    physics_terms = (*DECODED_OBSERVABLE_TERMS, *HEAD_REGULARIZER_TERMS)
    for term, checkpoint, switches in variants:
        weight = resolve_physics_weight(term) if term in physics_terms else 0.0
        output = args.output_root.resolve() / term
        command = [
            "torchrun", "--standalone", "--nproc-per-node", str(args.nproc_per_node),
            str(REPO / "scripts" / "run_re350k_stage2_variant.py"),
            "--stage1-checkpoint", str(checkpoint.resolve()),
            "--data-archive", str(args.data_dir.resolve()), "--output-dir", str(output),
            "--per-gpu-batch", str(args.batch_size), "--stage2-rollout", "dimensionless-direct",
            "--b-mode", "learned_dimensionless", "--cadence-stride", "3", "--max-native-horizon", "180",
            "--num-lead-bands", "4", "--temporal-80-20", *switches,
        ]
        if term in physics_terms:
            command.extend(("--physics-weight", repr(weight)))
        if args.max_steps is not None:
            command.extend(("--max-steps", str(args.max_steps)))
        if args.paired_leads_all or term == "ay":
            command.append("--paired-leads")
        commands.append((term, weight, output, command))
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--suite", choices=("six", "ten"), default="six")
    parser.add_argument("--head-b-stage1-checkpoint", type=Path,
                        help="Parent for Coulomb and harmonic runs (defaults to --stage1-checkpoint, which must be Head-B for those runs)")
    parser.add_argument("--nproc-per-node", type=int, choices=(1, 2), default=1)
    parser.add_argument("--batch-size", type=int, default=4, help="Windows per GPU")
    parser.add_argument("--max-steps", type=int, help="Maximum optimizer updates per experiment")
    parser.add_argument("--gpus", help="Comma-separated CUDA device IDs, one per process")
    parser.add_argument("--paired-leads-all", action="store_true", help="Use paired leads in all experiments")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands without starting training (default)")
    mode.add_argument("--execute", action="store_true", help="Run the selected suite sequentially")
    args = parser.parse_args()

    if args.batch_size < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("--batch-size and --max-steps must be positive")
    devices = [str(i) for i in range(args.nproc_per_node)] if args.gpus is None else [
        value.strip() for value in args.gpus.split(",")
    ]
    if len(devices) != args.nproc_per_node or not all(devices) or len(set(devices)) != len(devices):
        parser.error("--gpus must specify one distinct device per process")
    visibility = ",".join(devices)
    try:
        experiments = build_experiments(args)
    except KeyError as exc:
        parser.error(f"Calibrated physics weight is unavailable for {exc.args[0]!r}")
    print(f"{'Term':<12} {'Weight':>12}  Output directory")
    for term, weight, output, _ in experiments:
        print(f"{term:<12} {weight:>12g}  {output}")
    print()
    for _, _, _, command in experiments:
        print(shlex.join([f"CUDA_VISIBLE_DEVICES={visibility}", *command]))
    if args.execute:
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": visibility}
        for _, _, _, command in experiments:
            subprocess.run(command, cwd=REPO, env=environment, check=True)


if __name__ == "__main__":
    main()
