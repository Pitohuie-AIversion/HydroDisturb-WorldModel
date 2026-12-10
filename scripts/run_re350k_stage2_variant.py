"""Start a Re350k Stage 2 experiment from a completed Stage 1 checkpoint."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.utils.data import Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import json
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.re350k_rollout_diagnostics import DEFAULT_ROLLOUT_INTERVAL
from flow3d.training.re350k_stage2_ddp import (
    HISTORY, LEARNED_B, LR_DYNAMICS, STAGE2_ROLLOUTS, TRUE_B_FEEDBACK, fit_stage2,
    load_stage2_temporal_windows, load_stage2_windows, resolve_cadence_stride, resolve_stage2_rollout,
)
from flow3d.training.tensorboard import allocate_tensorboard_run, tensorboard_run_name
from stage1.io.checkpoint import CheckpointManager, sha256_file


def run(args, device, rank, world_size):
    checkpoint = args.stage1_checkpoint.resolve(strict=True)
    manager = CheckpointManager(checkpoint.parent, "dc_ae_head_a_ddp")
    payload = manager.verify_checkpoint(checkpoint)
    config = payload["config"]
    contract = payload["contract"]
    manifest_path = args.data_archive / "split_manifest.json"
    raw_manifest = json.loads(manifest_path.read_text())
    horizon, update_rule, b_mode = resolve_stage2_rollout(args.stage2_rollout, args.b_mode)
    oracle_b_feedback = b_mode == "oracle_feedback"
    cadence_stride = resolve_cadence_stride(
        raw_manifest, cadence_stride=args.cadence_stride,
        auto_cadence=args.auto_cadence, target_dt_ctu=args.target_dt_ctu,
    )
    stage2_split = None
    test = None
    if args.temporal_80_20:
        train, validation, manifest, stage2_split, test = load_stage2_temporal_windows(
            args.data_archive, HISTORY, horizon, update_rule=update_rule, cadence_stride=cadence_stride,
        )
        test_horizon = test.horizon
    else:
        train, validation, manifest = load_stage2_windows(
            args.data_archive, HISTORY, horizon, update_rule=update_rule, cadence_stride=cadence_stride,
        )
        test_horizon = validation.horizon
    stage1_epochs = config["training"]["max_epochs"]
    stage1_batch = config["training"]["batch_size"]
    stage1_updates = math.ceil(len(manifest["splits"]["train"]) / stage1_batch) * stage1_epochs
    if (
        payload["epoch"] != stage1_epochs or payload["global_step"] != stage1_updates
        or contract["schema"] != "flow3d.stage1.re350k.dc_conv.ddp.v1"
        or contract["split_sha256"] != sha256_file(manifest_path)
        or config["probe"]["enabled"] or config["spatial_transformer"]["enabled"]
    ):
        raise ValueError("Expected the Re350k convolutional DC-AE terminal Stage 1 checkpoint")
    ae = Flow3DStage1Autoencoder.from_config(config).to(device)
    ae.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(ae.parameters())
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    del payload
    output = args.output_dir.resolve()
    if rank == 0 and output.exists():
        raise FileExistsError(f"Use a fresh run directory: {output}")
    dist.barrier()
    tensorboard_run_dir = None
    if rank == 0:
        if args.probe_updates is None:
            name = tensorboard_run_name(
                reynolds_number=350000, model="DC-AE", stage="Stage 2", gpu_count=world_size,
                per_gpu_batch_size=args.per_gpu_batch, predictor=(args.stage2_depth, args.predictor_width, args.ffn_dim),
            )
            if update_rule == "direct_lead":
                name += " - Direct leads H1-H8 and H9-H100"
            elif args.stage2_rollout != "legacy":
                name += f" - H{horizon} - {'Full rate' if update_rule == 'latent_rate' else 'Fixed inertia'}"
            if args.stage2_predictor_lr != LR_DYNAMICS:
                name += f" - predictor LR {args.stage2_predictor_lr:g}"
            if b_mode == LEARNED_B:
                name += " - Learned b"
            if cadence_stride != 1:
                name += f" - stride {cadence_stride}"
            if args.temporal_80_20:
                name += " - temporal 80-20"
            tensorboard_run_dir = allocate_tensorboard_run(args.tensorboard_dir or output / "tensorboard", name)
        print(f"STAGE 2 reuse Stage 1 epoch={stage1_epochs} step={stage1_updates}; "
              f"GPUs={world_size} depth={args.stage2_depth} width={args.predictor_width} heads=4 ffn={args.ffn_dim} "
              f"batch_per_gpu={args.per_gpu_batch} "
              f"global_batch={world_size * args.per_gpu_batch} epochs={args.epochs} "
              f"rollout={args.stage2_rollout} b_mode={b_mode} stride={cadence_stride} "
              f"validation=H{test_horizon} probe_updates={args.probe_updates}",
              flush=True)
    fit_stage2(
        ae, optimizer, train, validation, manifest, output,
        device=device, rank=rank, world_size=world_size, epochs=args.epochs, parent_checkpoint=checkpoint,
        per_gpu_batch_size=args.per_gpu_batch, spatiotemporal_depth=args.stage2_depth, probe_updates=args.probe_updates,
        predictor_width=args.predictor_width, ffn_dim=args.ffn_dim,
        tensorboard_rollout_every=args.tensorboard_rollout_every,
        tensorboard_run_dir=tensorboard_run_dir,
        update_rule=update_rule, oracle_b_feedback=oracle_b_feedback,
        predictor_lr=args.stage2_predictor_lr, microbatch_size=args.stage2_microbatch, stage2_split=stage2_split,
        data_archive=args.data_archive, test_windows=test,
        b_mode=b_mode, b_loss_weight=args.b_loss_weight,
        cadence_stride=cadence_stride, include_reynolds=args.include_reynolds,
    )
    if rank == 0 and args.probe_updates is None:
        print("STAGE 2 FINISHED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-archive", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path, help="Log root (default: OUTPUT_DIR/tensorboard)")
    parser.add_argument("--per-gpu-batch", type=int, required=True)
    parser.add_argument("--stage2-depth", type=int, default=2)
    parser.add_argument("--stage2-predictor-lr", type=float, default=LR_DYNAMICS)
    parser.add_argument("--stage2-microbatch", type=int)
    parser.add_argument("--predictor-width", type=int, default=64)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--stage2-rollout", choices=STAGE2_ROLLOUTS, default="legacy",
                        help="Stage 2 forecasting strategy; direct-lead samples one short and one long target")
    parser.add_argument("--b-mode", choices=("oracle", "learned"), default="oracle",
                        help="Background statistics readout/supervision mode")
    parser.add_argument("--b-loss-weight", type=float, default=1.0)
    parser.add_argument("--cadence-stride", type=int, help="Fixed integer native-frame stride for this Reynolds case")
    parser.add_argument("--auto-cadence", action="store_true",
                        help="Select fixed integer cadence stride closest to --target-dt-ctu")
    parser.add_argument("--target-dt-ctu", type=float, default=0.28)
    parser.add_argument("--include-reynolds", action="store_true",
                        help="Enable Reynolds condition slot (keep off for single-Re training)")
    parser.add_argument("--temporal-80-20", action="store_true",
                        help="Use CFD steps 1–1000 for training and 1001–1251 for evaluation")
    parser.add_argument("--probe-updates", type=int)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--tensorboard-rollout-every", type=int, default=DEFAULT_ROLLOUT_INTERVAL,
                        help="Stage 2 long-rollout plots every N optimizer updates (default: %(default)s; 0 disables)")
    args = parser.parse_args()
    _, update_rule, b_mode = resolve_stage2_rollout(args.stage2_rollout, args.b_mode)
    if args.temporal_80_20 and update_rule != "direct_lead" and b_mode != LEARNED_B and (args.cadence_stride in (None, 1) and not args.auto_cadence):
        parser.error("--temporal-80-20 requires direct-lead, learned background mode, or strided cadence")
    if args.cadence_stride is not None and args.cadence_stride < 1:
        parser.error("--cadence-stride must be a positive integer")
    if not math.isfinite(args.b_loss_weight) or args.b_loss_weight <= 0:
        parser.error("--b-loss-weight must be positive and finite")
    if not math.isfinite(args.target_dt_ctu) or args.target_dt_ctu <= 0:
        parser.error("--target-dt-ctu must be positive and finite")
    if args.tensorboard_rollout_every < 0:
        parser.error("--tensorboard-rollout-every must be nonnegative")
    if min(args.epochs, args.per_gpu_batch, args.stage2_depth) < 1 or (
        args.probe_updates is not None and args.probe_updates < 1
    ):
        parser.error("epochs, batch size and probe updates must be positive")
    if not math.isfinite(args.stage2_predictor_lr) or args.stage2_predictor_lr <= 0:
        parser.error("--stage2-predictor-lr must be positive and finite")
    if args.stage2_microbatch is not None and not 1 <= args.stage2_microbatch <= args.per_gpu_batch:
        parser.error("--stage2-microbatch must be between one and --per-gpu-batch")
    if args.predictor_width < 8 or args.predictor_width % 4 or args.ffn_dim < 1:
        parser.error("predictor width must be a multiple of four and at least eight; FFN width must be positive")
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size not in (1, 2) or torch.cuda.device_count() != world_size:
        parser.error("Use torchrun --standalone with one process per visible CUDA device (one or two)")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(8)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 2 requires BF16 on each GPU")
    dist.init_process_group("nccl", device_id=device)
    try:
        run(args, device, dist.get_rank(), world_size)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
