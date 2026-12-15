"""Run fresh DC-AE pretraining followed by online Clean/Query training."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import runpy
import sys

import torch
import torch.distributed as dist

from train_re350k_dc import load_inputs

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from flow3d.data.schema import load_yaml_or_json_config
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.re350k_rollout_diagnostics import DEFAULT_ROLLOUT_INTERVAL
from flow3d.training.re350k_stage2_ddp import (
    AE_LR_RATIO, DEFAULT_MAX_NATIVE_HORIZON, DEFAULT_NUM_LEAD_BANDS, HISTORY, LEARNED_B, STAGE2_ROLLOUTS,
    TRUE_B_FEEDBACK, fit_stage2, load_stage2_temporal_windows, load_stage2_windows, resolve_cadence_stride,
    resolve_direct_horizon_and_bands, resolve_stage2_learning_rate, resolve_stage2_rollout,
    stage2_convergence_run_suffix,
)
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, allocate_tensorboard_run, tensorboard_run_name
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, sha256_file


SEED = 42
STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 50


def stage1_config(reference, manifest, epochs, output, *, global_batch, per_gpu_batch):
    config = load_yaml_or_json_config(REPO / "configs/flow3d/stage1.yaml")
    for section in ("grid", "normalizer", "runtime", "training"):
        config[section] = dict(reference["config"][section])
    config["codec"] = "dc_ae"
    config["spatial_transformer"] = {"enabled": False}
    config["latent_contract_version"] = "latent.flow3d.dc_ae_conv.v1"
    config["probe"]["enabled"] = False
    config["loss"]["divergence_weight"] = reference["config"]["loss"]["divergence_weight"]
    config["runtime"].update(num_gpus=1, strategy="single_gpu", cpu_threads=8, per_gpu_batch_size=per_gpu_batch)
    config["training"].update(
        max_epochs=epochs, save_dir=str(output), batch_size=global_batch, tensorboard=True,
        save_interval=DEFAULT_CHECKPOINT_INTERVAL,
        tensorboard_step_every=DEFAULT_STEP_INTERVAL, tensorboard_diagnostics_every=1,
    )
    config["grid"].update(
        spacing_zyx=manifest["spacing_over_d_zyx"], spacing_zyx_m=manifest["spacing_m_zyx"],
        cylinder_diameter_m=manifest["diameter_m"],
    )
    return config


def run(args, *, device, rank):
    from flow3d.training.re350k_stage1_ddp import fit_stage1

    world_size = dist.get_world_size()
    global_batch = args.per_gpu_batch * world_size
    archive, output = args.data_archive.resolve(), args.output_dir.resolve()
    registered = [None]
    if rank == 0:
        output.mkdir(parents=True)
        print(f"Verifying Re350k artifacts on {world_size} GPU(s).", flush=True)
        if args.smoke:
            registered[0] = tuple(json.loads((archive / f"{name}.json").read_text())
                                  for name in ("budget", "split_manifest", "frame_order"))
        else:
            registered[0] = load_inputs(archive)
    dist.broadcast_object_list(registered, src=0, device=device)
    reference, manifest, orders = registered[0]
    _, update_rule, b_mode = resolve_stage2_rollout(args.stage2_rollout, args.b_mode)
    oracle_b_feedback = b_mode == "oracle_feedback"
    cadence_stride = resolve_cadence_stride(
        manifest, cadence_stride=args.cadence_stride,
        auto_cadence=args.auto_cadence, target_dt_ctu=args.target_dt_ctu,
    )
    horizon, lead_bands = resolve_direct_horizon_and_bands(
        args.stage2_rollout, b_mode, cadence_stride,
        max_native_horizon=args.max_native_horizon, num_lead_bands=args.num_lead_bands,
    )
    predictor_lr, lr_schedule = resolve_stage2_learning_rate(b_mode, args.stage2_predictor_lr, args.lr_schedule)
    stage2_split, stage2_test = None, None
    if cadence_stride != 1 or args.temporal_80_20:
        stage2_train, stage2_val, window_manifest, stage2_split, stage2_test = load_stage2_temporal_windows(
            archive, HISTORY, horizon, update_rule=update_rule, cadence_stride=cadence_stride,
            lead_bands=lead_bands,
        )
        val_horizon = stage2_test.horizon
    else:
        stage2_train, stage2_val, window_manifest = load_stage2_windows(
            archive, HISTORY, horizon, update_rule=update_rule, cadence_stride=cadence_stride,
            lead_bands=lead_bands,
        )
        val_horizon = stage2_val.horizon
    if window_manifest != manifest:
        raise ValueError("Stage 1 and Stage 2 split manifests must be identical")
    if args.smoke:
        orders = [orders[0][:2 * global_batch - 1]]
    elif len(orders) != STAGE1_EPOCHS:
        raise ValueError("Expected three registered Stage 1 frame orders")
    stage2_epochs = 1 if args.smoke else args.stage2_epochs
    stage1_output = output / "stage1"
    stage2_output = output / "stage2"
    config = stage1_config(reference, manifest, len(orders), stage1_output,
                           global_batch=global_batch, per_gpu_batch=args.per_gpu_batch)
    archive_driver = runpy.run_path(str(archive / "train_maisi.py"))
    frames = archive_driver["Frames"]
    training, validation = frames("train", manifest), frames("val", manifest)
    ae = Flow3DStage1Autoencoder.from_config(config).to(device)
    training_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        ae.parameters(), lr=training_cfg["learning_rate"],
        betas=tuple(training_cfg["betas"]), weight_decay=training_cfg["weight_decay"],
    )
    tensorboard_run_dir = None
    if rank == 0:
        ffn_dim = args.ffn_dim or 2 * args.predictor_width
        name = tensorboard_run_name(
            reynolds_number=350000, model="DC-AE", stage="Stage 1+2", gpu_count=world_size,
            per_gpu_batch_size=args.per_gpu_batch, predictor=(args.stage2_depth, args.predictor_width, ffn_dim),
        )
        if update_rule != "direct_lead" and args.stage2_rollout != "legacy":
            name += f" - Stage 2 H{horizon} - {'Full rate' if update_rule == 'latent_rate' else 'Fixed inertia'}"
        name += stage2_convergence_run_suffix(
            lead_bands, b_mode=b_mode, cadence_stride=cadence_stride, predictor_lr=predictor_lr,
            lr_schedule=lr_schedule, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
        )
        if args.temporal_80_20 and cadence_stride == 1:
            name += " - temporal 80-20"
        tensorboard_run_dir = allocate_tensorboard_run(args.tensorboard_dir or output / "tensorboard", name)
        plan = {
            "schema": "flow3d.re350k.dc.two_stage_pipeline.v1", "smoke": args.smoke,
            "reynolds_number": 350000, "source": manifest["source"],
            "split_sha256": sha256_file(archive / "split_manifest.json"),
            "tensorboard_run_dir": str(tensorboard_run_dir),
            "devices": list(range(world_size)), "global_batch": global_batch, "precision": "bf16", "seed": SEED,
            "probe_enabled": False, "stage1": config,
            "stage1_update_budget": sum((len(order) + global_batch - 1) // global_batch for order in orders),
            "stage2_update_budget": (
                2 if args.smoke else (len(stage2_train) + global_batch - 1) // global_batch * stage2_epochs
            ),
            "stage2": {
                "epochs": stage2_epochs, "history": HISTORY, "horizon": horizon,
                "validation_horizon": val_horizon, "update_rule": update_rule,
                "predictor": f"dimensionless_{update_rule}" if b_mode == LEARNED_B else f"clean_query_{update_rule}",
                "patch_size": 1, "width": args.predictor_width,
                "heads": 4, "depth": args.stage2_depth, "ffn_dim": ffn_dim,
                "future_b": (
                    "learned_dimensionless" if b_mode == LEARNED_B
                    else ("ground_truth_decode_and_feedback" if oracle_b_feedback else "ground_truth_decode_only")
                ),
                "cadence_stride": cadence_stride,
                "include_reynolds": args.include_reynolds,
                "ae_initialization": "stage1_raw_final",
                "ae_optimizer_state": "carry_stage1_adamw", "lr_predictor": predictor_lr,
                "lr_ae": predictor_lr * AE_LR_RATIO,
                "lr_schedule": lr_schedule, "warmup_steps": args.warmup_steps, "min_lr_ratio": args.min_lr_ratio,
                "per_gpu_microbatch_size": args.stage2_microbatch or args.per_gpu_batch,
            },
        }
        if stage2_train.lead_bands is not None:
            plan["stage2"]["sampled_lead_bands"] = stage2_train.lead_bands
        archive_driver["write"](output / "pipeline_plan.json", plan)
        print(f"PIPELINE START random Stage 1 initialization, Stage1={len(orders)} epochs "
              f"Stage2={stage2_epochs} epochs {args.stage2_rollout} GPUs={world_size} global_batch={global_batch} "
              "precision=bf16 probe=off patch=1", flush=True)
    final = fit_stage1(
        ae, optimizer, training, validation, orders, manifest, config, stage1_output,
        device=device, rank=rank, world_size=world_size, per_gpu_batch_size=args.per_gpu_batch,
        tensorboard_run_dir=tensorboard_run_dir,
    )
    if not optimizer.state:
        raise RuntimeError("Expected live Stage 1 AdamW moments at the Stage 2 handoff")
    if rank == 0:
        print(f"STAGE 2 HANDOFF raw Stage 1 final weights and live AdamW state: {final}", flush=True)
    fit_stage2(
        ae, optimizer, stage2_train, stage2_val, manifest, stage2_output, device=device,
        rank=rank, world_size=world_size, epochs=stage2_epochs, parent_checkpoint=final,
        per_gpu_batch_size=args.per_gpu_batch, spatiotemporal_depth=args.stage2_depth,
        predictor_width=args.predictor_width, ffn_dim=args.ffn_dim,
        tensorboard_rollout_every=args.tensorboard_rollout_every,
        tensorboard_run_dir=tensorboard_run_dir,
        max_updates_per_epoch=2 if args.smoke else None,
        update_rule=update_rule, oracle_b_feedback=oracle_b_feedback, predictor_lr=predictor_lr,
        lr_schedule=lr_schedule, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
        microbatch_size=args.stage2_microbatch, stage2_split=stage2_split,
        data_archive=args.data_archive, test_windows=stage2_test,
        b_mode=b_mode, b_loss_weight=args.b_loss_weight,
        cadence_stride=cadence_stride, include_reynolds=args.include_reynolds,
    )
    if rank == 0:
        print("PIPELINE FINISHED", flush=True)


def resume_stage2(args, *, device, rank):
    archive = args.data_archive.resolve()
    root = args.output_dir.resolve()
    output = root / "stage2"
    plan = json.loads((root / "pipeline_plan.json").read_text())
    summary = json.loads((output / "training_summary.json").read_text())
    previous, last = summary["config"], summary["history"][-1]
    expected_split_sha = previous["contract"].get("stage1_split_sha256", previous["contract"]["split_sha256"])
    if sha256_file(archive / "split_manifest.json") != expected_split_sha:
        raise ValueError("Stage 2 must resume on the original data split")
    update_rule = previous.get("update_rule", "mode_res")
    cadence_stride = previous.get("cadence_stride", 1)
    saved_bands = previous.get("sampled_lead_bands")
    lead_bands = tuple(tuple(band) for band in saved_bands) if saved_bands is not None else None
    stage2_split, stage2_test = None, None
    if "stage2_split" in previous:
        train, val, manifest, stage2_split, stage2_test = load_stage2_temporal_windows(
            archive, previous["history_frames"], previous["horizon"],
            update_rule=update_rule, cadence_stride=cadence_stride,
            lead_bands=lead_bands,
        )
    else:
        train, val, manifest = load_stage2_windows(
            archive, previous["history_frames"], previous["horizon"],
            update_rule=update_rule, cadence_stride=cadence_stride,
            lead_bands=lead_bands,
        )
    ae_config = previous["stage1_config"]
    ae = Flow3DStage1Autoencoder.from_config(ae_config).to(device)
    optimizer = torch.optim.AdamW(ae.parameters())
    epoch, step = last["epoch"], last["global_step"]
    checkpoint_name = summary.get(
        "latest_checkpoint", f"dc_ae_clean_query_joint_ddp_epoch_{epoch:06d}_step_{step:09d}.pt",
    )
    if (not isinstance(checkpoint_name, str) or Path(checkpoint_name).name != checkpoint_name
            or not checkpoint_name.endswith(".pt")):
        raise ValueError("Invalid Stage 2 resume checkpoint name in the training summary")
    checkpoint = output / "checkpoints" / checkpoint_name
    b_rule = previous["contract"]["b_rule"]
    fit_stage2(
        ae, optimizer, train, val, manifest, output, device=device, rank=rank, world_size=dist.get_world_size(),
        epochs=epoch + args.resume_stage2, resume_checkpoint=checkpoint,
        per_gpu_batch_size=previous["per_gpu_batch_size"], spatiotemporal_depth=previous["spatiotemporal_depth"],
        predictor_width=previous["model_width"], ffn_dim=previous.get("ffn_dim"),
        tensorboard_rollout_every=args.tensorboard_rollout_every,
        tensorboard_run_dir=plan.get("tensorboard_run_dir"),
        update_rule=update_rule,
        oracle_b_feedback=b_rule == TRUE_B_FEEDBACK,
        predictor_lr=previous["lr_dynamics"],
        lr_schedule=previous.get("lr_schedule", "constant"), warmup_steps=previous.get("warmup_steps"),
        min_lr_ratio=previous.get("min_lr_ratio", 0.1),
        microbatch_size=previous.get("per_gpu_microbatch_size"), stage2_split=stage2_split,
        data_archive=archive, test_windows=stage2_test,
        b_mode=b_rule, b_loss_weight=previous.get("b_loss_weight", 1.0),
        cadence_stride=cadence_stride, include_reynolds=previous.get("include_reynolds", False),
    )
    if rank == 0:
        print(f"STAGE 2 CONTINUATION FINISHED at epoch {epoch + args.resume_stage2}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensorboard-dir", type=Path, help="Log root for new runs (default: OUTPUT_DIR/tensorboard)")
    parser.add_argument("--per-gpu-batch", type=int, default=1)
    parser.add_argument("--stage2-epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--stage2-depth", type=int, default=6)
    parser.add_argument("--stage2-predictor-lr", type=float, default=None,
                        help="Predictor learning rate; AE uses 0.1 times this rate")
    parser.add_argument("--lr-schedule", choices=("auto", "constant", "warmup_cosine"), default="auto")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--max-native-horizon", type=int,
                        help=f"Native-frame horizon for stratified direct leads (default: {DEFAULT_MAX_NATIVE_HORIZON})")
    parser.add_argument("--num-lead-bands", type=int,
                        help=f"Targets per stratified direct-lead window (default: {DEFAULT_NUM_LEAD_BANDS})")
    parser.add_argument("--stage2-microbatch", type=int,
                        help="Stage 2 windows per GPU forward/backward before accumulating to the full batch")
    parser.add_argument("--stage2-rollout", choices=STAGE2_ROLLOUTS, default="legacy",
                        help="Stage 2 forecasting strategy")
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
                        help="Use CFD steps 1–1000 for Stage 2 training and 1001–1251 for evaluation")
    parser.add_argument("--predictor-width", type=int, default=256)
    parser.add_argument("--ffn-dim", type=int)
    parser.add_argument("--smoke", action="store_true", help="Run two full-grid updates per stage into a separate directory")
    parser.add_argument("--resume-stage2", type=int, metavar="ADDITIONAL_EPOCHS",
                        help="Resume the last Stage 2 checkpoint and train this many additional epochs")
    parser.add_argument("--tensorboard-rollout-every", type=int, default=DEFAULT_ROLLOUT_INTERVAL,
                        help="Stage 2 long-rollout plots every N optimizer updates (default: %(default)s; 0 disables)")
    args = parser.parse_args()
    if args.cadence_stride is not None and args.cadence_stride < 1:
        parser.error("--cadence-stride must be a positive integer")
    if not math.isfinite(args.b_loss_weight) or args.b_loss_weight <= 0:
        parser.error("--b-loss-weight must be positive and finite")
    if not math.isfinite(args.target_dt_ctu) or args.target_dt_ctu <= 0:
        parser.error("--target-dt-ctu must be positive and finite")
    if args.stage2_predictor_lr is not None and (
        not math.isfinite(args.stage2_predictor_lr) or args.stage2_predictor_lr <= 0
    ):
        parser.error("--stage2-predictor-lr must be positive and finite")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if not 0 <= args.min_lr_ratio <= 1:
        parser.error("--min-lr-ratio must be between zero and one")
    if args.max_native_horizon is not None and args.max_native_horizon < 1:
        parser.error("--max-native-horizon must be positive")
    if args.num_lead_bands is not None and args.num_lead_bands < 1:
        parser.error("--num-lead-bands must be positive")
    if args.stage2_microbatch is not None and not 1 <= args.stage2_microbatch <= args.per_gpu_batch:
        parser.error("--stage2-microbatch must be between one and --per-gpu-batch")
    if args.tensorboard_rollout_every < 0:
        parser.error("--tensorboard-rollout-every must be nonnegative")
    if args.resume_stage2 is not None and (args.resume_stage2 < 1 or args.smoke):
        parser.error("--resume-stage2 requires positive additional epochs and a regular run")
    if args.resume_stage2 is not None and args.stage2_rollout != "legacy":
        parser.error("--resume-stage2 restores the rollout from the run's checkpoint; omit --stage2-rollout")
    world_size = int(os.environ.get("WORLD_SIZE", 0))
    if world_size not in (1, 2) or torch.cuda.device_count() != world_size:
        parser.error("Use torchrun --standalone with one process per visible CUDA device (one or two)")
    if (min(args.per_gpu_batch, args.stage2_epochs, args.stage2_depth) < 1
            or (world_size == 2 and args.per_gpu_batch != 1)
            or args.predictor_width < 8 or args.predictor_width % 4
            or (args.ffn_dim is not None and args.ffn_dim < 1)):
        parser.error("Expected valid Stage 2 dimensions and a supported batch size (one per GPU for dual-GPU Stage 1)")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires BF16 on each GPU")
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        entrypoint = run if args.resume_stage2 is None else resume_stage2
        entrypoint(args, device=device, rank=dist.get_rank())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
