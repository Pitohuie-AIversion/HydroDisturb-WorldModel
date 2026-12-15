"""Train or evaluate the joint DC-AE and Clean/Query Flow Matching model on Re350k."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from flow3d.data.re350k_windows import load_re350k_windows
from flow3d.data.schema import load_yaml_or_json_config
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.forecast_diagnostics import write_forecast_snapshot
from flow3d.training.joint_forecast import JointForecast, step_batch, validate
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, Stage1TensorBoard
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, CheckpointManager, sha256_file


HISTORY, HORIZON, SEED = 4, 2, 42
STAGE2_WIDTH, STAGE2_HEADS, STAGE2_DEPTH = 256, 4, 6
EULER_STEPS, SOURCE_SIGMA, FLOW_LOSS_WEIGHT = 4, 0.05, 1.0
CHECKPOINT_NAME = "dc_ae_flow_matching_joint"
CHECKPOINT_SCHEMA = "flow3d.stage2.joint.oracle_b.fm.v1"


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def build_model(ae_config, *, width, heads, depth, patch_size, ode_steps, source_sigma):
    ae = Flow3DStage1Autoencoder.from_config(ae_config)
    dynamics = FlowMatchingForecaster(
        ae_config["encoder"]["latent_channels"], history_length=HISTORY, width=width, num_heads=heads,
        patch_size=patch_size, spatiotemporal_depth=depth, ode_steps=ode_steps, source_sigma=source_sigma,
    )
    dynamics.dynamics.background_rate.requires_grad_(False)
    return JointForecast(ae, dynamics)


def initialize(manifest):
    ae_config = load_yaml_or_json_config(REPO / "configs/flow3d/stage1.yaml")
    ae_config["spatial_transformer"] = {"enabled": False}
    ae_config["latent_contract_version"] = "latent.flow3d.dc_ae_conv.v1"
    ae_config["grid"].update(
        spacing_zyx=manifest["spacing_over_d_zyx"],
        spacing_zyx_m=manifest["spacing_m_zyx"],
        cylinder_diameter_m=manifest["diameter_m"],
    )
    model = build_model(
        ae_config, width=STAGE2_WIDTH, heads=STAGE2_HEADS, depth=STAGE2_DEPTH,
        patch_size=1, ode_steps=EULER_STEPS, source_sigma=SOURCE_SIGMA,
    )
    return model, ae_config


def evaluate_checkpoint(path, val, geometry, split, device):
    path = path.resolve(strict=True)
    manager = CheckpointManager(path.parent, CHECKPOINT_NAME)
    payload = manager.verify_checkpoint(path)
    config = payload["config"]
    contract = payload["contract"]
    if (
        contract.get("schema") != CHECKPOINT_SCHEMA or contract.get("split_sha256") != split
        or config["history_frames"] != HISTORY or config["horizon"] != HORIZON
        or config["ode_steps"] != EULER_STEPS
    ):
        raise ValueError("Expected a joint Re350k Flow Matching checkpoint on this split with four Euler steps")
    model = build_model(
        config["stage1_config"], width=config["model_width"], heads=config["num_heads"],
        depth=config["spatiotemporal_depth"], patch_size=config["patch_size"],
        ode_steps=config["ode_steps"], source_sigma=config["source_sigma"],
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    del payload
    return validate(
        model.to(device), val, geometry, config["condition"], HISTORY,
        device=device, amp=device.type == "cuda", sample_seed=config["inference_seed"],
    )


def audit_gradients(model):
    modules = {"encoder": model.ae.encoder, "decoder": model.ae.decoder,
               "head_a": model.ae.head, "dynamics": model.dynamics}
    audit = {}
    for name, module in modules.items():
        norms = [parameter.grad.detach().norm() for parameter in module.parameters() if parameter.grad is not None]
        norm = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"First update did not reach {name}: gradient norm={norm}")
        audit[name] = norm
    return audit


def record_validation(tb, result, step):
    tb.writer.add_scalar("validation/forecast_loss", result["val_loss"], step)
    for row in result["per_lead"]:
        for model in ("forecast", "persistence_same_b"):
            for metric, value in row[model].items():
                tb.writer.add_scalar(f"validation/H{row['lead']}/{model}/{metric}", value, step)
    tb.writer.flush()


def fit(model, optimizer, train, val, geometry, config, output):
    epochs = config["epochs"]
    save_interval = config.get("save_interval", DEFAULT_CHECKPOINT_INTERVAL)
    if save_interval < 1:
        raise ValueError("Stage 2 checkpoint interval must be positive")
    manager = CheckpointManager(output / "checkpoints", CHECKPOINT_NAME, contract=config["contract"])
    condition = config["condition"]
    spacing_m = config["stage1_config"]["grid"]["spacing_zyx_m"]
    device = geometry.device
    parameters = [p for p in model.parameters() if p.requires_grad]
    step = 0
    best_loss = math.inf
    options = {"device": device, "amp": True}
    validation_options = {**options, "sample_seed": config["inference_seed"]}
    noise_rng = torch.Generator(device=device).manual_seed(config["seed"] + 2)
    started = perf_counter()
    with Stage1TensorBoard(output / "tensorboard", "dc-ae-joint-stage2") as tb:
        print(f"TensorBoard={tb.log_dir}", flush=True)
        initial = validate(model, val, geometry, condition, HISTORY, **validation_options)
        record_validation(tb, initial, 0)
        print("INITIAL VALIDATION", initial, flush=True)
        history = []
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = matching_sum = 0.
            snapshot_step = None
            for batch in train:
                optimizer.zero_grad(set_to_none=True)
                errors, matching, _, _, _ = step_batch(
                    model, batch, geometry, condition, HISTORY, generator=noise_rng, train_matching=True, **options,
                )
                components = errors.mean(dim=(0, 1))
                loss = components.sum() + config["flow_loss_weight"] * matching
                loss.backward()
                audit = audit_gradients(model) if step == 0 else None
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                total, velocity, pressure, flow_mse = torch.cat((
                    loss.detach().view(1), components.detach(), matching.detach().view(1),
                )).tolist()
                loss_sum += total * len(batch["norm"])
                matching_sum += flow_mse * len(batch["norm"])
                if audit is not None:
                    write_json(output / "first_update_gradients.json", audit)
                    print("FIRST UPDATE GRADIENTS", audit, flush=True)
                if step == 1 or step % DEFAULT_STEP_INTERVAL == 0:
                    for name, value in (("loss", total), ("velocity_loss", velocity),
                                        ("pressure_loss", pressure), ("flow_matching_mse", flow_mse),
                                        ("grad_norm", float(grad_norm)),
                                        ("lr_dynamics", optimizer.param_groups[0]["lr"]),
                                        ("lr_ae", optimizer.param_groups[1]["lr"])):
                        tb.writer.add_scalar(f"step/{name}", value, step)
                    tb.writer.flush()
                    print(f"UPDATE {step}/{config['total_updates']} loss={total:.6g} "
                          f"fm_mse={flow_mse:.6g}", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    snapshot = write_forecast_snapshot(
                        tb.writer, step, model, val, geometry, condition, HISTORY, spacing_m, **validation_options,
                    )
                    snapshot_step = step
            result = snapshot if snapshot_step == step else validate(
                model, val, geometry, condition, HISTORY, **validation_options,
            )
            result.update(epoch=epoch, global_step=step, train_loss=loss_sum / len(train.dataset),
                          train_flow_matching_mse=matching_sum / len(train.dataset))
            record_validation(tb, result, step)
            best = result["val_loss"] < best_loss
            best_loss = min(best_loss, result["val_loss"])
            history.append(result)
            if best or epoch == epochs or epoch % save_interval == 0:
                manager.save_checkpoint(
                    epoch, step, model, optimizer, config=config, metrics=result, is_best=best,
                    dataloader_state={"generator_state": train.generator.get_state(),
                                      "noise_generator_state": noise_rng.get_state()},
                )
            write_json(output / "training_summary.json", {
                "config": config, "global_steps": step, "history": history, "initial_validation": initial,
                "best_checkpoint": json.loads(manager.best_pointer_path.read_text()),
                "fit_seconds": perf_counter() - started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                "tensorboard_dir": str(tb.log_dir),
            })
            print("VALIDATION", result, flush=True)
        print(f"FINISHED {step} updates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-archive", type=Path, required=True)
    run_mode = parser.add_mutually_exclusive_group(required=True)
    run_mode.add_argument("--output-dir", type=Path, help="Train and write a new run")
    run_mode.add_argument("--evaluate-checkpoint", type=Path, help="Evaluate a joint checkpoint on the validation split")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("positive epochs, batch size and learning rate required")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Select one BF16 GPU via CUDA_VISIBLE_DEVICES")
    torch.manual_seed(SEED)
    torch.set_num_threads(16)
    device = torch.device("cuda:0")
    train, val, manifest = load_re350k_windows(args.data_archive, HISTORY, HORIZON)
    split = sha256_file(args.data_archive / "split_manifest.json")
    val_loader = DataLoader(val, batch_size=args.batch_size, pin_memory=True,
                            generator=torch.Generator().manual_seed(SEED + 1))
    if args.evaluate_checkpoint is not None:
        result = evaluate_checkpoint(args.evaluate_checkpoint, val_loader, val.geometry.to(device), split, device)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    model, ae_config = initialize(manifest)
    model.to(device)
    condition = {
        "reynolds_number": manifest["reynolds_number"], "u0_m_s": manifest["u0_m_s"],
        "diameter_m": manifest["diameter_m"], "dt_phys_s": manifest["dt_s"],
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    loaders = (DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=True,
                          generator=torch.Generator().manual_seed(SEED)),
               val_loader)
    lr = args.learning_rate
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.dynamics.parameters() if p.requires_grad], "lr": lr},
        {"params": model.ae.parameters(), "lr": 0.1 * lr},
    ], weight_decay=1e-3)
    predictor = model.dynamics.dynamics
    config = {
        "contract": {"schema": CHECKPOINT_SCHEMA, "reynolds_number": 350000,
                     "b_rule": "true_future_readout_only", "split_sha256": split,
                     "ae_spatial_transformer": False, "initialization": "random",
                     "spatiotemporal_depth": predictor.spatiotemporal_depth},
        "stage1_config": ae_config, "condition": condition, "history_frames": HISTORY, "horizon": HORIZON,
        "patch_size": predictor.patch_size, "dynamics": "clean_query_flow_matching",
        "model_width": model.dynamics.width, "num_heads": model.dynamics.num_heads,
        "spatiotemporal_depth": predictor.spatiotemporal_depth,
        "ffn_dim": predictor.spatiotemporal_blocks[0].spatial.mlp[0].out_features,
        "ode_solver": "explicit_euler", "ode_steps": model.dynamics.ode_steps,
        "source_sigma": model.dynamics.source_sigma, "flow_loss_weight": FLOW_LOSS_WEIGHT,
        "inference_seed": SEED + 3,
        "batch_size": args.batch_size, "seed": SEED, "precision": "bf16", "epochs": args.epochs,
        "save_interval": DEFAULT_CHECKPOINT_INTERVAL,
        "train_windows": len(train), "val_windows": len(val),
        "total_updates": len(loaders[0]) * args.epochs, "lr_dynamics": lr, "lr_ae": 0.1 * lr,
    }
    write_json(output / "budget.json", config)
    print(f"REGISTERED Re350k joint Stage 2: {len(train)} train / {len(val)} val windows, "
          f"{args.epochs} epochs, {config['total_updates']} updates, BF16, "
          f"patch={config['patch_size']}, width={config['model_width']}, heads={config['num_heads']}, "
          f"FFN={config['ffn_dim']}, depth={config['spatiotemporal_depth']}, Euler={config['ode_steps']}, "
          f"random initialization, lr={lr:g}/{0.1 * lr:g}", flush=True)
    fit(model, optimizer, *loaders, train.geometry.to(device), config, output)


if __name__ == "__main__":
    main()
