#!/usr/bin/env python3
"""Reconstruct the recorded MAISI validation split from every saved Stage 1 EMA."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from flow3d.data.normalization import Flow3DNormalizer
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.physics.boundary import first_fluid_shell_mask
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


VELOCITY = "velocity_vector_rmse_m_s"
PRESSURE = "pressure_rmse_pa"
COUNT = "fluid_cell_count"
_UPDATE = re.compile(r"UPDATE (\d+)/(\d+) loss=(\S+) lr=(\S+) kl=(\S+)")


def recorded_updates(log, total):
    rows = []
    for line in log.read_text().splitlines():
        match = _UPDATE.fullmatch(line)
        if match is None:
            continue
        step, budget, loss, lr, kl = match.groups()
        rows.append({"step": int(step), "loss": float(loss), "learning_rate": float(lr), "posterior_kl": float(kl)})
        if int(budget) != total or not 1 <= int(step) <= total:
            raise ValueError(f"optimizer update outside the recorded budget: {line}")
    steps = [row["step"] for row in rows]
    if steps != sorted(set(steps)):
        raise ValueError("logged optimizer steps must be increasing and unique")
    return rows


def validation_data(run, split, config):
    directory = run / "data"
    arrays = {}
    for name in ("norm", "b", "geometry", "val_phys"):
        path = directory / f"{name}.npy"
        if name != "norm" and sha256_file(path) != split["prepared"][path.name]["sha256"]:
            raise ValueError(f"validation array changed since preparation: {path}")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    steps = split["splits"]["val"]
    loaded = split["loaded_steps"]
    if (
        loaded != split["splits"]["train"] + steps
        or set(loaded) & set(split["splits"]["test_held_out"])
        or not steps
    ):
        raise ValueError("prepared rows must contain only the registered training and validation split")
    grid = tuple(config["grid"]["spatial_shape_zyx"])
    shapes = {"norm": (len(loaded), 4, *grid), "b": (len(loaded), 6),
              "geometry": (2, *grid), "val_phys": (len(steps), 4, *grid)}
    for name, values in arrays.items():
        if values.shape != shapes[name] or values.dtype != np.float32:
            raise ValueError(f"invalid prepared {name} shape or dtype")
    norm = arrays["norm"][-len(steps):].copy()
    stats = arrays["b"][-len(steps):].copy()
    geometry = arrays["geometry"].copy()
    truths = arrays["val_phys"]
    fluid = geometry[0] > 0.5
    if int(fluid.sum()) != split["fluid_cells"]:
        raise ValueError("prepared mask does not match registered fluid cell count")
    options = config.get("normalizer", {})
    normalizer = Flow3DNormalizer(
        scale_floor_uvw=options.get("scale_floor_uvw", 1e-6),
        scale_floor_p=options.get("scale_floor_p", 1e-6),
    )
    for step, values, stat, truth in zip(steps, norm, stats, truths, strict=True):
        normalized, expected = normalizer.normalize_frame(truth, fluid)
        if not np.array_equal(normalized, values) or not np.array_equal(expected.as_array(), stat):
            raise ValueError(f"recorded input or b does not reproduce from the SI field at step {step}")
    return steps, norm, stats, geometry, truths


def restore_ema(manager, record, summary, split_digest, budget_digest):
    epoch = record["epoch"]
    step = record["global_step"]
    checkpoint = manager.save_dir / f"{manager.model_name}_epoch_{epoch:06d}_step_{step:09d}.pt"
    digest = sha256_file(checkpoint)
    expected = summary["best_checkpoint"]["sha256"] if epoch == summary["best_epoch"] else None
    if expected is not None and digest != expected:
        raise ValueError("best checkpoint SHA-256 differs from training summary")
    payload = manager.verify_checkpoint(checkpoint, expected_sha256=digest)
    contract = payload["contract"]
    config = summary["config"]
    if (
        (payload["epoch"], payload["global_step"], payload["model_name"]) != (epoch, step, manager.model_name)
        or payload["config_sha256"] != sha256_json(config)
        or payload["config"] != config
        or payload["contract_sha256"] != sha256_json(contract)
        or contract["split_sha256"] != split_digest
        or contract["budget_sha256"] != budget_digest
        or payload["ema_state_dict"] is None
    ):
        raise ValueError(f"checkpoint metadata differs from the registered run at epoch {epoch}")
    return payload["ema_state_dict"], {"path": str(checkpoint), "sha256": digest,
                                       "contract_sha256": payload["contract_sha256"], "weight_source": "ema"}


def reconstruct(model, device, batch_size, norm, stats, geometry, spacing_star):
    geom = torch.from_numpy(geometry[None]).to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        for start in range(0, len(norm), batch_size):
            x = torch.from_numpy(norm[start:start + batch_size]).to(device)
            b = torch.from_numpy(stats[start:start + batch_size]).to(device)
            g = geom.expand(len(x), -1, -1, -1, -1).contiguous()
            fields = model.decode(model.encode(x, g), g, b, spacing_star)["phys_fields"]
            if fields.dtype != torch.float32:
                raise ValueError(f"expected FP32 physical readout, got {fields.dtype}")
            yield from fields.cpu().numpy()


def frame_metrics(prediction, truth, fluid, shell):
    volumes = {}
    for name, region in (("fluid_volume", fluid), ("first_fluid_shell", shell)):
        metrics = score_forecast_frame_si(prediction, truth, region)
        volumes[name] = {key: metrics[key] for key in (COUNT, VELOCITY, PRESSURE)}
    return volumes


def pooled(frames):
    result = {}
    for region in ("fluid_volume", "first_fluid_shell"):
        rows = [frame[region] for frame in frames]
        count = sum(row[COUNT] for row in rows)
        result[region] = {"space_time_cell_count": count}
        for key in (VELOCITY, PRESSURE):
            result[region][key] = math.sqrt(math.fsum(row[key] ** 2 * row[COUNT] for row in rows) / count)
    return result


def save_figure(figure, output, writer, tag, step):
    figure.savefig(output, dpi=132, bbox_inches="tight")
    writer.add_figure(tag, figure, global_step=step, close=True)


def render_epoch_losses(records):
    groups = (
        ("Total training / checkpoint validation loss", (("train_loss", "Train total"), ("val_loss", "Validation selection"))),
        ("Normalized velocity-vector MSE", (("train_loss_vel", "Train"), ("val_loss_vel", "Validation"))),
        ("Normalized pressure MSE", (("train_loss_press", "Train"), ("val_loss_press", "Validation"))),
        ("Raw posterior KL", (("train_kl_loss", "Train"), ("val_kl_loss", "Validation"))),
        ("Weighted auxiliary loss, training", (("train_loss_aux", "Train"),)),
        ("Learning rate at epoch end", (("learning_rate", "Learning rate"),)),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.1), layout="constrained")
    epochs = [row["epoch"] for row in records]
    for axis, (title, curves) in zip(axes.flat, groups, strict=True):
        for key, label in curves:
            if all(key in row for row in records):
                axis.plot(epochs, [row[key] for row in records], marker="o", label=label)
        axis.set(title=title, xlabel="Saved epoch", xticks=epochs)
        axis.grid(alpha=0.22)
        if axis.lines:
            axis.legend(frameon=False)
    return figure


def render_logged_updates(rows):
    figure, axes = plt.subplots(1, 3, figsize=(12.4, 3.4), layout="constrained")
    steps = [row["step"] for row in rows]
    for axis, (key, label) in zip(axes, (("loss", "Training loss"), ("posterior_kl", "Raw posterior KL"),
                                       ("learning_rate", "Learning rate")), strict=True):
        axis.scatter(steps, [row[key] for row in rows], s=15)
        axis.set(xlabel="Logged optimizer update", title=label)
        axis.grid(alpha=0.22)
    return figure


def render_validation_metrics(rows):
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), layout="constrained")
    metrics = (
        ("fluid_volume", VELOCITY, "Full-field velocity (m/s)"),
        ("fluid_volume", PRESSURE, "Full-field pressure (Pa)"),
        ("first_fluid_shell", VELOCITY, "First-fluid-shell velocity (m/s)"),
    )
    epochs = [row["epoch"] for row in rows]
    best = next(index for index, row in enumerate(rows) if row["selected"])
    for axis, (region, key, label) in zip(axes, metrics, strict=True):
        values = [row["pooled"][region][key] for row in rows]
        axis.plot(epochs, values, marker="o", color="#22748a")
        axis.scatter(epochs[best], values[best], marker="*", s=160, color="#c55228", label="Selected EMA", zorder=3)
        axis.set(xlabel="Saved epoch", ylabel=label, xticks=epochs)
        axis.grid(alpha=0.22)
    axes[0].legend(frameon=False)
    figure.suptitle("Validation reconstruction RMSE on the same six CFD frames")
    return figure


def verify_selected(epoch_result, recorded):
    if epoch_result["checkpoint"]["sha256"] != recorded["checkpoint"]["checkpoint_sha256"]:
        raise ValueError("replayed selected EMA is different from the previously scored checkpoint")
    differences = []
    for result, reference in zip(epoch_result["frames"], recorded["frames"], strict=True):
        if result["native_step"] != reference["native_step"]:
            raise ValueError("selected replay validation frames differ")
        for region in ("fluid_volume", "first_fluid_shell"):
            for key in (VELOCITY, PRESSURE):
                differences.append({"step": result["native_step"], "region": region, "metric": key,
                                    "absolute_difference": abs(result[region][key] - reference[region][key])})
    for region in ("fluid_volume", "first_fluid_shell"):
        for key in (VELOCITY, PRESSURE):
            delta = abs(epoch_result["pooled"][region][key] - recorded["pooled"][region][key])
            differences.append({"step": "pooled", "region": region, "metric": key, "absolute_difference": delta})
    return {"matches_reference_within_1e-6_si": max(row["absolute_difference"] for row in differences) <= 1e-6,
            "maximum_absolute_difference_si": max(row["absolute_difference"] for row in differences), "differences": differences}


def write_report(path, metadata):
    reference = metadata["selected_replay_verification"]
    lines = [
        "# MAISI Stage 1 诊断回放", "",
        f"使用 {len(metadata['epochs'])} 份已保存的 EMA 检查点重构验证步 "
        f"{', '.join(str(step) for step in metadata['native_validation_steps'])}。前向为 BF16，"
        "物理读出使用 FP32 和同帧真实背景统计量，RMSE 按格点和时刻合并平方误差后开方。", "",
        f"TensorBoard 事件目录为 `{metadata['tensorboard_event_directory']}`。逐步指标来自原日志的 "
        f"{len(metadata['recorded_steps'])} 个采样点，逐轮指标来自训练摘要。"
        "场图展示固定的第一验证帧，随壁面距离的误差统计覆盖全部验证帧。", "",
        "| 轮次 | 优化器步 | 全场速度（m/s） | 全场压力（Pa） | 首层流体速度（m/s） | 首层流体压力（Pa） |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metadata["epochs"]:
        values = [row["pooled"][region][key] for region in ("fluid_volume", "first_fluid_shell") for key in (VELOCITY, PRESSURE)]
        label = str(row["epoch"]) + ("（选中）" if row["selected"] else "")
        lines.append("| " + " | ".join([label, str(row["global_step"]), *(f"{v:.7g}" for v in values)]) + " |")
    lines += ["", f"选中轮次与此前复算所得最大绝对差为 {reference['maximum_absolute_difference_si']:.3g}（对应指标的 SI 单位）。",
              "逐帧数据和距离分箱样本数见 [replay.json](replay.json)。", "", "## 图表", "",
              "- [逐轮训练和验证损失](epoch_losses.png)",
              "- [逐轮验证物理误差](validation_physical_rmse.png)"]
    if metadata["recorded_steps"]:
        lines.append("- [原日志中的逐步损失、KL 和学习率](logged_updates.png)")
    for row in metadata["epochs"]:
        figures = row["figures"]
        links = " · ".join(f"[{title}]({figures[key]})" for key, title in (
            ("xy", "中跨切面"), ("wake", "尾流切面"), ("frame_rmse", "逐帧误差"), ("wall_profile", "近壁误差剖面"),
        ))
        lines.append(f"- 第 {row['epoch']} 轮（{row['global_step']} 次更新） {links}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay(args):
    from flow3d.training.reconstruction_diagnostics import (
        ReconstructionProfile, render_near_wall_profile, render_reconstruction_slice,
    )
    from flow3d.training.tensorboard import Stage1TensorBoard, render_frame_rmse

    run = args.run_dir.resolve()
    checkpoint_dir = run / "maisi"
    paths = {"summary": checkpoint_dir / "training_summary.json", "split": run / "split_manifest.json",
             "budget": run / "budget.json", "log": run / "training.log", "reference": run / "best_reconstruction.json"}
    summary, split, budget, reference = (json.loads(paths[key].read_text()) for key in ("summary", "split", "budget", "reference"))
    digests = {key: sha256_file(path) for key, path in paths.items()}
    config = summary["config"]
    all_epochs = summary["history"]
    if (
        config["codec"] != "maisi" or not config["training"]["ema"] or budget["precision"] != "bf16"
        or summary["split_manifest_sha256"] != digests["split"] or summary["budget_sha256"] != digests["budget"]
        or [entry["epoch"] for entry in all_epochs] != list(range(1, summary["epochs"] + 1))
        or checkpoint_dir.resolve() != Path(config["training"]["save_dir"]).resolve()
    ):
        raise ValueError("expected a registered MAISI BF16 run with saved EMA and matching split/budget")
    manager = CheckpointManager(checkpoint_dir, model_name=summary["best_checkpoint"]["model_name"])
    if json.loads(manager.best_pointer_path.read_text()) != summary["best_checkpoint"]:
        raise ValueError("best checkpoint pointer differs from recorded training summary")
    steps, norm, stats, geometry, truths = validation_data(run, split, config)
    if steps != budget["validation_steps"] or steps != reference["native_validation_steps"]:
        raise ValueError("validation split and recorded reference differ")
    updates = recorded_updates(paths["log"], summary["global_steps"])
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = Flow3DStage1Autoencoder.from_config(config).to(device).eval()
    fluid = geometry[0] > 0.5
    shell = first_fluid_shell_mask(fluid)
    epochs = []
    with Stage1TensorBoard(output / "events", "maisi-replay") as tb:
        for row in updates:
            for key in ("loss", "learning_rate", "posterior_kl"):
                tb.writer.add_scalar(f"step/{key}", row[key], row["step"])
        save_figure(render_epoch_losses(all_epochs), output / "epoch_losses.png", tb.writer, "replay/epoch_losses", 0)
        if updates:
            save_figure(render_logged_updates(updates), output / "logged_updates.png", tb.writer, "replay/logged_updates", 0)
        for record in all_epochs:
            epoch = record["epoch"]
            state, binding = restore_ema(manager, record, summary, digests["split"], digests["budget"])
            model.load_state_dict(state, strict=True)
            del state
            profile = ReconstructionProfile(geometry, split["diameter_m"])
            frames = []
            fixed_frame = None
            predictions = reconstruct(model, device, summary["batch_size"], norm, stats, geometry, split["spacing_over_d_zyx"])
            for step, prediction, truth in zip(steps, predictions, truths, strict=True):
                metrics = frame_metrics(prediction, truth, fluid, shell)
                frames.append({"native_step": step, **metrics})
                profile.add(prediction, truth)
                if fixed_frame is None:
                    fixed_frame = prediction
            plot_rows = [{"case_id": f"Re={split['reynolds_number']}",
                          "native_step": row["native_step"], **row["fluid_volume"],
                          "near_wall_velocity_vector_rmse_m_s": row["first_fluid_shell"][VELOCITY]} for row in frames]
            bins = profile.result()
            epoch_dir = output / f"epoch_{epoch:03d}"
            epoch_dir.mkdir()
            step = record["global_step"]
            context = f"Epoch {epoch} · update {step} · CFD step {steps[0]}"
            for stem, tag, figure in (
                ("xy", "xy", render_reconstruction_slice(fixed_frame, truths[0], geometry, split["spacing_m_zyx"],
                                                         section="xy", context=context)),
                ("wake", "wake", render_reconstruction_slice(fixed_frame, truths[0], geometry, split["spacing_m_zyx"],
                                                             section="wake", context=context)),
                ("frame_rmse", "frame_rmse", render_frame_rmse(plot_rows)),
                ("wall_profile", "near_wall", render_near_wall_profile(bins)),
            ):
                save_figure(figure, epoch_dir / f"{stem}.png", tb.writer, f"diagnostics/{tag}", step)
            scores = pooled(frames)
            selected = epoch == summary["best_epoch"]
            tb.log_epoch(record)
            for region, metrics in scores.items():
                for key in (VELOCITY, PRESSURE):
                    tb.writer.add_scalar(f"replay/{region}/{key}", metrics[key], epoch)
            tb.writer.add_scalar("replay/is_selected_epoch", int(selected), epoch)
            epochs.append({"epoch": epoch, "global_step": record["global_step"], "selected": selected,
                           "checkpoint": binding, "recorded_epoch": record, "frames": frames, "pooled": scores,
                           "profile": bins, "visualized_native_step": steps[0],
                           "figures": {filename.stem: str(filename.relative_to(output)) for filename in sorted(epoch_dir.glob("*.png"))}})
            print(f"Replayed epoch {epoch}: {json.dumps(scores)}", flush=True)
        selected_step = next(row["global_step"] for row in epochs if row["selected"])
        save_figure(render_validation_metrics(epochs), output / "validation_physical_rmse.png", tb.writer,
                    "diagnostics/validation_physical_rmse", selected_step)
        log_dir = tb.log_dir
    result = {
        "run_directory": str(run), "source_sha256": split["source_sha256"], "source_files_sha256": digests,
        "native_validation_steps": steps, "test_fields_read": False, "inference_device": str(device),
        "inference_batch_size": summary["batch_size"], "inference_autocast_dtype": "bfloat16",
        "si_readout_dtype": "float32", "metric_arithmetic": "float64 pooled square error",
        "tensorboard_event_directory": str(log_dir), "recorded_steps": updates, "epochs": epochs,
        "selected_replay_verification": verify_selected(next(row for row in epochs if row["selected"]), reference),
    }
    (output / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_report(output / "README.md", result)
    if device.type == "cuda" and not result["selected_replay_verification"]["matches_reference_within_1e-6_si"]:
        raise ValueError("selected CUDA replay differs from the archived result; see replay.json")
    print(f"TensorBoard events: {log_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=8, type=int)
    replay(parser.parse_args())


if __name__ == "__main__":
    main()
