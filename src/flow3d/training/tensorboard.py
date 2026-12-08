"""TensorBoard logging for Stage 1 optimizer updates and epoch records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .trainer import Flow3DTrainMetrics
    from .validation_diagnostics import Stage1ReconstructionDiagnostics


DEFAULT_STEP_INTERVAL = 200


def stage_tensorboard_tag(phase: str, tag: str) -> str:
    """Add the phase prefix once, preserving the metric path."""
    if phase not in ("stage1", "stage2"):
        raise ValueError(f"Unknown TensorBoard phase: {phase}")
    prefix = f"{phase}/"
    while tag.startswith(prefix):
        tag = tag[len(prefix):]
    return prefix + tag


def tensorboard_run_name(*, reynolds_number: int, model: str, stage: str, gpu_count: int,
                         per_gpu_batch_size: int, predictor: tuple[int, int, int] | None = None) -> str:
    fields = [f"Re{reynolds_number}", model, stage]
    if predictor is not None:
        depth, width, ffn_dim = predictor
        fields.extend((f"{depth} {'layer' if depth == 1 else 'layers'}", f"width {width}", f"FFN {ffn_dim}"))
    fields.extend((f"{gpu_count} {'GPU' if gpu_count == 1 else 'GPUs'}", f"batch {per_gpu_batch_size} per GPU"))
    return " - ".join(fields)


def allocate_tensorboard_run(parent_dir: str | Path, name: str) -> Path:
    """Reserve the readable directory, numbering repeats without racing writers."""
    parent = Path(parent_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        run_dir = parent / (name if number == 1 else f"{name} - run {number:02d}")
        try:
            run_dir.mkdir()
        except FileExistsError:
            number += 1
        else:
            return run_dir


class _StageWriter:
    def __init__(self, writer, phase: str) -> None:
        self._writer = writer
        self._phase = phase

    def add_scalar(self, tag, *args, **kwargs):
        self._writer.add_scalar(stage_tensorboard_tag(self._phase, tag), *args, **kwargs)

    def add_figure(self, tag, *args, **kwargs):
        self._writer.add_figure(stage_tensorboard_tag(self._phase, tag), *args, **kwargs)

    def flush(self):
        self._writer.flush()

    def close(self):
        self._writer.close()


_EPOCH_TAGS = {
    "train_loss": "train/loss",
    "train_loss_vel": "train/velocity_loss",
    "train_loss_press": "train/pressure_loss",
    "train_loss_aux": "train/auxiliary_loss",
    "train_kl_loss": "train/posterior_kl",
    "val_kl_loss": "validation/posterior_kl",
    "train_probe_enstrophy_loss": "train/probe_log1p_enstrophy_mse",
    "train_probe_log_spectrum_loss": "train/probe_log10_spectrum_mse",
    "val_probe_enstrophy_loss": "validation/probe_log1p_enstrophy_mse",
    "val_probe_log_spectrum_loss": "validation/probe_log10_spectrum_mse",
    "train_vorticity_loss": "train/normalized_curl_mse",
    "train_stat_consistency_loss": "train/scaled_si_statistics_mse",
    "val_vorticity_loss": "validation/normalized_curl_mse",
    "val_stat_consistency_loss": "validation/scaled_si_statistics_mse",
    "val_loss": "validation/loss",
    "val_loss_vel": "validation/velocity_loss",
    "val_loss_press": "validation/pressure_loss",
    "rmse_uvw_ms": "validation/velocity_rmse_m_s",
    "rmse_p_pa": "validation/pressure_rmse_pa",
    "div_rms_phys": "validation/divergence_rms_s_inv",
    "near_wall_vel_rmse_ms": "validation/near_wall_velocity_rmse_m_s",
    "solid_max_speed": "validation/solid_max_abs_velocity_component_m_s",
    "global_step": "optimization/updates",
    "learning_rate": "optimization/learning_rate",
    "next_learning_rate": "optimization/next_learning_rate",
    "epoch_time_s": "timing/epoch_seconds",
}

FRAME_METRICS = (
    ("velocity_vector_rmse_m_s", "Full-field velocity [m/s]"),
    ("pressure_rmse_pa", "Full-field pressure [Pa]"),
    ("near_wall_velocity_vector_rmse_m_s", "First fluid shell velocity [m/s]"),
)


def render_frame_rmse(rows: Sequence[Mapping[str, Any]]):
    """Plot the observed native steps without implying any frames in between."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.2), layout="constrained")
    labels = [str(row["native_step"]) for row in rows]
    if len({row["case_id"] for row in rows}) > 1:
        labels = [f"{row['case_id']}\n{step}" for row, step in zip(rows, labels, strict=True)]
    positions = list(range(len(rows)))
    for axis, (key, label) in zip(figure.subplots(1, 3), FRAME_METRICS, strict=True):
        values = [row.get(key) for row in rows]
        axis.plot(positions, [value if value is not None else float("nan") for value in values], "o", color="#246a94")
        axis.set_xticks(positions, labels, rotation=30)
        axis.set_xlabel("CFD native step")
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    return figure


class Stage1TensorBoard(AbstractContextManager):
    """Record metrics in a shared phase-aware run or a legacy invocation directory."""

    def __init__(self, parent_dir: str | Path, head_name: str, *,
                 run_dir: str | Path | None = None, phase: str | None = None) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ModuleNotFoundError as exc:
            if exc.name != "tensorboard":
                raise
            raise ImportError(
                "Stage 1 TensorBoard logging requires tensorboard. "
                "Install it with 'uv sync --locked --extra all' or pass --no-tensorboard."
            ) from exc

        if run_dir is not None:
            self.log_dir = Path(run_dir).resolve()
        else:
            parent = Path(parent_dir).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.log_dir = Path(mkdtemp(dir=parent, prefix=f"{head_name}-{timestamp}-"))
        self.phase = phase
        writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)
        self.writer = _StageWriter(writer, phase) if phase is not None else writer
        self.best_validation_loss = float("inf")

    def log_step(self, step: int, metrics: Flow3DTrainMetrics) -> None:
        self.writer.add_scalar("step/loss", metrics.total_loss, step)
        self.writer.add_scalar("step/velocity_reconstruction_mse", metrics.loss_vel, step)
        self.writer.add_scalar("step/pressure_reconstruction_mse", metrics.loss_press, step)
        self.writer.add_scalar("step/grad_norm", metrics.grad_norm, step)
        self.writer.add_scalar("step/learning_rate", metrics.learning_rate, step)
        if metrics.kl_loss is not None:
            self.writer.add_scalar("step/posterior_kl", metrics.kl_loss, step)

    def log_epoch(self, record: Mapping[str, Any]) -> None:
        step = record["global_step"] if self.phase == "stage1" else record["epoch"]
        for key, tag in _EPOCH_TAGS.items():
            if key in record:
                self.writer.add_scalar(tag, record[key], step)
        if "val_loss_vel" in record and "val_loss_press" in record:
            self.writer.add_scalar("validation/reconstruction_mse_sum", record["val_loss_vel"] + record["val_loss_press"], step)
        if record.get("val_loss", float("inf")) < self.best_validation_loss:
            self.best_validation_loss = record["val_loss"]
            self.writer.add_scalar("validation/new_best_loss", self.best_validation_loss, step)
        self.writer.flush()

    def log_diagnostics(self, epoch: int, step: int, diagnostics: Stage1ReconstructionDiagnostics) -> None:
        from .reconstruction_diagnostics import render_near_wall_profile, render_reconstruction_slice

        sample = diagnostics.frames[0]
        context = f"Epoch {epoch} · update {step} · {sample['case_id']} · CFD step {sample['native_step']}"
        for section in ("xy", "wake"):
            figure = render_reconstruction_slice(*diagnostics.sample, section=section, context=context)
            self.writer.add_figure(f"diagnostics/{section}", figure, step)
        self.writer.add_figure("diagnostics/frame_rmse", render_frame_rmse(diagnostics.frames), step)
        self.writer.add_scalar("diagnostics/native_step", sample["native_step"], step)
        self.writer.add_scalar("diagnostics/epoch", epoch, step)
        profile = diagnostics.profile.result() if diagnostics.profile is not None else []
        if profile:
            figure = render_near_wall_profile(profile)
            figure.suptitle(f"Epoch {epoch} · {sample['case_id']} · {len(diagnostics.profile_steps)} validation frames")
            self.writer.add_figure("diagnostics/near_wall", figure, step)
        output = self.log_dir / "diagnostics"
        output.mkdir(exist_ok=True)
        path = output / f"epoch-{epoch:06d}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "epoch": epoch, "global_step": step, "slice_frame": sample, "frames": diagnostics.frames,
            "profile_native_steps": diagnostics.profile_steps, "profile": profile,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
        self.writer.flush()

    def __exit__(self, *exc_info) -> None:
        self.writer.close()
