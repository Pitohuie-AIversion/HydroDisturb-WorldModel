"""TensorBoard snapshots of the joint model's future SI flow fields."""

from __future__ import annotations

from collections import defaultdict
import math

from .joint_forecast import validate
from .reconstruction_diagnostics import render_reconstruction_slice


_METRICS = (
    ("velocity_rmse_m_s", "Velocity [m/s]"),
    ("pressure_rmse_pa", "Pressure [Pa]"),
    ("first_shell_velocity_rmse_m_s", "First fluid layer [m/s]"),
)


def _lead_rmse_figure(rows, step):
    from matplotlib.figure import Figure

    groups = defaultdict(list)
    for row in rows:
        groups[row["lead"]].append(row)
    leads = sorted(groups)
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, (metric, label) in zip(axes, _METRICS, strict=True):
        for method, name, delta, color in (
            ("forecast", "Model forecast", -0.18, "#24758a"),
            ("persistence_same_b", "Last observed pattern", 0.18, "#bc5a30"),
        ):
            values = [
                math.sqrt(sum(row[method][metric] ** 2 for row in groups[lead]) / len(groups[lead]))
                for lead in leads
            ]
            ax.bar([lead + delta for lead in leads], values, width=0.33, color=color, label=name)
        ax.set(title=label, xlabel="Steps ahead", xticks=leads)
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Validation RMSE · optimizer update {step:,}")
    return fig


def write_forecast_snapshot(writer, step, model, loader, geometry, condition, history,
                            spacing_m_zyx, *, device, amp, sample_seed):
    """Score once and reuse the first validation window for the section images."""
    geometry_cpu = geometry.detach().cpu().numpy()

    def draw_sections(predictions, targets, target_steps):
        for lead, (prediction, target, native_step) in enumerate(
            zip(predictions, targets, target_steps, strict=True), start=1,
        ):
            context = f"Update {step:,} · {lead} step(s) ahead · target CFD step {native_step}"
            for section, tag in (("xy", "midspan_xy"), ("wake", "wake_yz")):
                figure = render_reconstruction_slice(
                    prediction, target, geometry_cpu, spacing_m_zyx, section=section,
                    context=context, prediction_label="Forecast",
                )
                writer.add_figure(f"stage2/step_ahead_{lead}/{tag}", figure, step)

    was_training = model.training
    try:
        result = validate(model, loader, geometry, condition, history,
                          device=device, amp=amp, sample_seed=sample_seed, on_window=draw_sections)
    finally:
        model.train(was_training)
    writer.add_figure("stage2/validation_rmse_by_forecast_step", _lead_rmse_figure(result["per_lead"], step), step)
    writer.flush()
    return result
