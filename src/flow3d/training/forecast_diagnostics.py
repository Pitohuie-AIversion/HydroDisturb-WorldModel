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
_METHODS = ("forecast", "persistence_same_b")


def summarize_lead_rmse(rows):
    """Pool squared physical errors across the windows for each available lead."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["lead"]].append(row)
    return {
        lead: {
            method: {
                metric: math.sqrt(sum(window[method][metric] ** 2 for window in windows) / len(windows))
                for metric, _ in _METRICS
            }
            for method in _METHODS
        }
        for lead, windows in sorted(groups.items())
    }


def _lead_rmse_figure(rows, step):
    from matplotlib.figure import Figure

    rmse = summarize_lead_rmse(rows)
    leads = list(rmse)
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, (metric, label) in zip(axes, _METRICS, strict=True):
        for method, name, color in (
            ("forecast", "Model forecast", "#24758a"),
            ("persistence_same_b", "Persistence", "#bc5a30"),
        ):
            values = [rmse[lead][method][metric] for lead in leads]
            ax.plot(leads, values, color=color, marker="o", label=name)
        ax.set(title=label, xlabel="CFD steps ahead", ylabel="RMSE", xticks=leads, ylim=(0, None))
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Validation RMSE · optimizer update {step:,}")
    return fig


def write_forecast_snapshot(writer, step, model, loader, geometry, condition, history,
                            spacing_m_zyx, *, device, amp, sample_seed, section_leads=None, max_rmse_lead=None,
                            physics=None, physics_terms=()):
    """Score once and reuse the first validation window for the section images."""
    geometry_cpu = geometry.detach().cpu().numpy()

    def draw_sections(predictions, targets, target_steps):
        for lead, (prediction, target, native_step) in enumerate(
            zip(predictions, targets, target_steps, strict=True), start=1,
        ):
            if section_leads is not None and lead not in section_leads:
                continue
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
                          device=device, amp=amp, sample_seed=sample_seed, on_window=draw_sections,
                          physics=physics, physics_terms=physics_terms)
    finally:
        model.train(was_training)
    rows = result["per_lead"]
    if max_rmse_lead is not None:
        rows = [row for row in rows if row["lead"] <= max_rmse_lead]
    writer.add_figure("stage2/validation_rmse_by_forecast_step", _lead_rmse_figure(rows, step), step)
    writer.flush()
    return result
