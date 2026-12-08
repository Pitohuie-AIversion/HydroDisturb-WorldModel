"""SI reconstruction slices and pooled errors near a cylinder wall."""

from __future__ import annotations

import math

import numpy as np

from flow3d.physics.boundary import first_fluid_shell_mask


_DISTANCE_EDGES_OVER_D = (0., .05, .1, .2, .5, 1., 2., 4.)


def _validate_fields(prediction, truth, spatial_shape):
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    expected = (4, *spatial_shape)
    if prediction.shape != expected or truth.shape != expected:
        raise ValueError(f"SI prediction and truth must both have shape {expected}")
    return prediction, truth


class ReconstructionProfile:
    """Accumulate FP64 squared errors by distance on one fixed geometry.

    The first fluid shell is reported separately. Distance bins include all
    fluid cells, so some of those cells also contribute to the first shell.
    """

    def __init__(self, geometry: np.ndarray, diameter_m: float):
        geometry = np.asarray(geometry)
        if geometry.ndim != 4 or geometry.shape[0] != 2:
            raise ValueError("geometry must have shape [2,Z,Y,X]")
        if not math.isfinite(diameter_m) or diameter_m <= 0:
            raise ValueError("cylinder diameter must be positive and finite")
        self._fluid = geometry[0] > .5
        distances = geometry[1, self._fluid].astype(np.float64)
        if np.any(~np.isfinite(distances)):
            raise ValueError("fluid wall distances must be finite")
        self._shell = first_fluid_shell_mask(geometry[0])[self._fluid]
        self._bins = np.searchsorted(_DISTANCE_EDGES_OVER_D[1:], distances, side="right")
        self._edges_m = np.asarray(_DISTANCE_EDGES_OVER_D) * diameter_m
        self._counts = np.r_[self._shell.sum(), np.bincount(self._bins, minlength=len(self._edges_m))]
        self._velocity_squared = np.zeros_like(self._counts, dtype=np.float64)
        self._pressure_squared = np.zeros_like(self._counts, dtype=np.float64)
        self._frames = 0

    def add(self, prediction: np.ndarray, truth: np.ndarray) -> None:
        prediction, truth = _validate_fields(prediction, truth, self._fluid.shape)
        delta = np.subtract(prediction[:, self._fluid], truth[:, self._fluid], dtype=np.float64)
        if np.any(~np.isfinite(delta)):
            raise ValueError("SI prediction and truth must be finite at fluid cells")
        np.square(delta, out=delta)
        for total, squared in ((self._velocity_squared, delta[:3].sum(axis=0)),
                               (self._pressure_squared, delta[3])):
            total[0] += squared[self._shell].sum()
            total[1:] += np.bincount(self._bins, weights=squared, minlength=len(self._edges_m))
        self._frames += 1

    def result(self) -> list[dict]:
        rows = []
        edges = [None, *self._edges_m.tolist(), None]
        for index, spatial_count in enumerate(self._counts.tolist()):
            low, high = edges[index:index + 2]
            if index == 0:
                label, low = "First fluid shell", None
                high = None
            else:
                label = f"{low:.4g}–{high:.4g} m" if high is not None else f"≥ {low:.4g} m"
            count = spatial_count * self._frames
            rows.append({
                "label": label,
                "distance_m": (low + high) / 2 if low is not None and high is not None else None,
                "bin_lower_m": low,
                "bin_upper_m": high,
                "spatial_cell_count": spatial_count,
                "frames": self._frames,
                "cell_count": count,
                "velocity_rmse_m_s": math.sqrt(self._velocity_squared[index] / count) if count else None,
                "pressure_rmse_pa": math.sqrt(self._pressure_squared[index] / count) if count else None,
            })
        return rows


def render_near_wall_profile(rows: list[dict]):
    """Render distance-band errors and spatial grid-cell counts with the shell separate."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    labels = [row["label"] for row in rows]
    positions = np.arange(len(rows))
    for ax, key, ylabel in zip(axes[:2], ("velocity_rmse_m_s", "pressure_rmse_pa"),
                               ("Velocity RMSE (m/s)", "Pressure RMSE (Pa)"), strict=True):
        values = np.asarray([row[key] for row in rows], dtype=float)
        ax.plot(positions[1:], values[1:], "o-", color="#21778c")
        ax.plot(positions[:1], values[:1], "s", color="#c45228")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.25)
    counts = [row["spatial_cell_count"] for row in rows]
    bars = axes[2].bar(positions, counts, color=["#c45228", *(["#21778c"] * (len(rows) - 1))])
    axes[2].bar_label(bars, labels=[f"{count:,}" for count in counts], padding=3, fontsize=8)
    axes[2].margins(y=0.3)
    axes[2].set_ylabel("Fluid grid cells")
    axes[2].set_xticks(positions, labels, rotation=22, ha="right")
    axes[2].set_xlabel("Wall distance (bins include the shell)")
    for ax in axes:
        ax.axvline(.5, color="#adb5bb", linewidth=1)
    fig.suptitle("Near-wall reconstruction error")
    return fig


def _section_view(fluid, section):
    z_count, _, x_count = fluid.shape
    midspan = z_count // 2
    if section == "xy":
        return (midspan, slice(None), slice(None)), 2, 1, f"Midspan XY at Z index {midspan}"
    if section != "wake":
        raise ValueError("section must be 'xy' or 'wake'")
    _, obstacle_x = np.nonzero(~fluid[midspan])
    x_index = 3 * x_count // 4
    if len(obstacle_x):
        width = int(obstacle_x.max() - obstacle_x.min() + 1)
        x_index = min(x_count - 1, int(obstacle_x.max()) + 2 * width)
    return (slice(None), slice(None), x_index), 1, 0, f"Wake YZ at X index {x_index}"


def _color_limits(values):
    low, high = float(values.min()), float(values.max())
    padding = max(abs(high), 1.) * 1e-6 if low == high else 0.
    return low - padding, high + padding


def _extension(values, limits):
    below, above = values.min() < limits[0], values.max() > limits[1]
    return "both" if below and above else "min" if below else "max" if above else "neither"


def _render_slice_row(fig, axes, fields, fluid, extent, labels, color, error_color, *, signed):
    from matplotlib import colormaps

    truth, prediction, error = fields
    limits = _color_limits(truth[fluid])
    max_error = max(float(np.abs(error[fluid]).max()), 1e-6)
    error_limits = (-max_error if signed else 0., max_error)
    drawings = []
    for ax, values, title, cmap, bounds in zip(
            axes, fields, labels, (color, color, error_color), (limits, limits, error_limits), strict=True):
        colormap = colormaps[cmap].with_extremes(bad="#555555")
        drawings.append(ax.imshow(np.ma.array(values, mask=~fluid), origin="lower", extent=extent,
                                  interpolation="nearest", cmap=colormap, vmin=bounds[0], vmax=bounds[1]))
        if not fluid.all() and min(fluid.shape) >= 2:
            ax.contour(fluid, levels=[.5], origin="lower", extent=extent, colors="white", linewidths=.8)
        ax.set_title(title)
    fig.colorbar(drawings[0], ax=axes[:2], extend=_extension(prediction[fluid], limits), shrink=.85)
    fig.colorbar(drawings[2], ax=axes[-1], shrink=.85)


def render_reconstruction_slice(
    prediction, truth, geometry, spacing_m_zyx, *, section: str,
    context: str = "", prediction_label: str = "Reconstructed",
):
    """Render two rows of truth, prediction and error for a physical cross-section."""
    from matplotlib.figure import Figure

    geometry = np.asarray(geometry)
    if geometry.ndim != 4 or geometry.shape[0] != 2:
        raise ValueError("geometry must have shape [2,Z,Y,X]")
    spacings = tuple(float(x) for x in spacing_m_zyx)
    if len(spacings) != 3 or any(not math.isfinite(x) or x <= 0 for x in spacings):
        raise ValueError("spacing_m_zyx must contain three positive finite spacings")
    fluid = geometry[0] > .5
    index, horizontal, vertical, title = _section_view(fluid, section)
    prediction, truth = _validate_fields(prediction, truth, fluid.shape)
    prediction, truth = prediction[(slice(None), *index)], truth[(slice(None), *index)]
    fluid = fluid[index]
    if not fluid.any() or not np.isfinite(prediction[:, fluid]).all() or not np.isfinite(truth[:, fluid]).all():
        raise ValueError("slice must contain fluid cells with finite prediction and truth")
    dx, dy = spacings[horizontal], spacings[vertical]
    ny, nx = fluid.shape
    extent = (-dx / 2, (nx - .5) * dx, -dy / 2, (ny - .5) * dy)
    delta = np.subtract(prediction, truth, dtype=np.float64)
    direction = "ZYX"

    fig = Figure(figsize=(13, 7), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    speed = (np.linalg.norm(truth[:3].astype(np.float64), axis=0),
             np.linalg.norm(prediction[:3].astype(np.float64), axis=0), np.linalg.norm(delta[:3], axis=0))
    _render_slice_row(fig, axes[0], speed, fluid, extent,
                      ("CFD speed (m/s)", f"{prediction_label} speed (m/s)", "Velocity vector error (m/s)"),
                      "viridis", "magma", signed=False)
    _render_slice_row(fig, axes[1], (truth[3], prediction[3], delta[3]), fluid, extent,
                      ("CFD pressure (Pa)", f"{prediction_label} pressure (Pa)", "Pressure error (Pa)"),
                      "cividis", "RdBu_r", signed=True)
    for ax in axes[-1]:
        ax.set_xlabel(f"{direction[horizontal]} from first cell (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{direction[vertical]} from first cell (m)")
    subtitle = f"{title} (0-based)\nTruth sets the shared scale. Colorbar arrows mark clipped predictions."
    fig.suptitle(f"{context}\n{subtitle}" if context else subtitle)
    return fig
