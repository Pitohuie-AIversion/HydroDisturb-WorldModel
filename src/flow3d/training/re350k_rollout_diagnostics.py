"""Fixed-window, observed-background forecast diagnostics for Re350k Stage 2."""

from __future__ import annotations

import h5py
import numpy as np
import torch

from flow3d.data.schema import denormalize_star_to_si

DEFAULT_ROLLOUT_INTERVAL = 500
ISSUE = 99
HORIZON = 100
WAVE_HORIZON = 60
XY_LEADS = (*range(1, HORIZON, 10), HORIZON)
STATION_THRESHOLD = .20


class Re350kRolloutDiagnostics:
    """Cache CFD references on CPU and log both figures from one model rollout."""

    def __init__(self, train, manifest):
        self.history, self.background, self.origin_s = train.forecast_observations(ISSUE, HORIZON)
        self.speed = manifest["u0_m_s"]
        self.dt_s = manifest["dt_s"]
        self.z_index = train.geometry.shape[-3] // 2
        self.fluid = train.geometry[0, self.z_index].numpy() > .5
        with h5py.File(manifest["source"], "r") as src:
            x, y = (src[f"coordinates/{name}_star"][:] for name in ("x", "y"))
            zi = self.z_index
            ix = int(np.abs(x - 2).argmin())
            iy = np.sort(np.argsort(np.abs(y))[:2])
            if iy[1] != iy[0] + 1:
                raise ValueError("Re350k station requires two adjacent centerline cells")
            self.station = (slice(zi - 2, zi + 2), slice(iy[0], iy[-1] + 1), ix)
            raw = src["flow_fields"]
            self.reference = float(raw[(0, 1, *self.station)].mean(dtype=np.float64))
            self.truth_wave = raw[(slice(ISSUE, ISSUE + WAVE_HORIZON), 1, *self.station)].mean(
                axis=(1, 2), dtype=np.float64
            ) - self.reference
            frames = [ISSUE - 1, *(ISSUE + lead - 1 for lead in XY_LEADS)]
            xy = raw[frames, :4, zi:zi + 1]
        xy = denormalize_star_to_si(xy, self.speed, manifest["density_kg_m3"], manifest["p_inf_pa"])[:, (1, 3), 0]
        self.hold_xy, self.truth_xy = xy[0], xy[1:]
        dx, dy = np.diff(x).mean(), np.diff(y).mean()
        self.extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
        self.sustain = int(np.ceil(.25 / (self.dt_s * self.speed / manifest["diameter_m"])))

    @torch.inference_mode()
    def log(self, writer, step, model, geometry, condition, *, amp):
        was_training = model.training
        model.eval()
        try:
            wave, xy = self._predict(model, geometry, condition, amp=amp)
        finally:
            model.train(was_training)
        mode = ("Direct leads · true b for decoding" if model.dynamics.update_rule == "direct_lead"
                else "Autoregressive · observed b feedback")
        writer.add_figure("stage2/rollout/cross_velocity_H001-H060", self._wave_figure(wave, step, mode), step)
        writer.add_figure("stage2/rollout/xy-comparison-H001-H100", self._xy_figure(xy, step, mode), step)
        writer.flush()

    def _predict(self, model, geometry, condition, *, amp):
        device = geometry.device
        geom = geometry.unsqueeze(0)
        history = self.history.unsqueeze(0).to(device)
        past_b, future_b = self.background.unsqueeze(0).to(device).split((history.size(1), HORIZON), dim=1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            initial = model.ae.encode(history, geom)
        leads = sorted(set(range(1, WAVE_HORIZON + 1)).union(XY_LEADS))
        if model.dynamics.update_rule == "direct_lead":
            z, _ = model.dynamics(
                initial, past_b, [condition], [self.origin_s], len(leads), mixed_precision=amp,
                predict_background=False, lead_steps=torch.tensor([leads]),
            )
        else:
            z, _ = model.dynamics(
                initial, past_b, [condition], [self.origin_s], HORIZON, mixed_precision=amp,
                predict_background=False, feedback_background=future_b,
            )
            z = z[:, [lead - 1 for lead in leads]]
        wave, xy = [], []
        for index, lead in enumerate(leads):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                fields = model.ae.decode(z[:, index:index + 1], geom, b=future_b[:, lead - 1:lead])["phys_fields"][0, 0]
            if lead <= WAVE_HORIZON:
                v = fields[(1, *self.station)].double().mean().item()
                wave.append(v / self.speed - self.reference)
            if lead in XY_LEADS:
                xy.append(fields[[1, 3], self.z_index].float().cpu().numpy())
        return np.asarray(wave), np.stack(xy)

    def _wave_figure(self, forecast, step, mode):
        from matplotlib.figure import Figure

        fig = Figure(figsize=(9, 3.8), dpi=100, layout="constrained")
        ax = fig.subplots()
        steps = np.arange(1, WAVE_HORIZON + 1)
        ax.plot(steps, self.truth_wave, color="#193c48", label="CFD")
        ax.plot(steps, forecast, color="#007f81", marker="o", markersize=2.6, label="Forecast")
        for threshold in (-STATION_THRESHOLD, STATION_THRESHOLD):
            ax.axhline(threshold, color="#aa4e72", linestyle="--", linewidth=.9)
        for values, color in ((self.truth_wave, "#193c48"), (forecast, "#007f81")):
            windows = np.lib.stride_tricks.sliding_window_view(values, self.sustain)
            sustained = (windows >= STATION_THRESHOLD).all(1) | (windows <= -STATION_THRESHOLD).all(1)
            if sustained.any():
                index = int(sustained.argmax())
                lead = index + 1
                ax.annotate(f"H{lead}", (lead, values[index]), xytext=(3, 9), textcoords="offset points", color=color)
        ax.set(title=f"Re 350,000 · CFD frame {ISSUE} · Update {step:,} · {mode}",
               xlabel="Native CFD steps ahead", ylabel="Cross-stream velocity departure / U", xlim=(1, WAVE_HORIZON))
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False)
        return fig

    def _xy_figure(self, forecast, step, mode):
        from matplotlib import colormaps
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 2.9 * len(XY_LEADS) + 1), dpi=100)
        fig.subplots_adjust(left=.085, right=.87, bottom=.035, top=.965, hspace=.34, wspace=.12)
        axes = fig.subplots(2 * len(XY_LEADS), 3, sharex=True, sharey=True)
        cmap = colormaps["RdBu_r"].with_extremes(bad="#b7c1c7")
        labels = ("CFD", "Persistence", "Forecast")
        limits = (.5, 700.)
        meshes = [None, None]
        for i, (lead, truth, prediction) in enumerate(zip(XY_LEADS, self.truth_xy, forecast, strict=True)):
            for col, values in enumerate((truth, self.hold_xy, prediction)):
                for quantity, limit in enumerate(limits):
                    ax = axes[2 * i + quantity, col]
                    field = np.ma.array(values[quantity], mask=~self.fluid | ~np.isfinite(values[quantity]))
                    meshes[quantity] = ax.imshow(
                        field, cmap=cmap, vmin=-limit, vmax=limit, origin="lower",
                        interpolation="nearest", extent=self.extent, aspect="equal",
                    )
                    ax.set_yticks((-2, 0, 2))
                    ax.set_xticks((-2, 0, 2, 4, 6, 8, 10))
                    ax.tick_params(labelsize=8, length=2)
                axes[2 * i, col].set_title(f"H{lead:03d} · {labels[col]}", fontsize=10, pad=4)
            axes[2 * i, 0].set_ylabel("v\ny/D", fontsize=8)
            axes[2 * i + 1, 0].set_ylabel("p\ny/D", fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("x/D")
        for mesh, y, label in zip(meshes, (.55, .34), ("v (m/s)", "p (Pa)"), strict=True):
            fig.colorbar(mesh, cax=fig.add_axes((.90, y, .018, .15)), extend="both", label=label)
        fig.suptitle(f"Re 350,000 · Central XY · CFD frame {ISSUE} · Update {step:,}\n{mode}", y=.993)
        return fig
