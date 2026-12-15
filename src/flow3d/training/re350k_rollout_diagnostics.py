"""Fixed-window, observed-background forecast diagnostics for Re350k Stage 2."""

from __future__ import annotations

import h5py
import numpy as np
import torch

from flow3d.data.schema import denormalize_star_to_si
from flow3d.physics.boundary import first_fluid_shell_mask

from .joint_forecast import forecast_losses, score_physical_forecast

DEFAULT_ROLLOUT_INTERVAL = 500
ISSUE = 99
HORIZON = 60
WAVE_HORIZON = 60
SCORE_LEADS = (20, 40, 60)
STATION_THRESHOLD = .20


class Re350kRolloutDiagnostics:
    """Cache CFD references on CPU and log both figures from one model rollout."""

    def __init__(self, windows, manifest, *, split="train", issue=ISSUE, horizon=HORIZON):
        self.split = split
        self.issue = issue
        self.stride = getattr(windows, "cadence_stride", 1)
        issue_index = int(torch.searchsorted(windows._steps, issue))
        window_limit = (len(windows._steps) - 1 - issue_index) // self.stride
        source_steps = manifest.get("source_step_count")
        if source_steps is not None:
            window_limit = min(window_limit, (int(source_steps) - issue) // self.stride)
        self.horizon = min(HORIZON, horizon, window_limit)
        if self.horizon < 1:
            raise ValueError("Rollout diagnostics require at least one available forecast step")
        self.wave_horizon = min(self.horizon, WAVE_HORIZON)
        self.xy_leads = (*range(1, self.horizon, 10), self.horizon)
        self.history, self.background, self.origin_s = windows.forecast_observations(issue, self.horizon)
        self.speed = manifest["u0_m_s"]
        self.dt_s = manifest["dt_s"] * self.stride
        self.z_index = windows.geometry.shape[-3] // 2
        self.fluid_volume = windows.geometry[0].numpy() > .5
        self.fluid = self.fluid_volume[self.z_index]
        self.shell = first_fluid_shell_mask(self.fluid_volume)
        self.truth_by_lead = {}
        score_leads = [lead for lead in SCORE_LEADS if lead <= self.horizon]
        with h5py.File(manifest["source"], "r") as src:
            x, y = (src[f"coordinates/{name}_star"][:] for name in ("x", "y"))
            zi = self.z_index
            ix = int(np.abs(x - 2).argmin())
            iy = np.sort(np.argsort(np.abs(y))[:2])
            if iy[1] != iy[0] + 1:
                raise ValueError("Re350k station requires two adjacent centerline cells")
            self.station = (slice(zi - 2, zi + 2), slice(iy[0], iy[-1] + 1), ix)
            raw = src["flow_fields"]
            reference_index = 0 if split == "train" else issue - 1 - (self.history.size(0) - 1) * self.stride
            self.reference = float(raw[(reference_index, 1, *self.station)].mean(dtype=np.float64))
            wave_slice = slice(issue + self.stride - 1, issue + self.wave_horizon * self.stride, self.stride)
            self.truth_wave = raw[(wave_slice, 1, *self.station)].mean(
                axis=(1, 2), dtype=np.float64
            ) - self.reference
            frames = [issue - 1, *(issue + lead * self.stride - 1 for lead in self.xy_leads)]
            xy = raw[frames, :4, zi:zi + 1]
            for lead in score_leads:
                truth = denormalize_star_to_si(
                    raw[issue + lead * self.stride - 1, :4], self.speed, manifest["density_kg_m3"], manifest["p_inf_pa"],
                )
                truth[:, ~self.fluid_volume] = 0
                self.truth_by_lead[lead] = truth
        xy = denormalize_star_to_si(xy, self.speed, manifest["density_kg_m3"], manifest["p_inf_pa"])[:, (1, 3), 0]
        self.hold_xy, self.truth_xy = xy[0], xy[1:]
        dx, dy = np.diff(x).mean(), np.diff(y).mean()
        self.extent = (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)
        self.sustain = max(1, int(np.ceil(.25 / (self.dt_s * self.speed / manifest["diameter_m"]))))

    @classmethod
    def for_test(cls, windows, manifest):
        return cls(windows, manifest, split="test", issue=windows.first_issue_step,
                   horizon=min(HORIZON, windows.max_forecast_horizon))

    @torch.inference_mode()
    def log(self, writer, step, model, geometry, condition, *, amp):
        was_training = model.training
        model.eval()
        try:
            wave, xy, scores = self._predict(model, geometry, condition, amp=amp)
        finally:
            model.train(was_training)
        learned_b = getattr(model, "predict_background", False)
        if learned_b:
            mode = "Direct leads · learned b" if model.dynamics.update_rule == "direct_lead" else "Autoregressive · learned b"
        elif model.dynamics.update_rule == "direct_lead":
            mode = "Direct leads · true b for decoding"
        elif self.split == "train" or getattr(model, "oracle_b_feedback", False):
            mode = "Autoregressive · observed b feedback"
        else:
            mode = "Autoregressive · true b for decoding"
        image_prefix = "stage2/rollout" if self.split == "train" else "stage2/rollout/test"
        writer.add_figure(f"{image_prefix}/cross_velocity_H001-H{self.wave_horizon:03d}",
                          self._wave_figure(wave, step, mode), step)
        writer.add_figure(f"{image_prefix}/xy-comparison-H001-H{self.horizon:03d}",
                          self._xy_figure(xy, step, mode), step)
        for lead, methods in scores.items():
            for method, metrics in methods.items():
                for metric, value in metrics.items():
                    writer.add_scalar(f"stage2/rollout/{self.split}/H{lead}/{method}/{metric}", value, step)
        writer.flush()

    def _predict(self, model, geometry, condition, *, amp):
        device = geometry.device
        geom = geometry.unsqueeze(0)
        history = self.history.unsqueeze(0).to(device)
        past_b, future_b = self.background.unsqueeze(0).to(device).split((history.size(1), self.horizon), dim=1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            initial = model.ae.encode(history, geom)
        leads = sorted(set(range(1, self.wave_horizon + 1)).union(self.xy_leads, self.truth_by_lead))
        learned_b = getattr(model, "predict_background", False)
        if model.dynamics.update_rule == "direct_lead":
            z, pred_b = model.dynamics(
                initial, past_b, [condition], [self.origin_s], len(leads), mixed_precision=amp,
                predict_background=learned_b, lead_steps=torch.tensor([leads], device=device),
            )
        else:
            feedback = None
            if not learned_b and (self.split == "train" or getattr(model, "oracle_b_feedback", False)):
                feedback = future_b[:, :leads[-1]]
            z, pred_b = model.dynamics(
                initial, past_b, [condition], [self.origin_s], leads[-1], mixed_precision=amp,
                predict_background=learned_b, feedback_background=feedback,
            )
            selected = [lead - 1 for lead in leads]
            z = z[:, selected]
            if pred_b is not None:
                pred_b = pred_b[:, selected]
        wave, xy, scores = [], [], {}
        for index, lead in enumerate(leads):
            true_b = future_b[:, lead - 1:lead]
            decode_b = pred_b[:, index:index + 1] if learned_b else true_b
            reference_b = past_b[:, -1:] if learned_b else true_b
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                fields = model.ae.decode(z[:, index:index + 1], geom, b=decode_b)["phys_fields"][0, 0]
            if lead <= self.wave_horizon:
                v = fields[(1, *self.station)].double().mean().item()
                wave.append(v / self.speed - self.reference)
            if lead in self.xy_leads:
                xy.append(fields[[1, 3], self.z_index].float().cpu().numpy())
            if lead in self.truth_by_lead:
                truth = self.truth_by_lead[lead]
                reference = model.ae.readout(history[:, -1:], reference_b, geom[:, :1])[0, 0]
                target = torch.from_numpy(truth).to(device)[None, None]
                scores[lead] = {}
                for method, output in (("forecast", fields), ("persistence_same_b", reference)):
                    metrics = score_physical_forecast(output.float().cpu().numpy(), truth, self.fluid_volume, self.shell)
                    metrics["forecast_loss"] = float(forecast_losses(output[None, None], target, true_b, geom).sum())
                    scores[lead][method] = metrics
        return wave, xy, scores

    def _wave_figure(self, forecast, step, mode):
        from matplotlib.figure import Figure

        fig = Figure(figsize=(9, 3.8), dpi=100, layout="constrained")
        ax = fig.subplots()
        native_steps = np.arange(1, self.wave_horizon + 1) * self.stride
        ax.plot(native_steps, self.truth_wave, color="#193c48", label="CFD")
        ax.plot(native_steps, forecast, color="#007f81", marker="o", markersize=2.6, label="Forecast")
        for threshold in (-STATION_THRESHOLD, STATION_THRESHOLD):
            ax.axhline(threshold, color="#aa4e72", linestyle="--", linewidth=.9)
        for values, color in ((self.truth_wave, "#193c48"), (forecast, "#007f81")):
            if len(values) < self.sustain:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(values, self.sustain)
            sustained = (windows >= STATION_THRESHOLD).all(1) | (windows <= -STATION_THRESHOLD).all(1)
            if sustained.any():
                index = int(sustained.argmax())
                native_lead = native_steps[index]
                ax.annotate(f"H{native_lead}", (native_lead, values[index]),
                            xytext=(3, 9), textcoords="offset points", color=color)
        split = "" if self.split == "train" else "Test · "
        ax.set(title=f"Re 350,000 · {split}CFD frame {self.issue} · Update {step:,} · {mode}",
               xlabel="Native CFD steps ahead", ylabel="Cross-stream velocity departure / U",
               xlim=((.8 if self.wave_horizon == 1 else 1) * self.stride,
                     max(self.wave_horizon, 1.2) * self.stride))
        if self.wave_horizon < 10:
            ax.set_xticks(native_steps)
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False)
        return fig

    def _xy_figure(self, forecast, step, mode):
        from matplotlib import colormaps
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 2.9 * len(self.xy_leads) + 1), dpi=100)
        fig.subplots_adjust(left=.085, right=.87, bottom=.035, top=.965, hspace=.34, wspace=.12)
        axes = fig.subplots(2 * len(self.xy_leads), 3, sharex=True, sharey=True)
        cmap = colormaps["RdBu_r"].with_extremes(bad="#b7c1c7")
        labels = ("CFD", "Persistence", "Forecast")
        limits = (.5, 700.)
        meshes = [None, None]
        for i, (lead, truth, prediction) in enumerate(zip(self.xy_leads, self.truth_xy, forecast, strict=True)):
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
        split = "" if self.split == "train" else "Test · "
        fig.suptitle(f"Re 350,000 · {split}Central XY · CFD frame {self.issue} · Update {step:,}\n{mode}", y=.993)
        return fig
