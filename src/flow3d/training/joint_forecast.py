"""Online Stage 2 rollouts and physical scoring with a trainable Stage 1 codec."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.models.flow_matching import straight_bridge
from flow3d.physics.boundary import first_fluid_shell_mask


class JointForecast(nn.Module):
    def __init__(self, ae, dynamics):
        super().__init__()
        self.ae = ae
        self.dynamics = dynamics

    def forward(self, history, history_b, future_b, geometry, conditions, origin_s, *,
                amp, generator=None, matching_targets=None):
        """Generate free forecasts and optionally supervise the flow on random denoising times."""
        with torch.autocast(history.device.type, dtype=torch.bfloat16, enabled=amp):
            z = self.ae.encode(history, geometry)
            if matching_targets is not None:
                with torch.no_grad():
                    matching_targets = self.ae.encode(matching_targets, geometry).float()

        noise = torch.randn((future_b.shape[1], z.shape[0], *z.shape[2:]),
                            dtype=torch.float32, device=z.device, generator=generator)
        predictions, vector_losses = [], []
        for lead in range(future_b.shape[1]):
            context = self.dynamics.context(z, history_b, conditions, origin_s, lead + 1,
                                            predict_background=False)
            source = context.last + self.dynamics.source_sigma * noise[lead]
            if matching_targets is not None:
                # Code time tau runs from source to truth, so denoising time t = 1 - tau.
                tau = torch.rand(len(z), device=z.device, generator=generator)
                bridge, tangent = straight_bridge(source.detach(), matching_targets[:, lead], tau)
                vector_losses.append(F.mse_loss(self.dynamics.velocity(context, bridge, tau), tangent))

            # The physical prediction starts at the prior and uses the same integration as inference.
            following = self.dynamics.integrate(context, source)
            predictions.append(following)
            z = torch.cat((z[:, 1:], following[:, None]), dim=1)
            history_b = torch.cat((history_b[:, 1:], history_b[:, -1:]), dim=1)

        with torch.autocast(history.device.type, dtype=torch.bfloat16, enabled=amp):
            prediction = self.ae.decode(torch.stack(predictions, dim=1), geometry, b=future_b)["phys_fields"]
        matching_loss = torch.stack(vector_losses).mean() if vector_losses else None
        return prediction, matching_loss


def forecast_losses(prediction, target, future_b, geometry):
    """Velocity-vector and pressure MSE, balanced by each target frame's SI scales."""
    mask = geometry[:, None, :1] > 0.5
    sigma_u, sigma_p = future_b[..., 4:].unbind(-1)
    scale = torch.stack((sigma_u, sigma_u, sigma_u, sigma_p), dim=-1)[..., None, None, None]
    difference = torch.where(mask, (prediction.float() - target.float()) / scale, 0.0)
    mse = difference.square().sum((-3, -2, -1)) / mask.sum((-3, -2, -1))
    return torch.stack((mse[..., :3].sum(-1), mse[..., 3]), dim=-1)


def step_batch(model, batch, geometry, condition, history, *, device, amp,
               generator=None, train_matching=False, persistence=False):
    fields = batch["norm"].to(device, non_blocking=True)
    statistics = batch["b"].to(device, non_blocking=True)
    geometry = geometry[None].expand(len(fields), -1, -1, -1, -1)
    observed, future_b = fields[:, :history], statistics[:, history:]
    lead_options = {"lead_steps": batch["lead_steps"]} if "lead_steps" in batch else {}
    prediction, aux_loss = model(
        observed, statistics[:, :history], future_b, geometry, [condition] * len(fields),
        batch["origin_s"].tolist(), amp=amp, generator=generator,
        matching_targets=fields[:, history:] if train_matching else None,
        **lead_options,
    )
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    ae = raw_model.ae
    with torch.no_grad():
        if "target_si" in batch:
            target = batch["target_si"].to(device, non_blocking=True)
        else:
            target = ae.readout(fields[:, history:], future_b, geometry[:, :1])
        baseline = None
        if persistence:
            repeated = observed[:, -1:].expand_as(target)
            baseline_b = future_b
            if getattr(raw_model, "predict_background", False):
                baseline_b = statistics[:, history - 1:history].expand_as(future_b)
            baseline = ae.readout(repeated, baseline_b, geometry[:, :1])
    return forecast_losses(prediction, target, future_b, geometry), aux_loss, prediction, target, baseline


def score_physical_forecast(fields, truth, fluid, shell):
    score = score_forecast_frame_si(fields, truth, fluid)
    wall = score_forecast_frame_si(fields, truth, shell)
    return {
        "velocity_rmse_m_s": score["velocity_vector_rmse_m_s"],
        "pressure_rmse_pa": score["pressure_rmse_pa"],
        "first_shell_velocity_rmse_m_s": wall["velocity_vector_rmse_m_s"],
    }


@torch.inference_mode()
def validate(model, loader, geometry, condition, history, *, device, amp, sample_seed, on_window=None):
    model.eval()
    fluid = geometry[0].cpu().numpy() > 0.5
    shell = first_fluid_shell_mask(fluid)
    generator = torch.Generator(device=device).manual_seed(sample_seed)
    metrics = []
    background_sum, background_windows = 0.0, 0
    for batch in loader:
        error, aux_loss, prediction, target, baseline = step_batch(
            model, batch, geometry, condition, history, device=device, amp=amp,
            generator=generator, persistence=True,
        )
        if aux_loss is not None:
            background_sum += float(aux_loss) * len(error)
            background_windows += len(error)
        for values, predictions, targets, baselines, steps in zip(
            error.cpu(), prediction.cpu(), target.cpu(), baseline.cpu(), batch["target_steps"], strict=True,
        ):
            if on_window is not None:
                on_window(predictions.numpy(), targets.numpy(), steps.tolist())
                on_window = None
            for lead, (losses, output, truth, reference, step) in enumerate(
                zip(values, predictions, targets, baselines, steps, strict=True), start=1,
            ):
                row = {"lead": lead, "target_native_step": int(step), "loss": float(losses.sum())}
                for name, fields in (("forecast", output), ("persistence_same_b", reference)):
                    row[name] = score_physical_forecast(fields.numpy(), truth.numpy(), fluid, shell)
                metrics.append(row)
    result = {"val_loss": sum(row["loss"] for row in metrics) / len(metrics), "per_lead": metrics}
    if background_windows:
        result["val_background_loss"] = background_sum / background_windows
    return result
