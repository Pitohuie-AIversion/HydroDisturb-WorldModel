from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Stage1Config
from .models.dcae import Stage1DC_AE, torch_available


@dataclass
class TrainStepResult:
    loss: float
    reconstruction: float
    divergence: float
    vorticity: float


if torch_available():
    import torch
    import torch.nn.functional as F
    from .physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl, torch_divergence
else:  # pragma: no cover - only used when torch is unavailable
    torch = None  # type: ignore[assignment]


class Stage1Trainer:
    """Minimal reconstruction-first trainer with explicit auxiliary-loss switches."""

    def __init__(self, model: Any | None = None, config: Stage1Config | None = None, optimizer: Any | None = None):
        if not torch_available():
            raise ImportError("Stage1Trainer requires PyTorch; install `pip install -e .[torch]`.")
        self.config = config or Stage1Config()
        self.model = model or Stage1DC_AE(
            latent_channels=self.config.model.latent_channels,
            base_channels=self.config.model.base_channels,
            hard_mask_output=self.config.model.hard_mask_output,
        )
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4)
        self.scheduler = None
        amp_Creator = getattr(torch, "amp", None)
        if amp_Creator is not None and hasattr(amp_Creator, "GradScaler"):
            self.scaler = amp_Creator.GradScaler("cuda", enabled=torch.cuda.is_available())
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    @staticmethod
    def _masked_mse(pred, target, mask):
        mask_bool = mask.expand_as(pred) >= 0.5
        pred_safe = torch.where(torch.isfinite(pred), pred, torch.zeros_like(pred))
        target_safe = torch.where(torch.isfinite(target), target, torch.zeros_like(target))
        sq_err = torch.where(mask_bool, (pred_safe - target_safe).square(), torch.zeros_like(pred_safe))
        return sq_err.sum() / mask_bool.to(pred_safe.dtype).sum().clamp_min(1.0)

    def train_step(self, batch: Any) -> TrainStepResult:
        if batch.ndim != 5 or batch.shape[1] != 6:
            raise ValueError("batch must have shape (B,6,D,H,W)")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        # Sanitize solid-region non-finite values before Conv3d forward or masked losses.
        safe_batch = torch.where(torch.isfinite(batch), batch, torch.zeros_like(batch))
        raw_mask = batch[:, 4:5].detach()
        mask_bool = raw_mask.ge(0.5) & torch.isfinite(raw_mask)
        use_amp = bool(self.scaler.is_enabled() and getattr(batch, "is_cuda", False))
        with torch.autocast(device_type=batch.device.type, enabled=use_amp):
            output = self.model(safe_batch)
            pred = output["reconstruction"]
            rec = self._masked_mse(pred[:, :4], safe_batch[:, :4], mask_bool)
        # Always compute finite-difference divergence and curl in float32 outside autocast
        # so small physical grid spacing (e.g. h=0.01875m -> 1/(2h)^2=711) never overflows fp16.
        mask_f32 = mask_bool.float()
        valid_stencil = torch_build_full_3d_stencil_mask(mask_f32)
        pred_vel_f32 = torch.where(
            mask_bool & torch.isfinite(pred[:, :3]),
            pred[:, :3].float(),
            torch.zeros_like(pred[:, :3], dtype=torch.float32),
        )
        div = torch_divergence(
            pred_vel_f32,
            mask_f32,
            spacing=self.config.grid.spacing,
        )
        div_sq = torch.where(valid_stencil > 0.5, div.square(), torch.zeros_like(div))
        div_loss = (div_sq.sum() / valid_stencil.sum().clamp_min(1.0)).to(rec.dtype)
        if self.config.loss.vorticity_weight > 0.0:
            target_vel_f32 = torch.where(
                mask_bool & torch.isfinite(safe_batch[:, :3]),
                safe_batch[:, :3].float(),
                torch.zeros_like(safe_batch[:, :3], dtype=torch.float32),
            )
            curl_err = torch_curl(
                pred_vel_f32 - target_vel_f32,
                mask_f32,
                spacing=self.config.grid.spacing,
            )
            vort_sq = torch.where(
                valid_stencil > 0.5,
                curl_err.square().sum(dim=1, keepdim=True),
                torch.zeros_like(mask_f32),
            )
            vort_loss = (vort_sq.sum() / valid_stencil.sum().clamp_min(1.0)).to(rec.dtype)
        else:
            vort_loss = rec.new_zeros(())
        loss = (
            self.config.loss.reconstruction_weight * rec
            + self.config.loss.divergence_weight * div_loss
            + self.config.loss.vorticity_weight * vort_loss
        )
        if use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        return TrainStepResult(float(loss.detach()), float(rec.detach()), float(div_loss.detach()), float(vort_loss.detach()))
