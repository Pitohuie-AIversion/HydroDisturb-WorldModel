"""Collect a bounded set of physical reconstructions from a validation pass."""

from __future__ import annotations

import numpy as np

from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.training.reconstruction_diagnostics import ReconstructionProfile


class Stage1ReconstructionDiagnostics:
    """Keep one slice source and summarize up to six validation frames."""

    def __init__(self, frame_limit: int = 6):
        self.frame_limit = frame_limit
        self.frames: list[dict] = []
        self.sample = None
        self.profile = None
        self.profile_steps: list[int] = []

    def add_batch(self, prediction, batch, masks, shell, spacing_m, spacing_star):
        count = min(len(prediction), self.frame_limit - len(self.frames))
        if count <= 0:
            return
        reconstructions = prediction[:count].detach().cpu().numpy()
        geometry = batch["geometry"][:count].detach().cpu().numpy()
        targets = batch["phys_field"][:count].detach().cpu().numpy()
        metadata = batch.get("meta", ())
        for i, (field, target, geom) in enumerate(zip(reconstructions, targets, geometry, strict=True)):
            meta = metadata[i] if i < len(metadata) else {}
            case_id = str(meta.get("case_id", "validation"))
            step = int(meta.get("step_index", len(self.frames) + 1))
            cell_mask = masks[i]
            first_shell = shell[i]
            full = score_forecast_frame_si(field, target, cell_mask)
            near = score_forecast_frame_si(field, target, first_shell) if first_shell.any() else {}
            self.frames.append({
                "case_id": case_id,
                "native_step": step,
                "velocity_vector_rmse_m_s": full["velocity_vector_rmse_m_s"],
                "pressure_rmse_pa": full["pressure_rmse_pa"],
                "near_wall_velocity_vector_rmse_m_s": near.get("velocity_vector_rmse_m_s"),
            })
            if self.sample is None:
                self.sample = (field.copy(), target.copy(), geom.copy(), spacing_m)
                if first_shell.any():
                    self.profile = ReconstructionProfile(geom, spacing_m[0] / spacing_star[0])
            if (
                self.profile is not None
                and case_id == self.frames[0]["case_id"]
                and np.array_equal(geom, self.sample[2])
            ):
                self.profile.add(field, target)
                self.profile_steps.append(step)
