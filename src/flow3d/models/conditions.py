"""Five forecast condition tokens from declared inputs and the supplied history window."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import math
import re

import numpy as np
import torch
from torch import Tensor, nn

from flow3d.contracts import (
    FORBIDDEN_FUTURE_CONDITION_KEYS,
    Flow3DConditions,
    action_descriptors,
    action_times_tolerance,
    condition_cadence,
)


SLOTS = ("text", "physics", "step", "action", "regime")
_TEXT = re.compile(r"(?:3d\s+)?cylinder\s+wake(?:\s+re\s*=\s*([-+\d.eE]+))?", re.IGNORECASE)


def _available(row, key, default=True):
    return row.get("known_mask", {}).get(key, default) is True and row.get("valid_mask", {}).get(key, default) is True


def _numeric(row, key, transform=float):
    if not _available(row, key) or row.get(key) is None:
        return [0.0, 0.0]
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"invalid physical condition {key}")
    if (key == "reynolds_number" and value == 0.0 and _available(row, "u0_m_s")
            and row.get("u0_m_s") is not None and float(row["u0_m_s"]) == 0.0):
        return [0.0, 0.0]
    if key != "u0_m_s" and value <= 0:
        raise ValueError(f"invalid physical condition {key}")
    return [1.0, transform(value)]


def _anti_shortcut_physics(row):
    known_u0 = _available(row, "u0_m_s") and row.get("u0_m_s") is not None
    u0 = float(row["u0_m_s"]) if known_u0 else 0.0
    if known_u0 and not math.isfinite(u0):
        raise ValueError("invalid physical condition u0_m_s")
    known_re = _available(row, "reynolds_number") and row.get("reynolds_number") is not None
    re = float(row["reynolds_number"]) if known_re else 0.0
    if known_re and (not math.isfinite(re) or (re <= 0 and not (known_u0 and abs(u0) == 0.0 and re == 0.0))):
        raise ValueError("invalid physical condition reynolds_number")
    dt_ctu = condition_cadence(row, "dt_ctu")
    known_dt_ctu = dt_ctu is not None
    return [
        float(known_re),
        (math.log10(re) - 5.0) / 2.0 if (known_re and re > 0) else 0.0,
        float(known_dt_ctu),
        float(dt_ctu) if known_dt_ctu else 0.0,
        math.log10(dt_ctu) if known_dt_ctu else 0.0,
        1.0 if (known_u0 and abs(u0) == 0.0) else 0.0,
    ]


def _symbol(label):
    # A fixed byte representation makes action identity independent of Python's hash seed.
    if not isinstance(label, str) or not label.strip():
        raise ValueError("declared actions require a channel and physical unit")
    return [byte / 127.5 - 1.0 for byte in hashlib.sha256(label.strip().encode()).digest()[:8]]


def _action(row, origin, target, structured_actions):
    missing = [0.0] * (25 if structured_actions else 18)
    if not _available(row, "action_schedule", default=False):
        return missing
    metadata = row["extra_metadata"]
    if metadata.get("exogenous") is not True:
        return missing
    issued = float(metadata["action_known_at_time_s"])
    if not math.isfinite(issued):
        raise ValueError("nonfinite action publication time")
    if issued > origin:
        return missing
    times = np.asarray(metadata["action_times_s"], dtype=float)
    values = np.asarray(row["action_schedule"], dtype=float)
    if (times.ndim != 1 or not len(times) or values.shape != times.shape
            or not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("invalid action schedule")
    # Schedules are sampled on the CFD time axis. Do not silently extrapolate a hold.
    dt_phys = condition_cadence(row, "dt_phys_s")
    tol = action_times_tolerance(times, target, dt_phys_s=dt_phys)
    if target < times[0] - tol or target > times[-1] + tol:
        return missing
    i = int(np.argmin(np.abs(times - target)))
    if abs(times[i] - target) > tol:
        return missing
    features = [1.0, float(values[i]), *_symbol(metadata["action_channel"]), *_symbol(metadata["action_unit"])]
    if structured_actions:
        declared = action_descriptors(metadata)
        direction = declared.get("action_direction_xyz")
        frequency = declared.get("action_frequency_hz")
        features.extend([float(direction is not None), *(direction or [0., 0., 0.]),
                         float(frequency is not None), frequency or 0., float(times[i]) - origin])
    return features


def _exogenous(row, origin, target, structured_actions, anti_shortcut=False):
    if isinstance(row, Flow3DConditions):
        row = row.to_dict()
    if not isinstance(row, Mapping) or not math.isfinite(origin) or not math.isfinite(target) or target < origin:
        raise ValueError("invalid forecast condition or timestamps")
    row = {"known_mask": {}, "valid_mask": {}, "extra_metadata": {}, **row}
    for sub in (row, row["known_mask"], row["valid_mask"], row["extra_metadata"]):
        if FORBIDDEN_FUTURE_CONDITION_KEYS.intersection(sub):
            raise ValueError("future truth is forbidden as a forecast condition")
    # The structured-text backend recognizes the G0 geometry and declared Re grammar.
    # Arbitrary prose or outcome labels cannot enter the model through this slot.
    text = [0.0, 0.0, 0.0]
    if _available(row, "text_prompt") and isinstance(row.get("text_prompt"), str):
        parsed = _TEXT.fullmatch(row["text_prompt"].strip())
        if parsed:
            text[0] = 1.0
            if parsed.group(1):
                re_text = float(parsed.group(1))
                if not math.isfinite(re_text) or re_text <= 0:
                    raise ValueError("invalid Reynolds number in structured text")
                text[1:] = [1.0, math.log10(re_text)]
    if anti_shortcut:
        physics = _anti_shortcut_physics(row)
    else:
        physics = (_numeric(row, "reynolds_number", math.log10) + _numeric(row, "u0_m_s")
                   + _numeric(row, "diameter_m") + _numeric(row, "viscosity_m2_s", lambda nu: nu * 1e6))
    step = []
    for key in ("dt_phys_s", "dt_ctu"):
        cadence = condition_cadence(row, key)
        step.extend([float(cadence is not None), cadence or 0.0])
    return text, physics, step, _action(row, origin, target, structured_actions)


class ConditionEncoder(nn.Module):
    """Project structured text, physics, cadence, target-time action and past regime to [B,5,D].

    Numeric exogenous features include presence flags. Action lookup requires the original
    forecast issue time, even on later rollout steps. Regime uses only the passed history.
    """

    def __init__(self, dim: int = 256, *, candidate_conditions: bool = False, structured_actions: bool = False,
                 anti_shortcut: bool = False, history_regime_dropout: float = 0.0):
        super().__init__()
        if dim < 1:
            raise ValueError("condition embedding size must be positive")
        if not math.isfinite(history_regime_dropout) or not 0.0 <= history_regime_dropout < 1.0:
            raise ValueError("history_regime_dropout must be in [0.0, 1.0)")
        self.candidate_conditions = candidate_conditions
        if structured_actions and not candidate_conditions:
            raise ValueError("structured actions require candidate conditions")
        self.structured_actions = structured_actions
        self.anti_shortcut = bool(anti_shortcut)
        self.history_regime_dropout = float(history_regime_dropout)
        if candidate_conditions:
            from flow3d.models.clip_text import FrozenCLIPPrompts
            self.clip_prompts = FrozenCLIPPrompts()
        physics_width = 6 if self.anti_shortcut else 8
        if candidate_conditions:
            widths = (513, physics_width + 20, 4, 25 if structured_actions else 18, 16)
        else:
            widths = (3, physics_width, 4, 18, 16)
        self.projections = nn.ModuleList(nn.Linear(width, dim) for width in widths)

    def forward(self, conditions: Sequence[Mapping | Flow3DConditions], history_z: Tensor, history_b: Tensor,
                *, origin_times_s: Sequence[float], target_times_s: Sequence[float],
                regime_drop_mask: Tensor | None = None, all_prefixes: bool = False) -> Tensor:
        if history_z.ndim not in (4, 6) or history_z.shape[1] < 1:
            raise ValueError("expected z[B,L,S,C] or z[B,L,C,Z,Y,X] with at least one history frame")
        batch, length = history_z.shape[:2]
        if (not batch or history_b.shape != (batch, length, 6) or len(conditions) != batch
                or len(origin_times_s) != batch or len(target_times_s) != batch):
            raise ValueError("condition batch dimensions must match the history")
        if regime_drop_mask is not None and regime_drop_mask.shape != (batch,):
            raise ValueError("regime_drop_mask must have shape (batch,)")
        rows = [_exogenous(row, float(origin), float(target), self.structured_actions, self.anti_shortcut)
                for row, origin, target in zip(conditions, origin_times_s, target_times_s)]
        dtype = self.projections[0].weight.dtype
        external = [torch.tensor(slot, device=history_z.device, dtype=dtype) for slot in zip(*rows)]
        if self.candidate_conditions:
            records = [r.to_dict() if isinstance(r, Flow3DConditions) else r for r in conditions]
            # Old caches store an inference-known cylinder/Re template without text flags.
            # Free-form descriptions require an explicit known/valid declaration.
            prompts = []
            for record in records:
                prompt = record.get("text_prompt", "")
                if not isinstance(prompt, str):
                    raise ValueError("CLIP text conditions must be strings")
                template = _TEXT.fullmatch(prompt.strip()) is not None
                prompts.append(prompt if _available(record, "text_prompt", template) else "")
            external[0] = self.clip_prompts(prompts, history_z.device, dtype)
            extensions = []
            for r in records:
                extra = _numeric(r, "density_kg_m3", math.log10) if _available(r, "density_kg_m3", False) else [0., 0.]
                for name in ("geometry_id", "boundary_condition_id"):
                    if _available(r, name, False) and r.get(name):
                        extra.extend([1., *_symbol(r[name])])
                    else:
                        extra.extend([0.] * 9)
                extensions.append(extra)
            external[1] = torch.cat((external[1], external[1].new_tensor(extensions)), dim=-1)
        axes = tuple(range(2, history_z.ndim))
        z_mean = history_z.mean(dim=axes, dtype=torch.float32)
        z_rms = torch.linalg.vector_norm(history_z, dim=axes, dtype=torch.float32) / math.sqrt(math.prod(history_z.shape[2:]))
        # Compress different SI scales while preserving the sign of each mean.
        b = history_b.float()
        b = torch.sign(b) * torch.log1p(b.abs())
        summary = torch.cat((b, z_mean[..., None], z_rms[..., None]), dim=-1)
        # For a long history, compute each frame summary once and reuse target-time exogenous slots.
        if all_prefixes:
            offsets = torch.arange(length, device=summary.device).clamp_min(1)[None, :, None]
            regime = torch.cat((summary, (summary - summary[:, :1]) / offsets), dim=-1)
        else:
            regime = torch.cat((summary[:, -1], (summary[:, -1] - summary[:, 0]) / max(1, length - 1)), dim=-1)
        if regime_drop_mask is not None:
            drop = regime_drop_mask.to(dtype=regime.dtype, device=regime.device)
        elif self.training and self.history_regime_dropout > 0.0:
            drop = (torch.rand(batch, device=regime.device) < self.history_regime_dropout).to(dtype=regime.dtype)
        else:
            drop = None
        if drop is not None:
            regime = regime * (1.0 - drop.view((batch,) + (1,) * (regime.ndim - 1)))
        external = [layer(slot) for layer, slot in zip(self.projections, external)]
        if all_prefixes:
            external = [slot[:, None].expand(-1, length, -1) for slot in external]
        return torch.stack([*external, self.projections[-1](regime.to(dtype))], dim=-2)
