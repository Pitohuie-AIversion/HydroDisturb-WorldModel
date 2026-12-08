"""Contiguous flow windows from the registered Re=350,000 Stage 1 split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from stage1.io.checkpoint import sha256_file


_GRID = (64, 96, 192)
DIRECT_LEAD_BANDS = ((1, 8), (9, 100))
_SPLITS = {
    "train": list(range(1, 1232)),
    "purge_before_val": list(range(1232, 1236)),
    "val": list(range(1236, 1242)),
    "purge_before_test": list(range(1242, 1246)),
    "test_held_out": list(range(1246, 1252)),
}


class Re350kWindows(Dataset):
    """Windows within a single split with on-demand access to the field arrays."""

    def __init__(
        self,
        norm: np.ndarray,
        background: np.ndarray,
        geometry: torch.Tensor,
        steps: list[int],
        times_s: np.ndarray,
        history: int,
        horizon: int,
        physical: np.ndarray | None = None,
        *,
        lead_bands: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self._norm = norm
        self._background = background
        self.geometry = geometry
        self._steps = torch.tensor(steps, dtype=torch.int64)
        self._times_s = torch.from_numpy(times_s)
        self._history = history
        self.horizon = horizon
        self._length = history + horizon
        self._physical = physical
        self.lead_bands = lead_bands
        self.set_epoch(0)

    def __len__(self) -> int:
        return len(self._steps) - self._length + 1

    def set_epoch(self, epoch: int, *, seed: int = 42) -> None:
        if self.lead_bands is not None:
            generator = torch.Generator().manual_seed(seed + epoch)
            self._target_leads = torch.stack([
                torch.randint(low, high + 1, (len(self),), generator=generator)
                for low, high in self.lead_bands
            ], dim=-1)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = range(len(self))[index]
        stop = start + self._length
        target_start = start + self._history
        if self.lead_bands is not None:
            leads = self._target_leads[start]
            targets = target_start - 1 + leads
            history = slice(start, target_start)
            return {
                "norm": torch.from_numpy(np.concatenate((self._norm[history], self._norm[targets.numpy()]))),
                "b": torch.from_numpy(np.concatenate((self._background[history], self._background[targets.numpy()]))),
                "origin_s": self._times_s[target_start - 1],
                "target_steps": self._steps[targets],
                "lead_steps": leads,
            }
        item = {
            "norm": torch.from_numpy(self._norm[start:stop]),
            "b": torch.from_numpy(self._background[start:stop]),
            "origin_s": self._times_s[target_start - 1],
            "target_steps": self._steps[target_start:stop],
        }
        if self._physical is not None:
            item["target_si"] = torch.from_numpy(self._physical[target_start:stop])
        return item


    def forecast_observations(self, issue: int, horizon: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Return initial fields, all matching b, and issue time from one contiguous split."""
        issue_index = int(torch.searchsorted(self._steps, issue))
        start = issue_index - self._history + 1
        stop = issue_index + horizon + 1
        if horizon < 1 or start < 0 or stop > len(self._steps) or not torch.equal(
            self._steps[start:stop], torch.arange(issue - self._history + 1, issue + horizon + 1)
        ):
            raise ValueError("Diagnostic history and targets must be contiguous and in one split")
        return (
            torch.from_numpy(self._norm[start:issue_index + 1]),
            torch.from_numpy(self._background[start:stop]),
            float(self._times_s[issue_index]),
        )


def _load_array(archive: Path, manifest: dict[str, Any], name: str, shape: tuple[int, ...]) -> np.ndarray:
    path = archive / "data" / name
    record = manifest["prepared"][name]
    if record["path"] != str(Path("data") / name):
        raise ValueError(f"Unexpected path in the registration for {name}")
    # The large norm array is already bound by the Stage 1 manifest. Check the small files directly.
    if name != "norm.npy" and sha256_file(path) != record["sha256"]:
        raise ValueError(f"Prepared Re350k array differs from its registered digest: {name}")
    array = np.load(path, mmap_mode="c", allow_pickle=False)
    if array.shape != shape or array.dtype != np.float32:
        raise ValueError(f"Unexpected Re350k {name} shape or dtype: {array.shape}, {array.dtype}")
    return array


def load_re350k_windows(
    archive: Path, history: int, horizon: int, *, lead_bands: tuple[tuple[int, int], ...] | None = None,
) -> tuple[Re350kWindows, Re350kWindows, dict[str, Any]]:
    """Use the registered splits, shortening only the horizon of validation windows if needed."""
    train_steps, val_steps = _SPLITS["train"], _SPLITS["val"]
    val_horizon = min(horizon, len(val_steps) - history)
    if min(history, horizon, val_horizon) < 1 or history + horizon > len(train_steps):
        raise ValueError("Re350k needs a positive training and validation horizon within their respective splits")
    if lead_bands is not None and (not lead_bands or any(not 1 <= lo <= hi <= horizon for lo, hi in lead_bands)):
        raise ValueError("Training lead bands must fit inside the Re350k training horizon")
    manifest = json.loads((archive / "split_manifest.json").read_text(encoding="utf-8"))
    loaded_steps = train_steps + val_steps
    train_count, val_count = len(train_steps), len(val_steps)
    if (
        Path(manifest["source"]).name != "re350k_wm_full_trajectory.h5"
        or manifest["reynolds_number"] != 350000
        or manifest["source_step_count"] != 1251
        or manifest["source_shape"] != [1251, 6, *_GRID]
        or manifest["splits"] != _SPLITS
        or manifest["loaded_steps"] != loaded_steps
        or manifest["loaded_counts"] != {"train": train_count, "val": val_count}
    ):
        raise ValueError("Archive differs from the registered Re350k source or split")
    times_s = np.asarray(manifest["time_s_by_loaded_step"], dtype=np.float64)
    expected_times_s = (np.asarray(loaded_steps) - 1) * 0.02
    if (
        manifest["dt_s"] != 0.02
        or times_s.shape != expected_times_s.shape
        or not np.allclose(times_s, expected_times_s, rtol=0.0, atol=2e-6)
    ):
        raise ValueError("Prepared times differ from the registered Re350k cadence")

    norm = _load_array(archive, manifest, "norm.npy", (len(loaded_steps), 4, *_GRID))
    background = _load_array(archive, manifest, "b.npy", (len(loaded_steps), 6))
    geometry = _load_array(archive, manifest, "geometry.npy", (2, *_GRID))
    val_physical = _load_array(archive, manifest, "val_phys.npy", (val_count, 4, *_GRID))
    if not np.isfinite(background).all() or (background[:, 4:] <= 0).any():
        raise ValueError("Prepared Re350k b must be finite with positive scales")
    if not np.isfinite(geometry).all() or np.count_nonzero(geometry[0] > 0.5) != manifest["fluid_cells"]:
        raise ValueError("Prepared Re350k geometry differs from the registered mask")
    geometry_tensor = torch.from_numpy(geometry)
    train = Re350kWindows(
        norm[:train_count], background[:train_count], geometry_tensor,
        train_steps, times_s[:train_count], history, horizon, lead_bands=lead_bands,
    )
    val = Re350kWindows(
        norm[train_count:], background[train_count:], geometry_tensor,
        val_steps, times_s[train_count:], history, val_horizon, val_physical,
    )
    return train, val, manifest
