"""Fixed-cadence flow windows from the registered Re=350,000 trajectory."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from stage1.io.checkpoint import sha256_file


_GRID = (64, 96, 192)
DIRECT_LEAD_BANDS = ((1, 8), (9, 100))
_TEMPORAL_TRAIN_FRAMES = 1000
_TEMPORAL_TEST_HORIZON = 8
_SPLITS = {
    "train": list(range(1, 1232)),
    "purge_before_val": list(range(1232, 1236)),
    "val": list(range(1236, 1242)),
    "purge_before_test": list(range(1242, 1246)),
    "test_held_out": list(range(1246, 1252)),
}


def build_stratified_lead_bands(max_horizon: int, num_bands: int = 4) -> tuple[tuple[int, int], ...]:
    """Partition the forecast horizon into narrow early and wider late lead bands."""
    if type(max_horizon) is not int or type(num_bands) is not int or not max_horizon >= num_bands >= 1:
        raise ValueError("Lead bands require integers with max_horizon >= num_bands >= 1")
    if (max_horizon, num_bands) == (60, 4):
        return ((1, 5), (6, 18), (19, 38), (39, 60))

    bands = []
    end = 0
    for index in range(1, num_bands + 1):
        start = end + 1
        boundary = round(Fraction(max_horizon * index**2, num_bands**2))
        end = min(max(boundary, start), max_horizon - (num_bands - index))
        bands.append((start, end))
    return tuple(bands)


def _validate_cadence_stride(cadence_stride: int) -> None:
    if isinstance(cadence_stride, bool) or not isinstance(cadence_stride, int) or cadence_stride < 1:
        raise ValueError("cadence_stride must be a positive int")


def _max_forecast_horizon(frame_count: int, history: int, cadence_stride: int) -> int:
    return (frame_count - 1 - (history - 1) * cadence_stride) // cadence_stride


class _ContiguousFrames:
    """Read a memmapped prefix and a short in-memory tail as one frame sequence."""

    def __init__(self, prefix: np.ndarray, tail: np.ndarray) -> None:
        self.prefix = prefix
        self.tail = tail

    def __getitem__(self, selection: slice) -> np.ndarray:
        boundary = len(self.prefix)
        start, stop, stride = selection.indices(boundary + len(self.tail))
        if stop <= boundary:
            return self.prefix[selection]
        if start >= boundary:
            return self.tail[start - boundary:stop - boundary:stride]
        tail_start = (start - boundary) % stride
        return np.concatenate((self.prefix[start:boundary:stride], self.tail[tail_start:stop - boundary:stride]))


class Re350kWindows(Dataset):
    """Windows with a fixed frame stride and issue origins one native frame apart."""

    def __init__(
        self,
        norm: np.ndarray | _ContiguousFrames,
        background: np.ndarray | _ContiguousFrames,
        geometry: torch.Tensor,
        steps: list[int],
        times_s: np.ndarray,
        history: int,
        horizon: int,
        physical: np.ndarray | None = None,
        *,
        lead_bands: tuple[tuple[int, int], ...] | None = None,
        cadence_stride: int = 1,
        random_paired_band: bool = False,
    ) -> None:
        _validate_cadence_stride(cadence_stride)
        if random_paired_band and (
            horizon < 2 or not lead_bands or any(not 1 <= lo <= hi <= horizon for lo, hi in lead_bands)
        ):
            raise ValueError("Random paired bands require lead bands within a horizon of at least two")
        self.cadence_stride = cadence_stride
        self._history_span = (history - 1) * cadence_stride
        self._window_span = self._history_span + horizon * cadence_stride + 1
        if len(steps) < self._window_span:
            raise ValueError(f"Re350k window requires {self._window_span} native frames, got {len(steps)}")
        self._norm = norm
        self._background = background
        self.geometry = geometry
        self._steps = torch.tensor(steps, dtype=torch.int64)
        self._times_s = torch.from_numpy(times_s)
        self._history = history
        self.horizon = horizon
        self._physical = physical
        self.lead_bands = lead_bands
        self.random_paired_band = random_paired_band
        self.set_epoch(0)

    def __len__(self) -> int:
        return len(self._steps) - self._window_span + 1

    @property
    def first_issue_step(self) -> int:
        return int(self._steps[self._history_span])

    @property
    def max_forecast_horizon(self) -> int:
        return _max_forecast_horizon(len(self._steps), self._history, self.cadence_stride)

    def set_epoch(self, epoch: int, *, seed: int = 42) -> None:
        if self.lead_bands is not None:
            generator = torch.Generator().manual_seed(seed + epoch)
            self._target_leads = torch.stack([
                torch.randint(low, high + 1, (len(self),), generator=generator)
                for low, high in self.lead_bands
            ], dim=-1)
            if self.random_paired_band:
                bands = len(self.lead_bands)
                windows = torch.arange(len(self))
                selected = torch.randint(bands, (len(self),), generator=generator)
                base = self._target_leads[windows, selected]
                at_horizon = base == self.horizon
                partner = torch.where(at_horizon, base - 1, base + 1)
                self._target_leads = torch.cat((self._target_leads, partner[:, None]), dim=1)

                partner_slot = torch.full_like(selected, bands)
                left = torch.where(at_horizon, partner_slot, selected)
                right = torch.where(at_horizon, selected, partner_slot)
                self._lead_pair_indices = torch.stack((left, right), dim=1)
                self._lead_weights = torch.full((len(self), bands + 1), 1.0 / bands, dtype=torch.float32)
                self._lead_weights[windows, selected] = 0.5 / bands
                self._lead_weights[:, bands] = 0.5 / bands

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = range(len(self))[index]
        stride = self.cadence_stride
        issue_index = start + self._history_span
        stop = start + self._window_span
        if self.lead_bands is not None:
            leads = self._target_leads[start]
            targets = issue_index + leads * stride
            history = slice(start, issue_index + 1, stride)
            item = {
                "norm": torch.from_numpy(np.concatenate((self._norm[history], self._norm[targets.numpy()]))),
                "b": torch.from_numpy(np.concatenate((self._background[history], self._background[targets.numpy()]))),
                "origin_s": self._times_s[issue_index],
                "target_steps": self._steps[targets],
                "lead_steps": leads,
            }
            # Preserve the original direct-lead item keys at the native cadence.
            if self._physical is not None and stride != 1:
                item["target_si"] = torch.from_numpy(self._physical[targets.numpy()])
            if self.random_paired_band:
                item["lead_pair_indices"] = self._lead_pair_indices[start]
                item["lead_weights"] = self._lead_weights[start]
            return item
        frames = slice(start, stop, stride)
        targets = slice(issue_index + stride, stop, stride)
        item = {
            "norm": torch.from_numpy(self._norm[frames]),
            "b": torch.from_numpy(self._background[frames]),
            "origin_s": self._times_s[issue_index],
            "target_steps": self._steps[targets],
        }
        if self._physical is not None:
            item["target_si"] = torch.from_numpy(self._physical[targets])
        return item


    def forecast_observations(self, issue: int, horizon: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Return strided initial fields, all matching b, and the native issue time."""
        issue_index = int(torch.searchsorted(self._steps, issue))
        stride = self.cadence_stride
        start = issue_index - self._history_span
        stop = issue_index + horizon * stride + 1
        if horizon < 1 or start < 0 or stop > len(self._steps) or not torch.equal(
            self._steps[start:stop], torch.arange(issue - self._history_span, issue + horizon * stride + 1)
        ):
            raise ValueError("Diagnostic history and targets must be contiguous and in one split")
        return (
            torch.from_numpy(self._norm[start:issue_index + 1:stride]),
            torch.from_numpy(self._background[start:stop:stride]),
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


def _load_manifest(archive: Path) -> tuple[dict[str, Any], np.ndarray]:
    train_steps, val_steps = _SPLITS["train"], _SPLITS["val"]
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

    return manifest, times_s


def _load_geometry(archive: Path, manifest: dict[str, Any]) -> torch.Tensor:
    geometry = _load_array(archive, manifest, "geometry.npy", (2, *_GRID))
    if not np.isfinite(geometry).all() or np.count_nonzero(geometry[0] > 0.5) != manifest["fluid_cells"]:
        raise ValueError("Prepared Re350k geometry differs from the registered mask")
    return torch.from_numpy(geometry)


def _load_prepared(archive: Path) -> tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray, dict[str, Any]]:
    manifest, times_s = _load_manifest(archive)
    n_loaded = len(manifest["loaded_steps"])
    norm = _load_array(archive, manifest, "norm.npy", (n_loaded, 4, *_GRID))
    background = _load_array(archive, manifest, "b.npy", (n_loaded, 6))
    if not np.isfinite(background).all() or (background[:, 4:] <= 0).any():
        raise ValueError("Prepared Re350k b must be finite with positive scales")
    return norm, background, _load_geometry(archive, manifest), times_s, manifest


def load_re350k_windows(
    archive: Path, history: int, horizon: int, *,
    lead_bands: tuple[tuple[int, int], ...] | None = None, cadence_stride: int = 1,
    random_paired_band: bool = False,
) -> tuple[Re350kWindows, Re350kWindows, dict[str, Any]]:
    """Use the registered splits, shortening only the horizon of validation windows if needed."""
    _validate_cadence_stride(cadence_stride)
    train_steps, val_steps = _SPLITS["train"], _SPLITS["val"]
    max_val_horizon = _max_forecast_horizon(len(val_steps), history, cadence_stride)
    if cadence_stride > 1 and max_val_horizon < 1:
        raise ValueError(
            f"The legacy {len(val_steps)}-frame Re350k validation split cannot support history={history} "
            f"and one future frame at cadence_stride={cadence_stride}. Use --temporal-80-20 or cadence_stride=1."
        )
    val_horizon = min(horizon, max_val_horizon)
    if min(history, horizon, val_horizon) < 1 or horizon > _max_forecast_horizon(len(train_steps), history, cadence_stride):
        raise ValueError("Re350k needs a positive training and validation horizon within their respective splits")
    if lead_bands is not None and (not lead_bands or any(not 1 <= lo <= hi <= horizon for lo, hi in lead_bands)):
        raise ValueError("Training lead bands must fit inside the Re350k training horizon")
    norm, background, geometry_tensor, times_s, manifest = _load_prepared(archive)
    train_count = len(train_steps)
    val_physical = _load_array(archive, manifest, "val_phys.npy", (len(val_steps), 4, *_GRID))
    train = Re350kWindows(
        norm[:train_count], background[:train_count], geometry_tensor,
        train_steps, times_s[:train_count], history, horizon, lead_bands=lead_bands, cadence_stride=cadence_stride,
        random_paired_band=random_paired_band,
    )
    val = Re350kWindows(
        norm[train_count:], background[train_count:], geometry_tensor,
        val_steps, times_s[train_count:], history, val_horizon, val_physical, cadence_stride=cadence_stride,
    )
    return train, val, manifest


def _registered_source(manifest):
    source = Path(manifest["source"])
    normalizer = Flow3DNormalizer()
    if manifest["normalizer"] != normalizer.version or source.stat().st_size != manifest["file_size_bytes"]:
        raise ValueError("Source or normalizer differs from the registered Re350k archive")
    return source, normalizer


def _registered_native_times(h5, manifest):
    fields = h5["flow_fields"]
    native_steps = h5["step_indices"][:]
    times = h5["time_physical_s"][:].astype(np.float64)
    if (
        fields.shape != tuple(manifest["source_shape"]) or fields.dtype != np.float32
        or not np.array_equal(native_steps, np.arange(1, manifest["source_step_count"] + 1))
        or times.shape != native_steps.shape
        or not np.allclose(times, (native_steps - 1) * manifest["dt_s"], rtol=0, atol=2e-6)
        or not np.array_equal(times[np.asarray(manifest["loaded_steps"]) - 1], manifest["time_s_by_loaded_step"])
    ):
        raise ValueError("Native Re350k frame metadata differs from the registered archive")
    return times


def _normalize_native_frame(fields, step, geometry, fluid, normalizer, manifest):
    star, frame_geometry = convert_h5_6channel_to_field_and_geometry(fields[step - 1], sdf_clip=manifest["sdf_clip"])
    if not np.array_equal(frame_geometry, geometry):
        raise ValueError(f"Geometry differs at native Re350k step {step}")
    star[:, ~fluid] = 0
    si = denormalize_star_to_si(star, manifest["u0_m_s"], manifest["density_kg_m3"], manifest["p_inf_pa"])
    si[:, ~fluid] = 0
    norm, stats = normalizer.normalize_frame(si, fluid)
    return norm, stats.as_array(), si


def load_re350k_held_out_windows(
    archive: Path, history: int = 4, horizon: int = 100, *, cadence_stride: int = 1,
) -> tuple[Re350kWindows, dict[str, Any]]:
    """Read only registered held-out flow frames for checkpoint diagnostics."""
    _validate_cadence_stride(cadence_stride)
    steps = _SPLITS["test_held_out"]
    test_horizon = min(horizon, _max_forecast_horizon(len(steps), history, cadence_stride))
    if min(history, test_horizon) < 1:
        message = "The held-out Re350k split needs the requested history and at least one future frame"
        if cadence_stride != 1:
            message += f" at cadence_stride={cadence_stride} within its {len(steps)} native frames"
        raise ValueError(message)
    import h5py

    manifest, _ = _load_manifest(archive)
    geometry = _load_geometry(archive, manifest)
    geom = geometry.numpy()
    fluid = geom[0] > .5
    source, normalizer = _registered_source(manifest)
    norm = np.empty((len(steps), 4, *_GRID), dtype=np.float32)
    background = np.empty((len(steps), 6), dtype=np.float32)
    physical = np.empty_like(norm)
    with h5py.File(source, "r") as h5:
        times = _registered_native_times(h5, manifest)
        fields = h5["flow_fields"]
        for row, step in enumerate(steps):
            norm[row], background[row], physical[row] = _normalize_native_frame(
                fields, step, geom, fluid, normalizer, manifest,
            )
    test = Re350kWindows(
        norm, background, geometry, steps, times[np.asarray(steps) - 1], history, test_horizon, physical,
        cadence_stride=cadence_stride,
    )
    return test, manifest


def _load_temporal_tail(norm, background, geometry, manifest):
    """Prepare only the missing archive frames at the end of the native sequence."""
    import h5py

    source, normalizer = _registered_source(manifest)
    head_count = len(_SPLITS["train"])
    tail_steps = range(head_count + 1, manifest["source_step_count"] + 1)
    tail_norm = np.empty((len(tail_steps), 4, *_GRID), dtype=np.float32)
    tail_b = np.empty((len(tail_steps), 6), dtype=np.float32)
    known_indices = {step: index for index, step in enumerate(manifest["loaded_steps"])}
    fluid = geometry[0] > .5
    with h5py.File(source, "r") as h5:
        times = _registered_native_times(h5, manifest)
        fields = h5["flow_fields"]
        for row, step in enumerate(tail_steps):
            if step in known_indices:
                tail_norm[row], tail_b[row] = norm[known_indices[step]], background[known_indices[step]]
                continue
            tail_norm[row], tail_b[row], _ = _normalize_native_frame(
                fields, step, geometry, fluid, normalizer, manifest,
            )
    return tail_norm, tail_b, times


def load_re350k_temporal_windows(
    archive: Path, history: int = 4, prediction_horizon: int = 100, *,
    sparse_targets: bool = True, cadence_stride: int = 1,
    lead_bands: tuple[tuple[int, int], ...] | None = None,
    random_paired_band: bool = False,
) -> tuple[Re350kWindows, Re350kWindows, dict[str, Any], dict[str, Any]]:
    """Use steps 1–1000 for training and steps 1001–1251 for testing at up to H8."""
    _validate_cadence_stride(cadence_stride)
    split = _TEMPORAL_TRAIN_FRAMES
    max_train_horizon = _max_forecast_horizon(split, history, cadence_stride)
    if min(history, prediction_horizon) < 1 or prediction_horizon > max_train_horizon:
        message = "Re350k training windows must fit within native steps 1–1000"
        if cadence_stride != 1:
            message += f" (maximum horizon {max_train_horizon} at history={history}, cadence_stride={cadence_stride})"
        raise ValueError(message)
    leads = None
    if sparse_targets and lead_bands is not None:
        message = "Training lead bands must be contiguous integer ranges within the Re350k training horizon"
        try:
            leads = tuple(tuple(band) for band in lead_bands)
        except TypeError as exc:
            raise ValueError(message) from exc
        if not leads or any(
            len(band) != 2 or any(type(lead) is not int for lead in band)
            or not 1 <= band[0] <= band[1] <= prediction_horizon
            for band in leads
        ) or any(right[0] != left[1] + 1 for left, right in zip(leads, leads[1:])):
            raise ValueError(message)
    elif sparse_targets:
        (short_start, short_end), (long_start, _) = DIRECT_LEAD_BANDS
        leads = ((short_start, min(short_end, prediction_horizon)),)
        if prediction_horizon >= long_start:
            leads += ((long_start, prediction_horizon),)

    norm, background, geometry, _, manifest = _load_prepared(archive)
    n_steps = manifest["source_step_count"]
    test_horizon = min(_TEMPORAL_TEST_HORIZON, _max_forecast_horizon(n_steps - split, history, cadence_stride))
    if test_horizon < 1 or (cadence_stride == 1 and test_horizon < _TEMPORAL_TEST_HORIZON):
        raise ValueError("Re350k test windows must fit within native steps 1001–1251")
    tail_norm, tail_b, times = _load_temporal_tail(norm, background, geometry.numpy(), manifest)
    head_count = len(_SPLITS["train"])

    train = Re350kWindows(
        norm[:split], background[:split], geometry, list(range(1, split + 1)),
        times[:split], history, prediction_horizon, lead_bands=leads, cadence_stride=cadence_stride,
        random_paired_band=random_paired_band,
    )
    test = Re350kWindows(
        _ContiguousFrames(norm[split:head_count], tail_norm),
        _ContiguousFrames(background[split:head_count], tail_b),
        geometry, list(range(split + 1, n_steps + 1)), times[split:], history, test_horizon,
        cadence_stride=cadence_stride,
    )
    metadata = {
        "strategy": "temporal_80_20",
        "train_native_steps": [1, split], "test_native_steps": [split + 1, n_steps],
        "train_frames": split, "test_frames": n_steps - split,
        "train_windows": len(train), "test_windows": len(test),
        "training_horizon": prediction_horizon, "test_horizon": test_horizon,
        "train_lead_bands": [list(band) for band in leads] if leads is not None else None,
    }
    if cadence_stride != 1:
        metadata["cadence_stride"] = cadence_stride
    return train, test, manifest, metadata
