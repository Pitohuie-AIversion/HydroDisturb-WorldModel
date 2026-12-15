"""Train-only wake statistics and differentiable supervision of decoded CFD fields."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from flow3d.data.re350k_windows import _TEMPORAL_TRAIN_FRAMES, _validate_cadence_stride
from flow3d.metrics.reconstruction import radial_spectrum_bins
from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl_h

PHYSICS_TERMS: tuple[str, ...] = ("du", "pod", "v", "ay", "enstrophy", "spectrum")
DECODED_OBSERVABLE_TERMS = PHYSICS_TERMS
RECONSTRUCTION_TERMS: tuple[str, ...] = ("velocity", "pressure")
DEFAULT_SPECTRAL_FLOOR = 3e-4
# Re350k calibration on matched fresh and trained Stage 2 windows.
CALIBRATED_PHYSICS_WEIGHTS: dict[str, float] = {
    "du": 0.0214,
    "pod": 0.0476,
    "v": 0.0178,
    "ay": 0.0383,
    "enstrophy": 0.659,
    "spectrum": 1.17,
}
_SCALE_SIZES = {"du": 1, "pod": 2, "v": 5, "ay": 5}
_ROI_BOUNDS = ((1., 3.), (-1., 1.), (1., 4.))
_STATION_OFFSETS_XY = ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8))
_STATION_SPANS = tuple(((30, 34), (47 + dy, 49 + dy), (63 + dx, 64 + dx))
                       for dx, dy in _STATION_OFFSETS_XY)
_POD_SEED, _POD_RANK = 920, 10
_CACHE_VERSION = 1


def normalize_physics_term(term: str | None) -> str | None:
    normalized = "" if term is None else str(term).strip().lower()
    if normalized in ("", "none"):
        return None
    if normalized not in PHYSICS_TERMS:
        raise ValueError(f"Unknown decoded physics term {term!r}; expected one of {PHYSICS_TERMS}")
    return normalized


def resolve_physics_weight(term: str | None, explicit_weight: float | None = None) -> float:
    normalized = normalize_physics_term(term)
    if normalized is None:
        return 0.0
    if explicit_weight is None:
        return CALIBRATED_PHYSICS_WEIGHTS[normalized]
    weight = float(explicit_weight)
    if not weight >= 0.0:
        raise ValueError("Decoded physics weight must be nonnegative")
    return weight


def _slices(spans):
    return tuple(slice(start, stop) for start, stop in spans)


def _validate_box(spans, fluid):
    if len(spans) != 3 or any(not 0 <= start < stop <= n for (start, stop), n in zip(spans, fluid.shape)):
        raise ValueError(f"Invalid ZYX box {spans} for grid {tuple(fluid.shape)}")
    if not fluid[_slices(spans)].all():
        raise ValueError(f"ZYX box {spans} includes solid cells")


def _coordinate_span(axis, low, high):
    ids = np.flatnonzero((axis >= low - 1e-6) & (axis <= high + 1e-6))
    if not len(ids) or not np.all(np.diff(ids) == 1):
        raise ValueError(f"Expected a contiguous wake ROI for coordinate bounds {(low, high)}")
    return int(ids[0]), int(ids[-1]) + 1


def _train_indices(steps, manifest, temporal_80_20):
    if temporal_80_20:
        # The registered Re350k loader uses native steps 1–1000. Scale that rule only for small fixtures.
        count = _TEMPORAL_TRAIN_FRAMES if len(steps) >= _TEMPORAL_TRAIN_FRAMES else len(steps) * 4 // 5
        return np.arange(count, dtype=np.int64)
    requested = np.asarray(sorted(set(manifest["splits"]["train"])), dtype=np.int64)
    indices = np.searchsorted(steps, requested)
    if np.any(indices >= len(steps)) or not np.array_equal(steps[indices], requested):
        raise ValueError("Archive training steps are missing from the HDF5 trajectory")
    return indices


def _strided_pairs(steps, stride):
    # A pair belongs to one contiguous block of native training steps.
    left = np.arange(max(0, len(steps) - stride))
    right = left + stride
    valid = steps[right] - steps[left] == stride
    if not valid.any():
        raise ValueError("Training frames contain no adjacent strided pairs")
    return left[valid], right[valid]


def _read_wake(fields, indices, roi, stations):
    dimensions = tuple(stop - start for start, stop in roi)
    wake = np.empty((len(indices), 3, *dimensions), dtype=np.float32)
    v = np.empty((len(indices), len(stations)), dtype=np.float64)
    crop = _slices(roi)
    boxes = tuple(_slices(box) for box in stations)
    for row, index in enumerate(indices):
        # The registered HDF5 chunks one full frame. Read it once for all six regions.
        frame = fields[index]
        wake[row] = frame[(slice(0, 3), *crop)]
        v[row] = [frame[(1, *box)].mean(dtype=np.float64) for box in boxes]
        if np.any(frame[(5, *crop)]) or any(np.any(frame[(5, *box)]) for box in boxes):
            raise ValueError(f"Source wake geometry includes solid cells at frame index {index}")
    if not np.isfinite(wake).all() or not np.isfinite(v).all():
        raise ValueError("Training wake velocities must be finite")
    return wake, v


def _correlations(coefs, anchors):
    centered = anchors - anchors.mean(0)
    coefs = coefs - coefs.mean(0)
    corr = coefs.T @ centered
    denom = np.linalg.norm(coefs, axis=0)[:, None] * np.linalg.norm(centered, axis=0)
    return np.divide(corr, denom, out=np.zeros_like(corr), where=denom > 1e-15)


def _shedding_spectrum(times, series):
    """G92 station-peak and modal-coherence checks within one training block."""
    grid = np.linspace(times[0], times[-1], len(times))
    dt = (grid[-1] - grid[0]) / (len(grid) - 1)
    freqs = np.fft.rfftfreq(len(grid), dt)
    allowed = np.flatnonzero((freqs >= .05) & (freqs <= .8))
    if not len(allowed):
        return None

    def detrend(values):
        t = np.linspace(-1., 1., len(values))
        return values - values.mean(0) - t[:, None] * (t @ values) / (t @ t)

    values = np.stack([np.interp(grid, times, column) for column in series.T], axis=1)
    power = abs(np.fft.rfft(detrend(values) * np.hanning(len(grid))[:, None], axis=0)) ** 2
    peaks = freqs[allowed[np.argmax(power[allowed], axis=0)]]
    frequency = peaks[0]
    tolerance = max(freqs[1], .2 * frequency)
    band = abs(freqs - frequency) <= tolerance
    strength = power[band, 0].sum() / max(power[1:, 0].sum(), 1e-15)
    amplitude = np.ptp(np.quantile(series[:, 0], (.05, .95))) / 2
    size = round(2.5 / (frequency * dt))
    starts = range(0, len(grid) - size + 1, max(1, size // 2))
    if (grid[-1] - grid[0]) * frequency < 4 - 1e-8 or amplitude < .025 or strength < .25 or len(starts) < 2:
        return None
    window = np.hanning(size) * np.exp(-2j * np.pi * frequency * dt * np.arange(size))
    samples = np.stack([window @ detrend(values[start:start + size]) for start in starts])
    cross = samples.conj().T @ samples
    norm = np.sqrt(cross.diagonal().real.clip(1e-30))
    cross /= norm[:, None] * norm[None, :]
    return abs(cross[0, 1:]) ** 2, np.angle(cross[1:, 1:], deg=True), abs(peaks[1:] - frequency) <= tolerance + 1e-12


def _select_pod_modes(modes, coefs, v, times, steps, energy):
    """Apply G92 spatial and temporal pair criteria to the available Re350k training blocks."""
    reflected = modes[:, :, :, ::-1, :].copy()
    reflected[:, 1] *= -1
    antisymmetry = -(modes * reflected).sum(axis=(1, 2, 3, 4), dtype=np.float64)
    span_energy = np.square(modes).sum(axis=(1, 3, 4), dtype=np.float64)
    span_energy /= span_energy.sum(1, keepdims=True)
    participation = 1 / (span_energy.shape[1] * np.square(span_energy).sum(1))
    spatial = (antisymmetry >= .40) & (participation >= .40)

    blocks = [block for block in np.split(np.arange(len(steps)), np.flatnonzero(np.diff(steps) != 1) + 1)
              if len(block) > 1]
    anchors = np.mean([_correlations(coefs[b], np.column_stack((v[b], -np.gradient(v[b], times[b]))))
                       for b in blocks], axis=0)
    spectra = [(b, _shedding_spectrum(times[b], np.column_stack((v[b], coefs[b])))) for b in blocks]

    candidates = []
    for pair in itertools.combinations(range(len(modes)), 2):
        i, j = sorted(pair, key=lambda k: (-abs(anchors[k, 0]), k))
        signs = [1 if value >= 0 else -1 for value in (anchors[i, 0], anchors[j, 1])]
        senses = []
        for block, spectrum in spectra:
            if spectrum is None:
                continue
            coherence, phases, agreement = spectrum
            selected = coefs[np.ix_(block, [i, j])]
            std = selected.std(0)
            ratio = std[0] / max(std[1], 1e-12)
            offset = np.linalg.norm(selected.mean(0)) / max(np.linalg.norm(std), 1e-12)
            phase = (phases[i, j] + (180 if signs[0] != signs[1] else 0) + 180) % 360 - 180
            if (agreement[[i, j]].all() and min(coherence[i], coherence[j]) >= .45
                    and 55 <= abs(phase) <= 125 and .4 <= ratio <= 2.5 and offset <= .5):
                senses.append(int(np.sign(phase)))
        spatial_pass = bool(spatial[i] and spatial[j])
        support = max(senses.count(1), senses.count(-1))
        score = (support if spatial_pass else 0, len(senses) if spatial_pass else 0,
                 spatial_pass, float(energy[i] + energy[j]))
        candidates.append((score, pair, [i, j], signs))

    winner = max(candidates, key=lambda row: row[0])
    if not winner[0][0]:
        winner = next(row for row in candidates if row[1] == (0, 1))
    score, _, ids, signs = winner
    diagnostics = {
        "mode_indices_zero_based": ids, "signs": signs,
        "temporal_supporting_blocks": score[0], "spatial_valid": score[2],
        "station_eligible_blocks": sum(result is not None for _, result in spectra),
        "signed_station_anchor": [float(abs(anchors[ids[0], 0])), float(abs(anchors[ids[1], 1]))],
        "pair_energy_fraction": score[3],
    }
    return modes[ids] * np.asarray(signs, dtype=np.float32)[:, None, None, None, None], diagnostics


def _fit_train_statistics(fields, indices, steps, times, cadence_stride, roi, stations):
    left, right = _strided_pairs(steps, cadence_stride)
    dt = times[right] - times[left]
    if len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("POD fit requires at least three training frames with increasing finite CTU times")
    wake, v = _read_wake(fields, indices, roi, stations)
    endpoints = np.unique(np.concatenate((left, right)))
    deficit = 1. - wake[:, 0].mean(axis=(1, 2, 3), dtype=np.float64)
    mean = wake.mean(axis=0, dtype=np.float64).astype(np.float32)
    wake -= mean
    matrix = wake.reshape(len(wake), -1)
    rank = min(_POD_RANK, len(wake) - 1, matrix.shape[1])
    rng = np.random.default_rng(_POD_SEED)
    trial = rng.standard_normal((matrix.shape[1], rank + 16), dtype=np.float32)
    q = np.linalg.qr(matrix @ trial, mode="reduced")[0]
    for _ in range(3):
        right_basis = np.linalg.qr(matrix.T @ q, mode="reduced")[0]
        q = np.linalg.qr(matrix @ right_basis, mode="reduced")[0]
    _, singular_values, modes = np.linalg.svd(q.T @ matrix, full_matrices=False)
    modes = modes[:rank].reshape(rank, *mean.shape)
    energy = singular_values[:rank].astype(np.float64) ** 2
    energy /= max(np.einsum("ij,ij->", matrix, matrix, dtype=np.float64), 1e-30)
    coefs = matrix @ modes.reshape(rank, -1).T
    modes, diagnostics = _select_pod_modes(modes, coefs, v[:, 0], times, steps, energy)
    projection = matrix @ modes.reshape(2, -1).T
    values = {"du": deficit[endpoints, None], "pod": projection[endpoints],
              "v": v[endpoints], "ay": (v[right] - v[left]) / dt[:, None]}
    # A constant synthetic target still needs a well-defined normalized loss.
    scales = {term: np.maximum(value.std(0, dtype=np.float64), 1e-6).astype(np.float32)
              for term, value in values.items()}
    return {"pod_mean_star": mean, "pod_modes_star": modes, **scales,
            "pod_selection": json.dumps(diagnostics, sort_keys=True)}


def _load_or_fit(cache_path, fields, indices, steps, times, stride, roi, stations):
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            return dict(cache)
    result = _fit_train_statistics(fields, indices, steps, times, stride, roi, stations)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            np.savez(tmp, **result)
            tmp.flush()
            tmp_path.replace(cache_path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return result


def _lead_pairs(lead_steps, lead_dt_ctu, shape, device):
    if lead_steps is None or lead_dt_ctu is None:
        raise ValueError("ay requires lead_steps and lead_dt_ctu")
    if lead_steps.shape != shape or lead_dt_ctu.shape != shape or lead_steps.dtype not in (torch.int32, torch.int64):
        raise ValueError("ay expects integer lead_steps and CTU times of shape [B,K]")
    steps = lead_steps.to(device=device)
    times = lead_dt_ctu.to(device=device, dtype=torch.float32)
    count = shape[1]
    if count >= 2 and count % 2 == 0 and (steps[:, 1::2] - steps[:, ::2] == 1).all():
        batch = torch.arange(shape[0], device=device)[:, None]
        left = torch.arange(0, count, 2, device=device)
        right = left + 1
    else:
        batch, left, right = torch.where((steps[:, None, :] - steps[:, :, None] == 1).triu(diagonal=1))
        if not batch.numel():
            raise ValueError("ay requires adjacent strided lead pairs")
    dt = (times[batch, right] - times[batch, left]).unsqueeze(-1)
    if not (torch.isfinite(dt) & (dt > 0)).all():
        raise ValueError("ay requires positive finite CTU intervals between paired leads")
    return batch, left, right, dt


def _field_sequence(field):
    if field.ndim == 5:
        return field[:, None]
    if field.ndim == 6:
        return field
    raise ValueError("Expected decoded fields [B,K,C,Z,Y,X] or [N,C,Z,Y,X]")


class _ShellSpectrum(nn.Module):
    def _build_spectrum_buffers(self, shape, device=None):
        _, indices = radial_spectrum_bins(shape, self.spacing_over_d_zyx, self.num_spectrum_shells)
        ordered = []
        spans = []
        stop = 0
        for shell in range(self.num_spectrum_shells):
            ids = np.flatnonzero(indices.ravel() == shell)
            ordered.append(ids)
            spans.append((stop, stop + len(ids)))
            stop += len(ids)
        self._shell_spans = tuple(spans)
        self.register_buffer("_shell_indices", torch.as_tensor(np.concatenate(ordered), device=device),
                             persistent=False)
        wz, wy, wx = (torch.hann_window(n, periodic=False, dtype=torch.float32, device=device) for n in shape)
        window = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
        multiplicity = window.new_full((shape[-1] // 2 + 1,), 2.)
        multiplicity[0] = 1.
        if shape[-1] % 2 == 0:
            multiplicity[-1] = 1.
        self.register_buffer("_hann_window", window, persistent=False)
        self.register_buffer("_half_multiplicity", .5 * multiplicity, persistent=False)

    def _shell_sums(self, power):
        # Fixed shell reductions avoid CUDA scatter accumulation order differences.
        ordered = power.flatten(-3).index_select(-1, self._shell_indices)
        return torch.stack([ordered[..., start:stop].sum(-1) for start, stop in self._shell_spans], dim=-1)


class DecodedPhysicsLoss(_ShellSpectrum):
    """Parameter-free physics losses operating on SI and normalized decoded fields."""

    def __init__(
        self, *, u_inf: float, spacing_over_d_zyx: Sequence[float], fluid_mask: torch.Tensor,
        roi_spans_zyx: Sequence[tuple[int, int]], station_spans_zyx: Sequence[Sequence[tuple[int, int]]],
        pod_mean_star: torch.Tensor, pod_modes_star: torch.Tensor,
        term_scales: Mapping[str, torch.Tensor | float], num_spectrum_shells: int = 16,
        metadata: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        speed = abs(float(u_inf))
        spacing = tuple(float(h) for h in spacing_over_d_zyx)
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("u_inf must be finite and nonzero")
        if len(spacing) != 3 or any(not math.isfinite(h) or h <= 0 for h in spacing):
            raise ValueError("Expected three positive finite dimensionless spacings")
        if not isinstance(num_spectrum_shells, int) or num_spectrum_shells < 1:
            raise ValueError("num_spectrum_shells must be a positive integer")
        fluid = torch.as_tensor(fluid_mask).detach() > .5
        if fluid.ndim != 3 or not fluid.any():
            raise ValueError("Expected a nonempty fluid mask [Z,Y,X]")
        self.u_inf = speed
        self.spacing_over_d_zyx = spacing
        self.roi_spans_zyx = tuple(tuple(span) for span in roi_spans_zyx)
        self.station_spans_zyx = tuple(tuple(tuple(span) for span in box) for box in station_spans_zyx)
        self.num_spectrum_shells = num_spectrum_shells
        self.metadata = dict(metadata or {})

        if len(self.station_spans_zyx) != 5:
            raise ValueError("Expected exactly five wake station boxes")
        for box in (self.roi_spans_zyx, *self.station_spans_zyx):
            _validate_box(box, fluid)
        roi_shape = tuple(stop - start for start, stop in self.roi_spans_zyx)
        for name, value, shape in (("pod_mean_star", pod_mean_star, (3, *roi_shape)),
                                   ("pod_modes_star", pod_modes_star, (2, 3, *roi_shape))):
            buffer = torch.as_tensor(value, dtype=torch.float32, device=fluid.device).detach()
            if buffer.shape != shape or not buffer.isfinite().all():
                raise ValueError(f"{name} must have shape {shape} and finite values")
            self.register_buffer(name, buffer, persistent=False)
        for term, size in _SCALE_SIZES.items():
            sd = torch.as_tensor(term_scales[term], dtype=torch.float32, device=fluid.device).detach().reshape(-1)
            if sd.numel() == 1:
                sd = sd.expand(size).clone()
            if sd.shape != (size,) or not (sd.isfinite() & (sd > 0)).all():
                raise ValueError(f"{term} requires {size} positive finite training scales")
            self.register_buffer(f"{term}_sd", sd, persistent=False)

        self.register_buffer("fluid_mask", fluid, persistent=False)
        self.register_buffer("_fluid_count", fluid.sum(), persistent=False)
        stencil = torch_build_full_3d_stencil_mask(fluid).bool()
        self.register_buffer("_stencil", stencil, persistent=False)
        self.register_buffer("_stencil_count", stencil.sum(), persistent=False)
        self._has_stencil = bool(stencil.any())
        self._build_spectrum_buffers(tuple(fluid.shape), fluid.device)
        prefactor = self._half_multiplicity / (self._hann_window.square().mean() + 1e-12)
        self.register_buffer("_spectral_prefactor", prefactor, persistent=False)

    @property
    def term_scales(self) -> dict[str, torch.Tensor]:
        return {term: getattr(self, f"{term}_sd") for term in _SCALE_SIZES}

    @classmethod
    def from_re350k_archive(
        cls, data_dir: str | Path, manifest: Mapping[str, Any], *, cadence_stride: int = 3,
        temporal_80_20: bool = True, cache_dir: str | Path | None = None,
    ) -> "DecodedPhysicsLoss":
        import h5py

        _validate_cadence_stride(cadence_stride)
        archive = Path(data_dir)
        source = Path(manifest["source"])
        if not source.is_absolute():
            source = archive / source
        source = source.resolve(strict=True)
        geom_path = archive / "data" / "geometry.npy"
        if not geom_path.is_file():
            geom_path = archive / "geometry.npy"
        fluid = np.load(geom_path, allow_pickle=False)[0] > .5
        speed = float(manifest["u0_m_s"])
        spacing = tuple(float(h) for h in manifest["spacing_over_d_zyx"])
        stat = source.stat()
        cache_root = Path(cache_dir) if cache_dir is not None else (
            Path(tempfile.gettempdir()) / f"flow3d-decoded-physics-{os.getuid()}"
        )
        with h5py.File(source, "r") as h5:
            fields = h5["flow_fields"]
            if fields.ndim != 5 or fields.shape[1] != 6 or fields.shape[-3:] != fluid.shape:
                raise ValueError("Source HDF5 and prepared geometry disagree on the flow field shape")
            coordinates = [np.asarray(h5[f"coordinates/{axis}_star"], dtype=np.float64) for axis in "zyx"]
            roi = tuple(_coordinate_span(axis, *bounds) for axis, bounds in zip(coordinates, _ROI_BOUNDS))
            for box in (roi, *_STATION_SPANS):
                _validate_box(box, fluid)
            steps = np.asarray(h5["step_indices"], dtype=np.int64)
            if steps.shape != (len(fields),) or np.any(np.diff(steps) <= 0):
                raise ValueError("Expected increasing native step indices matching the HDF5 fields")
            indices = _train_indices(steps, manifest, temporal_80_20)
            if temporal_80_20 and not np.array_equal(steps[indices], np.arange(1, len(indices) + 1)):
                raise ValueError("Temporal Re350k training steps must start at one and be contiguous")
            times = (np.asarray(h5["time_nondim_ctu"][indices], dtype=np.float64) if "time_nondim_ctu" in h5 else
                     np.asarray(h5["time_physical_s"][indices], dtype=np.float64) * abs(speed) / manifest["diameter_m"])
            identity = {
                "version": _CACHE_VERSION, "source": str(source), "file_size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "source_sha256_registered": manifest.get("source_sha256"),
                "field_shape": list(fields.shape), "field_dtype": fields.dtype.str, "roi_spans_zyx": roi,
                "cadence_stride": cadence_stride, "train_frame_indices": indices.tolist(),
                "train_times_sha256": hashlib.sha256(times.tobytes()).hexdigest(),
            }
            cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            fitted = _load_or_fit(cache_root / f"{cache_key}.npz", fields, indices, steps[indices], times,
                                  cadence_stride, roi, _STATION_SPANS)

        metadata = {**identity, "cache_key": cache_key, "temporal_80_20": temporal_80_20,
                    "train_native_step_bounds": [int(steps[indices[0]]), int(steps[indices[-1]])],
                    "pod_selection": json.loads(str(fitted["pod_selection"]))}
        return cls(u_inf=speed, spacing_over_d_zyx=spacing, fluid_mask=torch.from_numpy(fluid),
                   roi_spans_zyx=roi, station_spans_zyx=_STATION_SPANS,
                   pod_mean_star=torch.from_numpy(fitted["pod_mean_star"]),
                   pod_modes_star=torch.from_numpy(fitted["pod_modes_star"]),
                   term_scales={term: torch.from_numpy(fitted[term]) for term in _SCALE_SIZES},
                   metadata=metadata)

    @classmethod
    def from_synthetic_geometry(
        cls, geometry: torch.Tensor, *, u_inf: float = 1.0,
        spacing_over_d_zyx: Sequence[float] = (.1, .1, .1), num_spectrum_shells: int = 8,
    ) -> "DecodedPhysicsLoss":
        if geometry.ndim == 5 and geometry.shape[0] == 1:
            geometry = geometry[0]
        if geometry.ndim != 4 or geometry.shape[0] != 2:
            raise ValueError("Expected synthetic geometry [2,Z,Y,X] or [1,2,Z,Y,X]")
        fluid = geometry[0] > .5
        coords = torch.nonzero(fluid)
        if not len(coords):
            raise ValueError("Synthetic geometry must contain fluid")
        grid_center = (coords.new_tensor(fluid.shape, dtype=torch.float32) - 1.) / 2
        center = coords[(coords - grid_center).square().sum(1).argmin()].tolist()
        roi = tuple((max(0, p - 1), min(n, p + 2)) for p, n in zip(center, fluid.shape))
        if not fluid[_slices(roi)].all():
            roi = tuple((p, p + 1) for p in center)
        chosen = coords[torch.linspace(0, len(coords) - 1, 5, device=coords.device).round().long()]
        stations = [tuple((p, p + 1) for p in cell) for cell in chosen.tolist()]
        mean = torch.zeros((3, *(b - a for a, b in roi)), device=fluid.device)
        modes = torch.zeros((2, *mean.shape), device=fluid.device)
        cells = math.prod(mean.shape[-3:])
        modes[0, 1].fill_(1 / math.sqrt(cells))
        modes[1, 0].fill_(1 / math.sqrt(cells))
        return cls(u_inf=u_inf, spacing_over_d_zyx=spacing_over_d_zyx, fluid_mask=fluid,
                   roi_spans_zyx=roi, station_spans_zyx=stations, pod_mean_star=mean, pod_modes_star=modes,
                   term_scales={term: 1. for term in _SCALE_SIZES}, num_spectrum_shells=num_spectrum_shells)

    def _enstrophy(self, velocity):
        if not self._has_stencil:
            raise ValueError("Decoded enstrophy requires a full fluid derivative stencil")
        masked = torch.where(self.fluid_mask, velocity, 0.)
        # The stored full stencil discards every point with a solid/boundary neighbour.
        omega = torch_curl_h(masked, self.spacing_over_d_zyx)
        return .5 * (omega.square().sum(-4) * self._stencil).sum((-3, -2, -1)) / self._stencil_count

    def _spectrum(self, velocity):
        masked = torch.where(self.fluid_mask, velocity, 0.)
        mean = masked.sum((-3, -2, -1), keepdim=True) / self._fluid_count
        fluctuation = torch.where(self.fluid_mask, masked - mean, 0.)
        fft = torch.fft.rfftn(fluctuation * self._hann_window.float(), dim=(-3, -2, -1), norm="forward")
        power = fft.abs().square().sum(-4) * self._spectral_prefactor
        return self._shell_sums(power).clamp_min(1e-16).log10()

    def _wake_quantity(self, term, field):
        if term in ("du", "pod"):
            roi = field[(..., slice(0, 3), *_slices(self.roi_spans_zyx))].float() / self.u_inf
            if term == "du":
                return 1. - roi[..., 0, :, :, :].mean((-3, -2, -1))
            return torch.einsum("bkczyx,mczyx->bkm", roi - self.pod_mean_star.float(), self.pod_modes_star.float())
        return torch.stack([(field[(..., 1, *_slices(box))].float() / self.u_inf).mean((-3, -2, -1))
                            for box in self.station_spans_zyx], dim=-1)

    def _validate_fields(self, pred, target):
        pred, target = _field_sequence(pred), _field_sequence(target)
        if (pred.shape != target.shape or pred.shape[-4] < 3 or pred.shape[-3:] != self.fluid_mask.shape
                or pred.device != self.fluid_mask.device or target.device != pred.device):
            raise ValueError("Predicted and target fields must match each other and the loss grid/device")
        return pred, target

    def forward(
        self, term: str, *, pred_phys: torch.Tensor, target_phys: torch.Tensor,
        pred_norm: torch.Tensor | None = None, target_norm: torch.Tensor | None = None,
        lead_steps: torch.Tensor | None = None, lead_dt_ctu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        term = normalize_physics_term(term)
        if term is None:
            raise ValueError("A decoded physics term is required")
        with torch.amp.autocast(device_type=pred_phys.device.type, enabled=False):
            if term in ("enstrophy", "spectrum"):
                if pred_norm is None or target_norm is None:
                    raise ValueError(f"{term} requires pred_norm and target_norm")
                prediction, target = self._validate_fields(pred_norm, target_norm)
                velocity = prediction[..., :3, :, :, :].float()
                truth = target[..., :3, :, :, :].detach().float()
                if term == "enstrophy":
                    pred_value = self._enstrophy(velocity).clamp_min(0.).log1p()
                    with torch.no_grad():
                        target_value = self._enstrophy(truth).clamp_min(0.).log1p()
                else:
                    pred_value = self._spectrum(velocity)
                    with torch.no_grad():
                        target_value = self._spectrum(truth)
                loss = F.mse_loss(pred_value, target_value)
                return {"loss": loss, "raw_rmse": loss.detach().sqrt()}

            prediction, target = self._validate_fields(pred_phys, target_phys)
            pred_value = self._wake_quantity(term, prediction)
            with torch.no_grad():
                target_value = self._wake_quantity(term, target)
            if term == "ay":
                batch, left, right, dt = _lead_pairs(lead_steps, lead_dt_ctu, prediction.shape[:2], prediction.device)
                pred_value = (pred_value[batch, right] - pred_value[batch, left]) / dt
                target_value = (target_value[batch, right] - target_value[batch, left]) / dt
            difference = pred_value - target_value
            loss = (difference / getattr(self, f"{term}_sd").float()).square().mean()
            return {"loss": loss, "raw_rmse": difference.detach().square().mean().sqrt()}

    def compute_all_terms(
        self, *, pred_phys: torch.Tensor, target_phys: torch.Tensor, pred_norm: torch.Tensor,
        target_norm: torch.Tensor, lead_steps: torch.Tensor | None = None, lead_dt_ctu: torch.Tensor | None = None,
        include_ay: bool = True,
    ) -> dict[str, dict[str, torch.Tensor]]:
        return {
            term: self(term, pred_phys=pred_phys, target_phys=target_phys, pred_norm=pred_norm,
                       target_norm=target_norm, lead_steps=lead_steps, lead_dt_ctu=lead_dt_ctu)
            for term in PHYSICS_TERMS if include_ay or term != "ay"
        }


class AdaptiveDecodedPhysicsLoss(_ShellSpectrum):
    """Dimensionless acceleration and wall-tapered spectra from the batch geometry."""

    def __init__(self, *, u_inf, spacing_over_d_zyx, grid_shape, wall_taper_d=0.25,
                 spectral_floor: float = DEFAULT_SPECTRAL_FLOOR):
        super().__init__()
        self.u_inf = abs(float(u_inf))
        self.spacing_over_d_zyx = tuple(float(h) for h in spacing_over_d_zyx)
        self.grid_shape = tuple(grid_shape)
        self.wall_taper_d = float(wall_taper_d)
        self.spectral_floor = float(spectral_floor)
        self.num_spectrum_shells = 16
        if not math.isfinite(self.u_inf) or self.u_inf <= 0:
            raise ValueError("u_inf must be finite and nonzero")
        if len(self.spacing_over_d_zyx) != 3 or any(
            not math.isfinite(h) or h <= 0 for h in self.spacing_over_d_zyx
        ):
            raise ValueError("Expected three positive finite dimensionless spacings")
        if len(self.grid_shape) != 3 or min(self.grid_shape) < 1:
            raise ValueError("Expected a positive ZYX grid shape")
        if not math.isfinite(self.wall_taper_d) or self.wall_taper_d <= 0:
            raise ValueError("wall_taper_d must be positive and finite")
        if not math.isfinite(self.spectral_floor) or self.spectral_floor <= 0:
            raise ValueError("spectral_floor must be positive and finite")
        self._build_spectrum_buffers(self.grid_shape)

    @classmethod
    def from_manifest(cls, manifest, grid_shape, *, spectral_floor: float = DEFAULT_SPECTRAL_FLOOR):
        return cls(u_inf=manifest["u0_m_s"], spacing_over_d_zyx=manifest["spacing_over_d_zyx"],
                   grid_shape=grid_shape, spectral_floor=spectral_floor)

    def _geometry_channels(self, geometry):
        if geometry.ndim == 4:
            geometry = geometry.unsqueeze(0)
        if geometry.ndim != 5 or geometry.shape[1:] != (2, *self.grid_shape):
            raise ValueError("Expected geometry [2,Z,Y,X] or [B,2,Z,Y,X] on the loss grid")
        return geometry[:, 0] > 0.5, geometry[:, 1].float()

    @staticmethod
    def _cosine_ramp(distance, width):
        return 0.5 * (1.0 - torch.cos(math.pi * (distance / width).clamp(0.0, 1.0)))

    def ring_weights(self, geometry):
        fluid, distance = self._geometry_channels(geometry)
        outer = 0.15 + 0.85 * torch.exp(-0.5 * ((distance - 3.5).clamp_min(0.0) / 2.0).square())
        return torch.where(fluid, self._cosine_ramp(distance, 0.20) * outer, 0.0)

    def wall_window(self, geometry):
        fluid, distance = self._geometry_channels(geometry)
        wall = torch.where(fluid, self._cosine_ramp(distance, self.wall_taper_d), 0.0)
        return self._hann_window.float() * wall

    @staticmethod
    def _adjacent_pairs(lead_steps, lead_dt_ctu, lead_pair_indices, shape, device):
        if (lead_steps is None or lead_dt_ctu is None or lead_steps.shape != shape
                or lead_dt_ctu.shape != shape or lead_steps.dtype not in (torch.int32, torch.int64)):
            raise ValueError("a requires integer lead_steps and CTU times of shape [B,K]")
        steps = lead_steps.to(device=device)
        times = lead_dt_ctu.to(device=device, dtype=torch.float32)
        if lead_pair_indices is None:
            batch, left, right = torch.where(steps[:, None, :] - steps[:, :, None] == 1)
        else:
            pairs = lead_pair_indices.to(device=device)
            if pairs.ndim == 2:
                pairs = pairs[:, None, :]
            if (pairs.ndim != 3 or pairs.shape[0] != shape[0] or pairs.shape[-1] != 2
                    or pairs.dtype not in (torch.int32, torch.int64)
                    or not ((0 <= pairs) & (pairs < shape[1])).all()):
                raise ValueError("Expected integer lead_pair_indices [B,2] or [B,P,2] within the lead slots")
            left, right = pairs.long().reshape(-1, 2).unbind(-1)
            batch = torch.arange(shape[0], device=device).repeat_interleave(pairs.shape[1])
        if not batch.numel() or not (steps[batch, right] - steps[batch, left] == 1).all():
            raise ValueError("a requires adjacent strided lead pairs")
        dt = times[batch, right] - times[batch, left]
        if not (torch.isfinite(dt) & (dt > 0)).all():
            raise ValueError("a requires positive finite CTU intervals between paired leads")
        return batch, left, right, dt[:, None, None, None, None]

    def _acceleration(self, pred, target, geometry, lead_steps, lead_dt_ctu, lead_pair_indices):
        batch, left, right, dt = self._adjacent_pairs(
            lead_steps, lead_dt_ctu, lead_pair_indices, pred.shape[:2], pred.device,
        )
        scale = self.u_inf * dt
        pred_acc = (pred[batch, right] - pred[batch, left]) / scale
        with torch.no_grad():
            target_acc = (target[batch, right] - target[batch, left]) / scale
        sq_err = (pred_acc - target_acc).square().sum(dim=-4)
        ring = self.ring_weights(geometry).expand(pred.size(0), -1, -1, -1)[batch]
        return ((sq_err * ring).sum((-3, -2, -1)) / ring.sum((-3, -2, -1)).clamp_min(1e-12)).mean()

    def _spectrum(self, velocity, window, prefactor):
        weight = window[:, None, None]
        mean = (velocity * weight).sum((-3, -2, -1), keepdim=True) / weight.sum(
            (-3, -2, -1), keepdim=True,
        ).clamp_min(1e-12)
        fft = torch.fft.rfftn((velocity - mean) * weight, dim=(-3, -2, -1), norm="forward")
        power = fft.abs().square().sum(dim=-4) * prefactor
        shells = self._shell_sums(power)
        return (shells.clamp_min(0.0) + self.spectral_floor).log10()

    def _spectrum_loss(self, pred, target, geometry, lead_weights):
        window = self.wall_window(geometry)
        power = window.square().mean((-3, -2, -1))
        prefactor = self._half_multiplicity.float() / (power[:, None, None, None, None] + 1e-12)
        pred_log = self._spectrum(pred, window, prefactor)
        with torch.no_grad():
            target_log = self._spectrum(target, window, prefactor)
        per_frame = (pred_log - target_log).square().mean(dim=-1)
        if lead_weights is None:
            return per_frame.mean()
        if lead_weights.shape != per_frame.shape:
            raise ValueError("Expected lead_weights [B,K]")
        weights = lead_weights.to(per_frame)
        return (per_frame * weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)).sum(dim=-1).mean()

    def forward(self, term, *, geometry, pred_phys=None, target_phys=None, pred_norm=None, target_norm=None,
                lead_steps=None, lead_dt_ctu=None, lead_pair_indices=None, lead_weights=None):
        if term == "a":
            pred, target = pred_phys, target_phys
        elif term in ("sdf_spectrum", "spectrum"):
            pred, target = pred_norm, target_norm
        else:
            raise ValueError(f"Unknown adaptive decoded physics term {term!r}")
        if pred is None or target is None:
            raise ValueError(f"{term} requires predicted and target fields")
        pred, target = _field_sequence(pred), _field_sequence(target)
        if (pred.shape != target.shape or pred.shape[-4] < 3 or pred.shape[-3:] != self.grid_shape
                or target.device != pred.device or geometry.device != pred.device
                or (geometry.ndim == 5 and geometry.size(0) not in (1, pred.size(0)))):
            raise ValueError("Fields and geometry must match the loss grid, device and batch size")
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            pred = pred[..., :3, :, :, :].float()
            target = target[..., :3, :, :, :].detach().float()
            if term == "a":
                loss = self._acceleration(pred, target, geometry, lead_steps, lead_dt_ctu, lead_pair_indices)
            else:
                loss = self._spectrum_loss(pred, target, geometry, lead_weights)
        return {"loss": loss, "raw_rmse": loss.detach().sqrt()}
