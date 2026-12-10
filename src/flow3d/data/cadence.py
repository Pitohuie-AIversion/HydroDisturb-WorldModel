"""Choose one dimensionless training cadence per CFD case."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from fractions import Fraction
import math
from typing import Any

from flow3d.contracts import condition_cadence


def _validate_stride(stride: int) -> None:
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")


def _finite_number(value: Any, name: str, *, allow_negative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(number) or number == 0 or (number < 0 and not allow_negative):
        requirement = "nonzero" if allow_negative else "positive"
        raise ValueError(f"{name} must be finite and {requirement}")
    return number


def _strided_dt(native_dt: float, stride: int) -> float:
    try:
        return stride * native_dt
    except OverflowError:
        # A subnormal native timestep can require a stride too large to convert to float.
        try:
            return float(stride * Fraction(native_dt))
        except OverflowError:
            return math.inf


def _first_stride(start: int, predicate: Callable[[int], bool], *, upper: int | None = None) -> int:
    """Find the first true value of a monotone predicate on integer strides."""
    if upper is None:
        upper = start
        while not predicate(upper):
            upper *= 2
    while start < upper:
        middle = (start + upper) // 2
        if predicate(middle):
            upper = middle
        else:
            start = middle + 1
    return start


def select_cadence_stride(
    native_dt_ctu: float,
    *,
    stride: int | None = None,
    target_dt_ctu: float = 0.28,
    bounds_dt_ctu: tuple[float, float] = (0.18, 0.38),
) -> int:
    """Choose the closest in-band cadence, breaking ties toward the smaller stride."""
    native_dt_ctu = _finite_number(native_dt_ctu, "native_dt_ctu")
    if stride is not None:
        _validate_stride(stride)
        return stride

    lower, upper = bounds_dt_ctu
    if not math.isfinite(target_dt_ctu) or not all(map(math.isfinite, (lower, upper))) or lower > upper:
        raise ValueError("target and cadence bounds must be finite, with lower <= upper")

    def cadence(s: int) -> float:
        return _strided_dt(native_dt_ctu, s)

    first = _first_stride(1, lambda s: cadence(s) >= lower)
    if cadence(first) > upper:
        first, upper = 1, math.inf

    # The absolute error decreases up to the target and increases after it.
    right = _first_stride(first, lambda s: cadence(s) >= target_dt_ctu or cadence(s) > upper)
    if right == first:
        return first
    left = right - 1

    def error(s: int) -> float:
        return abs(cadence(s) - target_dt_ctu)

    if cadence(right) <= upper and error(right) < error(left):
        return right
    return _first_stride(first, lambda s: error(s) <= error(left), upper=left)


def build_strided_condition(
    source: Mapping[str, Any], stride: int = 1, *, include_reynolds: bool = False,
) -> dict[str, Any]:
    """Convert a manifest or condition to the metadata for its selected stride."""
    _validate_stride(stride)
    speed = _finite_number(source.get("u0_m_s"), "u0_m_s", allow_negative=True)
    diameter = _finite_number(source.get("diameter_m"), "diameter_m")
    seconds = source.get("dt_phys_s")
    seconds = _finite_number(source.get("dt_s") if seconds is None else seconds, "dt_phys_s")
    if source.get("dt_ctu") is not None:
        native_dt_ctu = condition_cadence(source, "dt_ctu", required=True)
    else:
        native_dt_ctu = _finite_number(seconds * abs(speed) / diameter, "native_dt_ctu")

    condition = {
        "u0_m_s": speed,
        "diameter_m": diameter,
        "dt_phys_s": _finite_number(_strided_dt(seconds, stride), "dt_phys_s"),
        "dt_ctu": _finite_number(_strided_dt(native_dt_ctu, stride), "dt_ctu"),
        "cadence_stride": stride,
    }
    if include_reynolds:
        condition["reynolds_number"] = _finite_number(source.get("reynolds_number"), "reynolds_number")
    elif "known_mask" in source:
        condition["known_mask"] = {"reynolds_number": False}
    return condition
