import math

import pytest

from flow3d.data.cadence import build_strided_condition, select_cadence_stride


@pytest.mark.parametrize(("native_dt_ctu", "expected"), [
    pytest.param(0.1, 3, id="Re126k"),
    pytest.param(0.071334, 4, id="Re180k"),
    pytest.param(0.108322, 3, id="Re200k"),
    pytest.param(0.092467, 3, id="Re350k"),
    pytest.param(0.1321, 2, id="Re1M"),
])
def test_select_one_cadence_per_case(native_dt_ctu, expected):
    assert select_cadence_stride(native_dt_ctu) == expected
    assert select_cadence_stride(native_dt_ctu, stride=7) == 7


@pytest.mark.parametrize(("native", "target", "bounds", "expected"), [
    (0.125, 0.3125, (0.25, 0.375), 2),  # Inclusive bounds and ties prefer the smaller stride.
    (0.125, 0.125, (0.25, 0.375), 2),  # A closer stride lies below the feasible band.
    (0.125, 0.625, (0.25, 0.375), 3),  # A closer stride lies above the feasible band.
    (0.125, 0.3125, (0.27, 0.36), 2),  # Empty band, distinct from native cadence above the band.
    (0.5, 0.28, (0.18, 0.38), 1),
    (0.5, 1.375, (0.18, 0.38), 3),  # Empty band with the nearest stride greater than one.
    (1e-12, 0.28, (0.18, 0.38), 280_000_000_000),
])
def test_select_cadence_bounds_target_and_fallback(native, target, bounds, expected):
    assert select_cadence_stride(native, target_dt_ctu=target, bounds_dt_ctu=bounds) == expected


@pytest.mark.parametrize("native", [0.0, -0.1, math.nan, math.inf, -math.inf])
def test_native_cadence_is_validated_even_with_an_override(native):
    with pytest.raises(ValueError, match="native_dt_ctu"):
        select_cadence_stride(native, stride=2)


@pytest.mark.parametrize("stride", [0, -1, True, False, 2.0, "2"])
def test_only_positive_integer_stride_overrides_are_accepted(stride):
    with pytest.raises(ValueError, match="stride"):
        select_cadence_stride(0.1, stride=stride)
    with pytest.raises(ValueError, match="stride"):
        build_strided_condition({"dt_s": 0.02, "u0_m_s": 1.5, "diameter_m": 0.3}, stride)


def test_condition_uses_declared_ctu_and_omits_reynolds_and_unrelated_metadata():
    source = {"dt_phys_s": 0.02, "dt_ctu": 0.09, "u0_m_s": -1.5, "diameter_m": 0.3,
              "reynolds_number": 350_000, "known_mask": {"dt_ctu": True, "reynolds_number": True},
              "text_prompt": "3D cylinder wake Re=350000", "extra_metadata": {"split": "train"}}
    condition = build_strided_condition(source, 3)
    assert condition == {"u0_m_s": -1.5, "diameter_m": 0.3, "dt_phys_s": 0.06, "dt_ctu": 0.27,
                         "cadence_stride": 3, "known_mask": {"reynolds_number": False}}
    assert source["known_mask"]["reynolds_number"] is True


def test_manifest_derives_ctu_from_physical_units_and_can_include_reynolds():
    manifest = {"dt_s": 0.02, "u0_m_s": -1.5, "diameter_m": 0.3, "reynolds_number": 350_000}
    condition = build_strided_condition(manifest, 3)
    assert condition == {"u0_m_s": -1.5, "diameter_m": 0.3, "dt_phys_s": 0.06,
                         "dt_ctu": pytest.approx(0.3), "cadence_stride": 3}
    assert build_strided_condition(manifest, 3, include_reynolds=True) == {**condition, "reynolds_number": 350_000}
    assert build_strided_condition(manifest)["cadence_stride"] == 1


@pytest.mark.parametrize(("key", "value", "match"), [
    ("u0_m_s", 0, "u0_m_s"), ("u0_m_s", math.inf, "u0_m_s"), ("u0_m_s", None, "u0_m_s"),
    ("diameter_m", -1, "diameter_m"), ("diameter_m", math.nan, "diameter_m"),
    ("dt_s", 0, "dt_phys_s"), ("dt_phys_s", -0.02, "dt_phys_s"), ("dt_s", math.inf, "dt_phys_s"),
    ("dt_ctu", 0, "dt_ctu"), ("dt_ctu", math.nan, "dt_ctu"),
])
def test_condition_rejects_invalid_physical_inputs(key, value, match):
    manifest = {"dt_s": 0.02, "u0_m_s": 1.5, "diameter_m": 0.3, key: value}
    with pytest.raises(ValueError, match=match):
        build_strided_condition(manifest)


@pytest.mark.parametrize("reynolds", [None, 0, -350_000, math.nan, math.inf])
def test_reynolds_is_validated_only_when_included(reynolds):
    source = {"dt_phys_s": 0.02, "u0_m_s": 1.5, "diameter_m": 0.3, "reynolds_number": reynolds}
    assert "reynolds_number" not in build_strided_condition(source)
    with pytest.raises(ValueError, match="reynolds_number"):
        build_strided_condition(source, include_reynolds=True)
