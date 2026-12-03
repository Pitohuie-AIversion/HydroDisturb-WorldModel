"""Check frozen wall diagnostics use registered frames and the true same-frame SI readout."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def scorer(monkeypatch):
    pytest.importorskip("h5py")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("check_stage1_wall_attribution")


def test_reserved_trajectory_is_rejected_before_any_cfd_access(scorer):
    plan = {"splits": {"val": ["re40k_wm_50steps.h5", "re100k_wm_50steps.h5"]}}
    with pytest.raises(ValueError, match="public development split"):
        scorer.registered_cases(plan, {}, {}, {})


@pytest.mark.parametrize("failure", ["clock", "ancestor", "coverage"])
def test_public_frame_index_rejects_shifted_times_lineage_and_partial_coverage(scorer, failure):
    shape = (50, 6, 2, 3, 4)
    case, ancestor = "a", "e:/a.mph"

    class Source(dict):
        attrs = {"source_model": "E:/A.mph", "reynolds_number": 10., "tensor_shape": shape,
                 "tensor_channels": scorer._H5_CHANNELS, "channel_units": ["1"] * 5 + ["binary"],
                 "cylinder_diameter_m": 1.}

    dataset = Source(flow_fields=np.zeros(shape, np.float32), step_indices=np.arange(100, 150),
                     time_physical_s=np.arange(50.) / 4, time_nondim_ctu=np.arange(50.) / 8,
                     coordinates={k: np.arange(n, dtype=float) for k, n in
                                  zip(("z_span_m", "y_cross_m", "x_stream_m"), shape[2:], strict=True)})
    row = dict(num_steps=50, trajectory_id=case, ancestor_id=ancestor, reynolds_number=10.,
               frame_indices=list(range(50)), step_indices=list(range(100, 150)))
    segment = {"conditions": {"diameter_m": 1.}, "spacing_m": [1.] * 3, "spacing_star": [1.] * 3, "frames": [
        dict(trajectory_id=case, ancestor_id=ancestor, split="val", ground_truth_verified=True,
             time_idx=i + 100, frame_index=i, time_phys_s=i / 4, time_ctu=i / 8) for i in range(50)]}
    diameter, spacing = scorer.check_frame_index(dataset, row, segment)
    assert diameter == 1. and np.array_equal(spacing, np.ones(3))
    if failure == "clock":
        segment["frames"][20]["time_ctu"] += .1
    elif failure == "ancestor":
        segment["frames"][20]["ancestor_id"] = "other"
    else:
        segment["frames"].pop()
    with pytest.raises(ValueError, match="misidentified development frame"):
        scorer.check_frame_index(dataset, row, segment)


def test_readout_control_detects_mismatched_physical_statistics(scorer):
    import torch

    from flow3d.data.fixtures import make_cylinder_geometry_3d
    from flow3d.data.normalization import Flow3DNormalizer
    from flow3d.models.heads import PhysicalReadout3D

    shape, spacing, diameter = (6, 28, 30), (.025, .02, .018), .20
    geom, _ = make_cylinder_geometry_3d(shape, spacing, diameter, (.27, .26))
    mask = geom[0].astype(bool)
    truth = np.random.default_rng(15).standard_normal((4, *shape), dtype=np.float32)
    norm, stats = Flow3DNormalizer().normalize_frame(truth, mask)
    geometry = torch.from_numpy(geom[None])
    b = torch.from_numpy(stats.as_array()[None])
    model = SimpleNamespace(readout=PhysicalReadout3D().eval())
    wall = scorer.cylinder_wall.prepare_cylinder_wall(*geom, spacing, diameter)
    field = torch.from_numpy(norm[None])
    result = scorer.readout_control(model, field, b, geometry, truth, mask, wall)
    assert result["normal_velocity_rmse_m_s"] < result["wall_tolerance_m_s"]
    assert result["fluid_component_max_abs_velocity_error_m_s"] < result["field_tolerance_m_s"]
    b[0, 0] += .1
    with pytest.raises(ValueError, match="FP32 roundtrip"):
        scorer.readout_control(model, field, b, geometry, truth, mask, wall)
