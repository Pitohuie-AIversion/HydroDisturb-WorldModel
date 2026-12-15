"""Exercise Re350k rollout diagnostics on small contiguous CFD windows."""

import h5py
import numpy as np
import pytest
import torch

from flow3d.data.re350k_windows import Re350kWindows
from flow3d.models.heads import PhysicalReadout3D
from flow3d.training.re350k_rollout_diagnostics import Re350kRolloutDiagnostics


class DirectLeads(torch.nn.Module):
    update_rule = "direct_lead"

    def __init__(self):
        super().__init__()
        self.requested_leads = []

    def forward(self, history, background, conditions, origins, horizon, *, lead_steps, **kwargs):
        assert len(lead_steps[0]) == horizon
        self.requested_leads.extend(lead_steps[0].tolist())
        return history[:, -1:].expand(-1, horizon, -1, -1, -1, -1), None


class Autoencoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = PhysicalReadout3D()

    def encode(self, history, geometry):
        return history

    def decode(self, latents, geometry, *, b):
        fields = latents.clone()
        fields[:, :, 0] += 1.
        return {"phys_fields": self.readout(fields, b, geometry[:, :1])}


class Forecast(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ae = Autoencoder()
        self.dynamics = DirectLeads()


class RecordedEvents:
    def __init__(self):
        self.figures = {}
        self.scalars = {}

    def add_figure(self, tag, figure, step):
        assert figure.axes
        self.figures[tag] = step

    def add_scalar(self, tag, value, step):
        self.scalars[tag] = (step, value)

    def flush(self):
        pass


@pytest.fixture
def trajectory(tmp_path):
    steps = np.arange(1, 304)
    times = (steps - 1) * .02
    grid = (4, 4, 5)
    geometry = torch.ones(2, *grid)
    geometry[0, :, 1, 1] = 0
    norm = np.zeros((len(steps), 4, *grid), dtype=np.float32)
    b = np.zeros((len(steps), 6), dtype=np.float32)
    b[:, 0] = steps / 100.
    b[:, 4:] = 1.
    raw = np.zeros((len(steps), 6, *grid), dtype=np.float32)
    raw[:, 0] = b[:, 0, None, None, None]
    raw[:, 4:] = geometry.numpy()
    source = tmp_path / "re350k_wm_full_trajectory.h5"
    with h5py.File(source, "w") as h5:
        h5["coordinates/x_star"] = np.array([-1., 0., 1., 2., 3.])
        h5["coordinates/y_star"] = np.array([-1.5, -.5, .5, 1.5])
        h5["coordinates/z_star"] = np.array([-1.5, -.5, .5, 1.5])
        h5["flow_fields"] = raw
        h5["step_indices"] = steps
        h5["time_physical_s"] = times

    manifest = {
        "source": str(source), "u0_m_s": 1., "dt_s": .02, "diameter_m": .3,
        "density_kg_m3": 2., "p_inf_pa": 0.,
    }

    def windows(start, stop, horizon):
        part = slice(start - 1, stop)
        return Re350kWindows(norm[part], b[part], geometry, steps[part].tolist(), times[part], 4, horizon)

    return manifest, windows


@pytest.mark.parametrize("split, start, stop, issue, expected_images", [
    ("train", 1, 199, 99, {
        "stage2/rollout/cross_velocity_H001-H060",
        "stage2/rollout/xy-comparison-H001-H060",
    }),
    ("test", 200, 303, 203, {
        "stage2/rollout/test/cross_velocity_H001-H060",
        "stage2/rollout/test/xy-comparison-H001-H060",
    }),
])
def test_long_rollout_logs_h20_h40_and_h60_under_its_own_split(
    trajectory, split, start, stop, issue, expected_images,
):
    manifest, windows = trajectory
    if split == "test":
        data = windows(start, stop, horizon=8)
        diagnostics = Re350kRolloutDiagnostics.for_test(data, manifest)
    else:
        data = windows(start, stop, horizon=100)
        diagnostics = Re350kRolloutDiagnostics(data, manifest)
    assert diagnostics.issue == issue
    writer = RecordedEvents()
    model = Forecast()

    diagnostics.log(writer, 200, model, data.geometry, {}, amp=False)

    assert model.training
    assert set(writer.figures) == expected_images
    assert set(writer.figures.values()) <= {200}
    assert model.dynamics.requested_leads == list(range(1, 61))
    assert {tag.split('/')[3] for tag in writer.scalars} == {'H20', 'H40', 'H60'}
    for lead in (20, 40, 60):
        tag = f"stage2/rollout/{split}/H{lead}/forecast/velocity_rmse_m_s"
        assert writer.scalars[tag] == pytest.approx((200, 1.))
        persistence = f"stage2/rollout/{split}/H{lead}/persistence_same_b/velocity_rmse_m_s"
        assert writer.scalars[persistence] == pytest.approx((200, 0.))
        other_split = "test" if split == "train" else "train"
        assert f"stage2/rollout/{other_split}/H{lead}/forecast/velocity_rmse_m_s" not in writer.scalars


def test_short_test_split_writes_h2_figures_and_no_long_metrics(trajectory):
    manifest, windows = trajectory
    data = windows(200, 205, horizon=2)
    diagnostics = Re350kRolloutDiagnostics.for_test(data, manifest)
    writer = RecordedEvents()

    diagnostics.log(writer, 200, Forecast(), data.geometry, {}, amp=False)

    assert writer.figures == {
        "stage2/rollout/test/cross_velocity_H001-H002": 200,
        "stage2/rollout/test/xy-comparison-H001-H002": 200,
    }
    assert not writer.scalars
