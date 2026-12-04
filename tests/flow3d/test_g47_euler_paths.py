"""A state-dependent scalar velocity gives opposite signs on the two G47 paths."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_bridge_queries_never_enter_native_fifo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    profile = importlib.import_module("diagnose_g47_euler_paths").profile_euler
    model = SimpleNamespace(ode_steps=4, velocity=lambda ctx, state, tau: 8 * state - 1)
    source = torch.zeros(1, 1)
    target = torch.ones_like(source)
    ctx = SimpleNamespace(last=torch.full_like(source, .125))
    end, _, rows = profile(model, ctx, source, target, torch.full_like(source, .5))
    assert end.item() == -10
    row, = rows
    assert [s["euler"]["projection"] for s in row["stages"]] == [-1, -3, -9, -27]
    assert [s["bridge"]["projection"] for s in row["stages"]] == [-1, 1, 3, 5]
    assert row["endpoint"]["final_mse"] == 121
    assert row["endpoint"]["bridge_quadrature_mse"] == 1
    assert [row["initial_projection_parts"][k] for k in ("history", "cfd_motion", "denoising")] == [-.375, -.5, -.125]
