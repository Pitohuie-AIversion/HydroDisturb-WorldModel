"""G45 must preserve the forward prediction and gradients from the separate label loss."""

import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def test_only_si_velocity_scale_gradient_is_removed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    transform = importlib.import_module("train_g45_stop_sigma").stop_velocity_scale_gradient
    b = torch.arange(1.0, 13.0).reshape(2, 6).requires_grad_()
    z = torch.arange(13.0, 25.0).reshape_as(b).requires_grad_()
    label_loss = (b - 0.5).square().sum()
    wrapped = transform(b)
    assert torch.equal(wrapped, b)
    field_loss = (z * wrapped).square().sum()
    ref_loss = (z * b).square().sum()
    assert torch.equal(field_loss, ref_loss)
    db, dz = torch.autograd.grad(field_loss + label_loss, (b, z))
    want_db = 2 * z.square() * b
    want_db[:, 4] = 0
    torch.testing.assert_close(db, want_db + 2 * (b - 0.5), rtol=0, atol=0)
    torch.testing.assert_close(dz, 2 * b.square() * z, rtol=0, atol=0)
