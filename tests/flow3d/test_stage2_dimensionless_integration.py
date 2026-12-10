"""Exercise learned background supervision through the live Stage 2 path."""

import h5py
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from flow3d.data.cadence import build_strided_condition
from flow3d.data.re350k_windows import Re350kWindows
from flow3d.models.dimensionless_predictor import (
    DimensionlessConditionedForecaster, background_huber_loss, target_background_coordinates,
)
from flow3d.models.heads import PhysicalReadout3D
from flow3d.training.joint_forecast import forecast_losses, step_batch, validate
from flow3d.training.re350k_rollout_diagnostics import Re350kRolloutDiagnostics
from flow3d.training.re350k_stage2_ddp import DeterministicJointForecast, _backward_stage2, _gradient_audit


MANIFEST = {"dt_s": .02, "u0_m_s": 1.4, "diameter_m": .3, "reynolds_number": 350000}
RULES = ("direct_lead",)
HISTORY = 4


class TinyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv3d(4, 8, 1)
        self.decoder = nn.Conv3d(8, 8, 1)
        self.head = nn.Conv3d(8, 4, 1)
        self.readout = PhysicalReadout3D()

    def encode(self, frames, geometry):
        return self.encoder(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])

    def decode(self, latents, geometry, *, b):
        fields = self.head(self.decoder(latents.flatten(0, 1))).unflatten(0, latents.shape[:2])
        return {"phys_fields": self.readout(fields, b, geometry[:, :1])}


def make_model(rule, *, device="cpu", initial_background=False):
    torch.manual_seed(37)
    dynamics = DimensionlessConditionedForecaster(
        8, history_length=HISTORY, width=12, num_heads=2, spatiotemporal_depth=1, update_rule=rule,
    )
    if not initial_background:
        # Move beyond the zero-initialized readout so shared-feature gradients can flow.
        with torch.no_grad():
            dynamics.dynamics.background_mlp[-1].weight.normal_(std=.25)
    return DeterministicJointForecast(TinyCodec(), dynamics, predict_background=True).to(device)


def make_batch(rule, *, size=2):
    generator = torch.Generator().manual_seed(12)
    shape = (size, HISTORY + 2)
    fields = torch.randn(*shape, 4, 2, 2, 2, generator=generator)
    background = torch.rand(*shape, 6, generator=generator) + .5
    leads = torch.tensor([[2, 8]]).expand(size, -1)
    batch = {"norm": fields, "b": background, "origin_s": torch.full((size,), .06),
             "target_steps": leads + HISTORY}
    if rule == "direct_lead":
        batch["lead_steps"] = leads
    geometry = torch.ones(2, 2, 2, 2)
    geometry[0, 0, 0, 0] = 0
    return batch, geometry


def assert_gradients(*modules):
    for module in modules:
        grads = [param.grad for param in module.parameters() if param.grad is not None]
        assert grads and all(grad.isfinite().all() for grad in grads)
        assert any(grad.count_nonzero() for grad in grads)


@pytest.mark.parametrize("rule", RULES)
def test_future_background_changes_supervision_and_scaling_only(rule):
    model = make_model(rule)
    batch, geometry = make_batch(rule)
    condition = build_strided_condition(MANIFEST)

    def run(data):
        return step_batch(model, data, geometry, condition, HISTORY, device="cpu", amp=False, persistence=True)

    first = run(batch)
    shifted_b = batch["b"].clone()
    shifted_b[:, HISTORY:, :4] += 2
    shifted_b[:, HISTORY:, 4:] *= 2
    changed = run({**batch, "b": shifted_b, "target_si": first[3]})
    errors, loss, prediction, target, baseline = first
    torch.testing.assert_close(changed[0], errors / 4)
    assert not torch.isclose(changed[1], loss)
    torch.testing.assert_close(changed[2], prediction, rtol=0, atol=0)
    torch.testing.assert_close(changed[3], target)
    torch.testing.assert_close(changed[4], baseline, rtol=0, atol=0)
    expected = model.ae.readout(batch["norm"][:, HISTORY - 1:HISTORY].expand_as(target),
                               batch["b"][:, HISTORY - 1:HISTORY].expand_as(shifted_b[:, HISTORY:]),
                               geometry[None, :1].expand(len(target), -1, -1, -1, -1))
    torch.testing.assert_close(baseline, expected)


@pytest.mark.parametrize("rule", RULES)
def test_gradient_isolation_and_background_coordinate_anchors(rule):
    model = make_model(rule)
    batch, geometry = make_batch(rule)
    condition = build_strided_condition(MANIFEST)
    predictor = model.dynamics.dynamics
    future_b = batch["b"][:, HISTORY:]
    past_b = batch["b"][:, :HISTORY]
    geom = geometry.expand(len(past_b), -1, -1, -1, -1)
    leads = batch.get("lead_steps")
    z = model.ae.encode(batch["norm"][:, :HISTORY], geom)
    with torch.no_grad():
        _, predicted_b, coords = model.dynamics(
            z, past_b, [condition] * len(past_b), batch["origin_s"].tolist(), future_b.size(1),
            lead_steps=leads, return_background_coords=True,
        )
        anchor = past_b[:, -1:].expand_as(future_b) if leads is not None else torch.cat(
            (past_b[:, -1:], predicted_b[:, :-1]), dim=1,
        )
        expected = background_huber_loss(coords, target_background_coordinates(anchor, future_b, predictor.scale_floors))

    errors, aux_loss, prediction, *_ = step_batch(
        model, batch, geometry, condition, HISTORY, device="cpu", amp=False,
    )
    torch.testing.assert_close(aux_loss, expected)
    prediction.sum().backward(retain_graph=True)
    assert all(p.grad is None or not p.grad.count_nonzero() for p in predictor.background_mlp.parameters())
    assert_gradients(model.ae.encoder, model.ae.decoder, model.ae.head, predictor.latent_rate)

    model.zero_grad(set_to_none=True)
    aux_loss.backward(retain_graph=True)
    assert_gradients(predictor.background_mlp, predictor.query, predictor.latent_in, predictor.spatiotemporal_blocks)

    model.zero_grad(set_to_none=True)
    (errors.mean(dim=(0, 1)).sum() + aux_loss).backward()
    audit = _gradient_audit(model)
    assert {"encoder", "decoder", "head_a", "dynamics", "background_head"} <= audit.keys()
    assert_gradients(predictor.latent_rate)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 unavailable",
))])
def test_learned_background_batch_and_validation(rule, device):
    model = make_model(rule, device=device, initial_background=True)
    batch, geometry = make_batch(rule)
    geometry = geometry.to(device)
    condition = build_strided_condition(MANIFEST)
    options = {"device": device, "amp": device == "cuda"}
    errors, background, *_ = step_batch(model, batch, geometry, condition, HISTORY, **options)
    assert errors.shape == (2, 2, 2) and errors.isfinite().all()
    assert background.dtype == torch.float32 and background.isfinite() and background > 0
    components = _backward_stage2(model, batch, geometry, condition, options, 1, b_loss_weight=1.75)
    torch.testing.assert_close(components[-1], background, rtol=.01, atol=.001)
    assert _gradient_audit(model)["background_head"] > 0

    result = validate(model, [batch], geometry, condition, HISTORY, sample_seed=42, **options)
    assert result["val_loss"] == pytest.approx(errors.mean(dim=(0, 1)).sum().item())
    assert result["val_background_loss"] == pytest.approx(background.item())
    assert all("persistence_same_b" in row for row in result["per_lead"])


def test_stride_three_windows_use_the_same_cadence_for_history_and_targets():
    model = make_model("direct_lead")
    example, geometry = make_batch("direct_lead")
    steps = np.arange(1, 20)
    times = (steps - 1) * MANIFEST["dt_s"]
    norm = np.repeat(example["norm"][0, :1].numpy(), len(steps), axis=0)
    stats = np.ones((len(steps), 6), dtype=np.float32)
    stats[:, :4] = steps[:, None] / 10
    windows = Re350kWindows(norm, stats, geometry, steps.tolist(), times, HISTORY, 2, cadence_stride=3)
    condition = build_strided_condition(MANIFEST, stride=3, include_reynolds=False)
    assert "reynolds_number" not in condition
    assert condition["dt_phys_s"] == pytest.approx(.06)
    assert condition["dt_ctu"] == pytest.approx(.28)
    loader = DataLoader(windows, batch_size=2)
    batch = next(iter(loader))
    assert batch["target_steps"].tolist() == [[13, 16], [14, 17]]
    torch.testing.assert_close(batch["b"][0, :, 0], torch.tensor([.1, .4, .7, 1., 1.3, 1.6]))
    errors, background, prediction, target, _ = step_batch(
        model, batch, geometry, condition, HISTORY, device="cpu", amp=False,
    )
    torch.testing.assert_close(errors, forecast_losses(prediction, target, batch["b"][:, HISTORY:],
                                                       geometry.expand(len(target), -1, -1, -1, -1)))
    assert errors.isfinite().all() and background.isfinite()


def test_strided_rollout_diagnostics_score_native_frames_with_learned_background(tmp_path):
    issue, stride, source_count = 10, 3, 71
    steps = np.arange(1, 75)
    grid = (4, 4, 5)
    fields = np.zeros((len(steps), 4, *grid), dtype=np.float32)
    stats = np.ones((len(steps), 6), dtype=np.float32)
    stats[:, :4] = 0
    stats[:, 1] = steps / 100
    geometry = torch.ones(2, *grid)
    geometry[0, :, 1, 1] = 0
    windows = Re350kWindows(fields, stats, geometry, steps.tolist(), (steps - 1) * .02,
                            HISTORY, 2, cadence_stride=stride)
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as h5:
        for name, size in zip(("z", "y", "x"), grid, strict=True):
            h5[f"coordinates/{name}_star"] = np.arange(size) - 1.5
        raw = np.zeros((source_count, 6, *grid), dtype=np.float32)
        raw[:, 1] = stats[:source_count, 1, None, None, None]
        h5["flow_fields"] = raw
    manifest = {**MANIFEST, "source": source, "source_step_count": source_count, "u0_m_s": 1.,
                "density_kg_m3": 2., "p_inf_pa": 0.}
    diagnostics = Re350kRolloutDiagnostics(windows, manifest, issue=issue)
    assert diagnostics.horizon == 20
    native = issue + np.arange(1, 21) * stride
    np.testing.assert_allclose(diagnostics.truth_wave, (native - 1) / 100, atol=1e-7)
    assert diagnostics.truth_by_lead[20][1, 0, 0, 0] == pytest.approx(.70)
    np.testing.assert_allclose(diagnostics.truth_xy[:, 0, 0, 0], (issue + np.array(diagnostics.xy_leads) * stride) / 100)

    model = make_model("direct_lead", initial_background=True)
    for parameter in model.ae.head.parameters():
        nn.init.zeros_(parameter)
    condition = build_strided_condition(manifest, stride=stride)
    with torch.inference_mode():
        wave, _, scores = diagnostics._predict(model, geometry, condition, amp=False)
    np.testing.assert_allclose(wave, .09, atol=1e-7)
    assert scores[20]["forecast"]["velocity_rmse_m_s"] == pytest.approx(.6)
    assert scores[20]["persistence_same_b"]["velocity_rmse_m_s"] == pytest.approx(.6)
