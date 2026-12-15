"""Exercise learned background supervision through the live Stage 2 path."""

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn
from torch.utils.data import DataLoader

from flow3d.data.cadence import build_strided_condition
from flow3d.data.re350k_windows import DIRECT_LEAD_BANDS, Re350kWindows
from flow3d.models.dimensionless_predictor import (
    DimensionlessConditionedForecaster, background_huber_loss, target_background_coordinates,
)
from flow3d.models.heads import PhysicalReadout3D
from flow3d.training.decoded_physics_losses import AdaptiveDecodedPhysicsLoss
from flow3d.training.joint_forecast import forecast_losses, step_batch, validate
from flow3d.training.re350k_rollout_diagnostics import Re350kRolloutDiagnostics
from flow3d.training.re350k_stage2_ddp import (
    AE_LR_RATIO, LEARNED_B, DeterministicJointForecast, _backward_stage2, _gradient_audit, _set_stage2_learning_rates,
    fit_stage2, resolve_direct_horizon_and_bands, resolve_stage2_learning_rate, stage2_convergence_run_suffix,
)


MANIFEST = {"dt_s": .02, "u0_m_s": 1.4, "diameter_m": .3, "reynolds_number": 350000}
RULES = ("direct_lead",)
HISTORY = 4


class TinyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv3d(4, 8, 1)
        self.encoder.latent_channels = 8
        self.decoder = nn.Conv3d(8, 8, 1)
        self.head = nn.Conv3d(8, 4, 1)
        self.readout = PhysicalReadout3D()
        self.decode_calls = []

    def encode(self, frames, geometry):
        return self.encoder(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])

    def decode(self, latents, geometry, *, b):
        self.decode_calls.append(latents.shape[:2])
        fields = self.head(self.decoder(latents.flatten(0, 1))).unflatten(0, latents.shape[:2])
        return {"phys_fields": self.readout(fields, b, geometry[:, :1]), "norm_fields": fields}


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


def test_direct_horizons_use_native_frame_budget_for_learned_or_explicit_modes():
    horizon, bands = resolve_direct_horizon_and_bands("dimensionless-direct", "learned", 3)
    assert horizon == 60 and horizon * 3 == 180
    assert bands == ((1, 5), (6, 18), (19, 38), (39, 60))
    assert resolve_direct_horizon_and_bands("direct-lead", LEARNED_B, 3) == (horizon, bands)
    assert resolve_direct_horizon_and_bands("dimensionless-direct", "learned", 1)[0] == 180
    assert resolve_direct_horizon_and_bands("direct-lead", "oracle", 3) == (100, DIRECT_LEAD_BANDS)
    assert resolve_direct_horizon_and_bands("direct-lead", "oracle", 3, max_native_horizon=180) == (horizon, bands)
    assert resolve_direct_horizon_and_bands("direct-lead", "oracle", 3, num_lead_bands=4) == (horizon, bands)
    assert resolve_direct_horizon_and_bands("dimensionless-direct", "learned", 3, max_native_horizon=6) == (
        4, ((1, 1), (2, 2), (3, 3), (4, 4)),
    )


def test_four_sampled_targets_supervise_one_learned_background_forecast():
    stride = 3
    horizon, bands = resolve_direct_horizon_and_bands("dimensionless-direct", "learned", stride)
    steps = np.arange(1, (HISTORY - 1 + horizon) * stride + 3)
    rng = np.random.default_rng(12)
    norm = rng.standard_normal((len(steps), 4, 2, 2, 2), dtype=np.float32)
    stats = rng.random((len(steps), 6), dtype=np.float32) + .5
    geometry = torch.ones(2, 2, 2, 2)
    windows = Re350kWindows(norm, stats, geometry, steps.tolist(), (steps - 1) * MANIFEST["dt_s"],
                            HISTORY, horizon, cadence_stride=stride, lead_bands=bands)
    batch = next(iter(DataLoader(windows, batch_size=2)))
    assert batch["norm"].shape == (2, HISTORY + 4, 4, 2, 2, 2)
    issues = torch.tensor([windows.first_issue_step, windows.first_issue_step + 1])
    torch.testing.assert_close(batch["target_steps"], issues[:, None] + stride * batch["lead_steps"])

    model = make_model("direct_lead", initial_background=True)
    condition = build_strided_condition(MANIFEST, stride=stride)
    errors, aux_loss, prediction, *_ = step_batch(
        model, batch, geometry, condition, HISTORY, device="cpu", amp=False,
    )
    assert errors.shape == (2, 4, 2) and errors.isfinite().all()
    assert prediction.shape == (2, 4, 4, 2, 2, 2)
    assert aux_loss.isfinite() and aux_loss > 0
    (errors.mean(dim=(0, 1)).sum() + aux_loss).backward()
    _gradient_audit(model)
    assert all(param.grad is not None for param in model.parameters() if param.requires_grad)


def test_warmup_cosine_sets_both_optimizer_group_rates_from_the_global_step():
    predictor_lr, schedule = resolve_stage2_learning_rate(LEARNED_B, None, "auto")
    assert (predictor_lr, schedule) == (5e-4, "warmup_cosine")
    assert resolve_stage2_learning_rate("oracle_readout", None, "auto") == (1e-4, "constant")
    assert resolve_stage2_learning_rate(LEARNED_B, 2e-4, "constant") == (2e-4, "constant")
    ae_lr = predictor_lr * AE_LR_RATIO
    optimizer = torch.optim.AdamW([
        {"params": [nn.Parameter(torch.ones(()))], "name": "ae"},
        {"params": [nn.Parameter(torch.ones(()))], "name": "dynamics"},
    ])
    settings = dict(ae_lr=ae_lr, predictor_lr=predictor_lr, total_updates=12, warmup_steps=4, min_lr_ratio=.2)
    rates = []
    for step in range(13):
        _set_stage2_learning_rates(optimizer, step, **settings)
        rates.append([group["lr"] for group in optimizer.param_groups])
    factors = np.asarray(rates) / np.array([ae_lr, predictor_lr])
    for group in factors.T:
        np.testing.assert_allclose(group[:5], [.25, .5, .75, 1., 1.])
        assert np.all(np.diff(group[4:]) < 0)
        assert group[8] == pytest.approx(.6)
        assert group[-2] > .2 and group[-1] == pytest.approx(.2)

    # A resumed update derives its rates from the saved global step alone.
    _set_stage2_learning_rates(optimizer, 8, **settings)
    assert [group["lr"] for group in optimizer.param_groups] == rates[8]
    _set_stage2_learning_rates(optimizer, 0, **{**settings, "warmup_steps": 0})
    assert [group["lr"] for group in optimizer.param_groups] == [ae_lr, predictor_lr]
    _set_stage2_learning_rates(optimizer, 8, **{**settings, "warmup_steps": None})
    assert [group["lr"] for group in optimizer.param_groups] == [ae_lr, predictor_lr]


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


@pytest.mark.parametrize("horizon", [20, 60])
def test_strided_rollout_diagnostics_score_native_frames_with_learned_background(tmp_path, horizon):
    issue, stride = 10, 3
    source_count = issue + horizon * stride + 1
    steps = np.arange(1, source_count + 4)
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
    assert diagnostics.horizon == horizon
    native_leads = np.arange(1, horizon + 1) * stride
    native = issue + native_leads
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
    assert set(scores) == ({20} if horizon == 20 else {20, 40, 60})
    assert scores[20]["forecast"]["velocity_rmse_m_s"] == pytest.approx(.6)
    assert scores[20]["persistence_same_b"]["velocity_rmse_m_s"] == pytest.approx(.6)
    if horizon == 60:
        assert scores[60]["forecast"]["velocity_rmse_m_s"] == pytest.approx(1.8)
    axis = diagnostics._wave_figure(wave, step=1, mode="Direct leads").axes[0]
    for line in axis.lines[:2]:
        np.testing.assert_array_equal(line.get_xdata(), native_leads)
    assert axis.get_xlim() == (3, 3 * horizon)
    assert axis.get_xlabel() == "Native CFD steps ahead"
    assert [(text.get_text(), text.xy[0]) for text in axis.texts] == [("H12", 12)]


@pytest.fixture
def stage2_windows(tmp_path):
    steps = np.arange(1, 236)
    times = (steps - 1) * MANIFEST["dt_s"]
    grid = (4, 4, 5)
    geometry = torch.full((2, *grid), .4)
    geometry[0] = 1.
    geometry[:, :, 1, 1] = torch.tensor([0., -.1])[:, None]
    geometry[1, :, 1, 2] = .0625
    rng = np.random.default_rng(32)
    fields = rng.standard_normal((len(steps), 4, *grid), dtype=np.float32)
    statistics = rng.random((len(steps), 6), dtype=np.float32) + .5

    def windows(selection, horizon, **kwargs):
        return Re350kWindows(fields[selection], statistics[selection], geometry, steps[selection].tolist(),
                              times[selection], HISTORY, horizon, **kwargs)

    horizon, bands = resolve_direct_horizon_and_bands("dimensionless-direct", "learned", 3)
    train = windows(slice(165), horizon, lead_bands=bands, random_paired_band=True)
    validation = windows(slice(165, 177), 8)
    test = windows(slice(165, None), 8)
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as h5:
        raw = np.zeros((len(steps), 6, *grid), dtype=np.float32)
        raw[:, :4] = fields
        h5["flow_fields"] = raw
        h5["coordinates/x_star"] = np.arange(grid[-1]) - 1.
        h5["coordinates/y_star"] = np.arange(grid[-2]) - 1.5
    manifest = {**MANIFEST, "source": str(source), "source_step_count": len(steps), "density_kg_m3": 2.0,
                "p_inf_pa": 0.0, "spacing_m_zyx": [.01875] * 3, "spacing_over_d_zyx": [.0625] * 3}
    return train, validation, test, manifest


@pytest.fixture
def single_stage2_rank(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()
        torch.set_num_threads(threads)


@pytest.mark.parametrize("probe", [False, True])
def test_fit_stage2_physics_with_live_codec_and_microbatches(tmp_path, stage2_windows, single_stage2_rank, probe):
    train, validation, test, manifest = stage2_windows
    torch.manual_seed(44)
    ae = TinyCodec()
    optimizer = torch.optim.AdamW(ae.parameters())
    # Populate inherited AdamW moments.
    sum(p.square().mean() for p in ae.parameters()).backward()
    optimizer.step()
    initial = [p.detach().clone() for p in ae.parameters()]
    parent = tmp_path / "stage1.pt"
    torch.save({"config": {}, "contract": {"split_sha256": "fixture"}, "epoch": 1, "global_step": 1}, parent)
    output = tmp_path / "stage2"
    predictor_lr = .0005
    a_weight, spectrum_weight = .003, .025
    result = fit_stage2(
        ae, optimizer, train, validation, manifest, output, device="cpu", rank=0, world_size=1, epochs=1,
        parent_checkpoint=parent, max_updates_per_epoch=1, per_gpu_batch_size=3, microbatch_size=2,
        spatiotemporal_depth=1, predictor_width=8, ffn_dim=16, predictor_lr=predictor_lr,
        probe_updates=1 if probe else None, tensorboard_rollout_every=1,
        b_mode=LEARNED_B, update_rule="direct_lead", test_windows=test,
        a_loss_weight=a_weight, spectrum_loss_weight=spectrum_weight, random_paired_band=True,
    )
    assert all(not torch.equal(before, after) for before, after in zip(initial, ae.parameters(), strict=True))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(AE_LR_RATIO * predictor_lr)
    assert ae.decode_calls[:4] == [(1, 8), (2, 5), (1, 5), (1, 8)]
    if probe:
        report = json.loads((output / "batch_probe.json").read_text())
        audit = report["first_update_gradients"]
        assert report["per_gpu_microbatch_size"] == 2
        assert len(ae.decode_calls) == 4
    else:
        audit = json.loads((output / "first_update_gradients.json").read_text())
        assert ae.decode_calls[4:] == [(1, 1)] * 120
        budget = json.loads((output / "budget.json").read_text())
        summary = json.loads((output / "training_summary.json").read_text())
        assert budget == summary["config"]
        assert (budget["a_loss_weight"], budget["spectrum_loss_weight"], budget["random_paired_band"]) == (
            a_weight, spectrum_weight, True,
        )
        assert budget["spectral_floor"] == 3e-4
        events = EventAccumulator(summary["tensorboard_dir"]).Reload()
        tag = "stage2/step/"
        assert events.Scalars(tag + "loss")[0].value == pytest.approx(
            events.Scalars(tag + "velocity_loss")[0].value + events.Scalars(tag + "pressure_loss")[0].value
        )
        for term, weight in (("a", a_weight), ("spectrum", spectrum_weight)):
            loss = events.Scalars(tag + f"physics_{term}_loss")[0].value
            assert np.isfinite(loss) and loss > 0
            assert summary["history"][-1][f"train_physics_{term}_loss"] == pytest.approx(loss)
            assert events.Scalars(tag + f"physics_{term}_weighted_loss")[0].value == pytest.approx(weight * loss)
            assert events.Scalars(tag + f"physics_{term}_raw_rmse")[0].value == pytest.approx(loss ** .5)
            val_loss, val_rmse = (events.Scalars(f"stage2/validation/physics_{term}_{metric}")[-1].value
                                  for metric in ("loss", "raw_rmse"))
            assert val_loss > 0 and val_rmse == pytest.approx(val_loss ** .5)
        validation_loss = events.Scalars("stage2/validation/forecast_loss")[-1].value
        assert validation_loss == pytest.approx(np.mean([row["loss"] for row in result[-1]["per_lead"]]))
        for split in ("train", "test"):
            tags = [name for name in events.Tags()["scalars"] if name.startswith(f"stage2/rollout/{split}/")]
            assert {name.split("/")[3] for name in tags} == {"H20", "H40", "H60"}
    assert set(audit) == {"encoder", "decoder", "head_a", "dynamics", "background_head"}
    assert all(np.isfinite(norm) and norm > 0 for norm in audit.values())


def test_paired_field_and_background_losses_are_weighted():
    model = make_model("direct_lead")
    batch, geometry = make_batch("direct_lead")
    condition = build_strided_condition(MANIFEST)
    options = {"device": "cpu", "amp": False}
    batch["lead_weights"] = torch.tensor([[1., 0.], [.25, .75]])
    errors, background, *_ = step_batch(model, batch, geometry, condition, HISTORY, **options)
    components = _backward_stage2(model, batch, geometry, condition, options, 1)
    expected = (errors * batch["lead_weights"][..., None]).sum(dim=1).mean(dim=0)
    torch.testing.assert_close(components[:2], expected)
    torch.testing.assert_close(components[2], background)

    full = model.dynamics.dynamics
    past, future = batch["b"].split((HISTORY, 2), dim=1)
    z = model.ae.encode(batch["norm"][:, :HISTORY], geometry)
    _, _, coords = model.dynamics(z, past, [condition] * 2, batch["origin_s"].tolist(), 2,
                                  lead_steps=batch["lead_steps"], return_background_coords=True)
    target = target_background_coordinates(past[:, -1:].expand_as(future), future, full.scale_floors)
    per_lead = nn.functional.smooth_l1_loss(coords, target, beta=.02, reduction="none").mean(dim=-1)
    torch.testing.assert_close(background, (per_lead * batch["lead_weights"]).sum(dim=-1).mean())


def test_convergence_name_includes_enabled_physics_and_standalone_pairing():
    horizon, bands = resolve_direct_horizon_and_bands("dimensionless-direct", "learned", 3)
    assert horizon == 60
    opts = dict(b_mode=LEARNED_B, cadence_stride=3, predictor_lr=.0005, lr_schedule="warmup_cosine",
                warmup_steps=None, min_lr_ratio=.1, random_paired_band=True)
    with_physics = stage2_convergence_run_suffix(bands, **opts, a_loss_weight=.003, spectrum_loss_weight=.025)
    assert with_physics.endswith(" - Physics a w=0.003 - SDF spectrum w=0.025")
    assert stage2_convergence_run_suffix(bands, **opts).endswith(" - paired band")


@pytest.fixture(scope="module")
def calibration():
    script = Path(__file__).resolve().parents[2] / "scripts" / "calibrate_re350k_physics_weights.py"
    spec = importlib.util.spec_from_file_location("calibrate_re350k_physics_weights", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_calibration_measures_the_stage2_field_loss_with_one_decode(calibration, stage2_windows):
    train, _, _, manifest = stage2_windows
    model = make_model("direct_lead")
    condition = build_strided_condition(manifest)
    physics = AdaptiveDecodedPhysicsLoss.from_manifest(manifest, train.geometry.shape[-3:])
    batch = next(iter(DataLoader(train, batch_size=2)))
    rows = calibration._measure_batch(model, physics, batch, HISTORY, train.geometry, condition, "cpu")
    assert model.ae.decode_calls == [(2, 5)]
    errors, *_ = step_batch(model, batch, train.geometry, condition, HISTORY, device="cpu", amp=True)
    main = (errors.sum(dim=-1) * batch["lead_weights"]).sum(dim=-1).mean()
    assert calibration.NEAR_WALL_WEIGHT == 0
    assert rows["main"]["loss"] == pytest.approx(main.item())
    for row in rows.values():
        assert row["grad_background_head_l2"] == 0
        assert all(np.isfinite(row[key]) and row[key] > 0 for key in ("grad_dyn_l2", "grad_ae_decoder_l2"))


@pytest.mark.parametrize(("fresh_decoder", "trained_decoder", "acceleration_limit", "spectrum_limit"), [
    (10., 12., .030 * 12 / 24, .035 * 10 / 20),
    (1., 12., .030 * 1 / 10, .030 * 1 / 6),
    (0., 12., .030 * 12 / 24, .035 * 10 / 20),
    (10., 0., 0., 0.),
])
def test_calibration_takes_the_conservative_limit_at_both_operating_points(
    calibration, fresh_decoder, trained_decoder, acceleration_limit, spectrum_limit,
):
    def row(dynamics, decoder):
        return {"grad_dyn_l2": dynamics, "grad_ae_decoder_l2": decoder, "loss": 1.0}

    points = {
        "fresh_stage2": {"summary": {"main": row(10, fresh_decoder), "a": row(10, 10), "sdf_spectrum": row(20, 6)}},
        "trained_stage2": {"summary": {"main": row(15, trained_decoder), "a": row(20, 24), "sdf_spectrum": row(9, 3)}},
    }
    weights = calibration._calibrate_weights(points)
    assert weights == pytest.approx({"a": acceleration_limit, "sdf_spectrum": spectrum_limit})
    for result in points.values():
        for term in weights:
            row = result["summary"][term]
            assert row["weighted_dynamics_gradient_ratio"] <= .035 + 1e-12
            assert row["weighted_decoder_gradient_ratio"] is None or row["weighted_decoder_gradient_ratio"] <= .030 + 1e-12
