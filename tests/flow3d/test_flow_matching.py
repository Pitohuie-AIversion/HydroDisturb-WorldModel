from hashlib import sha256

import pytest

torch = pytest.importorskip("torch")

from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge
from flow3d.training.flow_matching import (
    MEMBER_SEEDS, _two_step_loss, load_flow_matching, save_flow_matching, train_flow_matching,
)


def test_straight_bridge_endpoints_and_time_derivative():
    a, b = torch.randn(2, 8, 1, 1, 2), torch.randn(2, 8, 1, 1, 2)
    middle, tangent = straight_bridge(a, b, torch.tensor([0., 1.]))
    torch.testing.assert_close(middle[0], a[0])
    torch.testing.assert_close(middle[1], b[1])
    torch.testing.assert_close(tangent, b - a)
    t = torch.tensor([0.3, 0.7], requires_grad=True)
    val, _ = straight_bridge(a, b, t)
    torch.testing.assert_close(torch.autograd.grad(val.sum(), t)[0], tangent.flatten(1).sum(1))


def test_velocity_uses_current_state_and_flow_time_and_members_replay_independently():
    torch.manual_seed(17)
    model = FlowMatchingForecaster(8, width=12, num_heads=2).eval()
    z, b = torch.randn(4, 8, 1, 2, 2), torch.rand(4, 6) + 1.
    cond = {"dt_phys_s": 0.05, "dt_ctu": 0.1}
    ctx = model.context(z[None], b[None], [cond], [2.], 1)
    state = ctx.last.clone().requires_grad_()
    tau = torch.tensor([0.3], requires_grad=True)
    gradients = torch.autograd.grad(model.velocity(ctx, state, tau).sum(), (state, tau))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
    a, ab = model.rollout_member(z, b, cond, 2., 3, seed=MEMBER_SEEDS[0])
    c, cb = model.rollout_member(z, b, cond, 2., 3, seed=MEMBER_SEEDS[1])
    repeated, rb = model.rollout_member(z, b, cond, 2., 3, seed=MEMBER_SEEDS[0])
    assert torch.equal(a, repeated) and torch.equal(ab, rb) and not torch.equal(a, c)
    assert (ab[:, 4:] > 0).all() and (cb[:, 4:] > 0).all()
    seeds = [torch.Generator().manual_seed(s) for s in MEMBER_SEEDS[:2]]
    batched, _ = model.sample_step(z[None].expand(2, *z.shape), b[None].expand(2, *b.shape),
                                  [cond, cond], [2., 2.], 1, seeds)
    torch.testing.assert_close(batched, torch.stack([a[0], c[0]]), atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="separate RNG"):
        model.sample_step(z[None].expand(2, *z.shape), b[None].expand(2, *b.shape), [cond, cond],
                          [2., 2.], 1, [seeds[0], seeds[0]])


def test_two_step_fit_train_only_and_registered_checkpoint(tmp_path):
    torch.manual_seed(4)
    row = {"split":"train", "frames":[{"split":"train"}]*9, "z_clean":torch.randn(9, 8, 1, 2, 2),
           "b":torch.rand(9,6)+.3, "conditions":{"dt_phys_s":.05, "dt_ctu":.1},
           "time_physical_s":[i*.05 for i in range(9)]}
    with pytest.raises(ValueError, match="training segments"):
        train_flow_matching([dict(row, split="val")], device="cpu")
    model, trace = train_flow_matching([row], device="cpu", width=12, num_heads=2, epochs=1)
    assert trace["train_windows"] == 4 and trace["optimizer_updates"] == 2
    metadata = {"cache_manifest_sha256":"example", "ode_steps":4, "source_sigma":.05, "member_seeds":list(MEMBER_SEEDS)}
    path = tmp_path/"forecaster.pt"
    save_flow_matching(model, path, metadata)
    restored, stored = load_flow_matching(path)
    assert stored == metadata
    history = (row["z_clean"][:4], row["b"][:4], row["conditions"], 0.15, 3)
    for a,b in zip(model.rollout_member(*history, seed=11), restored.rollout_member(*history, seed=11)):
        assert torch.equal(a,b)
    with pytest.raises(FileExistsError):
        save_flow_matching(model, path, metadata)


def test_archived_g52_h2_clock_is_restored_without_rewriting_weights(tmp_path):
    registered = FlowMatchingForecaster(
        8, width=12, num_heads=2, candidate_conditions=True, structured_actions=True,
        history_secant=False, history_clock_cap=2,
    ).eval()
    digest = "cf290d2d9220184f5b6809b91b0992986f8c8e6fe061a49751c7d4d9f9ede03e"
    metadata = {
        "format": "flow3d.g52.stage2.v1", "source_code": {"train_g52_stage2.py": digest},
        "training_secant": False, "history_clock_cap": 2,
        "ode_steps": 4, "source_sigma": .05, "member_seeds": [9100],
    }
    path = tmp_path / "forecaster.pt"
    save_flow_matching(registered, path, metadata)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    del payload["config"]["history_clock_cap"]  # Shape of the archived G52 checkpoint.
    torch.save(payload, path)
    before = sha256(path.read_bytes()).digest()
    restored, stored = load_flow_matching(path)
    assert restored.history_clock_cap == 2 and stored == metadata
    assert sha256(path.read_bytes()).digest() == before
    actual, expected = restored.state_dict(), registered.state_dict()
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(actual[key], value), key
        else:
            assert actual[key] == value, key
    z = torch.randn(1, 4, 8, 1, 1, 1)
    b = torch.rand(1, 4, 6) + .5
    fields = (z, b, [{"dt_phys_s": .05, "dt_ctu": .1}], [0.], 100)
    torch.testing.assert_close(
        restored.sample_step(*fields, [torch.Generator().manual_seed(9100)]),
        registered.sample_step(*fields, [torch.Generator().manual_seed(9100)]), rtol=0, atol=0,
    )
    for config_changes, metadata_changes in (
        ({}, {"format": "unregistered"}),
        ({}, {"source_code": {}}),
        ({}, {"source_code": {"train_g52_stage2.py": "other"}}),
        ({"history_clock_cap": None}, {}),
        ({"history_clock_cap": 3}, {}),
        ({"history_clock_cap": 2}, {"history_clock_cap": 2.0}),
        ({}, {"history_clock_cap": True}),
        ({}, {"history_clock_cap": 2.0}),
        ({}, {"history_clock_cap": 3}),
        ({}, {"history_clock_cap": None}),
        ({"history_secant": True}, {}),
        ({}, {"training_secant": True}),
    ):
        torch.save(
            {**payload, "config": {**payload["config"], **config_changes},
             "metadata": {**metadata, **metadata_changes}}, path,
        )
        with pytest.raises(ValueError, match="history_clock_cap"):
            load_flow_matching(path)
    registered.history_clock_cap = None
    with pytest.raises(ValueError, match="history_clock_cap"):
        save_flow_matching(registered, tmp_path / "bad_save.pt", metadata)


def test_fixed_history_pairs_actual_initialization_and_windows_across_codecs(monkeypatch):
    from flow3d.training import flow_matching

    row = {"split": "train", "frames": [{"split": "train"}] * 9, "z_clean": torch.randn(9, 8, 1, 2, 2),
           "b": torch.rand(9, 6) + .3, "conditions": {"dt_phys_s": .05, "dt_ctu": .1},
           "time_physical_s": [i * .05 for i in range(9)]}
    seen = []

    def capture(model, z, b, conditions, origins, active, rng, **kwargs):
        seen.append((tuple(origins), active))
        return _two_step_loss(model, z, b, conditions, origins, active, rng, **kwargs)

    monkeypatch.setattr(flow_matching, "_two_step_loss", capture)
    settings = dict(device="cpu", epochs=2, width=12, num_heads=2, fixed_history=True)
    _, first = train_flow_matching([row], **settings)
    first_schedule = list(seen)
    seen.clear()
    _, other = train_flow_matching([{**row, "z_clean": 2 * row["z_clean"]}], **settings)
    assert seen == first_schedule and len(seen) == 4
    assert all(active == 4 for _, active in seen)
    assert first["initial_state_sha256"] == other["initial_state_sha256"]
    assert first["batch_schedule_sha256"] == other["batch_schedule_sha256"]


def test_second_cfm_step_history_is_independent_of_both_supervised_targets(monkeypatch):
    torch.manual_seed(6)
    model = FlowMatchingForecaster(8, width=12, num_heads=2)
    z, b = torch.randn(1, 6, 8, 1, 2, 2), torch.rand(1, 6, 6) + 1
    captures = []
    prepare = model.context

    def record(z_hist, b_hist, cond, origin, lead, **kwargs):
        if lead == 2:
            captures.append((z_hist.clone(), b_hist.clone()))
        return prepare(z_hist, b_hist, cond, origin, lead, **kwargs)

    monkeypatch.setattr(model, "context", record)
    original = _two_step_loss(model, z, b, [{"dt_phys_s": .05, "dt_ctu": .1}], [2.], 4,
                              torch.Generator().manual_seed(17), context_noise=.01)
    z[:, 4:] += 100
    b[:, 4:] += 20
    changed = _two_step_loss(model, z, b, [{"dt_phys_s": .05, "dt_ctu": .1}], [2.], 4,
                             torch.Generator().manual_seed(17), context_noise=.01)
    assert len(captures) == 2
    assert all(torch.equal(first, second) for first, second in zip(*captures))
    assert all(abs(float(a.detach() - b.detach())) > 1 for a, b in zip(original, changed))


@pytest.mark.parametrize("structured_actions", [False, True])
def test_per_frame_condition_memory_is_causal_and_background_is_conditioned(tmp_path, structured_actions):
    torch.manual_seed(17)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True,
                                   structured_actions=structured_actions)
    # Exercise the learned condition path beyond the zero-rate initialization.
    with torch.no_grad():
        model.dynamics.background_rate[-1].weight.normal_(std=.05)
    z, b = torch.randn(1, 4, 8, 1, 2, 2), torch.rand(1, 4, 6) + 1.
    record = {"dt_phys_s": .05, "dt_ctu": .1, "reynolds_number": 40000.}
    ctx = model.context(z, b, [record], [2.], 2)
    assert ctx.keys.shape[-2] == 4 * (4 + 5) and ctx.clean_last.shape[1] == 4
    later = z.clone()
    later[:, -1] += 5.
    changed = model.context(later, b, [record], [2.], 2)
    torch.testing.assert_close(ctx.keys[:, :, :27], changed.keys[:, :, :27])
    modified = model.context(z, b, [{**record, "reynolds_number": 500000.}], [2.], 2)
    assert not torch.equal(ctx.next_b, modified.next_b)
    assert torch.autograd.grad(ctx.next_b.sum(), model.background_condition.weight)[0].abs().sum() > 0
    path = tmp_path / "candidate.pt"
    save_flow_matching(model, path, {"ode_steps": 4, "source_sigma": .05, "member_seeds": [2]})
    restored, _ = load_flow_matching(path)
    assert restored.structured_actions is structured_actions
    assert restored.conditions.projections[3].in_features == (25 if structured_actions else 18)
    assert torch.equal(restored.context(z, b, [record], [2.], 2).keys, ctx.keys)
