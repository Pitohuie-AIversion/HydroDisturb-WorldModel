"""Matched native origins, noise streams and causal terminal supervision for the G21 comparison."""
import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def g21(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("train_g21_stage2")


def segment(case, first, length, split="train"):
    return {"trajectory_id": case, "ancestor_id": case + "-solver", "split": split,
            "frames": [{"split": split} for _ in range(length)], "step_indices": list(range(first, first + length))}


@pytest.fixture
def study_dir(tmp_path, g21, monkeypatch):
    from prepare_g21_sequences import CODEC_DIGEST

    # The fixture uses a small spatial grid and forecaster, and its own pinned registration.
    study = {"format": "flow3d.g21.study_design.v1", "design_sha256": g21.sha256_file(g21.ARCHITECTURE),
             "codec_sha256": CODEC_DIGEST,
             "arms": [{"name": name, "training_loss_physical_leads": [1, h], "source_sigma": s}
                      for name, (h, s) in g21.ARMS.items()],
             "optimizer": {"seed": 42, "epochs": 6, "history": 4, "batch_size": 2, "optimizer": "AdamW",
                           "fixed_clip_and_conditions": True, "supervised_targets_per_window": 2,
                           "max_common_starts_per_ancestor_per_epoch": 45, "lr": .0002,
                           "width": 12, "ode_steps": 2, "context_noise": .01}}
    path = tmp_path / "study_design.json"
    g21.register(path, study)
    monkeypatch.setattr(g21, "STUDY_SHA256", g21.sha256_file(path))
    return tmp_path


@pytest.mark.parametrize("change", ["registered_bytes", "architecture", "codec", "horizon", "sigma", "budget"])
def test_study_is_bound_to_the_registration_and_training_implementation(study_dir, g21, monkeypatch, change):
    path = study_dir / "study_design.json"
    doc, digest = g21.registered_study(study_dir)
    assert digest == g21.sha256_file(path)
    if change == "registered_bytes":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        if change == "architecture":
            doc["design_sha256"] = "changed"
        elif change == "codec":
            doc["codec_sha256"] = "changed"
        elif change == "horizon":
            doc["arms"][-1]["training_loss_physical_leads"] = [1, 2]
        elif change == "sigma":
            doc["arms"][-1]["source_sigma"] = .05
        else:
            doc["optimizer"]["max_common_starts_per_ancestor_per_epoch"] = 22
        path.write_text(g21.json.dumps(doc))
        monkeypatch.setattr(g21, "STUDY_SHA256", g21.sha256_file(path))
    with pytest.raises(ValueError, match="G21"):
        g21.registered_study(study_dir)


def test_matched_schedule_spreads_origins_through_each_ancestor_and_replays(g21):
    a, b = g21.TRAIN_CASES
    seqs = [segment(a, 3, 80), segment(a, 200, 18), segment(b, 4, 52)]
    plan = g21.issue_schedule(seqs)
    assert plan == g21.issue_schedule(seqs) and plan["issues_per_ancestor_per_epoch"] == 39
    for epoch in plan["epochs"]:
        origins = [row for batch in epoch for row in batch]
        assert len({tuple(x) for x in origins}) == 78
        assert set(x[0] for x in origins) == {0, 1, 2}
        assert sum(s < 2 for s, i, step in origins) == 39
        for s, i, step in origins:
            steps = seqs[s]["step_indices"]
            assert step == steps[i + 3] and steps[i + 13] == step + 10
    assert plan["epochs"][0] != plan["epochs"][1]
    with pytest.raises(ValueError, match="duplicated"):
        g21.issue_schedule(seqs + [segment(a, 75, 40)])
    with pytest.raises(ValueError, match="registered"):
        g21.issue_schedule([segment(a, 1, 40), segment(b, 1, 40, split="val")])
    gap = segment(a, 1, 40)
    gap["step_indices"][-1] += 1
    with pytest.raises(ValueError, match="contiguous"):
        g21.issue_schedule([gap, segment(b, 1, 40)])


def inputs():
    torch.manual_seed(3)
    z = torch.randn(1, 14, 8, 1, 2, 2)
    b = torch.rand(1, 14, 6) + 1
    conditions = [{"dt_phys_s": 0.2, "dt_ctu": 0.1}]
    return z, b, conditions, [4.2]


def test_two_lead_control_uses_the_same_training_equations_as_g20(g21):
    from flow3d.training.flow_matching import _two_step_loss

    z, b, cond, times = inputs()
    model = g21.FlowMatchingForecaster(8, width=12, num_heads=2)
    original = _two_step_loss(model, z, b, cond, times, 4, torch.Generator().manual_seed(4), context_noise=.01)
    rng = torch.Generator().manual_seed(4)
    actual = g21.endpoint_loss(model, z, b, cond, times, 2, rng, rng)
    for old, new in zip(original, actual, strict=True):
        torch.testing.assert_close(old, new.mean(), atol=0, rtol=0)


def test_long_terminal_history_uses_its_own_rollout_and_supervised_noise_is_matched(g21, monkeypatch):
    z, b, cond, times = inputs()
    model = g21.FlowMatchingForecaster(8, width=12, num_heads=2)
    context = model.context
    captured = []

    def record(history, background, metadata, time, lead, **kwargs):
        captured.append((lead, history.clone(), background.clone(), torch.is_grad_enabled()))
        return context(history, background, metadata, time, lead, **kwargs)

    monkeypatch.setattr(model, "context", record)

    def run(horizon, z, b):
        supervised = torch.Generator().manual_seed(5)
        rollout = torch.Generator().manual_seed(9)
        result = g21.endpoint_loss(model, z, b, cond, times, horizon, supervised, rollout)
        return result, supervised.get_state()

    _, short_state = run(2, z, b)
    captured.clear()
    (vector, bg), long_state = run(10, z, b)
    assert torch.equal(short_state, long_state)
    original = captured.copy()
    captured.clear()
    assert [row[0] for row in original] == list(range(1, 11))
    assert [row[3] for row in original] == [True] + [False] * 8 + [True]
    changed_z, changed_b = z.clone(), b.clone()
    changed_z[:, 4:-1] += 350
    changed_b[:, 4:-1] += 20
    changed, _ = run(10, changed_z, changed_b)
    # The first supervised label changes. Intermediate labels cannot enter model history or terminal loss.
    for old, new in zip(original, captured, strict=True):
        torch.testing.assert_close(old[1], new[1])
        torch.testing.assert_close(old[2], new[2])
    for old, new in zip((vector, bg), changed, strict=True):
        assert not torch.isclose(old[0], new[0])
        torch.testing.assert_close(old[-1], new[-1], atol=0, rtol=0)
    (vector.mean() + bg.mean()).backward()
    assert model.dynamics.latent_rate[-1].weight.grad.abs().sum() > 0


def test_frozen_arm_verifier_reads_actual_parameters_and_optimizer(study_dir, g21):
    from flow3d.training.forecast import _sequence

    torch.manual_seed(123)
    seqs = [segment(case, step, 14) for case, step in zip(g21.TRAIN_CASES, (1, 40))]
    for row in seqs:
        row.update(z_clean=torch.randn(14, 8, 1, 2, 2), b=torch.rand(14, 6) + 1,
                   conditions={"dt_ctu": .1, "dt_phys_s": .1}, time_physical_s=[.1 * i for i in row["step_indices"]])
    schedule = g21.issue_schedule(seqs)
    directory = study_dir / "dynamics"
    directory.mkdir()
    schedule_path = directory / "schedule.json"
    g21.register(schedule_path, schedule)
    bindings = {k: k for k in g21.BINDINGS}
    bindings["codec_sha256"] = g21.read(study_dir / "study_design.json")["codec_sha256"]
    bindings["segments"] = [{k: seq[k] for k in ("trajectory_id", "ancestor_id", "split", "step_indices")} for seq in seqs]
    (study_dir / "data").mkdir()
    manifest = study_dir / "data/manifest.json"
    g21.register(manifest, bindings)
    reg = g21.protocol(manifest, bindings, schedule_path, g21.registered_study(study_dir))
    protocol_path = directory / "protocol.json"
    g21.register(protocol_path, reg)
    arm = "h2_sigma0.05"
    summary = g21.fit_arm(directory, arm, [_sequence(s["z_clean"], s["b"]) for s in seqs],
                          seqs, schedule, reg, torch.device("cpu"))
    assert summary["adamw_step_each"] == summary["optimizer_updates"] == 6 and summary["adamw_state_slots"] > 1
    assert summary["study_design_sha256"] == summary["metadata"]["study_design_sha256"] == g21.STUDY_SHA256
    protocol_bytes = protocol_path.read_bytes()
    for name in ("width", "learning_rate", "ode_steps"):
        protocol_path.write_text(g21.json.dumps({**reg, name: reg[name] * 2}))
        with pytest.raises(ValueError, match="registration differs"):
            g21.verify_arm(directory, arm)
    # A different origin order must also fail if its new checksum was copied into the protocol.
    schedule_bytes = schedule_path.read_bytes()
    schedule["epochs"][0][0].reverse()
    schedule_path.write_text(g21.json.dumps(schedule))
    protocol_path.write_text(g21.json.dumps({**reg, "schedule_sha256": g21.sha256_file(schedule_path)}))
    with pytest.raises(ValueError, match="actual batch schedule"):
        g21.verify_arm(directory, arm)
    schedule_path.write_bytes(schedule_bytes)
    protocol_path.write_bytes(protocol_bytes)
    # Head count can change runtime attention while preserving all parameter names and shapes.
    weights_path = directory / arm / "forecaster.pt"
    weights_bytes = weights_path.read_bytes()
    checkpoint = torch.load(weights_path, weights_only=True)
    checkpoint["config"]["num_heads"] = 2
    torch.save(checkpoint, weights_path)
    summary_path = directory / arm / "training_summary.json"
    summary_path.write_text(g21.json.dumps({**summary, "checkpoint_sha256": g21.sha256_file(weights_path)}))
    with pytest.raises(ValueError, match="inconsistent G21 artifacts"):
        g21.verify_arm(directory, arm)
    weights_path.write_bytes(weights_bytes)
    opt = torch.load(directory / arm / "optimizer.pt", weights_only=True)
    next(iter(opt["state"].values()))["step"] -= 1
    torch.save(opt, directory / arm / "optimizer.pt")
    summary["optimizer_sha256"] = g21.sha256_file(directory / arm / "optimizer.pt")
    summary_path.write_text(g21.json.dumps(summary))
    with pytest.raises(ValueError, match="AdamW step count"):
        g21.verify_arm(directory, arm)
