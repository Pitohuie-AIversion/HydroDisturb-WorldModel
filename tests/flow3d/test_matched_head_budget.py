"""Exercise independent frame/window replay and on-disk weight checks without fitting a model."""
import importlib
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("verify_matched_head_budget")


def test_replays_seeded_frame_order_and_every_partial_fm_batch(audit):
    assert audit.expected_frame_orders(list("abcd"), 2, 4) == [list("dbac"), list("cbda")]
    settings = dict(epochs=2, seed=9, batch_size=2, history=4, target_steps=2)
    rows = [[0, [[1, 0], [0, 0]], 4], [0, [[1, 1]], 4],
            [1, [[0, 0], [1, 1]], 4], [1, [[1, 0]], 4]]
    signature = sha256("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()).hexdigest()
    assert audit.expected_fm_schedule([6, 7], settings) == dict(windows=3, updates=4, schedule_sha256=signature)
    assert audit.expected_fm_schedule([7, 6], settings)["schedule_sha256"] != signature


def test_window_source_uses_registered_training_file_hash_and_solver_clock(audit, tmp_path):
    name = "training.h5"
    with audit.h5py.File(tmp_path / name, "w") as source:
        source["step_indices"] = [100, 120, 140]
        source["time_physical_s"] = [.25, .35, .45]
    digest = audit.sha256_file(tmp_path / name)
    trajectory = dict(file_name=name, trajectory_id="training", ancestor_id="simulation", split="train",
                      num_steps=3, frame_indices=[0, 1, 2], step_indices=[100, 120, 140], source_sha256=digest)
    plan = dict(splits={"train": [name], "test": ["unavailable.h5"]}, dataset_dir=str(tmp_path),
                trajectories=[trajectory])
    expected = dict(case="training", ancestor="simulation", sha256=digest,
                    steps=[100, 120, 140], times_s=[.25, .35, .45])
    assert audit.registered_fm_inputs(plan, ["training"]) == [expected]
    trajectory["step_indices"][0] += 1
    with pytest.raises(ValueError, match="clocks differ"):
        audit.registered_fm_inputs(plan, ["training"])


def test_rejects_partial_or_miscounted_adamw_state(audit):
    training = dict(learning_rate=.01, betas=[.9, .95], weight_decay=1e-4)
    shapes = [(3, 2), (3,)]
    optimizer = {
        "param_groups": [dict(params=[0, 1], lr=.01, betas=(.9, .95), weight_decay=1e-4)],
        "state": {i: dict(step=torch.tensor(4.), exp_avg=torch.zeros(s), exp_avg_sq=torch.zeros(s))
                  for i, s in enumerate(shapes)},
    }
    assert audit.verify_adamw(optimizer, 4, training, shapes) == 2
    optimizer["state"][1]["step"] = torch.tensor(3.)
    with pytest.raises(ValueError, match="update count"):
        audit.verify_adamw(optimizer, 4, training, shapes)
    del optimizer["state"][1]
    optimizer["param_groups"][0]["params"] = [0]
    with pytest.raises(ValueError, match="membership"):
        audit.verify_adamw(optimizer, 4, training, shapes)


def test_frozen_codec_must_contain_the_final_checkpoint_tensors(audit, monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(audit.Flow3DStage1Autoencoder, "from_config", lambda _cfg: torch.nn.Linear(2, 3))
    cfg = {"training": dict(max_epochs=2, split_sha256="split-id", learning_rate=.01, betas=[.9, .95], weight_decay=1e-4)}
    arm = "rms_b"
    name = "dcae3d_" + arm
    contract = dict(split_sha256=cfg["training"]["split_sha256"])
    history = [dict(epoch=1, global_step=2), dict(epoch=2, global_step=4, val_loss=.2)]
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, betas=(.9, .95), weight_decay=1e-4)
    for p in model.parameters():
        optimizer.state[p] = dict(step=torch.tensor(4.), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
    original = audit.CheckpointManager(tmp_path / "stage1", name, contract)
    resume = original.save_checkpoint(2, 4, model, optimizer, config=cfg, metrics=history[-1],
                                      extra_state={"flow3d_trainer": {"history": history}}, is_best=True)
    digest = audit.sha256_file(resume)
    tensor_sha = audit.model_state_sha256(model.state_dict())
    evidence = dict(new_checkpoint_sha256=digest, trained_checkpoint=str(resume), final_metrics=history[-1],
                    final_model_sha256=tensor_sha, initialization={"model_sha256": "initial"})
    frozen_contract = dict(contract, original_checkpoint_sha256=digest, dataset_manifest_binding="training")
    def publish(run_name):
        manager = audit.CheckpointManager(tmp_path / "cache", run_name, frozen_contract)
        path = manager.save_checkpoint(2, 4, model, None, config=cfg, metrics=history[-1], include_rng=False)
        record = dict(checkpoint=path.name, checkpoint_sha256=audit.sha256_file(path),
                      contract_sha256=audit.sha256_json(frozen_contract))
        (tmp_path / "cache/cache_manifest.json").write_text(json.dumps(record))

    publish("valid")
    report = audit.verify_stage1_weights(tmp_path, arm, evidence, cfg, 4, history)
    assert report["tensor_sha256"] == tensor_sha and report["adamw_state_slots"] == 2
    with torch.no_grad():
        model.bias.add_(1)
    publish("substitute")
    with pytest.raises(ValueError, match="tensor-identical"):
        audit.verify_stage1_weights(tmp_path, arm, evidence, cfg, 4, history)


def test_fm_export_must_differ_from_the_verified_initial_parameters(audit):
    cfg = dict(channels=4, history_length=4, width=8, num_heads=2, source_sigma=.05, ode_steps=4,
               candidate_conditions=True, structured_actions=True)
    settings = dict(seed=41, history=4)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings["seed"])
        model = audit.FlowMatchingForecaster(**cfg)
    serialized = BytesIO()
    torch.save(model.state_dict(), serialized)
    summary = {"initial_state_sha256": sha256(serialized.getbuffer()).hexdigest()}
    payload = dict(config=cfg, state_dict=model.state_dict())
    with pytest.raises(ValueError, match="never changed"):
        audit.verify_fm_weights(payload, summary, settings)
    with torch.no_grad():
        model.flow_state.bias.add_(1)
    weights = audit.verify_fm_weights(payload, summary, settings)
    assert weights["changed_parameter_tensors"] == 1
    assert weights["tensor_sha256"] == audit.model_state_sha256(dict(model.named_parameters()))
    with pytest.raises(ValueError, match="initialization"):
        audit.verify_fm_weights(payload, summary, dict(settings, seed=40))
