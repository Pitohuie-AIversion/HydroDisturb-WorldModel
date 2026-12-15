"""Check matched Head-B initialization, protocol compatibility, and common-batch selection."""
from copy import deepcopy
import importlib
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("h5py")


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("train_matched_stage1")


def test_head_b_pair_has_equal_initial_fields_and_trainable_extensions(training):
    pure_cfg = training.arm_config("rms_b", 16, epochs=2, seed=18)
    expanded_cfg = training.arm_config("rms_b_expanded", 16, epochs=2, seed=18)
    expected = deepcopy(pure_cfg)
    expected["head"].update(use_potential_branch=True, separate_mean_potential=True)
    assert expanded_cfg == expected
    assert tuple(training.ARMS) == ("gn_a", "rms_a", "gn_b", "rms_b")
    for cfg in (pure_cfg, expanded_cfg):
        cfg["encoder"].update(base_channels=4, latent_channels=32, gn_groups=4)
        cfg["decoder"].update(base_channels=4, gn_groups=4)
        cfg["spatial_transformer"].update(embed_dim=32, mlp_dim=64, num_heads=4)
        cfg["probe"]["hidden_dim"] = 16
    pure, pure_init = training.initial_model(pure_cfg, seed=18)
    expanded, expanded_init = training.initial_model(expanded_cfg, seed=18)
    assert pure_init["backbone_and_probe_sha256"] == expanded_init["backbone_and_probe_sha256"]
    assert pure_init["readout_kernels_sha256"] == expanded_init["readout_kernels_sha256"]
    common = pure.state_dict()
    extra = expanded.state_dict().keys() - common.keys()
    assert extra == {"head.phi_proj.weight", "head.phi_proj.bias", "head.mean_head.weight", "head.mean_head.bias"}
    for name, tensor in expanded.state_dict().items():
        if name in extra:
            assert torch.count_nonzero(tensor) == 0
        else:
            assert torch.equal(tensor, common[name])

    rng = torch.Generator().manual_seed(41)
    feature = torch.randn(1, 4, 10, 12, 12, generator=rng)
    mask = torch.ones(1, 1, 10, 12, 12)
    mask[..., 3:5, 3:5] = 0.
    b = torch.tensor([[.2, -.3, .4, .1, .25, 1.5]])
    outputs = []
    for model in (pure, expanded):
        result = model.head(feature, fluid_mask=mask, spacing_zyx=(.1, .2, .3))
        outputs.append(model.readout(result["norm_fields"], b, mask))
    assert torch.equal(*outputs)
    target = torch.randn(outputs[1].shape, generator=rng)
    loss = (outputs[1] - target).square().mean()
    grad_phi, grad_mean = torch.autograd.grad(loss, (expanded.head.phi_proj.weight, expanded.head.mean_head.weight))
    assert grad_phi.norm().isfinite() and grad_phi.norm() > 0
    assert grad_mean.norm().isfinite() and grad_mean.norm() > 0


def test_only_registered_g17_trainer_may_resume_without_rewriting_settings(training):
    saved = {"arm": "rms_a", "script_sha256": training.G17_TRAINER_SHA256, "config": {"batch_size": 24}}
    requested = {**saved, "script_sha256": "additive-head-b-revision"}
    assert training.check_resume_registration(saved, saved) is None
    result = training.check_resume_registration(saved, requested)
    assert result == {"registered_script_sha256": saved["script_sha256"],
                      "resume_script_sha256": requested["script_sha256"]}
    with pytest.raises(ValueError, match="identical settings"):
        training.check_resume_registration(saved, {**requested, "config": {"batch_size": 16}})
    with pytest.raises(ValueError, match="identical settings"):
        training.check_resume_registration({**saved, "script_sha256": "unknown"}, requested)
    with pytest.raises(ValueError, match="identical settings"):
        training.check_resume_registration({**saved, "arm": "rms_b_expanded"}, {**requested, "arm": "rms_b_expanded"})


def test_new_checkpoint_cadence_preserves_a_known_previous_registration(training):
    requested = {
        "arm": "rms_b",
        "script_sha256": "current-trainer",
        "stage1_template_sha256": "current-template",
        "config": training.arm_config("rms_b", 24),
    }
    assert requested["config"]["training"]["save_interval"] == 20

    saved = deepcopy(requested)
    saved["script_sha256"] = training.PREVIOUS_MATCHED_TRAINER_SHA256
    saved["stage1_template_sha256"] = training.PREVIOUS_BLACKWELL_TEMPLATE_SHA256
    saved["config"]["training"]["save_interval"] = 15
    assert training.archived_save_interval(saved) == 15
    assert training.check_resume_registration(saved, requested) == {
        "registered_script_sha256": saved["script_sha256"],
        "resume_script_sha256": requested["script_sha256"],
    }
    changed_data = deepcopy(saved)
    changed_data["config"]["training"]["batch_size"] = 12
    with pytest.raises(ValueError, match="identical settings"):
        training.check_resume_registration(changed_data, requested)
    with pytest.raises(ValueError, match="identical settings"):
        training.check_resume_registration({**saved, "stage1_template_sha256": "unknown"}, requested)


def test_benchmark_only_selects_a_batch_completed_by_both_requested_arms(training, monkeypatch, tmp_path):
    benchmark = importlib.import_module("benchmark_matched_stage1")
    output = tmp_path / "benchmark.json"
    requested = ["rms_b", "rms_b_expanded"]
    monkeypatch.setattr(sys, "argv", ["benchmark", "--archive-root", str(tmp_path),
                                     "--output", str(output), "--arms", *requested])
    identity = {"files": dict.fromkeys(training.STAGE1_FILES), "splits": {"train": [], "val": []}}
    monkeypatch.setattr(benchmark, "read", lambda _: {"split_identity": identity})
    monkeypatch.setattr(benchmark, "stage1_samples", lambda *_: {"train": [{"phys_field": None}]})
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(benchmark.gc, "collect", lambda: None)
    measured = []
    def simulated_epoch(arm, batch, *_):
        measured.append((arm, batch))
        if arm == "rms_b_expanded" and batch == 24:
            raise torch.OutOfMemoryError("synthetic memory ceiling")
        return {"seconds": 1. / batch}
    monkeypatch.setattr(benchmark, "time_epoch", simulated_epoch)
    benchmark.main()
    report = training.read(output)
    assert report["arms"] == requested and report["selected_batch"] == 18
    assert measured == [(arm, batch) for batch in (8, 16, 18, 24) for arm in requested]
