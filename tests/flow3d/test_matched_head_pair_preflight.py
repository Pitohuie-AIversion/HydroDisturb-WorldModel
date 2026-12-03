"""Exercise real Stage 1 heads and probe objectives without taking an optimizer step."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def pair(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    mod = importlib.import_module("check_matched_head_pair")
    configs, models = {}, {}
    for key in mod.PAIR:
        cfg = mod.matched.arm_config(key, 1)
        cfg["grid"]["spatial_shape_zyx"] = [8, 16, 24]
        cfg["encoder"].update(base_channels=8, channel_mults=[1]*4, latent_channels=8, gn_groups=1)
        cfg["decoder"].update(base_channels=8, channel_mults=[1]*4, gn_groups=1)
        cfg["spatial_transformer"].update(embed_dim=8, num_heads=1, mlp_dim=16)
        cfg["latent_norm"]["num_groups"] = 1
        cfg["probe"].update(hidden_dim=8, spectrum_bins=4)
        configs[key], (model, _) = cfg, mod.matched.initial_model(cfg)
        models[key] = model.eval()
    shape = (8, 16, 24)
    geom = torch.ones(2, *shape)
    geom[0, :, 2:4, 2:4] = 0.
    gen = torch.Generator().manual_seed(12)
    sample = {"norm_field": torch.randn(4, *shape, generator=gen) * geom[:1],
              "geometry": geom, "b": torch.tensor([.1, .3, .5, 3., .2, .4]), "spacing_star": (.04, .06, .09)}
    return mod, configs, models, sample


def test_preflight_checks_real_output_equality_and_each_gradient_without_weight_updates(pair):
    import torch
    mod, configs, models, sample = pair
    before = {k: mod.model_state_sha256(m.state_dict()) for k, m in models.items()}
    shared = mod.check_initialization(models, configs)
    assert shared["shared_state_sha256"] == before["rms_b"]
    result = mod.check_frame(models, configs, sample, torch.device("cpu"), False)
    assert result["exact_equal_outputs"] == list(mod.OUTPUTS)
    for name, arm in result["arms"].items():
        assert set(arm["gradient_norms"]) == ({"enstrophy", "spectrum", "reconstruction"}
                                              if name == "rms_b_expanded" else {"enstrophy", "spectrum"})
        for loss in ("enstrophy", "spectrum"):
            assert all(v > 0 for v in arm["gradient_norms"][loss].values())
        if name == "rms_b_expanded":
            assert arm["gradient_norms"]["reconstruction"]["phi_kernel"] > 0
            assert arm["gradient_norms"]["reconstruction"]["mean_weight"] > 0
        assert mod.model_state_sha256(models[name].state_dict()) == before[name]
        assert all(p.grad is None for p in models[name].parameters())


def test_preflight_detects_changed_shared_initial_state_and_extra_output(pair):
    import torch
    mod, configs, models, sample = pair
    expanded = models[mod.PAIR[1]]
    with torch.no_grad():
        expanded.head.mean_head.bias.fill_(.1)
    with pytest.raises(ValueError, match="expansion parameter"):
        mod.check_initialization(models, configs)
    with pytest.raises(ValueError, match="nonzero mean_flow"):
        mod.check_frame(models, configs, sample, torch.device("cpu"), False)
    with torch.no_grad():
        expanded.head.mean_head.bias.zero_()
        expanded.encoder.stem_conv.weight.add_(.1)
    with pytest.raises(ValueError, match="shared initial parameter"):
        mod.check_initialization(models, configs)


def test_preflight_rejects_foreign_training_file_before_opening_cfd(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    mod = importlib.import_module("check_matched_head_pair")
    plan_path = tmp_path / "split.json"
    plan_path.write_text("{}")
    identity = {"files": {"reserved.h5": "x"}, "splits": {"train": []}}
    plan = {"stage1_split_identity_sha256": mod.sha256_json(identity), "stage1_files": identity["files"]}
    sources = {mod.PROJECT_SOURCES: {"registration": plan_path.name, "registration_sha256": mod.sha256_file(plan_path)},
               plan_path: plan, tmp_path / "g9_stage1_stage2_continuation/stage1/run/training_summary.json": {"split_identity": identity}}
    monkeypatch.setattr(mod, "read", lambda path: sources[path])
    monkeypatch.setattr(mod.h5py, "File", lambda *args: pytest.fail("trajectory opened before role check"))
    with pytest.raises(ValueError, match="training inventory"):
        mod.training_frames(tmp_path)
