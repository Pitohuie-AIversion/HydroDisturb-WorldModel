from pathlib import Path
import runpy
import sys

import pytest


CLI = Path(__file__).resolve().parents[2] / "scripts/train_stage1_flow3d.py"


@pytest.mark.parametrize(
    "visible, use_profile, overrides, expected",
    [
        (0, False, [], (0, 1, 1, "bf16")),
        (0, True, [], (0, 3, 0, "fp16")),
        (2, True, [], (2, 6, 0, "fp16")),
        (2, True, ["--num-gpus", "0", "--batch-size", "7", "--num-workers", "2",
                   "--amp-dtype", "fp32", "--no-amp"], (0, 7, 2, "fp32")),
    ],
)
def test_cli_runtime_precedence(tmp_path, monkeypatch, visible, use_profile, overrides, expected):
    torch = pytest.importorskip("torch")
    cli = runpy.run_path(str(CLI))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: visible > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    cfg = {"runtime": {"num_gpus": 0, "cpu_threads": 1, "num_workers": 1},
           "head": {"type": "head_b"}, "training": {"learning_rate": 0.0001}}
    args = [str(CLI)]
    if use_profile:
        path = tmp_path / "machine.yaml"
        path.write_text("runtime:\n  num_gpus: auto\n  per_gpu_batch_size: 3\n  num_workers: 0\n  amp_dtype: fp16\n"
                        "head:\n  type: head_a\ntraining:\n  learning_rate: 1\n")
        args.extend(["--runtime-profile", str(path)])
    monkeypatch.setattr(sys, "argv", [*args, *overrides])
    parsed = cli["parse_args"]()
    plan, batch_size, workers = cli["resolve_training_runtime"](cfg, parsed)
    assert (plan.active_gpus, batch_size, workers, plan.amp_dtype) == expected
    assert plan.cpu_threads_total == 1
    assert cfg["head"] == {"type": "head_b"} and cfg["training"] == {"learning_rate": 0.0001}
    assert parsed.no_amp == ("--no-amp" in overrides)


def test_profile_requires_runtime_mapping(tmp_path, monkeypatch):
    cli = runpy.run_path(str(CLI))
    profile = tmp_path / "invalid.yaml"
    profile.write_text("training:\n  batch_size: 20\n")
    monkeypatch.setattr(sys, "argv", [str(CLI), "--runtime-profile", str(profile)])
    with pytest.raises(ValueError, match="runtime mapping"):
        cli["resolve_training_runtime"]({}, cli["parse_args"]())
