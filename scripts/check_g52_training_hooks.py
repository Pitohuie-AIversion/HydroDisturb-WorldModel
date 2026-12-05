"""Trace the two supervised H1 losses on a real cached G52 window, without updating weights."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.manifest import sha256_file
from train_g21_stage2 import endpoint_loss


ARCHIVE = Path("/root/autodl-tmp/model")
RUN = ARCHIVE / "g52_stage2_full"
DEFAULT_OUTPUT = ARCHIVE / "v132_hook_audit_20261204/stage2_gradients.json"


def audit(device, issue):
    cache = RUN / "cache"
    selection = json.loads((RUN / "eval/verification.json").read_text())
    selected = RUN / "convergence" / f"epoch{selection['selected_epoch']:04d}" / "forecaster.pt"
    assert sha256_file(selected) == selection["model_sha256"]
    model, meta = load_flow_matching(selected, device)
    model.train()
    assert sha256_file(cache / "manifest.json") == meta["cache_manifest_sha256"]
    manifest = json.loads((cache / "manifest.json").read_text())
    assert sha256_file(cache / "segments.json") == manifest["segments_sha256"]
    rows = json.loads((cache / "segments.json").read_text())
    segment, = [r for r in rows if r["case_id"] == "re300k" and r["split"] == "train"]
    source, = [r for r in manifest["files"] if r["case_id"] == segment["case_id"]]
    assert source["codec"] == meta["codec_sha256"] == sha256_file(manifest["codec_path"])
    assert source["source_sha256"] == segment["full_file_sha256"]
    assert sha256_file(source["z"]) == source["sha256"] and sha256_file(source["b"]) == source["b_sha256"]
    codec_payload = torch.load(manifest["codec_path"], map_location="cpu", mmap=True, weights_only=False)
    codec = _model_from_payload(codec_payload, "cpu")
    steps = segment["step_indices"]
    start = steps.index(issue) - 3
    if start < 0 or steps[start:start + 5] != list(range(issue - 3, issue + 2)):
        raise ValueError("issue needs four contiguous training observations and one native target")
    z, b = [
        torch.from_numpy(np.load(source[key], mmap_mode="r")[start:start + 5].copy()).unsqueeze(0).to(device)
        for key in ("z", "b")
    ]
    cond = segment["conditions"]
    assert not cond["valid_mask"]["action_schedule"] and cond["text_prompt"] in model.conditions.clip_prompts.features
    assert z.shape == (1, 5, 256, 8, 12, 24) and b.shape == (1, 5, 6)
    study = json.loads((ARCHIVE / "g30_stage2_training_seeds/study_design.json").read_text())
    assert sha256_file(ARCHIVE / "g30_stage2_training_seeds/study_design.json") == meta["study_sha256"]
    counters = Counter()
    clip_requires_grad = []
    paths = {}
    params = dict(model.named_parameters())

    def record_clip(module, args, output):
        counters["clip_slot"] += 1
        clip_requires_grad.append(output.requires_grad)

    with ExitStack() as hooks:
        hooks.enter_context(model.conditions.clip_prompts.register_forward_hook(record_clip))
        for name in ("encoder", "decoder", "probe"):
            def count_call(module, args, output, key=name):
                counters[key] += 1
            hooks.enter_context(getattr(codec, name).register_forward_hook(count_call))

        generators = [torch.Generator(device=device).manual_seed(seed) for seed in (43, 44)]
        cfm, background = endpoint_loss(model, z, b, [cond], [segment["time_physical_s"][start + 3]],
                                       1, *generators, context_noise=study["context_noise"])
        for name, loss in (("cfm", cfm[0]), ("background", background[0])):
            captured = {}
            with ExitStack() as gradient_hooks:
                for key, parameter in params.items():
                    def record_gradient(gradient, key=key):
                        captured[key] = float(torch.linalg.vector_norm(gradient.detach().float()))
                    gradient_hooks.enter_context(parameter.register_hook(record_gradient))
                model.zero_grad(set_to_none=True)
                loss.backward(retain_graph=name == "cfm")
            norms = {key: captured.get(key) for key in params}
            for key, parameter in params.items():
                if parameter.grad is None:
                    assert norms[key] is None
                else:
                    assert np.isfinite(norms[key]) and norms[key] == float(parameter.grad.float().norm())
            paths[name] = {"loss": float(loss.detach()), "parameter_gradient_l2": norms}

    for group, positive, disconnected in (
        ("cfm", "dynamics.latent_rate.1.weight", "dynamics.background_rate.2.weight"),
        ("background", "dynamics.background_rate.2.weight", "dynamics.latent_rate.1.weight"),
    ):
        norms = paths[group]["parameter_gradient_l2"]
        assert norms[positive] > 0 and norms[disconnected] is None
        assert all(norms[n] > 0 for n in ("dynamics.latent_in.weight", "conditions.projections.0.weight",
                                           "conditions.projections.1.weight", "conditions.projections.2.weight",
                                           "conditions.projections.4.weight", "dynamics.temporal_qkv.weight"))
        assert norms["conditions.projections.3.weight"] == 0
    assert paths["cfm"]["parameter_gradient_l2"]["dynamics.memory_kv.1.weight"] > 0
    assert paths["background"]["parameter_gradient_l2"]["dynamics.memory_kv.1.weight"] is None
    assert counters == {"clip_slot": 4} and not any(clip_requires_grad)
    assert all(not p.requires_grad and p.grad is None for p in codec.parameters())
    return {
        "passed": True, "device": str(device), "optimizer_updates": 0, "model": str(selected),
        "model_sha256": selection["model_sha256"], "codec_sha256": meta["codec_sha256"],
        "source_sha256": source["source_sha256"], "cache_manifest_sha256": meta["cache_manifest_sha256"],
        "probe_script_sha256": sha256_file(Path(__file__)), "case": segment["case_id"],
        "split": segment["split"], "history_solver_steps": steps[start:start + 4], "target_solver_step": issue + 1,
        "latent_grid": list(z.shape[2:]), "supervised_seed": 43, "rollout_seed": 44,
        "context_noise": study["context_noise"],
        "objective": "G52 warm-up endpoint_loss H1 CFM and target background terms in isolation on selected weights; H2 terminal SI and source losses are outside this check.",
        "window_sha256": {k: hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for k, t in (("z", z), ("b", b))},
        "clip_feature_source": "precomputed training prompt stored in checkpoint",
        "clip_output_requires_grad_per_prefix": clip_requires_grad,
        "stage1_forward_calls": {key: counters[key] for key in ("encoder", "decoder", "probe")},
        "stage1_parameter_gradients": sum(p.grad is not None for p in codec.parameters()),
        "action_schedule_present": cond["valid_mask"]["action_schedule"],
        "gradient_units": "L2 norm of each parameter derivative; null means the backward hook never fired",
        "losses": paths,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--issue", type=int, default=100)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(torch.device(args.device), args.issue)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Two backward passes verified; results saved to {args.output}")
