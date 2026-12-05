"""Observe G52 H2 physical and Euler-source supervision on a native training endpoint."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from check_g52_training_hooks import ARCHIVE, RUN
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from score_g43_ensemble import field
from stage1.io.manifest import sha256_file
from train_g45_stop_sigma import TerminalCodec
from train_g48_source_supervision import h2_objective
from train_g52_stage2 import Inputs, physical_target
from verify_candidate_resume import model_state_sha256


def audit(issue):
    device = torch.device("cuda")
    selected = json.loads((RUN / "eval/verification.json").read_text())
    best = RUN / "convergence" / f"epoch{selected['selected_epoch']:04d}" / "forecaster.pt"
    assert sha256_file(best) == selected["model_sha256"]
    model, meta = load_flow_matching(best, device)
    model.train()
    cache = RUN / "cache"
    assert sha256_file(cache / "manifest.json") == meta["cache_manifest_sha256"]
    data = Inputs(cache, device)
    study_path = ARCHIVE / "g30_stage2_training_seeds/study_design.json"
    assert sha256_file(study_path) == meta["study_sha256"]
    study = json.loads(study_path.read_text())
    flags = study["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    raw_codec = _model_from_payload(torch.load(data.codec_path, map_location="cpu", mmap=True,
                                               weights_only=False), device)
    codec = TerminalCodec(raw_codec)
    assert meta["codec_sha256"] == sha256_file(data.codec_path)
    segment = data.segments[0]
    steps = segment["step_indices"]
    start = steps.index(issue) - 3
    assert start >= 0 and steps[start:start + 6] == list(range(issue - 3, issue + 3))
    assert segment["split"] == "train" and segment["case_id"] == "re300k"
    z, b, y, conditions, times = data.batch([(0, start)], physical=True)
    z, b, geometry = z.to(device), b.to(device), data.geometry[:1]
    target = physical_target(y.to(device), b[:, 5], geometry)
    with h5py.File(segment["source_path"], "r") as f:
        reference, native_geometry = field(f, issue + 2)
    np.testing.assert_array_equal(geometry[0].cpu().numpy(), native_geometry)
    errors = (target[0].cpu() - torch.as_tensor(reference)).abs().flatten(1).amax(1).tolist()
    assert max(errors[:3]) < 1e-5 and errors[3] < .02
    frozen_digest = model_state_sha256(codec.state_dict())
    temporal_digest = model_state_sha256(dict(model.named_parameters()))

    def decode(zp, bp):
        return codec.decode(zp, geometry, b=bp, spacing_zyx=data.spacing)["phys_fields"]

    def forward(trace):
        rngs = [torch.Generator(device=device).manual_seed(seed) for seed in (43, 44)]
        return h2_objective(model, z, b, conditions, times, rngs, decode_si=decode,
                            target_si=target, mask=geometry[:, 0], context_noise=study["context_noise"],
                            weight=meta["h2_source_weight"], trace=trace)

    with torch.no_grad():
        reference_base, reference_source, reference_total = forward(False)
    activations = {}
    rates = []
    with ExitStack() as hooks:
        def observe_readout(module, args, out):
            activations.update(readout_norm=args[0], readout_background=args[1], decoded_si=out)
        hooks.enter_context(raw_codec.readout.register_forward_hook(observe_readout))
        def observe_rate(module, args, out):
            rates.append(out)
        hooks.enter_context(model.dynamics.latent_rate.register_forward_hook(observe_rate))
        base, source, total = forward(True)
    for actual, expected in ((base.physical, reference_base.physical), (source, reference_source),
                             (total, reference_total)):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    assert len(rates) == 10
    assert len(base.states) == 2
    for lead, (zp, bp) in enumerate(base.states, 1):
        activations.update({f"h{lead}_z": zp, f"h{lead}_background": bp})
    activations["h2_initial_euler_velocity_head"] = rates[6]  # H1 bridge + four calls, H2 bridge then tau=0
    params = dict(model.named_parameters())
    components = ("dynamics.latent_rate.1.weight", "dynamics.background_rate.2.weight",
                  "dynamics.temporal_qkv.weight")
    rows = {}
    for name, loss in (("physical", base.physical), ("source", source)):
        norms = {}
        with ExitStack() as hooks:
            for key, tensor in {**activations, **{key: params[key] for key in components}}.items():
                def record_gradient(gradient, key=key):
                    derivative = gradient.detach().float()
                    if key.endswith("background"):
                        norms[key] = derivative[0].cpu().tolist()
                    else:
                        norms[key] = float(derivative.norm())
                hooks.enter_context(tensor.register_hook(record_gradient))
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=name == "physical")
        rows[name] = {k: norms.get(k) for k in (*activations, *components)}
        assert all(p.grad is None and not p.requires_grad for p in raw_codec.parameters())
        assert rows[name]["h1_z"] is None and rows[name]["h1_background"] is None
        assert rows[name]["dynamics.latent_rate.1.weight"] > 0 and rows[name]["dynamics.temporal_qkv.weight"] > 0
        assert rows[name]["h2_initial_euler_velocity_head"] > 0
    physical, src = rows["physical"], rows["source"]
    assert all(physical[key] > 0 for key in ("h2_z", "decoded_si", "readout_norm", "dynamics.background_rate.2.weight"))
    assert abs(physical["readout_background"][4]) > 0 and physical["h2_background"][4] == 0
    assert all(abs(physical["h2_background"][i]) > 0 for i in (0, 1, 2, 3, 5))
    assert all(src[k] is None for k in ("h2_z", "h2_background", "decoded_si", "readout_norm",
                                         "readout_background", "dynamics.background_rate.2.weight"))
    assert frozen_digest == model_state_sha256(codec.state_dict())
    assert temporal_digest == model_state_sha256(dict(model.named_parameters()))
    return {
        "passed": True, "optimizer_updates": 0, "device": torch.cuda.get_device_name(), "case": segment["case_id"],
        "source": segment["source_path"], "split": segment["split"], "history_steps": steps[start:start + 4],
        "target_step": issue + 2, "native_target_shape": list(target.shape), "native_roundtrip_abs_max_uvwp": errors,
        "model_sha256": selected["model_sha256"], "codec_sha256": meta["codec_sha256"],
        "script_sha256": sha256_file(Path(__file__)), "frozen_codec_and_forecaster_unchanged": True,
        "objective": "G52 h2_objective arm B_source and TerminalCodec; gradient passes isolate the unweighted terminal physical and additional source loss terms.",
        "source_weight_in_training": meta["h2_source_weight"], "context_noise": study["context_noise"],
        "source_seeds": [43, 44], "max_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "loss": {"physical": base.physical.item(), "source": source.item(), "combined_training_loss": total.item()},
        "production_no_trace_losses_match": True, "codec_parameter_gradient_count": 0,
        "gradient_format": "L2 norms except signed gradients for six background coordinates in u,v,w,p,sigma_uvw,sigma_p order; null means hook not fired.",
        "gradients": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ARCHIVE / "v132_hook_audit_20261204/physical.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.issue)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"H2 native physical and source supervision verified. Results saved to {args.output}.")
