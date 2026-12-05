"""Trace G55 joint's optional dynamics branches on a real, full-grid development history."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
import json
import os
from pathlib import Path

import h5py
import torch

import evaluate_g52_stage2 as panel
import evaluate_stage2_improvements as native


@torch.inference_mode()
def audit(output):
    root = Path("/root/autodl-tmp/model/g55_end_to_end/joint")
    trained = native.read_json(root / "completed.json")
    codec_digest = native.sha256_file(root / "codec.pt")
    forecaster_digest = native.sha256_file(root / "forecaster.pt")
    assert codec_digest == trained["codec_sha256"] and forecaster_digest == trained["forecaster_sha256"]
    manifest = native.read_json(native.DEFAULT_CACHE / "manifest.json")
    assert native.sha256_file(native.DEFAULT_CLIP) == manifest["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(native.DEFAULT_CLIP)
    native.apply_precision_flags(manifest)
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    dev = torch.device("cuda")
    codec, contract = native._load_stage1_codec(root / "codec.pt", dev)
    model, meta = native.load_flow_matching(root / "forecaster.pt", dev)
    assert meta["codec_sha256"] == codec_digest
    assert model.streamwise_conv and model.b_conditioned_delta and model.anti_shortcut
    assert model.history_clock_cap == 2 and model.ode_steps == 4 and not model.training

    case, issue = "re40k", 752
    binding = panel.development_binding(case)
    with h5py.File(native.DEFAULT_DATA / f"{case}_wm_full_trajectory.h5") as source:
        frames, geom, origin_s = panel.history_at(source, case, issue)
    source_digests = [panel.native.digest(f) for f in frames]
    segment = {"fields": frames, "geometry": geom, "spacing_star": binding["spacing_star"]}
    native.encode_history(codec, contract, segment, dev)
    hz = segment["z_clean"]
    hb = torch.as_tensor(segment["b"], device=dev, dtype=torch.float32)
    cond = binding["conditions"]
    seeds = native.MEMBER_SEEDS[:2]
    horizon = 100
    all_leads = list(range(1, horizon + 1))
    args = (model, hz, hb, cond, origin_s, all_leads, seeds, dev)
    baseline = native.rollout_batched_members(*args, clock_cap=False)

    calls = Counter()
    sample_leads = {1, 2, 3, 100}
    observed = {}
    delta_above_bias = []
    current = {}
    z_fifo = deque(hz.unsqueeze(0).expand(len(seeds), *hz.shape).unbind(1), maxlen=4)
    b_fifo = deque(hb.unsqueeze(0).expand(len(seeds), *hb.shape).unbind(1), maxlen=4)
    lead = 0

    def conditions_hook(module, args, kwargs, out):
        nonlocal lead
        _, z, b = args
        length = z.shape[1]
        if length == 1:
            if lead:
                next_z, next_b = baseline[lead]
                z_fifo.append(next_z)
                b_fifo.append(next_b)
            lead += 1
        assert kwargs["origin_times_s"] == [origin_s] * len(seeds)
        assert kwargs["target_times_s"] == [origin_s + lead * cond["dt_phys_s"]] * len(seeds)
        assert length == calls["causal_prefix"] % 4 + 1
        if length == 4:
            assert torch.equal(z, torch.stack(tuple(z_fifo), dim=1))
            assert torch.equal(b, torch.stack(tuple(b_fifo), dim=1))
            current["delta_b"] = model.dynamics.compute_delta_b_norm(b, baseline[lead][1])
            calls["verified_history"] += 1
        calls["causal_prefix"] += 1

    def clock_hook(module, args, out):
        effective = min(lead, 2)
        values = args[0][..., 0]
        expected = values.new_tensor(cond["dt_ctu"]) * torch.arange(effective - 4, effective, device=dev)
        assert torch.equal(values, expected.expand_as(values))
        calls["clock"] += 1
        if lead in sample_leads:
            observed[str(lead)] = {"history_clock_ctu": values[0].tolist()}

    def stream_hook(module, args, out):
        assert tuple(out.shape) == (len(seeds) * 4, model.width, *hz.shape[-3:])
        calls["streamwise_pointwise"] += 1
        norm = out.float().norm()
        assert torch.isfinite(norm) and norm > 0
        if lead in sample_leads:
            observed[str(lead)]["streamwise_residual_rms"] = (norm / out.numel()**0.5).item()

    def delta_hook(module, args, out):
        assert torch.equal(args[0], current["delta_b"].to(args[0].dtype))
        assert tuple(out.shape) == (len(seeds), model.width)
        norm = out.float().norm()
        assert torch.isfinite(norm) and norm > 0
        calls["b_conditioned_delta"] += 1
        # Compare in the output dtype. A nonzero bias alone can give a nonzero norm.
        deviation = (out - module.bias.to(out.dtype)[None]).abs().amax()
        delta_above_bias.append(deviation.item())
        if lead in sample_leads:
            observed[str(lead)]["projected_delta_b_rms"] = (norm / out.numel()**0.5).item()
            observed[str(lead)]["normalized_delta_b_absmax"] = args[0].abs().amax().item()

    modules = [(model.conditions, conditions_hook), (model.history_clock, clock_hook),
               (model.dynamics.stream_pw, stream_hook), (model.dynamics.delta_b_proj, delta_hook)]
    original_hooks = [tuple(m._forward_hooks) for m, _ in modules]
    with ExitStack() as stack:
        for m, hook in modules:
            handle = m.register_forward_hook(hook, with_kwargs=(m is model.conditions))
            stack.callback(handle.remove)
        result = native.rollout_batched_members(*args, clock_cap=False)
    assert [tuple(m._forward_hooks) for m, _ in modules] == original_hooks
    assert calls == dict(verified_history=100, causal_prefix=400, clock=100, streamwise_pointwise=100,
                         b_conditioned_delta=400)
    assert all(v > 0 for v in delta_above_bias), "Real G55 background changes rounded to the projection bias"
    for h, (z, b) in result.items():
        assert torch.equal(z, baseline[h][0]) and torch.equal(b, baseline[h][1]), f"hook output differs at H{h}"
    receipt = {
        "model": "G55 joint", "codec_sha256": codec_digest, "forecaster_sha256": forecaster_digest,
        "case": case, "history_steps": list(range(issue-3, issue+1)), "input_frame_sha256": source_digests,
        "member_seeds": seeds, "horizon": horizon, "calls_per_batched_rollout": dict(calls),
        "positive_nonzero_stream_residual_every_step": True, "delta_b_input_matches_predicted_change_every_euler": True,
        "h2_clock_verified_to_final_lead": True, "compared_fifo_transitions_per_member": 99,
        "delta_b_projection_calls_differing_from_bias_at_native_precision": sum(v > 0 for v in delta_above_bias),
        "delta_b_projection_max_absolute_difference_from_bias": max(delta_above_bias),
        "per_member_z_b_bitwise_equal_to_unhooked_leads": all_leads, "original_hooks_restored": True,
        "samples": observed, "data_scope": "issued four-frame CFD history; no future target read",
        "device": torch.cuda.get_device_name(dev), "source_sha256": native.sha256_file(__file__),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    native.write_json(output, receipt)
    print(json.dumps({"path": str(output), "calls": dict(calls), "seeds": seeds, "samples": observed}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args().output)
