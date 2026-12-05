"""Trace the registered G51/G52 network on two real four-frame development starts."""

import os
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

import evaluate_g52_stage2 as g52
from flow3d.cli.predict_from_history import encode_history, load_encoder
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.physics.torch_operators import torch_curl_h
from flow3d.training.flow_matching import load_flow_matching
from g52_temporal_hooks import run_temporal
from stage1.io.checkpoint import sha256_file


def load_pair():
    manifest_path = g52.RUN / "cache/manifest.json"
    manifest = g52.native.read(manifest_path)
    verification = g52.native.read(g52.RUN / "eval/verification.json")
    checkpoint = g52.RUN / "convergence" / f"epoch{verification['selected_epoch']:04d}" / "forecaster.pt"
    codec_path = Path(manifest["codec_path"])
    clip = g52.ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == manifest["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    flags = manifest["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    model, meta = load_flow_matching(checkpoint, g52.DEVICE)
    assert sha256_file(checkpoint) == verification["model_sha256"]
    assert sha256_file(codec_path) == meta["codec_sha256"] == manifest["codec_sha256"]
    assert sha256_file(manifest_path) == meta["cache_manifest_sha256"]
    payload = torch.load(codec_path, map_location="cpu", mmap=True, weights_only=False)
    codec = _model_from_payload(payload, g52.DEVICE).eval().requires_grad_(False)
    # This checks the published prediction entry's loader separately from the research runner.
    try:
        load_encoder(manifest_path, meta["cache_manifest_sha256"], "cpu")
    except (KeyError, ValueError) as exc:
        cli_status = {"loaded": False, "exception": type(exc).__name__, "message": str(exc)}
    else:
        cli_status = {"loaded": True}
    identity = {"forecaster": str(checkpoint), "forecaster_sha256": verification["model_sha256"],
                "codec": str(codec_path), "codec_sha256": meta["codec_sha256"],
                "cache_manifest_sha256": meta["cache_manifest_sha256"], "clip_sha256": sha256_file(clip),
                "loaded_clock_cap": model.history_clock_cap, "registered_clock_cap": meta["history_clock_cap"],
                "generic_cli_loader": cli_status}
    return codec, payload["contract"], model.requires_grad_(False), identity


def describe(output):
    if isinstance(output, dict):
        return {k: list(v.shape) for k, v in output.items() if torch.is_tensor(v)}
    return list(output.shape)


def register_spatial_hooks(codec, stack, events):
    names = ("encoder.stem_conv", "encoder.down1", "encoder.down2", "encoder.down3",
             "spatial_transformer.blocks.0", "latent_norm", "decoder.up1", "decoder.up2",
             "decoder.up3", "head.a_proj", "head.p_proj", "head", "readout", "probe")

    def record(name):
        def hook(module, args, output):
            events.append({"module": name, "input": list(args[0].shape), "output": describe(output)})
        return hook

    for name in names:
        stack.callback(codec.get_submodule(name).register_forward_hook(record(name)).remove)


def check_readouts(codec, z, b, geo, spacing, normalizer):
    probe = codec.probe(z)
    result = codec.decode(z, geo, b=b, spacing_zyx=spacing)
    mask = geo[:, :1] > .5
    vector_potential = result["head_aux"]["vector_potential"]
    curl = torch_curl_h(vector_potential, spacing, mask=None, edge_order1=codec.head.edge_order1)
    torch.testing.assert_close(torch.where(mask, curl, 0.), result["norm_fields"][:, :3], rtol=0, atol=0)
    scale = b[:, [4, 4, 4, 5], None, None, None]
    recovered = result["norm_fields"].float() * scale + b[:, :4, None, None, None]
    expected = torch.where(mask, recovered, 0.)
    torch.testing.assert_close(expected, result["phys_fields"], rtol=0, atol=0)
    assert torch.isfinite(expected).all() and probe["enstrophy_tilde"].numel() == 1
    assert probe["log_spectrum_tilde"].numel() == 16 and all(torch.isfinite(v).all() for v in probe.values())
    decoded_b = normalizer.fit_frame(expected[0].cpu().numpy(), geo[0, 0].cpu().numpy()).as_array()
    return {"decoded_si_shape": list(expected.shape), "vector_potential_shape": list(vector_potential.shape),
            "masked_curl_exact": True, "si_from_predicted_b_exact": True,
            "predicted_b": b[0].tolist(), "b_recomputed_from_si": decoded_b.tolist(),
            "probe": {k: v.flatten().tolist() for k, v in probe.items()}}


def check_loaded_clock(model, hz, hb, cond, issue_time, seed, registered):
    """Compare the saved network's native sampler to the archived runner, given the same observations."""
    clocks = []
    with model.history_clock.register_forward_pre_hook(lambda _, args: clocks.append(args[0].flatten().tolist())):
        z, b = model.rollout_member(hz[0], hb[0], cond, issue_time, 3, seed=seed)
    assert len(clocks) == 3
    differences = {}
    for h in (1, 2, 3):
        zr, br = registered[h]
        differences[str(h)] = {"z_max_abs": float((z[h-1] - zr[0]).abs().max()),
                               "b_max_abs": float((b[h-1] - br[0]).abs().max()),
                               "observed_clock_ctu": clocks[h-1]}
    return differences


@torch.inference_mode()
def check_case(codec, contract, model, case, issue, horizon, seed):
    binding = g52.development_binding(case)
    with h5py.File(g52.DATA / f"{case}_wm_full_trajectory.h5", "r") as src:
        frames, geometry, issue_time = g52.history_at(src, case, issue)
    archived = g52.native.read(g52.RUN / "eval" / case / f"issue{issue}.json")
    assert archived["history_sha256"] == [g52.native.digest(x) for x in frames]
    segment = {"fields": frames, "geometry": geometry}
    geo = torch.as_tensor(geometry[None], device=g52.DEVICE)
    events = []
    with ExitStack() as hooks:
        register_spatial_hooks(codec, hooks, events)
        encode_history(codec, contract, segment, g52.DEVICE)
        hz = segment["z_clean"][None]
        hb = torch.as_tensor(segment["b"][None], device=g52.DEVICE)
        assert tuple(hz.shape) == (1, 4, 256, 8, 12, 24) and tuple(hb.shape) == (1, 4, 6)
        assert codec.latent_norm.mode == "affine_free_rmsnorm" and not list(codec.latent_norm.parameters())
        assert codec.head.phi_proj is None and codec.head.mean_head is None
        enc_events = events.copy()
        assert [e["module"] for e in enc_events] == [
            "encoder.stem_conv", "encoder.down1", "encoder.down2", "encoder.down3",
            "spatial_transformer.blocks.0", "latent_norm"] * 4
        assert enc_events[0]["input"] == [1, 6, 64, 96, 192]
        assert enc_events[4]["input"] == [1, 2304, 256]
        temporal, ends = run_temporal(model, hz, hb, binding["conditions"], issue_time, horizon, seed)
        normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
        readouts = {str(h): check_readouts(codec, z, b, geo, binding["spacing_star"], normalizer)
                    for h, (z, b) in ends.items()}
        dec_events = events[len(enc_events):]
        assert [e["module"] for e in dec_events] == [
            "probe", "decoder.up1", "decoder.up2", "decoder.up3", "head.a_proj",
            "head.p_proj", "head", "readout"] * len(ends)

    # Rerun the identical production sampler with all our observers removed.
    for h, z, b in g52.native.rollout(model, hz, hb, binding["conditions"], issue_time, horizon, seed):
        if h in ends:
            for observed, plain in zip(ends[h], (z, b), strict=True):
                torch.testing.assert_close(observed, plain, rtol=0, atol=0)
    clock = check_loaded_clock(model, hz, hb, binding["conditions"], issue_time, seed, ends)
    replay = None
    if horizon == 100:
        slot = archived["seeds"].index(seed)
        evidence = archived["rollout_evidence"]
        digest = g52.native.digest(ends[100][0][0].cpu().numpy())
        np.testing.assert_array_equal(ends[100][1][0].cpu().numpy(), evidence["h100_b_by_member"][slot])
        assert digest == evidence["h100_z_sha256"][slot]
        replay = {"h100_z_sha256": digest, "h100_b_exact": True}
    return {"issue": issue, "history_steps": archived["history_steps"], "history_sha256": archived["history_sha256"],
            "action_schedule_present": bool(binding["conditions"]["action_schedule"]),
            "observed_spatial_calls": dict(Counter(e["module"] for e in events)),
            "first_encode_shapes": enc_events[:6], "first_readout_shapes": dec_events[:8],
            "temporal": temporal, "readouts": readouts, "without_hooks_bitwise_match_leads": sorted(ends),
            "loaded_network_vs_registered": clock, "comparison_with_published_member": replay}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, choices=(3, 100), default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    codec, contract, model, identity = load_pair()
    cases = {case: check_case(codec, contract, model, case, g52.FINAL[case][0], args.horizon, 9100)
             for case in g52.FINAL}
    g52.native.save(args.output, {"identity": identity, "cases": cases, "device": torch.cuda.get_device_name(),
                                 "seed": 9100, "optimizer_updates": 0, "blind_used": False})


if __name__ == "__main__":
    main()
