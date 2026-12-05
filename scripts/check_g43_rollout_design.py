"""Verify the paired Stage 2 rollout loss and cross-step gradients on one registered training batch."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.train_g21_stage2 import endpoint_loss
from scripts.verify_candidate_resume import model_state_sha256

from flow3d.data.adapters import _grid_spacing
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import (
    convert_h5_6channel_to_field_and_geometry,
    denormalize_star_to_si,
)
from flow3d.training.flow_matching import load_flow_matching
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file

PROJECT = _PROJECT_ROOT
BATCH = (
    340  # Original 1-based batch containing both training ancestors and four admissible future frames.
)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    posix = path.as_posix()
    archive_root = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model"))
    data_root = Path(os.environ.get("FLOW3D_DATASET_DIR", PROJECT / "datasets/world_model"))
    if posix == "artifacts/model":
        return archive_root
    if posix.startswith("artifacts/model/"):
        return archive_root / posix.removeprefix("artifacts/model/")
    if posix == "datasets/world_model":
        return data_root
    if posix.startswith("datasets/world_model/"):
        return data_root / posix.removeprefix("datasets/world_model/")
    return PROJECT / path


def check_sources(cfg):
    required = (
        "forecaster",
        "optimizer",
        "codec",
        "pressure_head",
        "schedule",
        "segments",
        "train_latents",
        "re300k_frames_manifest",
        "re3m_full_h5",
        "re300k_attributes_h5",
    )
    paths = {k: resolve_repo_path(cfg["sources"][k]["path"]) for k in required}
    for k, path in paths.items():
        actual = sha256_file(path)
        if actual != cfg["sources"][k]["sha256"]:
            raise ValueError(f"{k} source hash mismatch: {path}")
    return paths


def read_training_batch(paths, cfg, cache, codec, device):
    schedule = read(paths["schedule"])
    phase = cfg["schedule"]["phase1"]
    assert phase["first_archive_batch_1based"] <= BATCH <= phase["last_archive_batch_1based"]
    assert BATCH not in phase["omitted_archive_batches_1based"]
    batch = schedule["batches"][BATCH - 1]
    segments = read(paths["segments"])
    raw_meta = read(paths["re300k_frames_manifest"])["segments"]
    assert sorted(item[0] for item in batch) == [0, 2] and schedule["blind_used"] is False
    assert cache["source_sha256"] == cfg["sources"]["re3m_full_h5"]["sha256"]
    assert cache["segments_sha256"] == cfg["sources"]["segments"]["sha256"]
    z_batches, b_batches, geometries, conditions, times, spacings, receipt = [], [], [], [], [], [], []
    targets = {2: [], 4: []}
    with ExitStack() as stack, torch.no_grad():
        re3m = stack.enter_context(h5py.File(paths["re3m_full_h5"], "r"))
        re300k = stack.enter_context(h5py.File(paths["re300k_attributes_h5"], "r"))
        for slot, start, issue in batch:
            segment = segments[slot]
            native = segment["step_indices"][start : start + 8]
            assert segment["split"] == "train" and native == list(range(issue - 3, issue + 5))
            cond = segment["conditions"]
            case = raw_meta[slot]
            file = re3m if slot == 2 else re300k
            expected_re = 3000000 if slot == 2 else 300000
            assert (
                round(cond["reynolds_number"]) == expected_re
                and case["ancestor_id"] == segment["ancestor_id"]
            )
            sf = (
                float(file.attrs["u0_m_s"]),
                float(file.attrs["density_kg_m3"]),
                float(file.attrs.get("p_inf_pa", 0.0)),
            )
            assert np.allclose(sf[:2], [cond["u0_m_s"], cond["density_kg_m3"]])
            spacing = (
                np.asarray(_grid_spacing(file, file["flow_fields"].shape, cond["diameter_m"]))
                / cond["diameter_m"]
            )
            np.testing.assert_allclose(spacing, case["spacing_star"], rtol=1e-7)
            arrays = cache["files"][slot]
            assert arrays["slot"] == slot and arrays["codec"] == cfg["sources"]["codec"]["sha256"]
            assert (
                sha256_file(arrays["z"]) == arrays["sha256"]
                and sha256_file(arrays["b"]) == arrays["b_sha256"]
            )
            z = np.load(arrays["z"], mmap_mode="r")[start : start + 8].copy()
            b = np.load(arrays["b"], mmap_mode="r")[start : start + 8].copy()
            folder = Path(arrays["b"]).parent
            geometry = np.load(folder / "geometry.npy")
            normalized = np.load(folder / "fields.npy", mmap_mode="r")
            geo_device = torch.from_numpy(geometry[None]).to(device)
            hashes = {}
            for k, step in enumerate(native):
                t = segment["time_physical_s"][start + k]
                if slot == 2:
                    assert (
                        int(file["step_indices"][step - 1]) == step
                        and float(file["time_physical_s"][step - 1]) == t
                    )
                    raw = file["flow_fields"][step - 1]
                else:
                    row = case["frames"][start + k]
                    assert row["step"] == step and row["time_s"] == t
                    raw = np.load(paths["re300k_frames_manifest"].parent / row["relpath"])
                    assert digest(raw) == row["raw_six_sha256"]
                star, geo = convert_h5_6channel_to_field_and_geometry(raw, sdf_clip=8.0)
                assert np.array_equal(geometry, geo)
                si = denormalize_star_to_si(star, *sf)
                x, stats = Flow3DNormalizer().normalize_frame(si, geo[0])
                np.testing.assert_array_equal(b[k], stats.as_array())
                np.testing.assert_array_equal(normalized[start + k], x)
                encoded = codec.encode(torch.from_numpy(x[None]).to(device), geo_device)[0]
                np.testing.assert_array_equal(encoded.float().cpu().numpy(), z[k])
                if step - issue in targets:
                    si[:, geo[0] < 0.5] = 0.0
                    targets[step - issue].append(si)
                hashes[step] = digest(raw)
            z_batches.append(z)
            b_batches.append(b)
            geometries.append(geometry)
            times.append(segment["time_physical_s"][start + 3])
            conditions.append(cond)
            spacings.append(spacing)
            receipt.append(
                {
                    "re": expected_re,
                    "ancestor": segment["ancestor_id"],
                    "slot": slot,
                    "issue": issue,
                    "steps": native,
                    "raw_six_channel_sha256": hashes,
                    "geometry_sha256": digest(geometry),
                    "z_file_sha256": arrays["sha256"],
                    "b_file_sha256": arrays["b_sha256"],
                    "calibrated_codec_reencoding_exact_frames": len(native),
                }
            )
    np.testing.assert_array_equal(spacings[0], spacings[1])

    def upload(data):
        return torch.from_numpy(np.stack(data)).to(device)

    return (
        upload(z_batches),
        upload(b_batches),
        conditions,
        times,
        upload(geometries),
        spacings[0].tolist(),
        {h: upload(x) for h, x in targets.items()},
        receipt,
    )


def relative_gradient_difference(actual, reference):
    assert actual.keys() == reference.keys()
    squared_difference = sum(
        (g.double() - reference[name].double()).square().sum().item() for name, g in actual.items()
    )
    squared_reference = sum(g.double().square().sum().item() for g in reference.values())
    return (squared_difference / squared_reference) ** 0.5


def run(cfg_path):
    config_bytes = cfg_path.read_bytes()
    config_sha = sha256(config_bytes).hexdigest()
    cfg = yaml.safe_load(config_bytes)
    objective_path = PROJECT / "src/flow3d/training/rollout_objective.py"
    code_hashes = (sha256_file(__file__), sha256_file(objective_path))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    paths = check_sources(cfg)
    history = read(paths["forecaster"].with_name("training_summary.json"))
    assert history["checkpoint_sha256"] == cfg["sources"]["forecaster"]["sha256"]
    assert history["optimizer_sha256"] == cfg["sources"]["optimizer"]["sha256"]
    assert history["objective_sha256"] == sha256_file(Path(__file__).with_name("train_g21_stage2.py"))
    meta = history["metadata"]
    assert meta["optimizer_updates"] == 270 and meta["training_secant"] and meta["ode_steps"] == 4
    assert (meta["schedule_sha256"], meta["codec_sha256"], meta["cache_manifest_sha256"]) == tuple(
        cfg["sources"][k]["sha256"] for k in ("schedule", "codec", "train_latents")
    )
    archive = paths["forecaster"].parents[4]
    clip = archive / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == meta["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    device = torch.device("cuda:0")
    assert torch.cuda.is_bf16_supported()
    precision = read(archive / "g30_stage2_training_seeds/study_design.json")["codec_precision"]
    assert torch.__version__ == precision["torch"]
    torch.backends.cuda.matmul.allow_tf32 = precision["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = precision["cudnn_tf32"]
    torch.backends.cudnn.deterministic = precision["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = precision["cudnn_benchmark"]
    torch.set_num_threads(16)
    model, loaded = load_flow_matching(paths["forecaster"], device)
    assert loaded == meta
    model.train()
    optimizer_state = torch.load(paths["optimizer"], map_location="cpu", weights_only=True)["state"]
    assert len(optimizer_state) == len(list(model.parameters())) and all(
        state["step"].item() == 270
        and torch.isfinite(state["exp_avg"]).all()
        and torch.isfinite(state["exp_avg_sq"]).all()
        for state in optimizer_state.values()
    )
    model_hash = model_state_sha256(dict(model.named_parameters()))
    assert model_hash == history["final_parameter_sha256"]
    codec_payload = CheckpointManager(paths["codec"].parent).verify_checkpoint(
        paths["codec"], expected_sha256=cfg["sources"]["codec"]["sha256"]
    )
    codec = _model_from_payload(codec_payload, device)
    pressure = torch.load(paths["pressure_head"], map_location="cpu", weights_only=True)
    codec.head.p_proj.load_state_dict(pressure, strict=True)
    codec_state = model_state_sha256(codec.state_dict())
    assert all(not p.requires_grad for p in codec.parameters())
    cache = read(paths["train_latents"])
    z, b, conditions, times, geo, spacing, targets, origins = read_training_batch(
        paths, cfg, cache, codec, device
    )

    def generators():
        seed = meta["training_seed"] + 1 + 2 * (BATCH - 1)
        return tuple(torch.Generator(device=device).manual_seed(s) for s in (seed, seed + 1))

    # These are physical SI fields. No future field, scale, geometry change or target b enters free integration.
    def decode(zz, bb):
        return codec.decode(zz, geo, b=bb, spacing_zyx=spacing)["phys_fields"]

    def grad_snapshot():
        return {
            name: p.grad.detach().cpu().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }

    # Native CUDA attention backward is nondeterministic. Isolate mathematical equivalence with
    # deterministic kernels, then measure the deployed training path under its registered flags.
    torch.use_deterministic_algorithms(True)
    vec, bg = endpoint_loss(model, z, b, conditions, times, 2, *generators())
    (vec.mean() + bg.mean()).backward()
    ref_v, ref_b, ref_grads = vec.detach(), bg.detach(), grad_snapshot()
    model.zero_grad(set_to_none=True)
    del vec, bg
    a = rollout_objective(model, z, b, conditions, times, 2, *generators(), arm="A", trace=False)
    assert torch.equal(a.cfm, ref_v) and torch.equal(a.background, ref_b)
    a.total.backward()
    actual = grad_snapshot()
    assert actual.keys() == ref_grads.keys()
    for name, g in actual.items():
        torch.testing.assert_close(g, ref_grads[name], rtol=0, atol=0, msg=f"old vs A gradient {name}")
    matched_count = len(actual)
    del a, actual
    model.zero_grad(set_to_none=True)
    torch.use_deterministic_algorithms(False)
    vec, bg = endpoint_loss(model, z, b, conditions, times, 2, *generators())
    (vec.mean() + bg.mean()).backward()
    ref_v, ref_b, ref_grads = vec.detach(), bg.detach(), grad_snapshot()
    model.zero_grad(set_to_none=True)
    del vec, bg
    vec, bg = endpoint_loss(model, z, b, conditions, times, 2, *generators())
    assert torch.equal(vec, ref_v) and torch.equal(bg, ref_b)
    (vec.mean() + bg.mean()).backward()
    native_repeat_delta = relative_gradient_difference(grad_snapshot(), ref_grads)
    assert native_repeat_delta < 1e-3
    model.zero_grad(set_to_none=True)
    del vec, bg
    rows = []
    reference = {}
    for h, arm in ((2, "A"), (2, "B"), (2, "C"), (4, "C")):
        torch.cuda.reset_peak_memory_stats(device)
        clocks, query_times, calls = [], [], []

        def observe_clock(_module, inputs, _out, records=clocks):
            records.append(inputs[0].detach().cpu())

        def observe_query(_module, _inputs, kwargs, records=query_times):
            records.append(list(kwargs["target_times_s"]))

        def count_velocity(_module, _inputs, _out, records=calls):
            records.append(1)

        with (
            model.history_clock.register_forward_hook(observe_clock),
            model.conditions.register_forward_pre_hook(observe_query, with_kwargs=True),
            model.flow_time.register_forward_hook(count_velocity),
        ):
            r = rollout_objective(
                model,
                z,
                b,
                conditions,
                times,
                h,
                *generators(),
                arm=arm,
                trace=True,
                decode_si=decode,
                target_si=targets[h],
                fluid_mask=geo[:, 0],
            )
        assert len(calls) == 4 * h + 2 and len(clocks) == h and len(query_times) == 4 * h
        for lead in range(1, h + 1):
            expected = np.array([[t + lead * c["dt_phys_s"] for t, c in zip(times, conditions)]] * 4)
            np.testing.assert_allclose(query_times[(lead - 1) * 4 : lead * 4], expected, rtol=1e-10)
            offset = min(lead, 2)
            torch.testing.assert_close(
                clocks[lead - 1][:, :, 0],
                torch.tensor([c["dt_ctu"] for c in conditions])[:, None]
                * torch.arange(offset - 4, offset),
                rtol=0,
                atol=0,
            )
        row = {
            "arm": arm,
            "K": h,
            "cfm": r.cfm.detach().tolist(),
            "background": r.background.detach().tolist(),
            "terminal_velocity_mse": r.velocity_mse.item(),
            "terminal_pressure_mse": r.pressure_mse.item(),
            "physical": r.physical.item(),
            "total": r.total.item(),
            "euler_nfe": len(calls) - 2,
            "bridge_nfe": 2,
            "external_clock_verified": True,
            "internal_clock_cap_verified": True,
        }
        signatures = [digest(x.detach().cpu().numpy()) for pair in r.states for x in pair]
        row["pre_fifo_state_sha256"] = signatures
        if arm in {"B", "C"}:
            grads = torch.autograd.grad(
                r.physical, (*r.states[0], *r.states[-1]), allow_unused=True, retain_graph=True
            )
            assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads[2:])
            row["terminal_si_gradient_to_terminal_z_b"] = [g.norm().item() for g in grads[2:]]
            row["terminal_si_gradient_to_first_z_b"] = [
                g.norm().item() if g is not None else None for g in grads[:2]
            ]
            if arm == "B":
                assert grads[:2] == (None, None)
            else:
                assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads)
            del grads
        r.total.backward()
        if h == 2:
            assert torch.equal(r.cfm, ref_v) and torch.equal(r.background, ref_b)
            if arm == "A":
                actual = grad_snapshot()
                assert actual.keys() == ref_grads.keys()
                row["native_legacy_self_repeat_relative_l2_grad_delta"] = native_repeat_delta
                row["native_legacy_relative_l2_grad_delta"] = relative_gradient_difference(
                    actual, ref_grads
                )
                assert row["native_legacy_relative_l2_grad_delta"] < 1e-3
                row["deterministic_kernel_legacy_gradients_bitwise_identical"] = matched_count
                reference.update(states=signatures)
            else:
                assert reference["states"] == signatures
                if arm == "B":
                    reference["physical"] = r.physical.item()
                else:
                    assert reference["physical"] == r.physical.item()
        train_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), error_if_nonfinite=True
        )
        assert train_grad_norm > 0 and all(p.grad is None for p in codec.parameters())
        row.update(
            train_gradient_norm=float(train_grad_norm),
            frozen_codec_gradients=0,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        )
        rows.append(row)
        print(f"{arm}/K{h} checked, peak {row['peak_allocated_gib']:.3f} GiB", flush=True)
        model.zero_grad(set_to_none=True)
        del r
    assert model_state_sha256(dict(model.named_parameters())) == model_hash
    assert model_state_sha256(codec.state_dict()) == codec_state
    assert sha256_file(cfg_path) == config_sha and code_hashes == (
        sha256_file(__file__),
        sha256_file(objective_path),
    )
    return {
        "config_sha256": config_sha,
        "config": str(cfg_path),
        "source_bindings": cfg["sources"],
        "forecaster_parameters_sha256_before_and_after": model_hash,
        "calibrated_codec_state_sha256_before_and_after": codec_state,
        "archive_batch_1based": BATCH,
        "batch_size": len(origins),
        "history_length": 4,
        "origins": origins,
        "hardware": torch.cuda.get_device_name(device),
        "precision": precision,
        "optimizer_updates": 0,
        "blind_used": False,
        "arms": rows,
        "script_sha256": sha256_file(__file__),
        "objective_sha256": code_hashes[1],
        "optimizer_state_slots_verified": len(optimizer_state),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=PROJECT / "configs/flow3d/g43_rollout_design.yaml")
    default_output = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model")) / "g43_rollout_design/preflight.json"
    p.add_argument("--output", type=Path, default=default_output)
    args = p.parse_args()
    result = run(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(args.output)
