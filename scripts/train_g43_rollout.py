"""Run the registered G43 paired FM fine-tuning arms, restoring the matching AdamW state."""

import argparse
import fcntl
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import PROJECT, check_sources, digest, read
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.verify_candidate_resume import model_state_sha256


def checked_schedule(cfg, paths, phase, segments):
    spec = cfg["schedule"][phase]
    source = read(paths["schedule"])
    assert not source["blind_used"] and source["seed"] == cfg["fine_tuning"]["seed"]
    numbers, batches = [], []
    for number in range(spec["first_archive_batch_1based"], spec["last_archive_batch_1based"] + 1):
        batch = source["batches"][number - 1]
        if all(segments[s]["step_indices"][i:i + 8] == list(range(t - 3, t + 5)) for s, i, t in batch):
            numbers.append(number)
            batches.append(batch)
        else:
            assert number in spec["omitted_archive_batches_1based"]
    assert len(batches) == spec["updates"] and all(len(b) == cfg["fine_tuning"]["global_batch"] for b in batches)
    assert sha256_json(batches) == spec["batch_digest"]
    assert len({(s, i) for b in batches for s, i, _ in b}) == spec["distinct_origins"]
    return numbers, batches


class TrainingInputs:
    def __init__(self, cfg, paths, stack, device):
        self.paths = paths
        self.segments = read(paths["segments"])
        manifest = read(paths["train_latents"])
        assert manifest["segments_sha256"] == cfg["sources"]["segments"]["sha256"]
        assert manifest["source_sha256"] == cfg["sources"]["re3m_full_h5"]["sha256"]
        assert manifest["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
        assert all(s["split"] == "train" for s in self.segments)
        assert [round(s["conditions"]["reynolds_number"]) for s in self.segments] == [300000, 300000, 3000000]
        self.raw = read(paths["re300k_frames_manifest"])["segments"]
        self.files = [stack.enter_context(h5py.File(paths[key], "r")) for key in ("re300k_attributes_h5", "re3m_full_h5")]
        self.z, self.b, self.geometry = [], [], []
        for slot, (s, arrays) in enumerate(zip(self.segments, manifest["files"], strict=True)):
            raw = self.raw[slot]
            if slot < 2:
                assert [r["step"] for r in raw["frames"]] == s["step_indices"]
                np.testing.assert_array_equal([r["time_s"] for r in raw["frames"]], s["time_physical_s"])
            else:
                np.testing.assert_array_equal(self.files[1]["step_indices"][:], s["step_indices"])
                np.testing.assert_array_equal(self.files[1]["time_physical_s"][:], s["time_physical_s"])
            assert raw["ancestor_id"] == s["ancestor_id"] and arrays["slot"] == slot
            assert arrays["codec"] == manifest["codec_sha256"]
            for k, hashed, target in (("z", "sha256", self.z), ("b", "b_sha256", self.b)):
                assert sha256_file(arrays[k]) == arrays[hashed]
                arr = np.load(arrays[k], mmap_mode="r")
                assert len(arr) == arrays["frames"] == len(s["step_indices"])
                target.append(arr)
            self.geometry.append(np.load(Path(arrays["b"]).with_name("geometry.npy")))
        np.testing.assert_array_equal(self.raw[0]["spacing_star"], self.raw[1]["spacing_star"])
        np.testing.assert_array_equal(self.raw[0]["spacing_star"], self.raw[2]["spacing_star"])
        self.spacing = self.raw[0]["spacing_star"]
        self.geo_device = torch.from_numpy(np.stack(self.geometry)).to(device)
        # Both physical arms request the identical endpoints. Reuse exact native SI targets in RAM.
        self.target = lru_cache(maxsize=540)(self._target)

    def _target(self, slot, index):
        segment = self.segments[slot]
        step = segment["step_indices"][index]
        t = segment["time_physical_s"][index]
        file = self.files[int(slot == 2)]
        if slot == 2:
            assert int(file["step_indices"][index]) == step and float(file["time_physical_s"][index]) == t
            raw = file["flow_fields"][index]
        else:
            row = self.raw[slot]["frames"][index]
            assert row["step"] == step and row["time_s"] == t
            raw = np.load(self.paths["re300k_frames_manifest"].parent / row["relpath"])
            assert digest(raw) == row["raw_six_sha256"]
        star, geometry = convert_h5_6channel_to_field_and_geometry(raw, sdf_clip=8.)
        np.testing.assert_array_equal(self.geometry[slot], geometry)
        attrs = file.attrs
        si = denormalize_star_to_si(star, attrs["u0_m_s"], attrs["density_kg_m3"], attrs.get("p_inf_pa", 0.))
        si[:, geometry[0] < .5] = 0.
        return si, digest(si)

    def batch(self, windows, horizon, physical):
        values = []
        for array in (self.z, self.b):
            data = np.stack([array[s][i:i+4+horizon] for s, i, _ in windows])
            values.append(torch.from_numpy(data))
        targets = hashes = None
        if physical:
            items = [self.target(s, i + 3 + horizon) for s, i, _ in windows]
            targets = torch.from_numpy(np.stack([item[0] for item in items]))
            hashes = [item[1] for item in items]
        return *values, targets, hashes

    def close(self):
        self.target.cache_clear()


def verified_checkpoint(folder, expected_stage, bindings=None):
    row = read(folder / "training_summary.json")
    assert sha256_file(folder / "forecaster.pt") == row["checkpoint_sha256"]
    assert sha256_file(folder / "optimizer.pt") == row["optimizer_sha256"]
    restored, meta = load_flow_matching(folder / "forecaster.pt")
    assert meta == row["metadata"] and meta["optimizer_updates"] == expected_stage
    assert model_state_sha256(dict(restored.named_parameters())) == row["final_parameter_sha256"]
    state = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    moment = state["state"]
    assert len(moment) == len(list(restored.parameters())) == 67
    assert all(v["step"].item() == expected_stage and torch.isfinite(v["exp_avg"]).all() and
               torch.isfinite(v["exp_avg_sq"]).all() for v in moment.values())
    if bindings is not None:
        assert row["bindings"] == bindings and row["optimizer_updates_this_arm"] == len(row["history"])
    return restored, state, row


def save_checkpoint(folder, model, opt, metadata, bindings, records, codec_digest, peak, elapsed):
    folder.parent.mkdir(parents=True, exist_ok=True)
    n = metadata["optimizer_updates"]
    with tempfile.TemporaryDirectory(dir=folder.parent) as staging:
        tmp = Path(staging) / "checkpoint"
        tmp.mkdir()
        save_flow_matching(model, tmp / "forecaster.pt", metadata)
        torch.save(opt.state_dict(), tmp / "optimizer.pt")
        clipped = sum(r["gradient_norm_before_clipping"] > 1. for r in records)
        row = {
            "metadata": metadata, "bindings": bindings, "final_parameter_sha256": model_state_sha256(dict(model.named_parameters())),
            "checkpoint_sha256": sha256_file(tmp / "forecaster.pt"), "optimizer_sha256": sha256_file(tmp / "optimizer.pt"),
            "frozen_calibrated_codec_state_sha256": codec_digest, "optimizer_updates_this_arm": len(records),
            "exposures_this_arm": sum(len(r["windows"]) for r in records), "adamw_step_each": n, "adamw_state_slots": len(opt.state),
            "gradient_clipped_batches": clipped, "gradient_clip_fraction": clipped / len(records),
            "peak_cuda_allocated_bytes": peak, "elapsed_training_s": elapsed, "actual_schedule_sha256": sha256_json([r["windows"] for r in records]),
            "source_blind_accessed": False, "blind_used": False, "history": records,
        }
        (tmp / "training_summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        verified_checkpoint(tmp, n, bindings)
        tmp.rename(folder)
    print(f"verified {folder} peak {peak/2**30:.2f} GiB", flush=True)


def train_arm(variant, cfg, config_hash, paths, root, data, codec, codec_digest, device):
    tuning = cfg["fine_tuning"]
    phase2 = variant in {"C_K2", "C_K4"}
    arm = "C" if phase2 else variant
    horizon = 4 if variant == "C_K4" else 2
    phase = "phase2" if phase2 else "phase1"
    parent_step = 540 if phase2 else 270
    parent = root / "C/update540" if phase2 else paths["forecaster"].parent
    numbers, batches = checked_schedule(cfg, paths, phase, data.segments)
    end = parent_step + len(batches)
    dest = root / variant
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model, state, base = verified_checkpoint(parent, parent_step)
        base_meta = base["metadata"]
        if phase2:
            assert base["bindings"]["arm"] == "C" and base["bindings"]["config_sha256"] == config_hash
        else:
            assert base["checkpoint_sha256"] == cfg["sources"]["forecaster"]["sha256"]
            assert base["optimizer_sha256"] == cfg["sources"]["optimizer"]["sha256"]
        assert base_meta["codec_sha256"] == cfg["sources"]["codec"]["sha256"] and base_meta["training_secant"]
        assert base_meta["cache_manifest_sha256"] == cfg["sources"]["train_latents"]["sha256"]
        assert base_meta["training_seed"] == tuning["seed"] and model.history_length == 4 and model.ode_steps == 4
        clock_cap = tuning.get("history_clock_cap", 2)
        if clock_cap is not None:
            model.history_clock_cap = int(clock_cap)
        if tuning.get("train_secant") is False:
            model.history_secant = False
        bindings = {
            "arm": variant, "parent_step": parent_step, "parent_checkpoint_sha256": base["checkpoint_sha256"],
            "parent_optimizer_sha256": base["optimizer_sha256"], "parent_parameter_sha256": base["final_parameter_sha256"],
            "config_sha256": config_hash, "schedule_sha256": sha256_json(batches), "training_code_sha256": sha256_file(__file__),
            "objective_sha256": sha256_file(PROJECT / "src/flow3d/training/rollout_objective.py"),
            "pressure_head_sha256": cfg["sources"]["pressure_head"]["sha256"],
            "nfe": model.ode_steps, "horizon": horizon, "seed": tuning["seed"],
        }
        final = dest / f"update{end}"
        if final.exists():
            verified_checkpoint(final, end, bindings)
            print(f"already verified {final}", flush=True)
            return
        records, previous_peak, previous_seconds = [], 0, 0.
        for step in reversed(range(parent_step+45, end, 45)):
            cp = dest / "progress" / f"update{step}"
            if cp.is_dir():
                model, state, row = verified_checkpoint(cp, step, bindings)
                records = row["history"]
                assert len(records) == step-parent_step and [r["archive_batch_1based"] for r in records] == numbers[:len(records)]
                previous_peak, previous_seconds = row["peak_cuda_allocated_bytes"], row["elapsed_training_s"]
                break
        model.to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=tuning["learning_rate"], weight_decay=tuning["weight_decay"])
        opt.load_state_dict(state)
        assert all(group["lr"] == tuning["learning_rate"] and group["weight_decay"] == tuning["weight_decay"] for group in opt.param_groups)
        assert all(q["step"].item() == parent_step+len(records) for q in opt.state.values())
        del state
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        start_index = len(records)
        with ThreadPoolExecutor(max_workers=1) as loader:
            def prepare(index):
                return loader.submit(data.batch, batches[index], horizon, arm != "A")

            future = prepare(start_index)
            for index in range(start_index, len(batches)):
                batch_start = time.monotonic()
                windows, number = batches[index], numbers[index]
                z, b, target, target_hashes = future.result()
                if index+1 < len(batches):
                    future = prepare(index+1)
                z = z.to(device)
                b = b.to(device)
                if target is not None:
                    target = target.to(device)
                slots = [s for s, _, _ in windows]
                geo = data.geo_device[slots]
                cond = [data.segments[s]["conditions"] for s in slots]
                times = [data.segments[s]["time_physical_s"][i+3] for s, i, _ in windows]
                rng_seed = tuning["seed"] + 1 + 2*(number-1)
                rngs = [torch.Generator(device=device).manual_seed(seed) for seed in (rng_seed, rng_seed+1)]

                def decode(zz, bb):
                    return codec.decode(zz, geo, b=bb, spacing_zyx=data.spacing)["phys_fields"]

                opt.zero_grad(set_to_none=True)
                obj = rollout_objective(model, z, b, cond, times, horizon, *rngs, arm=arm, decode_si=decode,
                                        target_si=target, fluid_mask=geo[:, 0], context_noise=tuning["context_noise"])
                obj.total.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), tuning["gradient_clip_norm"], error_if_nonfinite=True)
                assert all(p.grad is None for p in codec.parameters())
                opt.step()
                step = parent_step+index+1
                record = {
                    "optimizer_step": step, "archive_batch_1based": number, "windows": windows,
                    "supervised_seed": rng_seed, "rollout_seed": rng_seed+1, "terminal_target_si_sha256": target_hashes,
                    "cfm": obj.cfm.detach().tolist(), "background": obj.background.detach().tolist(), "total": obj.total.item(),
                    "physical": obj.physical.item(), "velocity_mse": obj.velocity_mse.item(), "pressure_mse": obj.pressure_mse.item(),
                    "gradient_norm_before_clipping": grad.item(), "euler_nfe": 4*horizon, "bridge_nfe": 2,
                    "elapsed_s": time.monotonic()-batch_start,
                }
                records.append(record)
                del obj, target, z, b, grad
                if (index+1) % 45 == 0:
                    assert model_state_sha256(codec.state_dict()) == codec_digest
                    meta = {**base_meta, "format": "flow3d.g43.rollout_training.v1", "training_arm": variant,
                            "optimizer_updates": step, "target_leads": [1, horizon], "pressure_head_sha256": bindings["pressure_head_sha256"],
                            "paired_schedule_sha256": bindings["schedule_sha256"],
                            "history_clock_cap": model.history_clock_cap, "history_secant": model.history_secant}
                    path = final if step == end else dest / "progress" / f"update{step}"
                    save_checkpoint(path, model, opt, meta, bindings, records, codec_digest,
                                    max(previous_peak, torch.cuda.max_memory_allocated(device)),
                                    previous_seconds + time.monotonic()-start)
        assert len(records) == 270 and sha256_json([r["windows"] for r in records]) == bindings["schedule_sha256"]


def run(args):
    cfg = yaml.safe_load(args.config.read_bytes())
    config_hash = sha256_file(args.config)
    receipt = read(args.output.parent / "preflight.json")
    assert receipt["config_sha256"] == config_hash
    assert receipt["objective_sha256"] == sha256_file(PROJECT / "src/flow3d/training/rollout_objective.py")
    print("validating registered CFD, cached tensors and checkpoint inputs", flush=True)
    paths = check_sources(cfg)
    archive = paths["forecaster"].parents[4]
    study = read(archive / "g30_stage2_training_seeds/study_design.json")
    clip = archive / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == study["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    flags = study["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(cfg["fine_tuning"]["cpu_threads"])
    device = torch.device("cuda:0")
    codec_payload = CheckpointManager(paths["codec"].parent).verify_checkpoint(
        paths["codec"], expected_sha256=cfg["sources"]["codec"]["sha256"]
    )
    codec = _model_from_payload(codec_payload, device)
    codec.head.p_proj.load_state_dict(torch.load(paths["pressure_head"], map_location="cpu", weights_only=True), strict=True)
    assert all(not p.requires_grad for p in codec.parameters())
    codec_hash = model_state_sha256(codec.state_dict())
    assert codec_hash == receipt["calibrated_codec_state_sha256_before_and_after"]
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        data = TrainingInputs(cfg, paths, stack, device)
        try:
            for arm in args.arms:
                train_arm(arm, cfg, config_hash, paths, args.output, data, codec, codec_hash, device)
                torch.cuda.empty_cache()
        finally:
            data.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/flow3d/g43_rollout_design.yaml")
    default_output = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model")) / "g43_rollout_design/train"
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--arms", nargs="+", choices=("A", "B", "C", "C_K2", "C_K4"), default=("B", "C", "A"))
    run(parser.parse_args())
