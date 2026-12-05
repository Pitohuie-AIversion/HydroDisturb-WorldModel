"""Train the G44 secant-off arms from the G41 parent with the G43 optimizer and native targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys
from time import monotonic

import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import PROJECT, check_sources, read
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g43_rollout import TrainingInputs, checked_schedule, save_checkpoint, verified_checkpoint
from scripts.verify_candidate_resume import model_state_sha256

BASE_CONFIG = PROJECT / "configs/flow3d/g43_rollout_design.yaml"
ARCHIVE = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model"))
OUTPUT = ARCHIVE / "g44_stage2_feedback"
REFERENCE = ARCHIVE / "g43_rollout_design"


def train(arm, cfg, paths, data, codec, codec_hash, source_bindings, root):
    base_arm = "A" if arm == "A_off" else "B"
    physical = base_arm == "B"
    numbers, batches = checked_schedule(cfg, paths, "phase1", data.segments)
    reference = read(REFERENCE / f"train/{base_arm}/update540/training_summary.json")
    assert reference["actual_schedule_sha256"] == sha256_json(batches)
    for n, b, row in zip(numbers, batches, reference["history"], strict=True):
        assert n == row["archive_batch_1based"] and b == row["windows"]
    schedule_binding = {}
    if arm == "B_balanced":
        manifest = root / "balanced_schedule.json"
        schedule_binding["balanced_manifest_sha256"] = sha256_file(manifest)
        batches = read(manifest)["batches"]
        assert len(batches) == len(numbers) == 270
        for batch in batches:
            assert len(batch) == 2
            for slot, i, issue in batch:
                assert slot in (0, 1, 2) and i >= 0 and data.segments[slot]["step_indices"][i:i+8] == list(range(issue-3, issue+5))

    dest = root / "train" / arm
    dest.mkdir(parents=True, exist_ok=True)
    tuning = cfg["fine_tuning"]
    model, state, parent = verified_checkpoint(paths["forecaster"].parent, 270)
    base = parent["metadata"]
    assert model.history_secant is True and base["training_secant"] is True
    assert parent["checkpoint_sha256"] == cfg["sources"]["forecaster"]["sha256"]
    assert parent["optimizer_sha256"] == cfg["sources"]["optimizer"]["sha256"]
    assert parent["final_parameter_sha256"] == reference["bindings"]["parent_parameter_sha256"]
    assert base["training_seed"] == tuning["seed"] and model.ode_steps == model.history_length == 4
    assert base["cache_manifest_sha256"] == cfg["sources"]["train_latents"]["sha256"]
    assert base["codec_sha256"] == cfg["sources"]["codec"]["sha256"]
    model.history_secant = False
    clock_cap = tuning.get("history_clock_cap", 2)
    if clock_cap is not None:
        model.history_clock_cap = int(clock_cap)
    bindings = dict(reference["bindings"])
    bindings.update(source_bindings, **schedule_binding, arm=arm, training_secant=False,
                    loss_arm=base_arm, schedule_sha256=sha256_json(batches))
    metadata = dict(base, format="flow3d.g44.feedback_training.v1", training_arm=arm,
                    training_secant=False, history_secant=False, history_clock_cap=model.history_clock_cap,
                    target_leads=[1, 2], paired_schedule_sha256=bindings["schedule_sha256"],
                    pressure_head_sha256=bindings["pressure_head_sha256"])
    final = dest / "update540"
    records, completed_time, completed_peak = [], 0., 0
    with (dest / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            saved, _, _ = verified_checkpoint(final, 540, bindings)
            assert not saved.history_secant
            return
        for n in range(495, 270, -45):
            p = dest / "progress" / f"update{n}"
            if p.is_dir():
                model, state, progress = verified_checkpoint(p, n, bindings)
                assert not model.history_secant
                records = progress["history"]
                assert len(records) == n-270 and [r["windows"] for r in records] == batches[:len(records)]
                completed_time, completed_peak = progress["elapsed_training_s"], progress["peak_cuda_allocated_bytes"]
                break
        model.cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=tuning["learning_rate"], weight_decay=tuning["weight_decay"])
        optimizer.load_state_dict(state)
        assert all(g["lr"] == tuning["learning_rate"] and g["weight_decay"] == tuning["weight_decay"]
                   for g in optimizer.param_groups)
        assert all(q["step"].item() == 270+len(records) for q in optimizer.state.values())
        del state
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        with ThreadPoolExecutor(max_workers=1) as loader:
            future = loader.submit(data.batch, batches[len(records)], 2, physical)
            for index in range(len(records), 270):
                start_batch = monotonic()
                number, windows = numbers[index], batches[index]
                z, b, target, hashes = future.result()
                if index < 269:
                    future = loader.submit(data.batch, batches[index+1], 2, physical)
                slots = [s for s, _, _ in windows]
                geometry = data.geo_device[slots]
                conds = [data.segments[s]["conditions"] for s in slots]
                times = [data.segments[s]["time_physical_s"][i+3] for s, i, _ in windows]
                paired = reference["history"][index]
                supervised_seed = tuning["seed"] + 1 + 2*(number-1)
                assert paired["supervised_seed"] == supervised_seed and paired["rollout_seed"] == supervised_seed + 1
                if arm != "B_balanced":
                    assert hashes == paired["terminal_target_si_sha256"]
                rng = [torch.Generator(device="cuda").manual_seed(s) for s in (supervised_seed, supervised_seed+1)]

                def decode(latent, background):
                    return codec.decode(latent, geometry, b=background, spacing_zyx=data.spacing)["phys_fields"]

                optimizer.zero_grad(set_to_none=True)
                obj = rollout_objective(model, z.cuda(), b.cuda(), conds, times, 2, *rng, arm=base_arm,
                                        decode_si=decode, target_si=target.cuda() if physical else None,
                                        fluid_mask=geometry[:, 0], context_noise=tuning["context_noise"])
                obj.total.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), tuning["gradient_clip_norm"], error_if_nonfinite=True)
                assert all(p.grad is None for p in codec.parameters())
                optimizer.step()
                step = 271 + index
                records.append(dict(optimizer_step=step, archive_batch_1based=number, windows=windows,
                                    supervised_seed=supervised_seed, rollout_seed=supervised_seed+1,
                                    terminal_target_si_sha256=hashes, cfm=obj.cfm.detach().tolist(),
                                    background=obj.background.detach().tolist(), total=obj.total.item(),
                                    physical=obj.physical.item(), velocity_mse=obj.velocity_mse.item(),
                                    pressure_mse=obj.pressure_mse.item(), gradient_norm_before_clipping=grad.item(),
                                    euler_nfe=8, bridge_nfe=2, elapsed_s=monotonic()-start_batch))
                del obj, z, b, target, grad
                if step % 45 == 0:
                    assert codec_hash == model_state_sha256(codec.state_dict())
                    path = final if step == 540 else dest / "progress" / f"update{step}"
                    save_checkpoint(path, model, optimizer, dict(metadata, optimizer_updates=step),
                                    bindings, records, codec_hash,
                                    max(completed_peak, torch.cuda.max_memory_allocated()), completed_time + monotonic()-start)
        assert sha256_json([r["windows"] for r in records]) == bindings["schedule_sha256"]


def main(args):
    cfg = yaml.safe_load(BASE_CONFIG.read_bytes())
    preflight = read(REFERENCE / "preflight.json")
    bindings = {
        "config_sha256": sha256_file(BASE_CONFIG),
        "objective_sha256": sha256_file(PROJECT / "src/flow3d/training/rollout_objective.py"),
        "training_code_sha256": sha256_file(__file__),
        "shared_training_code_sha256": sha256_file(PROJECT / "scripts/train_g43_rollout.py"),
        "fm_model_code_sha256": sha256_file(PROJECT / "src/flow3d/models/flow_matching.py"),
        "fm_io_code_sha256": sha256_file(PROJECT / "src/flow3d/training/flow_matching.py"),
    }
    ref = read(REFERENCE / "train/B/update540/training_summary.json")["bindings"]
    assert bindings["config_sha256"] == preflight["config_sha256"] == ref["config_sha256"]
    assert bindings["objective_sha256"] == preflight["objective_sha256"] == ref["objective_sha256"]
    assert bindings["shared_training_code_sha256"] == ref["training_code_sha256"]
    paths = check_sources(cfg)
    study = read(ARCHIVE / "g30_stage2_training_seeds/study_design.json")
    clip = ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == study["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    flags = study["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(cfg["fine_tuning"]["cpu_threads"])
    codec_payload = CheckpointManager(paths["codec"].parent).verify_checkpoint(
        paths["codec"], expected_sha256=cfg["sources"]["codec"]["sha256"]
    )
    codec = _model_from_payload(codec_payload, "cuda")
    codec.head.p_proj.load_state_dict(torch.load(paths["pressure_head"], weights_only=True))
    codec_hash = model_state_sha256(codec.state_dict())
    assert codec_hash == preflight["calibrated_codec_state_sha256_before_and_after"]
    assert all(not p.requires_grad for p in codec.parameters())
    with ExitStack() as stack:
        data = TrainingInputs(cfg, paths, stack, "cuda")
        stack.callback(data.close)
        for arm in args.arms:
            train(arm, cfg, paths, data, codec, codec_hash, bindings, args.root)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=("A_off", "B_off", "B_balanced"))
    parser.add_argument("--root", type=Path, default=OUTPUT)
    main(parser.parse_args())
