"""Read-only CPU verification of the G20 matched Head-B training budgets and frozen weights."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch

from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.flow_matching import FlowMatchingForecaster
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.run_architecture_probe_pipeline import read
from scripts.train_matched_stage1 import arm_config
from scripts.verify_candidate_resume import model_state_sha256


def expected_frame_orders(rows, epochs, seed):
    """Replay each epoch's independent CPU permutation over the registered source rows."""
    orders = []
    for epoch in range(1, epochs + 1):
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(rows), generator=generator).tolist()
        orders.append([rows[i] for i in order])
    return orders


def expected_fm_schedule(lengths, settings):
    """Rebuild chronological (training trajectory, issue-window start) pairs before shuffling."""
    history = settings["history"]
    window_length = history + settings["target_steps"]
    if not lengths or any(n < window_length for n in lengths):
        raise ValueError("registered trajectories do not support the specified FM windows")
    windows = [(trajectory, start) for trajectory, n in enumerate(lengths) for start in range(n - window_length + 1)]
    rng = torch.Generator().manual_seed(settings["seed"])
    schedule = sha256()
    steps = 0
    for epoch in range(settings["epochs"]):
        permutation = torch.randperm(len(windows), generator=rng).tolist()
        for start in range(0, len(windows), settings["batch_size"]):
            batch = [windows[i] for i in permutation[start:start + settings["batch_size"]]]
            schedule.update(json.dumps([epoch, batch, history], separators=(",", ":")).encode() + b"\n")
            steps += 1
    return {"windows": len(windows), "updates": steps, "schedule_sha256": schedule.hexdigest()}


def verify_adamw(optimizer, updates, training, parameter_shapes):
    groups = optimizer["param_groups"]
    if len(groups) != 1:
        raise ValueError("expected the single matched AdamW parameter group")
    group = groups[0]
    slots = optimizer["state"]
    if (not slots or group["params"] != list(range(len(parameter_shapes))) or set(group["params"]) != slots.keys()
            or group["lr"] != training["learning_rate"] or list(group["betas"]) != training["betas"]
            or group["weight_decay"] != training["weight_decay"]):
        raise ValueError("AdamW parameter membership or hyperparameters differ")
    for index, shape in enumerate(parameter_shapes):
        state = slots[index]
        first, second = state["exp_avg"].numpy(), state["exp_avg_sq"].numpy()
        if (float(state["step"]) != updates or first.shape != shape or second.shape != shape
                or not np.isfinite(first).all() or not np.isfinite(second).all() or np.any(second < 0)):
            raise ValueError("invalid final AdamW update count or moment tensor")
    return len(slots)


def verify_stage1_weights(directory, arm, evidence, cfg, updates, history):
    """Reconcile the best pointer, on-disk optimizer, final history and tensor content of the export."""
    name = "dcae3d_" + arm
    best = read(directory / "stage1" / (name + "_best.json"))
    epoch = cfg["training"]["max_epochs"]
    filename = f"{name}_epoch_{epoch:06d}_step_{updates:09d}.pt"
    digest = evidence["new_checkpoint_sha256"]
    if (best["checkpoint"] != filename or best["model_name"] != name or best["checkpoint_sha256"] != digest
            or best["sha256"] != digest or Path(evidence["trained_checkpoint"]).name != filename):
        raise ValueError("best pointer does not select the arm's final epoch and update")
    manager = CheckpointManager(directory / "stage1", model_name=name)
    checkpoint = manager.verify_checkpoint(filename, expected_sha256=digest)
    if (checkpoint["model_name"] != name or checkpoint["epoch"] != epoch or checkpoint["global_step"] != updates
            or checkpoint["checkpoint_kind"] != "resume" or checkpoint["config"] != cfg
            or sha256_json(cfg) != checkpoint["config_sha256"] or checkpoint["ema_state_dict"] is not None
            or checkpoint["scheduler_state_dict"] is not None or checkpoint["scaler_state_dict"] is not None
            or checkpoint["contract_sha256"] != best["contract_sha256"]
            or sha256_json(checkpoint["contract"]) != checkpoint["contract_sha256"]
            or checkpoint["contract"]["split_sha256"] != cfg["training"]["split_sha256"]
            or checkpoint["extra_state"]["flow3d_trainer"]["history"] != history
            or checkpoint["metrics"] != history[-1] or evidence["final_metrics"] != history[-1]):
        raise ValueError("actual Stage 1 checkpoint, registered settings or trainer history differ")
    with torch.device("meta"):
        model = Flow3DStage1Autoencoder.from_config(cfg)
    expected_state = model.state_dict()
    actual_state = checkpoint["model_state_dict"]
    if (expected_state.keys() != actual_state.keys() or
            any(tensor.shape != actual_state[k].shape or tensor.dtype != actual_state[k].dtype
                for k, tensor in expected_state.items())):
        raise ValueError("Stage 1 checkpoint tensor schema differs from the registered architecture")
    parameters = [param.shape for param in model.parameters()]
    slots = verify_adamw(checkpoint["optimizer_state_dict"], updates, cfg["training"], parameters)
    tensor_sha = model_state_sha256(checkpoint["model_state_dict"])
    if tensor_sha != evidence["final_model_sha256"] or tensor_sha == evidence["initialization"]["model_sha256"]:
        raise ValueError("final Stage 1 tensor contents differ from evidence or never changed")
    # The expanded head starts with two zero projections. Their learned nonconstant
    # weights show they participated in the actual optimized model.
    if arm == "rms_b_expanded":
        for key in ("head.mean_head.weight", "head.phi_proj.weight"):
            if not torch.count_nonzero(checkpoint["model_state_dict"][key]):
                raise ValueError("an expanded Head-B projection stayed at zero")
    exported_contract = {**checkpoint["contract"], "original_checkpoint_sha256": digest, "dataset_manifest_binding": "training"}
    del checkpoint, actual_state
    manifest = read(directory / "cache/cache_manifest.json")
    frozen_name = manifest["checkpoint"]
    if Path(frozen_name).name != frozen_name:
        raise ValueError("exported weight file must be local to the arm cache")
    frozen = CheckpointManager(directory / "cache").verify_checkpoint(frozen_name, manifest["checkpoint_sha256"])
    if (frozen["checkpoint_kind"] != "weights" or frozen["contract"] != exported_contract
            or frozen["epoch"] != epoch or frozen["global_step"] != updates or frozen["config"] != cfg
            or frozen["config_sha256"] != sha256_json(cfg) or frozen["metrics"] != history[-1]
            or frozen["contract_sha256"] != sha256_json(frozen["contract"])
            or frozen["contract_sha256"] != manifest["contract_sha256"] or frozen["optimizer_state_dict"] is not None
            or model_state_sha256(frozen["model_state_dict"]) != tensor_sha):
        raise ValueError("exported codec is not the tensor-identical final Stage 1 checkpoint")
    return {"updates": updates, "adamw_state_slots": slots, "adamw_step_each": updates,
            "checkpoint_sha256": digest, "frozen_codec_sha256": manifest["checkpoint_sha256"],
            "tensor_sha256": tensor_sha}


def verify_stage1(directory, arm, spec, batch, identity, orders, preflight):
    evidence = read(directory / "stage1_evidence.json")
    reg = read(directory / "stage1_protocol.json")
    summary = read(directory / "stage1/training_summary.json")
    cfg = arm_config(arm, batch, seed=spec["seed"], epochs=spec["epochs"])
    cfg["training"].update(split_sha256=sha256_json(identity), save_dir=reg["config"]["training"]["save_dir"])
    if (reg["arm"] != arm or reg["config"] != cfg or reg["split_sha256"] != sha256_json(identity)
            or reg["final_epoch"] != spec["epochs"] or reg["script_sha256"] != preflight["source_hashes"]["initializer_sha256"]
            or reg["stage1_template_sha256"] != preflight["source_hashes"]["template_sha256"]
            or summary["config"] != cfg or summary["split_identity"] != identity
            or evidence["arm"] != arm or evidence["training_config"] != cfg["training"]
            or evidence["initialization"] != preflight["initialization"][arm]):
        raise ValueError("Stage 1 registration, preflight, data or actual configuration differ")
    per_epoch = math.ceil(len(identity["splits"]["train"]) / batch)
    updates = per_epoch * spec["epochs"]
    order_path = directory / "train_order.json"
    expected = [{"epoch": epoch, "updates": per_epoch, "frames": frames} for epoch, frames in enumerate(orders, 1)]
    history = summary["history"]
    if (read(order_path) != expected or evidence["train_order_sha256"] != sha256_json(orders)
            or evidence["train_order_file_sha256"] != sha256_file(order_path)
            or evidence["sample_exposures"] != sum(map(len, orders)) or evidence["optimizer_updates"] != updates
            or [(h["epoch"], h["global_step"]) for h in history] != [(i, i * per_epoch) for i in range(1, len(orders) + 1)]
            or [h["epoch"] for h in history if "val_loss" in h] != [spec["epochs"]]
            or history[-1]["val_loss"] != summary["best_val_loss"] or history[-1]["stop_reason"] != "MAX_EPOCHS"):
        raise ValueError("actual Stage 1 input order, updates, or final-only validation differ from the registered budget")
    return verify_stage1_weights(directory, arm, evidence, cfg, updates, history)


def registered_fm_inputs(plan, cases):
    """Read only the authenticated training sources to bind native solver steps and physical clocks."""
    inputs = []
    if plan["splits"]["train"] != [case + ".h5" for case in cases]:
        raise ValueError("FM training cases differ from the registered split")
    for case in cases:
        name = case + ".h5"
        row, = [r for r in plan["trajectories"] if r["file_name"] == name]
        path = Path(plan["dataset_dir"]) / name
        if (row["trajectory_id"] != case or row["split"] != "train" or row["frame_indices"] != list(range(row["num_steps"]))
                or sha256_file(path) != row["source_sha256"]):
            raise ValueError("registered FM training source or coverage differs")
        with h5py.File(path, "r") as source:
            steps = source["step_indices"][:].tolist()
            times = source["time_physical_s"][:].tolist()
        if steps != row["step_indices"] or len(times) != len(steps):
            raise ValueError("registered FM training clocks differ from CFD")
        inputs.append({"case": case, "ancestor": row["ancestor_id"], "sha256": row["source_sha256"],
                       "steps": steps, "times_s": times})
    return inputs


def verify_fm_weights(payload, summary, settings):
    """Replay the seeded forecaster initialization and compare its parameter tensors to the export."""
    cfg = payload["config"]
    if not cfg.get("candidate_conditions") or not cfg.get("structured_actions") or cfg["history_length"] != settings["history"]:
        raise ValueError("unexpected frozen forecaster architecture")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings["seed"])
        model = FlowMatchingForecaster(**cfg)
    with BytesIO() as serialized:
        torch.save(model.state_dict(), serialized)
        if sha256(serialized.getbuffer()).hexdigest() != summary["initial_state_sha256"]:
            raise ValueError("FM initialization is not the registered seeded forecaster")
    trained = payload["state_dict"]
    changed = []
    for name, initial in model.named_parameters():
        actual = trained[name]
        if actual.shape != initial.shape or actual.dtype != initial.dtype or not np.isfinite(actual.numpy()).all():
            raise ValueError("invalid frozen forecaster parameter")
        if not np.array_equal(initial.detach().numpy(), actual.numpy()):
            changed.append(name)
    if not changed:
        raise ValueError("frozen FM parameter tensors never changed from initialization")
    model.load_state_dict(trained, strict=True)
    return {"changed_parameter_tensors": len(changed),
            "tensor_sha256": model_state_sha256(dict(model.named_parameters()))}


def verify_fm(directory, split_hash, source_inputs, budget, settings, stage1):
    fm = read(directory / "dynamics/training_summary.json")
    manifest_path = directory / "cache/cache_manifest.json"
    manifest = read(manifest_path)
    index_path = directory / "cache/index.json"
    if (manifest["cache_index"] != "index.json" or sha256_file(index_path) != manifest["cache_index_sha256"]
            or sha256_file(manifest_path) != fm["cache_manifest_sha256"]):
        raise ValueError("FM cache manifest or index digest differs")
    index = read(index_path)
    if (index["checkpoint_sha256"] != stage1["frozen_codec_sha256"] or index["contract_sha256"] != manifest["contract_sha256"]
            or any(segment["split"] not in ("train", "val") for segment in index["segments"])):
        raise ValueError("cache points to a different encoder or includes extra splits")
    segments = [s for s in index["segments"] if s["split"] == "train"]
    inputs = []
    for segment, source in zip(segments, source_inputs, strict=True):
        shard = segment["shard"]
        if (Path(shard).name != shard or sha256_file(directory / "cache" / shard) != manifest["shards_sha256"][shard]
                or segment["trajectory_id"] != source["case"] or segment["ancestor_id"] != source["ancestor"]
                or segment["file_name"] != source["case"] + ".h5"
                or index["split_identity"]["files"][segment["file_name"]] != source["sha256"]
                or [f["frame_index"] for f in segment["frames"]] != list(range(len(source["steps"])))
                or any(f["split"] != "train" or f["trajectory_id"] != source["case"] for f in segment["frames"])
                or [f["time_idx"] for f in segment["frames"]] != source["steps"]
                or [f["time_phys_s"] for f in segment["frames"]] != source["times_s"]):
            raise ValueError("FM training windows do not use the registered CFD sources")
        inputs.append({**source, "conditions": segment["conditions"]})
    path = directory / "dynamics/forecaster.pt"
    if (fm["training_inputs"] != inputs or fm["training_input_sha256"] != sha256_json(inputs)
            or fm["batch_schedule_sha256"] != budget["schedule_sha256"] or fm["optimizer_updates"] != budget["updates"]
            or fm["train_windows"] != budget["windows"] or fm["train_segments"] != len(inputs)
            or fm["effective_history_lengths"] != [settings["history"]]
            or fm["codec_sha256"] != stage1["frozen_codec_sha256"] or fm["stage1_original_checkpoint_sha256"] != stage1["checkpoint_sha256"]
            or fm["source_split_sha256"] != split_hash or index["downstream_split_sha256"] != split_hash
            or fm["checkpoint_sha256"] != sha256_file(path) or fm["blind_trajectory_used"] is not False):
        raise ValueError("FM inputs, measured updates, schedule, or weight provenance differ")
    metadata = fm["metadata"]
    fm_plan_path = directory / "dynamics/protocol.json"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["metadata"] != metadata or not payload["state_dict"] or "optimizer_state_dict" in payload
            or metadata["stage1_original_checkpoint_sha256"] != stage1["checkpoint_sha256"]
            or metadata["downstream_split_sha256"] != split_hash or metadata["cache_manifest_sha256"] != fm["cache_manifest_sha256"]
            or metadata["protocol_sha256"] != sha256_file(fm_plan_path)
            or read(fm_plan_path)["settings"] != {k: v for k, v in metadata.items() if k != "protocol_sha256"}
            or any(metadata[k] != settings[k] for k in ("epochs", "seed", "batch_size"))
            or metadata["history_length"] != settings["history"] or metadata["rollout_train_steps"] != settings["target_steps"]
            or metadata["fixed_history"] is not True
            or [r["epoch"] for r in fm["history"]] != list(range(1, settings["epochs"] + 1))
            or any(not math.isfinite(r[k]) for r in fm["history"] for k in ("cfm_mse", "scaled_background_mse"))):
        raise ValueError("FM training history, registered settings or frozen forecaster differ")
    weights = verify_fm_weights(payload, fm, settings)
    return {**weights, "updates_reported_after_optimizer_step": fm["optimizer_updates"], "training_input_sha256": sha256_json(inputs),
            "checkpoint_sha256": fm["checkpoint_sha256"], "optimizer_state_saved": False}


def verify_head_budget(archive_root, run):
    """Recompute both budgets from registration and verify the actual artifacts on CPU."""
    from scripts.run_matched_architecture import common_batch, protocol

    root, run = Path(archive_root), Path(run)
    spec = read(run / "protocol.json")
    if spec != protocol("head-b"):
        raise ValueError("unexpected matched head pair registration")
    pinned = read(PROJECT_SOURCES)
    plan_path = root / pinned["registration"]
    split_sha = sha256_file(plan_path)
    if split_sha != pinned["registration_sha256"]:
        raise ValueError("G2 split differs from project registration")
    plan = read(plan_path)
    identity = read(root / "g9_stage1_stage2_continuation/stage1/run/training_summary.json")["split_identity"]
    if (sha256_json(identity) != plan["stage1_split_identity_sha256"] or identity["files"] != plan["stage1_files"]
            or len(identity["splits"]["train"]) != spec["stage1"]["training_frames"]):
        raise ValueError("G9 Stage 1 population differs from the G2 registration")
    stage1_sources = root / "g1_ab_plateau_20261123/data"
    for name, digest in identity["files"].items():
        if digest != pinned["stage1"][name]["sha256"] or sha256_file(stage1_sources / name) != digest:
            raise ValueError("Stage 1 CFD content differs from its registered population")
    batch = common_batch(read(run / "benchmark.json"), tuple(spec["arms"]))
    preflight = read(run / "preflight.json")
    orders = expected_frame_orders(identity["splits"]["train"], spec["stage1"]["epochs"], spec["stage1"]["seed"])
    inputs = registered_fm_inputs(plan, spec["stage2"]["training_cases"])
    schedule = expected_fm_schedule([len(row["steps"]) for row in inputs], spec["stage2"])
    if schedule["windows"] != spec["stage2"]["training_windows"]:
        raise ValueError("registered FM sources do not contain the specified number of training windows")
    arms = {}
    for arm in spec["arms"]:
        stage1 = verify_stage1(run / arm, arm, spec["stage1"], batch, identity, orders, preflight)
        stage2 = verify_fm(run / arm, split_sha, inputs, schedule, spec["stage2"], stage1)
        arms[arm] = {"stage1": stage1, "stage2": stage2}
    return {"format": "flow3d.matched-head-budget.v1", "registration_sha256": split_sha,
            "stage1_frame_order_sha256": sha256_json(orders), "stage1_sample_exposures_per_arm": sum(map(len, orders)),
            "stage2_expected": schedule, "arms": arms,
            "stage2_evidence": "Optimizer.step is counted in the training loop. The counter, per-epoch losses, "
                               "recomputed window-order digest, and bound inference weights are verified. "
                               "The FM export has no optimizer state or per-parameter step counters."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_head_budget(args.archive_root, args.run_dir), indent=2, allow_nan=False))
