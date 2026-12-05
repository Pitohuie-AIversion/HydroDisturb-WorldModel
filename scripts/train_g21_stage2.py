"""Train and verify the registered G21 horizon × source-noise comparison on frozen Stage 1 latents."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from flow3d.cli.train_flow_matching import publish
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge
from flow3d.training.flow_matching import MEMBER_SEEDS, load_flow_matching, save_flow_matching
from flow3d.training.forecast import _sequence
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.verify_candidate_resume import model_state_sha256


ARMS = {f"h{horizon}_sigma{sigma}": (horizon, sigma)
        for horizon in (2, 10) for sigma in (0.05, 0.005)}
HISTORY, MAX_HORIZON, EPOCHS, BATCH_SIZE, SEED = 4, 10, 6, 2, 42
MAX_ISSUES = 45
STUDY_SHA256 = "102cc7098c4bfab8afe131e8916d85a086e9e8a87ad3cf4c9496f939b4b70f58"
ARCHITECTURE = Path(__file__).resolve().parents[1] / "docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio"
BINDINGS = ("data_manifest_sha256", "cache_manifest_sha256", "codec_sha256", "stage1_original_checkpoint_sha256",
            "source_split_sha256")
ARM_BINDINGS = (*BINDINGS, "study_design_sha256", "schedule_sha256", "ode_steps", "member_seeds", "clip_weights_sha256")
TRAIN_CASES = ("re300k_wm_50steps", "re3m_wm_50steps")


def read(path):
    return json.loads(Path(path).read_text())


def registered_study(run_dir):
    """Read the original pre-training registration and check the assumptions used by this implementation."""
    from scripts.prepare_g21_sequences import CODEC_DIGEST

    raw = (Path(run_dir) / "study_design.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != STUDY_SHA256:
        raise ValueError("G21 study design differs from the original pre-training registration")
    study = json.loads(raw)
    if (study["format"] != "flow3d.g21.study_design.v1" or study["design_sha256"] != sha256_file(ARCHITECTURE)
            or study["codec_sha256"] != CODEC_DIGEST):
        raise ValueError("G21 study, V1.3.2 architecture or frozen pure-Curl codec differs")
    arms = [{"name": name, "training_loss_physical_leads": [1, horizon], "source_sigma": sigma}
            for name, (horizon, sigma) in ARMS.items()]
    if study["arms"] != arms:
        raise ValueError("G21 training leads or source noise differ from the registered arms")
    assumptions = {"seed": SEED, "epochs": EPOCHS, "history": HISTORY, "batch_size": BATCH_SIZE,
                   "optimizer": "AdamW", "fixed_clip_and_conditions": True, "supervised_targets_per_window": 2,
                   "max_common_starts_per_ancestor_per_epoch": MAX_ISSUES}
    if any(study["optimizer"].get(k) != value for k, value in assumptions.items()):
        raise ValueError("G21 sampling, optimizer or training budget differs from the study design")
    return study, digest


def training_settings(study, digest):
    optimizer = study["optimizer"]
    return {"study_design_sha256": digest, "architecture_sha256": study["design_sha256"],
            "codec_sha256": study["codec_sha256"],
            "arms": {arm["name"]: {"target_leads": arm["training_loss_physical_leads"], "source_sigma": arm["source_sigma"]}
                     for arm in study["arms"]},
            "history_length": optimizer["history"], "epochs": optimizer["epochs"], "batch_size": optimizer["batch_size"],
            "seed": optimizer["seed"], "learning_rate": optimizer["lr"], "width": optimizer["width"],
            "ode_steps": optimizer["ode_steps"], "context_noise": optimizer["context_noise"],
            "weight_decay": 0.001, "num_heads": 4, "fixed_history": True, "candidate_conditions": True,
            "structured_actions": True, "member_seeds": list(MEMBER_SEEDS), "clip_weights_sha256": CLIP_SHA256,
            "gradient_clip_norm": 1.0}


def issue_schedule(sequences, *, epochs=EPOCHS, per_ancestor=MAX_ISSUES, seed=SEED):
    """Cover each eligible continuous segment each epoch, sampling at most once per stratum."""
    cases = {}
    segments = []
    for index, seq in enumerate(sequences):
        steps = list(map(int, seq["step_indices"]))
        case, ancestor = seq["trajectory_id"], seq["ancestor_id"]
        frames = seq.get("frames")  # Materialized sequences have frame records; the source manifest has only native steps.
        if case not in TRAIN_CASES or seq["split"] != "train" or not steps or any(
                row["split"] != "train" for row in (frames or ())):
            raise ValueError("G21 accepts the two registered training trajectories only")
        if (frames is not None and len(frames) != len(steps)) or any(b != a + 1 for a, b in zip(steps, steps[1:])):
            raise ValueError("G21 windows require contiguous native solver steps")
        entry = cases.setdefault(case, {"ancestor": ancestor, "seen": set(), "blocks": []})
        if entry["ancestor"] != ancestor or entry["seen"].intersection(steps):
            raise ValueError("inconsistent ancestry or duplicated source steps")
        entry["seen"].update(steps)
        segments.append({"index": index, "case": case, "ancestor": ancestor, "first_step": steps[0],
                         "last_step": steps[-1], "frames": len(steps)})
        available = len(steps) - HISTORY - MAX_HORIZON + 1
        if available > 0:
            entry["blocks"].append((index, available, steps[0]))
    if set(cases) != set(TRAIN_CASES) or len({row["ancestor"] for row in cases.values()}) != 2:
        raise ValueError("two independent training ancestors are required")
    count = min(per_ancestor, *(sum(n for _, n, _ in row["blocks"]) for row in cases.values()))
    if count <= 0:
        raise ValueError("both ancestors need a segment with four history frames and ten future frames")
    rng = torch.Generator().manual_seed(seed)
    strata = []
    for case in TRAIN_CASES:
        blocks = cases[case]["blocks"]
        # Give even the shortest usable segment a visit, then allocate the rest by length.
        if len(blocks) > count:
            raise ValueError("more training segments than per-ancestor issues; choose a larger registered budget")
        allocation = [1] * len(blocks)
        while sum(allocation) < count:
            k = max((i for i, (_, n, _) in enumerate(blocks) if allocation[i] < n),
                    key=lambda i: blocks[i][1] / (allocation[i] + 1))
            allocation[k] += 1
        for (index, n, first), size in zip(blocks, allocation, strict=True):
            for chunk in np.array_split(np.arange(n), size):
                shuffled = chunk[torch.randperm(len(chunk), generator=rng).numpy()]
                strata.append([(index, int(i), first + int(i) + HISTORY - 1) for i in shuffled])
    rounds = []
    for epoch in range(epochs):
        picks = [options[epoch % len(options)] for options in strata]
        order = torch.randperm(len(picks), generator=rng).tolist()
        rounds.append([[list(picks[i]) for i in order[k:k + BATCH_SIZE]] for k in range(0, len(picks), BATCH_SIZE)])
    return {"format": "flow3d.g21.issue_schedule.v1", "columns": ["segment", "history_start_index", "issue_solver_step"],
            "common_horizon": MAX_HORIZON, "issues_per_ancestor_per_epoch": count, "segments": segments, "epochs": rounds}


def endpoint_loss(model, z, b, conditions, times, horizon, supervised_rng, rollout_rng, *, context_noise=0.01):
    """Supervise exactly the first and terminal lead, keeping the sampled history free of future observations."""
    hz, hb = z[:, :HISTORY], b[:, :HISTORY]
    su, sp = hb[:, -1, 4:].unbind(-1)
    units = torch.stack((su, su, su, sp, su, sp), -1).clamp_min(1e-6)
    vector, background = [], []
    for lead in range(1, horizon + 1):
        supervised = lead == 1 or lead == horizon
        rng = supervised_rng if supervised else rollout_rng
        # At a supervised lead, take the same standardized perturbation, bridge source and tau
        # across all four arms; intervening draws use the independent rollout generator.
        with nullcontext() if supervised else torch.no_grad():
            noise = torch.randn(hz.shape, device=hz.device, dtype=hz.dtype, generator=rng)
            ctx = model.context(hz, hb, conditions, times, lead, clean_input=hz + context_noise * noise)
        if supervised:
            eps = torch.randn(ctx.last.shape, device=hz.device, dtype=hz.dtype, generator=rng)
            source = ctx.last + model.source_sigma * eps
            tau = torch.rand(len(z), device=hz.device, generator=rng)
            target = HISTORY + lead - 1
            bridge, tangent = straight_bridge(source, z[:, target], tau)
            vector.append(F.mse_loss(model.velocity(ctx, bridge, tau), tangent))
            background.append(((ctx.next_b - b[:, target]) / units).square().mean())
        if lead < horizon:
            with torch.no_grad():
                eps = torch.randn(ctx.last.shape, device=hz.device, dtype=hz.dtype, generator=rollout_rng)
                following = model.integrate(ctx, ctx.last + model.source_sigma * eps)
                hz = torch.cat((hz[:, 1:], following[:, None]), dim=1)
                hb = torch.cat((hb[:, 1:], ctx.next_b[:, None]), dim=1)
    return torch.stack(vector), torch.stack(background)


def register(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"existing registration differs: {path}")
    else:
        publish(path, obj)


def source_bindings(manifest, data_path):
    return {"data_manifest_sha256": sha256_file(data_path),
            **{key: manifest[key] for key in BINDINGS if key != "data_manifest_sha256"}}


def protocol(data_path, manifest, schedule_path, registration):
    from flow3d.models import conditions, dynamics, flow_matching

    settings = training_settings(*registration)
    if manifest["codec_sha256"] != settings["codec_sha256"]:
        raise ValueError("training data use a different codec than the G21 study design")
    return {"format": "flow3d.g21.stage2.v1", **source_bindings(manifest, data_path), **settings,
            "schedule_sha256": sha256_file(schedule_path),
            "objective": "Mean of leads 1 and terminal for CFM velocity and issue-scale-normalized SI background. "
                         "All intervening histories are sampled and detached. Long arms use more integration calls.",
            "source_sigma_interpretation": "Sigma sets both the noisy source amplitude and the divisor of the ODE "
                                           "state displacement in the velocity network. Contrasts measure their joint effect.",
            "noise_policy": "At zero-based batch update k: supervised RNG seed=43+2k for first and terminal contexts, "
                            "source and tau. Rollout RNG seed=44+2k for synthetic history and intermediate contexts.",
            "sources_sha256": {Path(path).name: sha256_file(path) for path in (
                __file__, flow_matching.__file__, conditions.__file__, dynamics.__file__)}}


def verify_weights(folder, model, summary, reg, updates):
    optimizer_file = folder / "optimizer.pt"
    if sha256_file(optimizer_file) != summary["optimizer_sha256"]:
        raise ValueError("final optimizer file changed")
    optimizer = torch.load(optimizer_file, map_location="cpu", weights_only=True)
    group, = optimizer["param_groups"]
    parameters = list(model.named_parameters())
    slots = optimizer["state"]
    if (group["params"] != list(range(len(parameters))) or group["lr"] != reg["learning_rate"]
            or group["weight_decay"] != reg["weight_decay"] or tuple(group["betas"]) != (0.9, 0.999)
            or not slots or len(slots) != summary["adamw_state_slots"] or summary["adamw_step_each"] != updates):
        raise ValueError("invalid G21 optimizer membership or settings")
    for i, state in slots.items():
        if i not in group["params"] or state["step"].item() != updates:
            raise ValueError("actual AdamW step count differs from the common budget")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            if moment.shape != parameters[i][1].shape or not torch.isfinite(moment).all():
                raise ValueError("invalid optimizer moment or parameter shape")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(reg["seed"])
        initial = FlowMatchingForecaster(model.channels, reg["history_length"], reg["width"], reg["num_heads"],
                                        model.source_sigma, reg["ode_steps"], candidate_conditions=True,
                                        structured_actions=True)
    with BytesIO() as buffer:
        torch.save(initial.state_dict(), buffer)
        if sha256(buffer.getbuffer()).hexdigest() != summary["initial_state_sha256"]:
            raise ValueError("initial parameters differ from the registered seed")
    initial_by_name = dict(initial.named_parameters())
    if (model_state_sha256(dict(parameters)) != summary["final_parameter_sha256"]
            or any(not torch.isfinite(param).all() for _, param in parameters)
            or not any(not torch.equal(param, initial_by_name[name]) for name, param in parameters)):
        raise ValueError("final trained parameters differ from the registered export or the initialization was unchanged")


def verify_arm(directory, arm, *, artifact_dir=None, data_path=None):
    directory = Path(directory)
    folder = directory / arm if artifact_dir is None else Path(artifact_dir)
    reg, schedule = read(directory / "protocol.json"), read(directory / "schedule.json")
    settings = training_settings(*registered_study(directory.parent))
    if (reg["schedule_sha256"] != sha256_file(directory / "schedule.json") or reg["format"] != "flow3d.g21.stage2.v1"
            or any(reg.get(k) != v for k, v in settings.items())):
        raise ValueError("G21 schedule or registration differs")
    data_path = directory.parent / "data/manifest.json" if data_path is None else data_path
    manifest = read(data_path)
    if (any(reg.get(k) != v for k, v in source_bindings(manifest, data_path).items())
            or issue_schedule(manifest["segments"]) != schedule):
        raise ValueError("G21 source manifest or actual batch schedule differs from the registered experiment")
    summary = read(folder / "training_summary.json")
    model, metadata = load_flow_matching(folder / "forecaster.pt")
    horizon, sigma = ARMS[arm]
    expected = {**{k: reg[k] for k in ARM_BINDINGS},
                "protocol_sha256": sha256_file(directory / "protocol.json"), "arm": arm,
                "target_leads": [1, horizon], "source_sigma": sigma}
    batches = sum(len(epoch) for epoch in schedule["epochs"])
    samples = sum(len(batch) for epoch in schedule["epochs"] for batch in epoch)
    if (metadata != expected or reg["arms"][arm] != {"target_leads": [1, horizon], "source_sigma": sigma}
            or any(summary.get(k) != v for k, v in expected.items())
            or summary["checkpoint_sha256"] != sha256_file(folder / "forecaster.pt")
            or summary["metadata"] != metadata or not model.structured_actions or not model.candidate_conditions
            or model.history_length != reg["history_length"] or model.width != reg["width"]
            or model.source_sigma != sigma or model.ode_steps != reg["ode_steps"] or model.num_heads != reg["num_heads"]
            or summary["optimizer_updates"] != batches
            or summary["sample_exposures"] != samples or summary["supervised_target_exposures"] != 2 * samples
            or summary["detached_steps_per_sample"] != horizon - 1
            or summary["actual_batch_schedule_sha256"] != sha256_json(schedule["epochs"])
            or len(summary["history"]) != EPOCHS or summary["blind_trajectory_used"] is not False
            or sha256_json(summary["history"]) != summary["history_sha256"]
            or [row["epoch"] for row in summary["history"]] != list(range(1, EPOCHS + 1))
            or [row["optimizer_updates"] for row in summary["history"]] !=
               np.cumsum([len(epoch) for epoch in schedule["epochs"]]).tolist()
            or any(not math.isfinite(row[k]) for row in summary["history"] for k in
                   ("cfm_mse_first", "cfm_mse_terminal", "background_mse_first", "background_mse_terminal"))):
        raise ValueError(f"inconsistent G21 artifacts for {arm}")
    verify_weights(folder, model, summary, reg, batches)
    return summary


def fit_arm(directory, name, tensors, sequences, schedule, reg, device, *, data_path=None):
    horizon, sigma = ARMS[name]
    torch.manual_seed(SEED)
    model = FlowMatchingForecaster(tensors[0][0].shape[1], history_length=HISTORY, width=reg["width"],
                                   num_heads=reg["num_heads"], source_sigma=sigma, ode_steps=reg["ode_steps"],
                                   candidate_conditions=True, structured_actions=True)
    with BytesIO() as buffer:
        torch.save(model.state_dict(), buffer)
        initial_sha = sha256(buffer.getbuffer()).hexdigest()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=reg["learning_rate"], weight_decay=reg["weight_decay"])
    meta = {**{k: reg[k] for k in ARM_BINDINGS},
            "protocol_sha256": sha256_file(directory / "protocol.json"), "arm": name,
            "target_leads": [1, horizon], "source_sigma": sigma}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history, orders = [], []
    updates = samples = 0
    for epoch, batches in enumerate(schedule["epochs"], 1):
        start = monotonic()
        used, sums = [], torch.zeros(4, dtype=torch.float64, device=device)
        for group in batches:
            z, b = (torch.stack([tensors[s][channel][i:i + HISTORY + horizon] for s, i, _ in group]).to(device)
                    for channel in (0, 1))
            origins = [float(sequences[s]["time_physical_s"][i + HISTORY - 1]) for s, i, _ in group]
            batch_cases = [sequences[s]["conditions"] for s, _, _ in group]
            actual = [[s, i, int(sequences[s]["step_indices"][i + HISTORY - 1])] for s, i, _ in group]
            if actual != group:
                raise ValueError("actual native issue step differs from the shared schedule")
            supervised_rng = torch.Generator(device=device).manual_seed(SEED + 1 + 2 * updates)
            rollout_rng = torch.Generator(device=device).manual_seed(SEED + 2 + 2 * updates)
            vector, bg = endpoint_loss(model, z, b, batch_cases, origins, horizon, supervised_rng, rollout_rng,
                                       context_noise=reg["context_noise"])
            loss = vector.mean() + bg.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"nonfinite {name} loss at update {updates + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), reg["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            samples += len(group)
            used.append(actual)
            sums += torch.cat((vector.detach(), bg.detach())).double() * len(group)
        orders.append(used)
        metrics = (sums / sum(map(len, batches))).tolist()
        history.append(dict(epoch=epoch, optimizer_updates=updates, seconds=monotonic() - start, **dict(zip(
            ("cfm_mse_first", "cfm_mse_terminal", "background_mse_first", "background_mse_terminal"), metrics))))
        print(name, history[-1], flush=True)
    steps = [int(state["step"]) for state in optimizer.state.values()]
    if not steps or min(steps) != updates or max(steps) != updates:
        raise ValueError("AdamW populated states disagree about the actual step")
    with TemporaryDirectory(prefix=f".{name}-", dir=directory) as temp:
        output = Path(temp) / name
        output.mkdir()
        save_flow_matching(model.eval(), output / "forecaster.pt", meta)
        torch.save(optimizer.state_dict(), output / "optimizer.pt")
        summary = {**meta, "metadata": meta, "checkpoint_sha256": sha256_file(output / "forecaster.pt"),
                   "optimizer_sha256": sha256_file(output / "optimizer.pt"),
                   "final_parameter_sha256": model_state_sha256(dict(model.named_parameters())),
                   "initial_state_sha256": initial_sha, "actual_batch_schedule_sha256": sha256_json(orders),
                   "optimizer_updates": updates, "sample_exposures": samples, "supervised_target_exposures": 2 * samples,
                   "adamw_state_slots": len(steps), "adamw_step_each": updates, "detached_steps_per_sample": horizon - 1,
                   "history": history, "history_sha256": sha256_json(history), "blind_trajectory_used": False,
                   "runtime": {"device": str(device),
                               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                               "bf16_autocast": device.type == "cuda" and torch.cuda.is_bf16_supported(),
                               "cpu_threads": torch.get_num_threads(), "dataloader_workers": 0,
                               "dtype_integration_and_loss": "float32"},
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        publish(output / "training_summary.json", summary)
        verify_arm(directory, name, artifact_dir=output, data_path=data_path)
        output.rename(directory / name)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=tuple(ARMS), help="execute one registered arm; default executes all four")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(16)
    directory, data_dir = args.output_dir.resolve(), args.data_dir.resolve()
    registration = registered_study(directory.parent)
    if args.verify_existing:
        if not all((directory / name).is_file() for name in ("schedule.json", "protocol.json", ".g21.lock")):
            raise ValueError("no existing G21 schedule and protocol to verify")
    else:
        directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".g21.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from scripts.prepare_g21_sequences import load_g21_sequences

        data_path = data_dir / "manifest.json"
        manifest = read(data_path)
        seqs = list(load_g21_sequences(data_dir))
        schedule = issue_schedule(seqs)
        register(directory / "schedule.json", schedule)
        reg = protocol(data_path, manifest, directory / "schedule.json", registration)
        register(directory / "protocol.json", reg)
        if args.prepare_only:
            print(directory / "protocol.json")
            return
        if not args.verify_existing:
            if args.clip_weights is None or sha256_file(args.clip_weights) != CLIP_SHA256:
                raise ValueError("training needs the official frozen CLIP ViT-B/32 weights")
            os.environ["FLOW3D_CLIP_WEIGHTS"] = str(args.clip_weights.resolve())
        names = [args.arm] if args.arm else ARMS
        tensors = None
        initial = set()
        for name in names:
            if args.verify_existing or (directory / name).exists():
                summary = verify_arm(directory, name, data_path=data_path)
            else:
                if tensors is None:
                    tensors = [_sequence(s["z_clean"], s["b"]) for s in seqs]
                summary = fit_arm(directory, name, tensors, seqs, schedule, reg, torch.device(args.device), data_path=data_path)
            initial.add(summary["initial_state_sha256"])
        if len(initial) != 1:
            raise ValueError("arms must share the same initial trainable tensors")


if __name__ == "__main__":
    main()
