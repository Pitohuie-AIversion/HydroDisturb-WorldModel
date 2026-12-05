"""Run the V1.3.2 one-step versus detached two-step Mode-Res comparison."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import json
import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from torch.nn import functional as F

from flow3d.cli.forecast import forecast_latents
from flow3d.cli.train_flow_matching import publish
from flow3d.data.latent_cache import load_latent_cache
from flow3d.models import conditions, dynamics
from flow3d.training import dynamics as conditioned
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.forecast import _sequence, load_forecaster, save_forecaster
from scripts.prepare_g21_sequences import CACHE_DIGEST, CODEC_DIGEST, INDEX_DIGEST, STAGE1_DIGEST
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.verify_candidate_resume import model_state_sha256


ARMS = {"one_step": 1, "detached_two_step": 2}
HISTORY, EPOCHS, BATCH, SEED, WIDTH = 4, 6, 2, 42, 64
TRAIN = ("re300k_wm_50steps", "re3m_wm_50steps")
DEV = ("re40k_wm_50steps", "re500k_wm_50steps")
DIAGRAM = Path(__file__).resolve().parents[1] / "docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio"
DIAGRAM_SHA = "e727c2d55a18a8903183ec912b6a8dd746c1e846933ded027841cbe1a13b2cfc"


def read(path):
    return json.loads(path.read_bytes())


def register(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"existing registration differs: {path}")
    else:
        publish(path, obj)


def cache_info(root):
    folder = root / "g20_matched_head_pair/rms_b/cache"
    manifest = folder / "cache_manifest.json"
    if sha256_file(manifest) != CACHE_DIGEST or sha256_file(folder / "index.json") != INDEX_DIGEST:
        raise ValueError("G22 requires the frozen G20 pure-Curl training/development cache")
    cache = load_latent_cache(manifest)
    if (cache.checkpoint_sha256 != CODEC_DIGEST or cache.contract["original_checkpoint_sha256"] != STAGE1_DIGEST
            or [(s["split"], s["trajectory_id"]) for s in cache.segments] !=
                [("train", x) for x in TRAIN] + [("val", x) for x in DEV]
            or len({s["ancestor_id"] for s in cache.segments}) != 4):
        raise ValueError("incorrect codec or training/development population")
    return cache


def common_schedule(segments):
    """Register the actual solver issue for every 4+2 window, including the short-horizon arm."""
    windows = []
    for i, seq in enumerate(segments):
        frames = seq["frames"]
        steps = [f["time_idx"] for f in frames]
        if (seq["split"] != "train" or any(f["split"] != "train" for f in frames)
                or len(steps) < HISTORY + 2 or any(b != a + 1 for a, b in zip(steps, steps[1:]))):
            raise ValueError("expected contiguous native training frames")
        windows.extend([i, j, steps[j + HISTORY - 1]] for j in range(len(steps) - HISTORY - 1))
    rng = torch.Generator().manual_seed(SEED)
    epochs = []
    for _ in range(EPOCHS):
        order = [windows[i] for i in torch.randperm(len(windows), generator=rng).tolist()]
        epochs.append([order[i:i + BATCH] for i in range(0, len(order), BATCH)])
    return {"columns": ["segment", "history_start_index", "issue_solver_step"], "epochs": epochs}


def design(cache, schedule):
    segments = [s for s in cache.segments if s["split"] == "train"]
    if (sha256_file(DIAGRAM) != DIAGRAM_SHA or [len(s["frames"]) for s in segments] != [50, 50]
            or len(schedule["epochs"]) != EPOCHS or any(len(ep) != 45 for ep in schedule["epochs"])
            or any(len(g) != BATCH for ep in schedule["epochs"] for g in ep)):
        raise ValueError("drawing, training windows or budget differs from the matched pair")
    return {"format": "flow3d.g22.mode_res_feedback.v1", "design_sha256": DIAGRAM_SHA,
            "arms": {k: {"loss_lead": v, "detach_feedback": v == 2} for k,v in ARMS.items()},
            "history": HISTORY, "seed": SEED, "epochs": EPOCHS, "width": WIDTH, "heads": 4,
            "batch": BATCH, "updates_per_arm": 270, "windows_per_arm": 540, "target_frames_per_arm": 540,
            "context_noise_std": .01, "context_noise_policy": "Same Gaussian draw at update k (seed 43+k).",
            "optimizer": "AdamW", "lr": .0002, "weight_decay": .001, "clip_grad_norm": 1.,
            "increment_factor": 1., "initialization": "shared deterministic fresh CPU initialization with seed 42",
            "loss": "One terminal supervised target per window. MSE(z) + six-component MSE(b / observed scales). "
                    "H2 shifts in its predicted z and b, both detached, before the terminal loss.",
            "architecture": "ConditionedForecaster/CleanQueryModeRes and deterministic ConditionEncoder on G20 pure-Curl latents.",
            "cache_manifest_sha256": CACHE_DIGEST, "codec_sha256": CODEC_DIGEST,
            "stage1_checkpoint_sha256": STAGE1_DIGEST, "source_split_sha256": cache.downstream_split_sha256,
            "schedule_sha256": sha256_json(schedule), "cases": [
                {"case": s["trajectory_id"], "ancestor": s["ancestor_id"], "split": s["split"],
                 "source_sha256": cache.split_identity["files"][s["file_name"]]} for s in cache.segments],
            "scoring": {"primary": "H10 at 0.7926 CTU", "secondary": ["native H10", "common H5"],
                        "baselines": ["persistence", "si_linear", "g13", "g20"],
                        "decision": "Compare absolute decoded SI RMSE and two-step minus one-step within each case. "
                                    "Full-field skill requires both velocity and pressure below both raw controls. "
                                    "Report first-shell and wall-normal RMSE separately. No model promotion."},
            "limitation": "One seed, two 50-frame training and two development trajectories, correlated windows.",
            "code_sha256": {Path(f).name if Path(f).name != "dynamics.py" else str(Path(f).parts[-2])+"/dynamics.py":
                             sha256_file(f) for f in (__file__, conditions.__file__, dynamics.__file__, conditioned.__file__)}}


def model_at_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        return ConditionedForecaster(256, HISTORY, WIDTH, 4, increment_factor=1.)


def endpoint_loss(model, z, b, rows, times, lead, perturbation, *, mixed_precision):
    """Only observed frames are model inputs. Score exactly one target on either arm."""
    z0, b0 = z[:, :HISTORY], b[:, :HISTORY]
    pred, stats = model(z0 + perturbation, b0, rows, times, lead,
                        mixed_precision=mixed_precision, detach_feedback=lead == 2)
    su, sp = b0[:, -1, 4:].clamp_min(1e-6).unbind(-1)
    scales = torch.stack((su, su, su, sp, su, sp), -1)
    target = HISTORY + lead - 1
    return F.mse_loss(pred[:, -1], z[:, target]), ((stats[:, -1] - b[:, target]) / scales).square().mean()


def verify_arm(run, name):
    spec, schedule = read(run / "study_design.json"), read(run / "schedule.json")
    cache = cache_info(run.parent)
    expected = common_schedule([s for s in cache.segments if s["split"] == "train"])
    if schedule != expected or spec != design(cache, expected):
        raise ValueError("registration or native batch order differs")
    directory = run / name
    result = read(directory / "training_summary.json")
    model, metadata = load_forecaster(directory / "forecaster.pt")
    targets = sum(len(group) for ep in schedule["epochs"] for group in ep)
    steps = sum(map(len, schedule["epochs"]))
    expected_meta = {"study_sha256": sha256_file(run / "study_design.json"), "arm": name,
                     "loss_lead": ARMS[name], "cache_manifest_sha256": CACHE_DIGEST, "history_length": HISTORY}
    if (metadata != expected_meta or result["metadata"] != expected_meta
            or result["checkpoint_sha256"] != sha256_file(directory / "forecaster.pt")
            or result["optimizer_sha256"] != sha256_file(directory / "optimizer.pt")
            or result["actual_schedule_sha256"] != spec["schedule_sha256"]
            or result["updates"] != steps or result["target_frames"] != targets
            or result["model_forward_steps_per_window"] != ARMS[name] or len(result["history"]) != EPOCHS
            or model_state_sha256(model.state_dict()) != result["final_state_sha256"]
            or result["initial_state_sha256"] != model_state_sha256(model_at_initialization().state_dict())
            or result["final_state_sha256"] == result["initial_state_sha256"]
            or not isinstance(model, ConditionedForecaster) or model.increment_factor != 1.
            or (model.channels, model.width, model.num_heads, model.history_length) != (256, WIDTH, 4, HISTORY)
            or any(not torch.isfinite(param).all() for param in model.parameters())
            or any(not math.isfinite(row[k]) for row in result["history"] for k in ("z_mse", "b_scaled_mse"))):
        raise ValueError(f"G22 {name} checkpoint, metrics, budget or provenance mismatch")
    optimizer = torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
    group, = optimizer["param_groups"]
    named = list(model.parameters())
    slots = optimizer["state"]
    if (group["lr"] != spec["lr"] or group["weight_decay"] != spec["weight_decay"]
            or group["params"] != list(range(len(named))) or not slots
            or any(v["step"].item() != steps or v["exp_avg"].shape != named[i].shape
                   or not torch.isfinite(v["exp_avg"]).all() or not torch.isfinite(v["exp_avg_sq"]).all()
                   for i,v in slots.items())):
        raise ValueError("G22 optimizer and registered update budget differ")
    return model.eval(), result


def fit(run, name, specs, schedule, train, device):
    lead = ARMS[name]
    model = model_at_initialization()
    initial = model_state_sha256(model.state_dict())
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=specs["lr"], weight_decay=specs["weight_decay"])
    tensors = [_sequence(seq["z_clean"], seq["b"]) for seq in train]
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    used = []
    updates = exposures = 0
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = monotonic()
    for epoch, groups in enumerate(schedule["epochs"], 1):
        actual, losses = [], torch.zeros(2, device=device, dtype=torch.float64)
        for group in groups:
            issues = [[s, i, train[s]["step_indices"][i + HISTORY - 1]] for s,i,_ in group]
            if group != issues:
                raise ValueError("window does not start on its registered training issue")
            actual.append(issues)
            z, b = (torch.stack([tensors[s][c][i:i+HISTORY+lead] for s,i,_ in group]).to(device) for c in (0,1))
            cond = [train[s]["conditions"] for s,_,_ in group]
            times = [train[s]["time_physical_s"][i+HISTORY-1] for s,i,_ in group]
            rng = torch.Generator(device=device).manual_seed(43 + updates)
            perturbation = torch.randn(z[:, :HISTORY].shape, device=device, generator=rng) * specs["context_noise_std"]
            terms = torch.stack(endpoint_loss(model, z, b, cond, times, lead, perturbation, mixed_precision=amp))
            if not torch.isfinite(terms).all():
                raise ValueError("nonfinite G22 training loss")
            opt.zero_grad(set_to_none=True)
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), specs["clip_grad_norm"], error_if_nonfinite=True)
            opt.step()
            losses += terms.detach().double() * len(group)
            exposures += len(group)
            updates += 1
        used.append(actual)
        mz, mb = (losses / sum(map(len, groups))).tolist()
        history.append({"epoch": epoch, "updates": updates, "z_mse": mz, "b_scaled_mse": mb})
        print(name, history[-1], flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = monotonic() - start
    meta = {"study_sha256": sha256_file(run / "study_design.json"), "arm": name,
            "loss_lead": lead, "cache_manifest_sha256": CACHE_DIGEST, "history_length": HISTORY}
    with TemporaryDirectory(prefix=f".{name}-", dir=run) as temporary:
        output = Path(temporary) / name
        output.mkdir()
        save_forecaster(model.eval(), output / "forecaster.pt", metadata=meta)
        torch.save(opt.state_dict(), output / "optimizer.pt")
        report = {"metadata": meta, "initial_state_sha256": initial, "final_state_sha256": model_state_sha256(model.state_dict()),
                  "actual_schedule_sha256": sha256_json({**schedule, "epochs": used}), "updates": updates,
                  "target_frames": exposures, "model_forward_steps_per_window": lead, "history": history,
                  "optimizer_sha256": sha256_file(output / "optimizer.pt"), "checkpoint_sha256": sha256_file(output / "forecaster.pt"),
                  "fit_seconds": seconds, "device": str(device), "bf16": amp,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.}
        publish(output / "training_summary.json", report)
        output.rename(run / name)
    verify_arm(run, name)


def forecast(model, history, device):
    return forecast_latents(model.to(device), history, 0, HISTORY, 10, device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "score", "verify"))
    parser.add_argument("--archive-root", type=Path, default=Path(__import__("os").environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--arm", choices=tuple(ARMS), help="train or verify a single arm")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    torch.set_num_threads(16)
    root = args.archive_root.resolve()
    run = root / "g22_mode_res_feedback"
    run.mkdir(exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = cache_info(root)
        schedule = common_schedule([s for s in cache.segments if s["split"] == "train"])
        specs = design(cache, schedule)
        register(run / "schedule.json", schedule)
        register(run / "study_design.json", specs)
        if args.action == "prepare":
            print(run / "study_design.json")
            return
        if args.arm and args.action == "score":
            parser.error("scoring requires both arms")
        names = [args.arm] if args.arm else ARMS
        train = None
        methods, summaries = {}, {}
        for name in names:
            if args.action == "train" and not (run / name).exists():
                if train is None:
                    train = list(cache.sequences("train"))
                fit(run, name, specs, schedule, train, torch.device(args.device))
            model, summaries[name] = verify_arm(run, name)
            methods[name] = partial(forecast, model)
        if len({s["initial_state_sha256"] for s in summaries.values()}) != 1:
            raise ValueError("initializations differ")
        if args.action == "score":
            from scripts.evaluate_frozen_development_arms import evaluate_arms
            result = evaluate_arms(root, methods)
            result["study_sha256"] = sha256_file(run / "study_design.json")
            result["training"] = summaries
            result["two_step_minus_one_step"] = {
                case: {end: {metric: values["detached_two_step"][metric] - values["one_step"][metric]
                             for metric in values["one_step"]} for end, values in points.items()}
                for case, points in result["cases"].items()}
            result["full_field_skill"] = {
                case: {end: {arm: all(values[arm][metric] < values[baseline][metric]
                                      for baseline in ("persistence", "si_linear")
                                      for metric in ("velocity_vector_rmse_m_s", "pressure_rmse_pa"))
                             for arm in ARMS} for end, values in points.items()}
                for case, points in result["cases"].items()}
            register(run / "development.json", result)
            print(run / "development.json")


if __name__ == "__main__":
    main()
