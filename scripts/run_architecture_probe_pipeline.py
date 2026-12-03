"""Exercise the supervised Stage 1 probe, refreeze its representation, and forecast from four raw CFD frames.

Uses the registered local G9/G13 training and development sources. Stages publish
separate checkpoints so these connectivity results can be reproduced without
changing any locked model. Use an empty output directory for a new training run.
"""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from flow3d.cli.forecast import forecast_latents
from flow3d.data.adapters import _grid_spacing
from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.data.latent_cache import export_downstream_cache, load_latent_cache
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.models import Flow3DStage1Autoencoder, LatentPhysicsProbe
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.dynamics import train_conditioned
from flow3d.training.forecast import load_forecaster, save_forecaster
from flow3d.training.probe import physics_probe_losses, physics_probe_targets
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json

DEVICE = torch.device("cuda:0")
DEV_CASES = ("re40k_wm_50steps", "re500k_wm_50steps")
TRAIN_CASES = ("re300k_wm_50steps", "re3m_wm_50steps")


def codec_precision():
    """Record the FP32 kernel policy used to build or verify a frozen representation."""
    return {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "torch": str(torch.__version__)}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frame_sample(source, index, case, normalizer, spacing):
    field, geometry = convert_h5_6channel_to_field_and_geometry(source["flow_fields"][index], sdf_clip=8.)
    attrs = source.attrs
    si = denormalize_star_to_si(field, attrs["u0_m_s"], attrs["density_kg_m3"], attrs.get("p_inf_pa", 0.))
    norm, stats = normalizer.normalize_frame(si, geometry[0])
    return {
        "norm_field": torch.from_numpy(norm), "phys_field": torch.from_numpy(np.where(geometry[:1] > .5, si, 0.)),
        "geometry": torch.from_numpy(geometry), "b": torch.from_numpy(stats.as_array()),
        "spacing_m": spacing, "spacing_star": tuple(s / attrs["cylinder_diameter_m"] for s in spacing),
        "case_id": case, "step_index": int(source["step_indices"][index]),
        "reynolds_number": float(attrs["reynolds_number"]), "u0_m_s": float(attrs["u0_m_s"]),
        "time_physical_s": float(source["time_physical_s"][index]), "time_nondim_ctu": float(source["time_nondim_ctu"][index]),
    }


def stage1_samples(directory, identity):
    """Read only the dynamic frames listed under train or val, keeping the recorded ordering."""
    samples = {}
    expected = {name: identity["splits"][name] for name in ("train", "val")}
    rows = [tuple(item) for seq in expected.values() for item in seq]
    if len(rows) != len(set(rows)):
        raise ValueError("duplicate Stage 1 frame")
    normalizer = Flow3DNormalizer()
    for name, digest in identity["files"].items():
        path = directory / name
        if sha256_file(path) != digest:
            raise ValueError(f"changed Stage 1 CFD source {name}")
        with h5py.File(path, "r") as source:
            spacing = tuple(_grid_spacing(source, source["flow_fields"].shape, source.attrs["cylinder_diameter_m"]))
            positions = {int(step): idx for idx, step in enumerate(source["step_indices"][:])}
            for row in rows:
                if row[0] == name:
                    samples[row] = frame_sample(source, positions[row[2]], row[1], normalizer, spacing)
    return {split: [samples[tuple(row)] for row in members] for split, members in expected.items()}


def isolated_gradients(model, sample):
    """Both supervised losses must individually reach the encoder before any optimizer update."""
    field, geo = (sample[k][None].to(DEVICE) for k in ("norm_field", "geometry"))
    pred = model.probe(model.encode(field, geo))
    losses = physics_probe_losses(pred, field, geo[:, :1], sample["spacing_star"])
    report = {}
    for name, loss, head in zip(("enstrophy", "spectrum"), losses,
                                (model.probe.enstrophy_head, model.probe.spectrum_head), strict=True):
        encoder_grad, head_grad = torch.autograd.grad(loss, (model.encoder.stem_conv.weight, head.weight), retain_graph=True)
        report[name] = {"loss": float(loss.detach()), "encoder_stem_grad_norm": float(encoder_grad.norm()),
                        "probe_head_grad_norm": float(head_grad.norm())}
        if any(not np.isfinite(v) or v <= 0 for v in report[name].values()):
            raise ValueError("missing supervised gradient")
    return report


def train_codec(root, out, batch_size):
    run = out / "stage1"
    if run.exists():
        raise FileExistsError(f"use a fresh path for Stage 1: {run}")
    old = read(root / "g9_stage1_stage2_continuation/stage1/run/training_summary.json")
    cfg, identity = old["config"], old["split_identity"]
    bundle = root / "g13_forecast_lock/bundle"
    frozen = read(bundle / "cache_manifest.json")
    parent_path = bundle / frozen["checkpoint"]
    parent = CheckpointManager(bundle).verify_checkpoint(parent_path, frozen["checkpoint_sha256"])
    if sha256_json(identity) != parent["contract"]["split_sha256"] or parent["config"]["probe"]["enabled"]:
        raise ValueError("expected the registered A854 head-A encoder without a latent probe")
    cfg["probe"].update(enabled=True, loss_weight=.01)
    cfg["training"].update(batch_size=batch_size, max_epochs=1, ema=False, learning_rate=2e-5,
                           scheduler="constant", save_dir=str(run))
    cfg["runtime"].update(cpu_threads=16, num_workers=0, per_gpu_batch_size=batch_size)
    data_dir = root / "g1_ab_plateau_20261123/data"
    contract = build_stage1_contract(cfg, identity, data_dir)
    samples = stage1_samples(data_dir, identity)
    torch.manual_seed(42)
    net = Flow3DStage1Autoencoder.from_config(cfg)
    incompatible = net.load_state_dict(parent["model_state_dict"], strict=False)
    if set(incompatible.missing_keys) != {f"probe.{k}" for k in net.probe.state_dict()} or incompatible.unexpected_keys:
        raise ValueError("the only fresh parameters must belong to the latent probe")
    manager = CheckpointManager(run, model_name="dcae3d_probe", contract=contract)
    trainer = Flow3DStage1Trainer(net, config=cfg, checkpoint_manager=manager, device=DEVICE,
                                  num_gpus=1, amp=True, amp_dtype="bf16", save_dir=run)
    grads = isolated_gradients(net, samples["train"][0])
    initial = {k: v.detach().cpu().clone() for k, v in net.named_parameters() if
               k in ("encoder.stem_conv.weight", "probe.enstrophy_head.weight", "probe.spectrum_head.weight")}
    train_loader = DataLoader(samples["train"], batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(42),
                              collate_fn=partial(collate_flow3d_stage1, include_phys_field=False))
    val_loader = DataLoader(samples["val"], batch_size=batch_size, collate_fn=collate_flow3d_stage1)
    steps = []
    history = trainer.fit(train_loader, val_loader, epochs=1, eval_interval=1, save_interval=1,
                          step_callback=lambda step, metrics: steps.append({"step": step, **asdict(metrics)}))
    changes = {k: float((net.state_dict()[k].cpu()-v).abs().max()) for k, v in initial.items()}
    if any(not np.isfinite(v) or v <= 0 for v in changes.values()):
        raise ValueError("a supervised component did not update")
    if not all(step["probe_enstrophy_loss"] > 0 and step["probe_log_spectrum_loss"] > 0 for step in steps):
        raise ValueError("missing probe losses in the formal trainer")
    write(run / "training_summary.json", {"config": cfg, "split_identity": identity, "history": history,
                                          "best_val_loss": trainer.best_val_loss})
    best = read(manager.best_pointer_path)
    saved = manager.verify_checkpoint(run / best["checkpoint"], best["checkpoint_sha256"], contract)
    if not all(torch.equal(v.cpu(), saved["model_state_dict"][k]) for k, v in net.state_dict().items()):
        raise ValueError("Stage 1 checkpoint did not recover the trained tensors")
    # Fixed constant comparator for the independent development assessment; fit on training CFD only.
    targets = []
    for sample in samples["train"]:
        result = physics_probe_targets(sample["norm_field"][None].to(DEVICE), sample["geometry"][None, :1].to(DEVICE),
                                       sample["spacing_star"], cfg["probe"]["spectrum_bins"])
        targets.append({k: v.cpu().numpy()[0] for k, v in result.items()})
    means = {k: np.mean([t[k] for t in targets], axis=0, dtype=np.float64).tolist() for k in targets[0]}
    write(out / "stage1_evidence.json", {
        "parent_frozen_sha256": frozen["checkpoint_sha256"], "new_checkpoint_sha256": best["checkpoint_sha256"],
        "warm_start": "A854 EMA weights, fresh probe, fresh AdamW, one candidate epoch, raw trained weights exported",
        "train_frames": len(samples["train"]), "val_frames": len(samples["val"]), "global_batch": batch_size,
        "train_probe_target_means": means, "gradients_from_each_supervised_loss": grads,
        "max_abs_parameter_changes": changes, "steps": steps, "history": history, "seed": 42,
    })


def train_dynamics(root, out):
    stage1 = out / "stage1"
    trained = read(out / "stage1_evidence.json")
    plan_path = root / "g2_tenstep_v1/data/split_manifest.json"
    dataset = Path(read(plan_path)["dataset_dir"])
    manifest = out / "cache/cache_manifest.json"
    if not manifest.exists():
        export_downstream_cache(stage1, root / "g1_ab_plateau_20261123/data", dataset, plan_path,
                                manifest.parent, DEVICE, expected_checkpoint_sha256=trained["new_checkpoint_sha256"])
    cache = load_latent_cache(manifest, source_dir=dataset)
    if (cache.contract["original_checkpoint_sha256"] != trained["new_checkpoint_sha256"] or
            {s["trajectory_id"] for s in cache.segments if s["split"] == "train"} != set(TRAIN_CASES) or
            {s["trajectory_id"] for s in cache.segments if s["split"] == "val"} != set(DEV_CASES) or
            any(s["split"] == "test" for s in cache.segments)):
        raise ValueError("unexpected cache lineage or development cohort")
    # Check a real, hash-bound training frame before accepting a pre-existing cache.
    first = next(cache.sequences("train"))
    with h5py.File(dataset / first["file_name"], "r") as source, torch.inference_mode():
        frame = first["frames"][0]
        sample = frame_sample(source, frame["frame_index"], first["trajectory_id"], Flow3DNormalizer(), first["spacing_m"])
        if sample["step_index"] != frame["time_idx"]:
            raise ValueError("cache origin differs from raw CFD")
        encoded = cache.load_model(DEVICE).encode(sample["norm_field"][None].to(DEVICE),
                                                  sample["geometry"][None].to(DEVICE))[0].cpu()
        torch.testing.assert_close(encoded, torch.from_numpy(first["z_clean"][0]))
    del first
    net, stats = train_conditioned(cache.sequences("train"), history_length=4, rollout_steps=2, epochs=1,
                                   learning_rate=2e-4, batch_size=2, seed=42, device=DEVICE, increment_factor=.75)
    stats.update(cache_manifest_sha256=sha256_file(manifest), codec_sha256=cache.checkpoint_sha256,
                 split_sha256=cache.downstream_split_sha256, codec_precision=codec_precision())
    path = out / "stage2/forecaster.pt"
    save_forecaster(net, path, metadata=stats)
    restored, meta = load_forecaster(path, device="cpu")
    if meta != stats or not all(torch.equal(v.cpu(), restored.state_dict()[k]) for k, v in net.state_dict().items()):
        raise ValueError("Stage 2 checkpoint did not recover its cache-bound run")
    write(out / "stage2_evidence.json", {**stats, "forecaster_sha256": sha256_file(path),
                                         "train_cases": TRAIN_CASES, "development_cases": DEV_CASES})


def probe_rmse(pred, target):
    error = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return np.sqrt(np.square(error).mean(0)).tolist()


@torch.inference_mode()
def frozen_case_targets(dataset, cache, codec, sequence):
    """Verify the old cached representation and derive real same-frame labels on its grid."""
    path = dataset / sequence["file_name"]
    if sha256_file(path) != cache.split_identity["files"][path.name]:
        raise ValueError("changed frozen-probe source")
    labels = []
    norm = Flow3DNormalizer()
    with h5py.File(path, "r") as source:
        for i, frame in enumerate(sequence["frames"]):
            sample = frame_sample(source, frame["frame_index"], sequence["trajectory_id"], norm, sequence["spacing_m"])
            if sample["step_index"] != frame["time_idx"]:
                raise ValueError("frozen representation and CFD have different time axes")
            np.testing.assert_allclose(sample["b"].numpy(), sequence["b"][i], rtol=1e-6, atol=1e-7)
            field, geo = (sample[k][None].to(DEVICE) for k in ("norm_field", "geometry"))
            if i == 0:
                torch.testing.assert_close(codec.encode(field, geo)[0].cpu(), torch.from_numpy(sequence["z_clean"][i]))
            labels.append(physics_probe_targets(field, geo[:, :1], sequence["spacing_star"], 16))
    return {k: torch.cat([t[k] for t in labels]) for k in labels[0]}


def frozen_probe(root, out):
    """Fit a separate readout from the cached A854 latents while keeping the codec frozen."""
    manifest_record = read(root / "g13_forecast_lock/lock.json")["cache_manifest"]
    manifest = Path(manifest_record["path"])
    if sha256_file(manifest) != manifest_record["sha256"]:
        raise ValueError("expected the locked A854 cache")
    dataset = Path(read(root / "g2_tenstep_v1/data/split_manifest.json")["dataset_dir"])
    cache = load_latent_cache(manifest, source_dir=dataset)
    codec = cache.load_model(DEVICE)
    if codec.probe is not None or any(p.requires_grad for p in codec.parameters()):
        raise ValueError("expected frozen A854 without a pre-existing probe")
    epochs, batch_size, lr, seed = 40, 10, .001, 42
    proposal = {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed, "optimizer": "AdamW",
                "fit": "MSE(log1p enstrophy) + MSE(log10 spectrum), fixed epochs; no development model selection",
                "train_cases": TRAIN_CASES, "development_cases": DEV_CASES, "cache_sha256": sha256_file(manifest),
                "frozen_stage1_sha256": cache.checkpoint_sha256, "codec_precision": codec_precision()}
    if (out / "frozen_probe.pt").exists():
        raise FileExistsError("frozen probe weights already exist; use a fresh output directory")
    write(out / "frozen_probe_protocol.json", proposal)
    train_z, targets, train_ancestors = [], [], []
    for row in cache.sequences("train"):
        if row["trajectory_id"] not in TRAIN_CASES:
            raise ValueError("unexpected frozen probe training trajectory")
        targets.append(frozen_case_targets(dataset, cache, codec, row))
        train_z.append(torch.from_numpy(row["z_clean"]).to(DEVICE))
        train_ancestors.append(row["ancestor_id"])
    if len(set(train_ancestors)) != 2:
        raise ValueError("expected two independent frozen probe training trajectories")
    x = torch.cat(train_z)
    # No encoder graph is retained. Cached latents serve only as fixed supervised inputs.
    ys = {k: torch.cat([y[k] for y in targets]) for k in targets[0]}
    means = {k: target.mean(0).cpu().numpy() for k, target in ys.items()}
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = LatentPhysicsProbe(latent_channels=x.shape[1], spectrum_bins=16).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.001)
    losses, first_grad = [], {}
    for epoch in range(epochs):
        total = 0.
        for batch in torch.randperm(len(x), generator=generator).split(batch_size):
            idx = batch.to(DEVICE)
            output = head(x[idx])
            enstrophy_loss = (output["enstrophy_tilde"].log1p()-ys["enstrophy_tilde"][idx].log1p()).square().mean()
            spectrum_loss = (output["log_spectrum_tilde"]-ys["log_spectrum_tilde"][idx]).square().mean()
            loss = enstrophy_loss + spectrum_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not first_grad:
                first_grad = {name: float(param.grad.norm()) for name, param in head.named_parameters()}
                if not all(np.isfinite(val) and val > 0 for val in first_grad.values()):
                    raise ValueError("missing frozen-probe weight gradient")
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(x))
    path = out / "frozen_probe.pt"
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"state_dict": head.state_dict(), "protocol": proposal}, tmp)
    tmp.replace(path)
    expected = torch.load(path, map_location=DEVICE, weights_only=True)
    head.load_state_dict(expected["state_dict"], strict=True)
    head.eval().requires_grad_(False)
    dev = {}
    with torch.inference_mode():
        for row in cache.sequences("val"):
            name = row["trajectory_id"]
            if name not in DEV_CASES or row["ancestor_id"] in train_ancestors:
                raise ValueError("development ancestor entered training")
            labels = frozen_case_targets(dataset, cache, codec, row)
            pred = head(torch.from_numpy(row["z_clean"]).to(DEVICE))
            dev[name] = {"ancestor": row["ancestor_id"], "frames": len(row["frames"]), "metrics": {}}
            for k, target in labels.items():
                truth = target.cpu().numpy()
                dev[name]["metrics"][k] = {"probe_rmse": probe_rmse(pred[k].cpu().numpy(), truth),
                                           "train_mean_rmse": probe_rmse(means[k], truth)}
    if (len(dev) != 2 or len(x) != 100 or any(p.grad is not None for p in codec.parameters())
            or sha256_file(cache.checkpoint_path) != cache.checkpoint_sha256):
        raise ValueError("frozen probe changed the codec or lost a trajectory")
    write(out / "frozen_probe.json", {"protocol": proposal, "weight_sha256": sha256_file(path),
                                      "training_frames": len(x), "train_ancestors": train_ancestors,
                                      "epochs_mean_loss": losses, "initial_gradient_norms": first_grad,
                                      "development": dev, "frozen_codec_verified": True})


@torch.inference_mode()
def forecast(root, out):
    evidence = read(out / "stage1_evidence.json")
    run = read(out / "stage2_evidence.json")
    manifest, weights = out / "cache/cache_manifest.json", out / "stage2/forecaster.pt"
    dataset = Path(read(root / "g2_tenstep_v1/data/split_manifest.json")["dataset_dir"])
    cache = load_latent_cache(manifest, source_dir=dataset)
    codec = cache.load_model(DEVICE)
    dynamics, _ = load_forecaster(weights, device=DEVICE)
    if run.get("codec_precision") is not None and run["codec_precision"] != codec_precision():
        raise ValueError("raw history forecast and Stage 2 cache used different convolution settings")
    if sha256_file(manifest) != run["cache_manifest_sha256"] or sha256_file(weights) != run["forecaster_sha256"]:
        raise ValueError("candidate artifacts changed")
    histories = root / "g13_forecast_lock/replay_inputs"
    inventory = read(histories / "inputs.json")["cases"]
    normalizer = Flow3DNormalizer()
    report = {}
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        hist = histories / (case + ".npz")
        info = inventory[case]
        pred = out / "forecast" / (case + ".npz")
        fast = out / "forecast" / (case + "_latent_only.npz")
        if (case not in DEV_CASES or info["split"] != "val" or info["read_observation_indices"] != [10, 11, 12, 13]
                or sha256_file(hist) != info["input_sha256"]):
            raise ValueError("unexpected four-frame input")
        args = ["--history", str(hist), "--cache-manifest", str(manifest), "--model", str(weights), "--horizon", "10",
                "--device", str(DEVICE), "--latent-probe"]
        cli = [sys.executable, "-m", "flow3d.cli.predict_from_history"]
        subprocess.run([*cli, *args, "--output", str(pred)], check=True)
        subprocess.run([*cli, *args, "--latent-only", "--output", str(fast)], check=True)
        metrics = {}
        replay_z, replay_b = forecast_latents(dynamics, seq, 10, 4, 10, DEVICE)
        replay_probe = codec.probe(replay_z)
        with (np.load(pred, allow_pickle=False) as archive, np.load(fast, allow_pickle=False) as fast_archive,
              h5py.File(dataset / seq["file_name"], "r") as source):
            if {"fields", "decoded_b"}.intersection(fast_archive.files):
                raise ValueError("latent-only forecast performed a field readout")
            for key in ("predicted_b", "probe_enstrophy_tilde", "probe_log_spectrum_tilde", "target_step_indices"):
                np.testing.assert_array_equal(fast_archive[key], archive[key])
            if (archive["stage1_sha256"].item() != cache.checkpoint_sha256 or
                    archive["cache_manifest_sha256"].item() != run["cache_manifest_sha256"]):
                raise ValueError("forecast lineage differs from the trained candidate")
            prediction = archive["fields"]
            np.testing.assert_allclose(archive["predicted_b"], replay_b.cpu().numpy(), rtol=1e-5, atol=2e-6)
            for key, values in replay_probe.items():
                np.testing.assert_allclose(archive["probe_"+key], values.cpu().numpy(), rtol=1e-5, atol=2e-6)
            targets, direct, si_targets = [], [], []
            for h in range(10):
                index = 14 + h
                np.testing.assert_equal(archive["target_step_indices"][h], seq["step_indices"][index])
                sample = frame_sample(source, index, case, normalizer, tuple(seq["spacing_m"]))
                targets.append({k:v.cpu().numpy()[0] for k,v in physics_probe_targets(
                    sample["norm_field"][None].to(DEVICE), sample["geometry"][None, :1].to(DEVICE),
                    sample["spacing_star"], 16).items()})
                # True future z is used after forecasting, only to diagnose the frozen probe.
                direct.append({k:v.cpu().numpy()[0] for k,v in codec.probe(
                    torch.as_tensor(seq["z_clean"][index:index+1], device=DEVICE)).items()})
                mask = sample["geometry"][0].numpy() > .5
                si_targets.append(sample["phys_field"].numpy())
                recomputed = normalizer.fit_frame(prediction[h], mask).as_array()
                np.testing.assert_allclose(archive["decoded_b"][h], recomputed, rtol=1e-5, atol=1e-6)
            for k in targets[0]:
                y = [r[k] for r in targets]
                metrics[k] = {"true_z_probe_rmse": probe_rmse([r[k] for r in direct], y),
                              "forecast_z_probe_rmse": probe_rmse(archive["probe_"+k], y),
                              "train_mean_rmse": probe_rmse(evidence["train_probe_target_means"][k], y)}
            sq = (prediction[-1].astype(np.float64) - si_targets[-1])**2
            metrics.update(h10_velocity_m_s=float(np.sqrt(sq[:3, mask].sum(0).mean())),
                           h10_pressure_pa=float(np.sqrt(sq[3, mask].mean())),
                           b_consistency_rmse=probe_rmse(archive["predicted_b"], archive["decoded_b"]))
        report[case] = {"forecast_sha256": sha256_file(pred), "latent_only_sha256": sha256_file(fast),
                        "cache_precision": run.get("codec_precision"), "standalone_cli_replayed_against_cache": True,
                        "latent_only_matches_full_values": True, "history_sha256": sha256_file(hist),
                        "ancestor": seq["ancestor_id"], "history_indices": list(range(10,14)),
                        "verification_target_indices": list(range(14,24)), "metrics": metrics}
    write(out / "forecast_evidence.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=("all", "stage1", "stage2", "forecast", "frozen-probe"), default="all")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    root, out = args.archive_root.resolve(), args.output.resolve()
    if args.phase == "all":
        # The Stage 1 trainer changes process-wide cuDNN flags. Keep the real
        # export, training, and forecast entry points in their native runtime.
        for phase in ("stage1", "stage2", "forecast", "frozen-probe"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--archive-root", str(root),
                            "--output", str(out), "--batch-size", str(args.batch_size), "--phase", phase], check=True)
        return
    torch.set_num_threads(16)
    if args.phase == "stage1":
        train_codec(root, out, args.batch_size)
    elif args.phase == "stage2":
        train_dynamics(root, out)
    elif args.phase == "forecast":
        forecast(root, out)
    elif args.phase == "frozen-probe":
        frozen_probe(root, out)


if __name__ == "__main__":
    main()
