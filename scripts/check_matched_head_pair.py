"""Verify the matched pure/expanded Stage 1 pair on registered CFD frames without weight updates."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from flow3d.data.adapters import _grid_spacing, _source_key
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.stage1_sources import PROJECT_SOURCES, resolve_stage1_files
from flow3d.training.probe import physics_probe_losses
from stage1.io.checkpoint import sha256_file, sha256_json

from scripts.run_architecture_probe_pipeline import frame_sample, read
import scripts.train_matched_stage1 as matched
from scripts.verify_candidate_resume import model_state_sha256


PAIR = ("rms_b", "rms_b_expanded")
EXTRA = {"head.phi_proj.weight", "head.phi_proj.bias", "head.mean_head.weight", "head.mean_head.bias"}
OUTPUTS = ("z_clean", "norm_fields", "phys_fields", "enstrophy_tilde", "log_spectrum_tilde")


def check_initialization(models, configs):
    pure, expanded = PAIR
    expected = deepcopy(configs[pure])
    if expected["head"]["separate_mean_potential"] or expected["head"]["use_potential_branch"]:
        raise ValueError("pure Head-B config enables an extension")
    expected["head"].update(separate_mean_potential=True, use_potential_branch=True)
    if expected != configs[expanded]:
        raise ValueError("paired configurations differ beyond their two expansion flags")
    left, right = (models[k].state_dict() for k in PAIR)
    if right.keys() - left.keys() != EXTRA or left.keys() - right.keys():
        raise ValueError("unexpected keys in paired initial states")
    if any(not torch.equal(value, right[key]) or value.dtype != right[key].dtype for key, value in left.items()):
        raise ValueError("a shared initial parameter or buffer differs")
    if any(torch.count_nonzero(right[key]).item() for key in EXTRA):
        raise ValueError("an expansion parameter is nonzero at initialization")
    return {"shared_tensors": len(left), "shared_state_sha256": model_state_sha256(left),
            "zero_initial_tensors": sorted(EXTRA)}


def training_frames(root):
    registration = read(PROJECT_SOURCES)
    plan_path = root / registration["registration"]
    if sha256_file(plan_path) != registration["registration_sha256"]:
        raise ValueError("Stage 1 split registration has changed")
    plan = read(plan_path)
    identity = read(root / "g9_stage1_stage2_continuation/stage1/run/training_summary.json")["split_identity"]
    split_sha = sha256_json(identity)
    if (split_sha != plan["stage1_split_identity_sha256"] or identity["files"] != plan["stage1_files"]
            or set(identity["files"]) != matched.STAGE1_FILES):
        raise ValueError("training inventory differs from the registered Stage 1 split")
    directory = root / "g1_ab_plateau_20261123/data"
    names = resolve_stage1_files(directory, sorted(matched.STAGE1_FILES))
    if names is None or set(names) != matched.STAGE1_FILES:
        raise ValueError("could not authenticate all dedicated Stage 1 training sources")
    samples = []
    for name in names:
        rows = [r for r in identity["splits"]["train"] if r[0] == name]
        _, case, step = rows[0]
        ancestor = registration["stage1"][name]["ancestor_id"]
        if case != Path(name).stem or len(rows) != 30 or ancestor not in plan["stage1_ancestor_ids"]:
            raise ValueError("unexpected training trajectory, frame count or source ancestor")
        with h5py.File(directory / name, "r") as source:
            if _source_key(str(source.attrs["source_model"])) != ancestor:
                raise ValueError("training source differs from the registered solver ancestor")
            index, = np.flatnonzero(source["step_indices"][:] == step)
            spacing = _grid_spacing(source, source["flow_fields"].shape, float(source.attrs["cylinder_diameter_m"]))
            sample = frame_sample(source, int(index), case, Flow3DNormalizer(), spacing)
        if sample["step_index"] != step:
            raise ValueError("sample differs from the registered training frame")
        samples.append((sample, {"case": case, "ancestor": ancestor, "filename": name, "source_sha256": identity["files"][name],
                                 "frame_index": int(index), "step": step, "time_s": sample["time_physical_s"],
                                 "time_ctu": sample["time_nondim_ctu"], "b": sample["b"].tolist(),
                                 "spacing_over_d": sample["spacing_star"]}))
    return samples, split_sha, registration["registration_sha256"]


def gradient_norms(loss, params):
    gradients = torch.autograd.grad(loss, tuple(params.values()), retain_graph=True)
    result = {name: float(g.detach().double().norm()) for name, g in zip(params, gradients, strict=True)}
    if not all(np.isfinite(value) and value > 0 for value in result.values()):
        raise ValueError(f"expected positive, finite gradient norms: {result}")
    return result


def observe(model, sample, cfg, device, use_bf16):
    field, geometry, b = (sample[k][None].to(device) for k in ("norm_field", "geometry", "b"))
    spacing = sample["spacing_star"]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        out = model(field, geometry, b=b, spacing_zyx=spacing, run_probe=True)
        probe = out["probe"]
        mask = geometry[:, :1] > .5
        errors = (out["norm_fields"] - field).square() * mask
        recon = (cfg["loss"]["reconstruction_weight"] * errors[:, :3].sum()
                 + cfg["loss"]["pressure_weight"] * errors[:, 3:].sum()) / mask.sum()
        losses = physics_probe_losses(probe, field, mask, spacing)
    grads = {}
    for name, loss, head in zip(("enstrophy", "spectrum"), losses,
                                (model.probe.enstrophy_head, model.probe.spectrum_head), strict=True):
        grads[name] = gradient_norms(cfg["probe"]["loss_weight"] * loss, {
            "encoder_stem_weight": model.encoder.stem_conv.weight, "probe_head_weight": head.weight})
    if model.head.phi_proj is not None:
        # Adding a constant to phi has zero gradient in physical space, so test its kernel.
        grads["reconstruction"] = gradient_norms(recon, {"phi_kernel": model.head.phi_proj.weight,
                                                          "mean_weight": model.head.mean_head.weight,
                                                          "mean_bias": model.head.mean_head.bias})
        for name in ("potential_phi", "mean_flow"):
            if torch.count_nonzero(out["head_aux"][name].detach()).item():
                raise ValueError(f"expanded branch first forward produced a nonzero {name}")
    tensors = {name: value.detach().cpu() for name, value in
               ((k, out[k] if k in out else probe[k]) for k in OUTPUTS)}
    if not all(value.isfinite().all() for value in tensors.values()):
        raise ValueError("nonfinite outputs in zero-update diagnostic")
    normalized = tensors["norm_fields"].float()
    cpu_b = b.detach().cpu()
    scales = cpu_b[:, [4, 4, 4, 5], None, None, None]
    means = cpu_b[:, :4, None, None, None]
    reference = torch.where(mask.cpu(), normalized * scales + means, 0.)
    if not torch.allclose(tensors["phys_fields"], reference, rtol=4e-7, atol=1e-7):
        raise ValueError("physical readout differs from the same-frame means, scales and mask")
    summary = {"gradient_norms": grads, "normalized_reconstruction_loss": float(recon.detach()),
               "probe_losses": {k: float(loss.detach()) for k, loss in zip(("enstrophy", "spectrum"), losses, strict=True)},
               "physical_readout_max_abs_difference": float((tensors["phys_fields"] - reference).abs().max()),
               "outputs_sha256": model_state_sha256(tensors),
               "output_dtypes": {k: str(t.dtype) for k, t in tensors.items()}}
    return tensors, summary


def check_frame(models, configs, sample, device, bf16):
    first, report = None, {}
    for arm in PAIR:
        values, report[arm] = observe(models[arm], sample, configs[arm], device, bf16)
        if first is None:
            first = values
        else:
            for name in OUTPUTS:
                if values[name].dtype != first[name].dtype or not torch.equal(values[name], first[name]):
                    raise ValueError(f"initial paired outputs differ for {name}")
    return {"exact_equal_outputs": list(OUTPUTS), "arms": report}


def evaluate(root, device, batch_size, seed):
    frames, split_sha, registration_hash = training_frames(root)
    models, initial, configs = {}, {}, {}
    for arm in PAIR:
        configs[arm] = matched.arm_config(arm, batch_size, seed=seed)
        models[arm], initial[arm] = matched.initial_model(configs[arm], seed)
    init_check = check_initialization(models, configs)
    for model in models.values():
        model.eval().to(device)
    modes = {"fp32": False}
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("the configured AMP training precision requires BF16")
        modes["bf16_amp"] = True
    evidence = []
    for sample, meta in frames:
        print(f"Checking {meta['case']} step {meta['step']}", flush=True)
        item = {**meta, "modes": {name: check_frame(models, configs, sample, device, amp) for name, amp in modes.items()}}
        evidence.append(item)
    final = {k: model_state_sha256(m.state_dict()) for k, m in models.items()}
    if any(final[k] != initial[k]["model_sha256"] or any(p.grad is not None for p in m.parameters()) for k, m in models.items()):
        raise ValueError("zero-update preflight changed state or accumulated gradients")
    return {"format": "flow3d.matched-head-pair-preflight.v1", "optimizer_updates": 0, "initializer_seed": seed,
            "source": "First registered training frame of each dedicated Stage 1 training trajectory. Random initial weights.",
            "initialization": initial, "shared_initialization": init_check, "final_model_sha256": final,
            "split_sha256": split_sha, "registered_plan_sha256": registration_hash, "frames": evidence,
            "configs": configs, "source_hashes": {"initializer_sha256": sha256_file(Path(matched.__file__)),
                "template_sha256": sha256_file(matched.TEMPLATE), "preflight_sha256": sha256_file(Path(__file__))},
            "runtime": {"device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                        "torch": str(torch.__version__), "diagnostic_batch_size": 1, "modes": list(modes),
                        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32},
            "blind_trajectory_used": False, "trained_selection_result": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1, help="arm configuration batch; preflight evaluates one frame at a time")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"choose a new preflight report: {args.output}")
    torch.set_num_threads(16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report = evaluate(args.archive_root, torch.device(args.device), args.batch_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.output.parent, prefix=".matched-heads-", encoding="utf-8") as stage:
        json.dump(report, stage, indent=2, allow_nan=False)
        stage.write("\n")
        stage.flush()
        os.link(stage.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
