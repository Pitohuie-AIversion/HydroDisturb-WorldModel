"""Exercise the optional Head-B/CLIP/FM path on admitted train/dev CFD histories.

Run against a fresh output directory. Short train windows check wiring and
gradients. Its checkpoints are engineering fixtures, separate from accuracy candidates.
"""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from flow3d.cli import predict_from_history
from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.clip_text import CLIP_SHA256
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.physics.boundary import evaluate_cylinder_boundary_conditions
from flow3d.physics.torch_operators import torch_curl_h, torch_div_h, torch_valid_div_of_curl_mask
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.flow_matching import _two_step_loss, load_flow_matching, save_flow_matching
from flow3d.training.probe import physics_probe_losses
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


CASES = {"train": "re300k_wm_50steps", "val": "re40k_wm_50steps"}
SEEDS = [9100, 9101]
DEVICE = torch.device("cuda:0")
CACHE_FORMAT = "g15.candidate.wiring.shards.v2"
REPORT_FORMAT = "flow3d.candidate.official-stage1.v2"
CACHE_ARRAYS = ("geometry", "spacing_m", "spacing_star", "step_indices", "time_physical_s", "time_nondim_ctu")
CACHE_ID = ("case", "ancestor", "source", "sha256")
CONDITION_SOURCES = {
    "density_kg_m3": "CFD HDF5 attribute", "geometry_id": "G0 frame provenance",
    "boundary_condition_id": "undeclared by both solvers (masked); nonzero sensitivity uses a synthetic BC label",
    "action": "no certified paired interventions; same-history input schedules and scoring fixtures only",
}


def store(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_case(path, index, split):
    case = CASES[split]
    row, = [r for r in index["segments"] if r["trajectory_id"] == case and r["split"] == split]
    source = path / row["file_name"]
    digest = sha256_file(source)
    assert digest == index["split_identity"]["files"][source.name]
    length = 7 if split == "train" else 6
    with h5py.File(source, "r") as h:
        attrs = h.attrs
        fields = []
        for raw in h["flow_fields"][:length]:
            star, geom = convert_h5_6channel_to_field_and_geometry(raw, sdf_clip=8.)
            fields.append(denormalize_star_to_si(star, attrs["u0_m_s"], attrs["density_kg_m3"], attrs.get("p_inf_pa", 0.)))
        rho = float(attrs["density_kg_m3"])
        clocks = {k: h[k][:length] for k in ("time_physical_s", "time_nondim_ctu", "step_indices")}
    cond = deepcopy(row["conditions"])
    cond.update(density_kg_m3=rho, geometry_id=row["frames"][0]["geometry_id"], boundary_condition_id=None)
    for name, available in (("action_schedule", False), ("text_prompt", True), ("density_kg_m3", True),
                            ("geometry_id", True), ("boundary_condition_id", False)):
        cond["known_mask"][name] = cond["valid_mask"][name] = available
    assert row["frames"][0]["boundary_condition_id"] == "unspecified_solver_boundary_conditions"
    np.testing.assert_array_equal(clocks["step_indices"], [f["time_idx"] for f in row["frames"][:length]])
    return {**clocks, "fields": np.stack(fields), "geometry": geom.astype(np.float32),
            "spacing_m": np.asarray(row["spacing_m"]), "spacing_star": tuple(row["spacing_star"]),
            "case": case, "ancestor": row["ancestor_id"], "source": str(source), "sha256": digest, "conditions": cond,
            "source_split_sha256": index["downstream_split_sha256"]}


def normalize(row):
    norm = Flow3DNormalizer()
    pairs = [norm.normalize_frame(frame, row["geometry"][0]) for frame in row["fields"]]
    return (torch.from_numpy(np.stack([v for v, _ in pairs])).to(DEVICE),
            torch.from_numpy(np.stack([b.as_array() for _, b in pairs])).to(DEVICE),
            torch.from_numpy(row["geometry"]).unsqueeze(0).to(DEVICE))


def checked_grad_norm(grad, path):
    norm = grad.norm().item() if grad is not None else None
    if norm is None or not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"missing or invalid gradient on {path}")
    return norm


def candidate_split_identity(train):
    name = Path(train["source"]).name
    frame = [name, train["case"], int(train["step_indices"][0])]
    return {"files": {name: train["sha256"]}, "splits": {"train": [frame], "val": [], "test": []}}


def candidate_stage1_config(parent_config, train, output, parent_sha256, split_identity):
    config = deepcopy(parent_config)
    config["latent_norm"]["type"] = "affine_free_rmsnorm"
    config["head"]["use_potential_branch"] = True
    config["probe"].update(enabled=True, loss_weight=.01)
    config["training"] = {
        "batch_size": 1, "amp": False, "amp_dtype": "fp32", "learning_rate": 1e-6,
        "betas": [.9, .999], "weight_decay": .01, "clip_grad_norm": 1., "optimizer": "AdamW",
        "ema": False, "scheduler": "none", "max_epochs": 1, "save_interval": 1,
        "save_dir": str(output), "seed": 1503, "eligible_files": list(split_identity["files"]),
        "split_strategy": "explicit_frames", "split_sha256": sha256_json(split_identity),
    }
    config["runtime"] = {
        "num_gpus": int(DEVICE.type == "cuda"), "strategy": "auto", "amp_dtype": "fp32",
        "per_gpu_batch_size": 1, "scale_batch_linearly_with_n": False, "cpu_threads": 16,
        "maximize_all_resources": False, "num_workers": 0, "dataloader_workers_per_gpu": 0,
        "pin_memory": False, "non_blocking": True, "persistent_workers": False,
        "allow_tf32": False, "cudnn_benchmark": False,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if DEVICE.type == "cuda" else None,
    }
    config["candidate_training"] = {
        "format": REPORT_FORMAT, "parent_checkpoint_sha256": parent_sha256, "source_split_sha256": train["source_split_sha256"],
        "split_identity": split_identity, "train_ancestor": train["ancestor"],
        "preload": "RAM", "trainer_method": "Flow3DStage1Trainer.train_step",
    }
    return config


def candidate_train_loader(train, config):
    training = config["training"]
    normalizer = Flow3DNormalizer(**config["normalizer"])
    field, stats = normalizer.normalize_frame(train["fields"][0], train["geometry"][0])
    sample = {"norm_field": torch.from_numpy(field), "geometry": torch.from_numpy(train["geometry"]),
              "b": torch.from_numpy(stats.as_array()), "spacing_star": train["spacing_star"], "spacing_m": train["spacing_m"],
              "case_id": train["case"], "reynolds_number": train["conditions"]["reynolds_number"],
              "u0_m_s": train["conditions"]["u0_m_s"], "step_index": int(train["step_indices"][0]),
              "time_physical_s": float(train["time_physical_s"][0]), "time_nondim_ctu": float(train["time_nondim_ctu"][0])}
    return torch.utils.data.DataLoader(
        [sample], batch_size=training["batch_size"], shuffle=False, num_workers=config["runtime"]["num_workers"],
        generator=torch.Generator().manual_seed(training["seed"] + 1),
        collate_fn=partial(collate_flow3d_stage1, include_phys_field=False),
    )


def train_codec(parent, train, dataset_dir, output, resume_codec=None):
    # Training configures process-wide kernels. Frozen encoding and standalone inference
    # must return to the same precision policy used by downstream evaluation.
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        return _train_codec(parent, train, dataset_dir, output, resume_codec)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = flags
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _train_codec(parent, train, dataset_dir, output, resume_codec):
    from scripts.verify_candidate_resume import verify_candidate_resume

    manifest = json.loads((parent / "cache_manifest.json").read_text())
    payload = CheckpointManager(parent).verify_checkpoint(parent / manifest["checkpoint"], manifest["checkpoint_sha256"])
    identity = candidate_split_identity(train)
    config = candidate_stage1_config(payload["config"], train, output, manifest["checkpoint_sha256"], identity)
    assert config["head"]["type"] == "head_b"
    codec = Flow3DStage1Autoencoder.from_config(config).to(DEVICE)
    loading = codec.load_state_dict(payload["model_state_dict"], strict=False)
    if any(k not in {"head.phi_proj.weight", "head.phi_proj.bias"} and not k.startswith("probe.") for k in loading.missing_keys) or any(
            not k.startswith("latent_norm.") for k in loading.unexpected_keys):
        raise RuntimeError(f"unexpected change to the Head-B backbone: {loading}")
    assert not list(codec.latent_norm.parameters())
    del payload
    contract = build_stage1_contract(config, identity, dataset_dir)
    checkpoint = CheckpointManager(output, model_name="g15_candidate_head_b", contract=contract)
    training = config["training"]
    trainer = Flow3DStage1Trainer(codec, config=config, checkpoint_manager=checkpoint, device=DEVICE,
                                  num_gpus=config["runtime"]["num_gpus"], amp=training["amp"],
                                  amp_dtype=training["amp_dtype"], clip_grad_norm=training["clip_grad_norm"],
                                  save_dir=output)
    config["runtime"]["cpu_threads"] = torch.get_num_threads()
    loader = candidate_train_loader(train, config)
    if resume_codec is not None:
        resume_path = Path(resume_codec).resolve()
        previous = checkpoint.verify_checkpoint(resume_path)
        binding = config["candidate_training"]
        saved_binding = previous["config"].get("candidate_training", {})
        if (previous["config_sha256"] != sha256_json(previous["config"])
                or any(saved_binding.get(key) != value for key, value in binding.items())
                or previous["checkpoint_kind"] != "resume" or previous["model_name"] != checkpoint.model_name):
            raise ValueError("resume requires a matching official-loss candidate training checkpoint and sample identity")
        binding["resumed_from_sha256"] = sha256_file(resume_path)
        del previous
        trainer.resume(resume_path, loader)
        training["max_epochs"] = trainer.current_epoch + 1
    start_epoch, start_step = trainer.current_epoch, trainer.global_step
    sample = loader.dataset[0]
    fields, b, geo = (sample[key][None].to(DEVICE) for key in ("norm_field", "b", "geometry"))
    out = codec(fields[:1], geo, b=b[:1], spacing_zyx=train["spacing_star"], run_probe=True)
    aux = out["head_aux"]
    fluid = geo[0, 0].bool()
    loss = ((out["norm_fields"][0, :, fluid] - fields[0, :, fluid]) ** 2).mean()
    enstrophy, spectrum = physics_probe_losses(out["probe"], fields[:1], geo[:, :1], train["spacing_star"])
    probe_gradients = {}
    for name, probe_loss, head in (("enstrophy", enstrophy, codec.probe.enstrophy_head),
                                   ("spectrum", spectrum, codec.probe.spectrum_head)):
        encoder_grad, head_grad = torch.autograd.grad(
            probe_loss, (codec.encoder.stem_conv.weight, head.weight), retain_graph=True)
        probe_gradients[name] = {
            "loss": probe_loss.item(),
            "encoder_stem_grad_norm": checked_grad_norm(encoder_grad, f"{name} → encoder"),
            "probe_head_grad_norm": checked_grad_norm(head_grad, f"{name} → probe head"),
        }
    st = train["spacing_star"]
    with torch.no_grad():
        curl = torch_curl_h(aux["vector_potential"].double(), st)
        divcurl = torch_div_h(*curl.unbind(dim=1), st)
        mask = torch_valid_div_of_curl_mask(geo[:, :1]).bool()
        divcurl_max = divcurl.reshape(-1)[mask.reshape(-1)].abs().max().item()
        assert divcurl_max < 1e-9
    result = {"parent_sha256": manifest["checkpoint_sha256"], "state_mismatches": list(loading.missing_keys) + list(loading.unexpected_keys),
              "candidate_norm": config["latent_norm"]["type"], "norm_trainable_parameters": 0,
              "gradients_from_each_supervised_loss": probe_gradients,
              "diagnostic_channel_mean_mse": loss.item(), "div_curl_valid_max_fp64": divcurl_max,
              "coulomb": aux["coulomb_gauge_loss"].item(), "harmonic": aux["harmonic_laplacian_loss"].item(),
              "true_probe_enstrophy_loss": enstrophy.item(), "true_probe_spectrum_loss": spectrum.item()}
    del out, aux, loss, curl, divcurl, enstrophy, spectrum, probe_loss
    record = trainer.fit(loader, epochs=training["max_epochs"], save_interval=training["save_interval"])[-1]
    if trainer.global_step != start_step + 1:
        raise RuntimeError("expected exactly one official training update")
    trained = checkpoint._make_filename(trainer.current_epoch, trainer.global_step)
    result["resume_verification"] = verify_candidate_resume(trainer, trained, loader)
    result["train_metrics"] = record
    result["gradient_norms"] = {name: checked_grad_norm(param.grad, name) for name, param in
                 (("encoder", codec.encoder.stem_conv.weight), ("A_projection", codec.head.a_proj.weight),
                  ("phi_projection", codec.head.phi_proj.weight), ("enstrophy_head", codec.probe.enstrophy_head.weight),
                  ("spectrum_head", codec.probe.spectrum_head.weight))}
    result["gradient_norms_phase"] = "after gradient clipping in Flow3DStage1Trainer.train_step"
    group, = trainer.optimizer.param_groups
    result["training_protocol"] = {
        **config["candidate_training"], "batch_size": loader.batch_size, "amp": trainer.use_amp,
        "amp_dtype": trainer.amp_dtype_str, "cpu_threads": torch.get_num_threads(), "num_workers": loader.num_workers,
        "learning_rate": group["lr"], "betas": list(group["betas"]), "weight_decay": group["weight_decay"],
        "optimizer": type(trainer.optimizer).__name__, "ema": trainer.ema_model is not None,
        "scheduler": training["scheduler"], "trained_checkpoint": trained.name,
        "trained_checkpoint_sha256": sha256_file(trained), "split_sha256": contract["split_sha256"],
        "dataset_manifest_sha256": contract["dataset_manifest_sha256"],
        "start_epoch": start_epoch, "start_global_step": start_step, "trained_epoch": trainer.current_epoch,
        "trained_global_step": trainer.global_step, "updates_in_run": trainer.global_step - start_step,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": config["runtime"]["cublas_workspace_config"],
    }
    with torch.no_grad():
        result["additional_forward_only"] = []
        for norm, head in (("group_norm", "head_b"), ("affine_free_rmsnorm", "head_a")):
            alternate = deepcopy(config)
            alternate["head"]["type"] = head
            alternate["latent_norm"]["type"] = norm
            branch = Flow3DStage1Autoencoder.from_config(alternate).to(DEVICE).eval()
            check = branch(fields[:1], geo, b=b[:1], spacing_zyx=train["spacing_star"])
            assert all(check[k].isfinite().all() for k in ("z_clean", "phys_fields")) and b[:1].isfinite().all()
            result["additional_forward_only"].append({"norm": norm, "head": head, "initialization": "seeded random",
                                                      "z_shape":list(check["z_clean"].shape), "si_shape":list(check["phys_fields"].shape)})
            del check, branch
    export_contract = {**contract, "original_checkpoint_sha256": sha256_file(trained), "dataset_manifest_binding": "training"}
    frozen = CheckpointManager(output, model_name="g15_candidate_head_b_frozen", contract=export_contract)
    frozen_path = frozen.save_checkpoint(trainer.current_epoch, trainer.global_step, codec, optimizer=None,
                                         config=config, include_rng=False)
    codec.zero_grad(set_to_none=True)
    return codec.eval().requires_grad_(False), frozen, frozen_path, export_contract, result


@torch.no_grad()
def encode(codec, row):
    fields, b, geom = normalize(row)
    z = torch.stack([codec.encode(x[None], geom)[0].float() for x in fields])
    return z, b, geom


def train_fm(row, z, b):
    model = FlowMatchingForecaster(256, width=64, candidate_conditions=True, structured_actions=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    rng = torch.Generator(device=DEVICE).manual_seed(20261124)
    results = []
    tracked = {"clip_projection":model.conditions.projections[0].weight,
               "expanded_physics":model.conditions.projections[1].weight, "history_clock":model.history_clock.weight,
               "conditional_background":model.background_condition.weight, "FM_velocity":model.flow_state.weight}
    # The last layer of the background rate starts at zero. The second genuine window
    # propagates gradients into its condition features after the first optimizer step.
    for start in range(2):
        origin = [float(row["time_physical_s"][start+3])]
        optimizer.zero_grad(set_to_none=True)
        velocity, bg = _two_step_loss(model, z[None, start:start+6], b[None, start:start+6], [row["conditions"]],
                                      origin, 4, rng, context_noise=.01)
        (velocity + bg).backward()
        grads = {k:None if v.grad is None else float(v.grad.norm()) for k,v in tracked.items()}
        if start == 1 and any(v is None or not np.isfinite(v) or v <= 0 for v in grads.values()):
            raise ValueError(f"missing or invalid gradient on a candidate trainable path: {grads}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        results.append({"issue_step":int(row["step_indices"][start+3]), "velocity_mse": velocity.item(),
                        "scaled_b_mse": bg.item(), "gradient_norms": grads})
    return model.eval(), {"updates":results}


@torch.no_grad()
def sample(model, codec, row, z, b, geo, cond, seed):
    future, stats = model.rollout_member(z[:4], b[:4], cond, float(row["time_physical_s"][3]), 2, seed=seed)
    decoded = np.stack([codec.decode(zi[None], geo, b=bi[None], spacing_zyx=row["spacing_star"])["phys_fields"][0].cpu().numpy()
                        for zi, bi in zip(future, stats, strict=True)])
    assert np.isfinite(decoded).all()
    return decoded, stats.cpu().numpy()


def difference(a, b, fluid):
    error = (a.astype(np.float64) - b.astype(np.float64))[:, fluid]
    return {"velocity_vector_rms_m_s": float(np.sqrt(np.sum(error[:3]**2, axis=0).mean())), "pressure_rms_pa": float(np.sqrt((error[3]**2).mean()))}


def paired_score(base_prediction, changed_prediction, base_truth, changed_truth, fluid):
    predicted = changed_prediction.astype(np.float64) - base_prediction
    reference = changed_truth.astype(np.float64) - base_truth
    p, q = predicted[:3, fluid].reshape(-1), reference[:3, fluid].reshape(-1)
    p_norm, q_norm = np.linalg.norm(p), np.linalg.norm(q)
    return {"delta_rmse": difference(predicted, reference, fluid),
            "velocity_magnitude_ratio": float(p_norm / q_norm) if q_norm else None,
            "velocity_direction_cosine": float(np.dot(p, q) / (p_norm * q_norm)) if p_norm and q_norm else None}


def future_action(condition, times, value, issue):
    condition = deepcopy(condition)
    condition["action_schedule"] = [value] * len(times)
    condition["known_mask"]["action_schedule"] = condition["valid_mask"]["action_schedule"] = True
    condition["extra_metadata"] = {"action_known_at_time_s": issue, "exogenous": True, "action_channel": "inlet_velocity",
                                  "action_times_s": times.tolist(), "action_unit": "m/s"}
    return condition


@torch.no_grad()
def evaluate_fm(model, codec, row, z, b, geo, observed_future):
    cond = row["conditions"]
    origin = float(row["time_physical_s"][3])
    dt = cond["dt_phys_s"]
    fluid = row["geometry"][0].astype(bool)
    ctx = model.context(z[:4][None], b[:4][None], [cond], [origin], 1)
    slots = model.conditions([cond], z[:4][None], b[:4][None],
                             origin_times_s=[origin], target_times_s=[origin + dt])
    if slots.shape != (1, 5, 256):
        raise ValueError(f"expected five 256-dimensional condition tokens, got {slots.shape}")
    nspots = np.prod(z.shape[-3:])
    assert ctx.keys.shape[-2] == 4 * (nspots + 5)
    result = {"spatial_tokens": int(nspots), "candidate_memory_tokens": ctx.keys.shape[-2], "leads": 2,
              "condition_token_shape": list(slots.shape), "seeds": SEEDS, "known_conditions": cond, "nfe": {}}
    for nfe in (1, 2, 4):
        model.ode_steps = nfe
        torch.cuda.synchronize()
        start = time.monotonic()
        members = [sample(model, codec, row, z, b, geo, cond, seed) for seed in SEEDS]
        mean_field = (members[0][0].astype(np.float64) + members[1][0]) / 2
        torch.cuda.synchronize()
        result["nfe"][nfe] = {"seconds": time.monotonic() - start, "velocity_calls": nfe * 2 * len(SEEDS),
                                "last_si_mean_rmse": difference(mean_field[-1], observed_future[1], fluid),
                                "si_ensemble_scores_by_lead": [score_forecast_frame_si(
                                    np.stack([m[0][h] for m in members]), observed_future[h], fluid) for h in range(2)],
                                "member_spread": difference(members[1][0][-1], members[0][0][-1], fluid)}
        assert result["nfe"][nfe]["member_spread"]["velocity_vector_rms_m_s"] > 0
    ref, ref_b = members[0]
    actual_b = Flow3DNormalizer().fit_frame(ref[-1], fluid).as_array()
    result["b_predicted"] = ref_b[-1].tolist()
    result["b_measured_on_decoded_field"] = actual_b.tolist()
    result["wall"] = evaluate_cylinder_boundary_conditions(
        ref[-1], fluid, row["geometry"][1], row["spacing_m"],
        reference_4ch=observed_future[1], cylinder_diameter_m=cond["diameter_m"],
    ).to_dict()
    masked = deepcopy(cond)
    masked["known_mask"]["text_prompt"] = False
    without_text, _ = sample(model, codec, row, z, b, geo, masked, SEEDS[0])
    observed = difference(without_text[-1], ref[-1], fluid)
    assert observed["velocity_vector_rms_m_s"] > 0
    result["text_mask_ablation"] = {"paired_change": observed, "masked_vs_CFD": difference(without_text[-1], observed_future[1], fluid),
                                   "text_vs_CFD": difference(ref[-1], observed_future[1], fluid)}
    changed_prompt = deepcopy(cond)
    changed_prompt["text_prompt"] = "Water flowing past a circular cylinder."
    natural, _ = sample(model, codec, row, z, b, geo, changed_prompt, SEEDS[0])
    result["new_natural_prompt_sensitivity"] = difference(natural[-1], ref[-1], fluid)
    assert result["new_natural_prompt_sensitivity"]["velocity_vector_rms_m_s"] > 0
    tones = np.asarray([origin + dt, origin + 2 * dt])
    control = future_action(cond, tones, 0., origin)
    treatment = future_action(cond, tones, .25, origin)
    treatment["extra_metadata"].update(action_direction_xyz=[1., 0., 0.], action_frequency_hz=2.)
    control["extra_metadata"].update(action_direction_xyz=[1., 0., 0.], action_frequency_hz=2.)
    no_action, _ = sample(model, codec, row, z, b, geo, control, SEEDS[0])
    with_action, _ = sample(model, codec, row, z, b, geo, treatment, SEEDS[0])
    late = deepcopy(treatment)
    late["extra_metadata"]["action_known_at_time_s"] = origin + 0.1
    with_late, _ = sample(model, codec, row, z, b, geo, late, SEEDS[0])
    np.testing.assert_array_equal(with_late, ref)
    changed_bc = deepcopy(cond)
    changed_bc["boundary_condition_id"] = "fixture_no_slip_wall"
    changed_bc["known_mask"]["boundary_condition_id"] = changed_bc["valid_mask"]["boundary_condition_id"] = True
    bc_field, _ = sample(model, codec, row, z, b, geo, changed_bc, SEEDS[0])
    response = with_action[-1].astype(np.float64) - no_action[-1]
    actual = difference(with_action[-1], no_action[-1], fluid)
    assert actual["velocity_vector_rms_m_s"] > 0
    result["paired_action_interface"] = {
        "status": "two synthetic schedules on one genuine history, common noise; no paired CFD response labels",
        "schedules_m_s": [0., .25], "predicted_response_rms": actual,
        "predicted_signed_mean_velocity_xyz_m_s": response[:3, fluid].mean(-1).tolist(),
        "late_publication_exactly_masked": True, "cf_truth_direction_accuracy": None,
        "scorer_zero_response_fixture": paired_score(no_action[-1], with_action[-1], observed_future[1], observed_future[1], fluid),
    }
    plan_checks = {}
    for key, new_value in (("action_direction_xyz", [0., 1., 0.]), ("action_frequency_hz", 3.)):
        changed = deepcopy(treatment)
        changed["extra_metadata"][key] = new_value
        field, _ = sample(model, codec, row, z, b, geo, changed, SEEDS[0])
        delta = difference(field[-1], with_action[-1], fluid)
        if delta["velocity_vector_rms_m_s"] <= 0:
            raise ValueError(f"the changed {key} did not reach the forecast")
        plan_checks[key] = delta
    result["paired_action_interface"]["synthetic_plan_feature_sensitivity"] = plan_checks
    # A known analytic response also checks the signed, nonzero-target branch of the scorer.
    zero = np.zeros((4, 1, 1, 1))
    unit = zero.copy()
    unit[0] = 1.
    self_check = paired_score(zero, -2*unit, zero, unit, np.ones((1,1,1), dtype=bool))
    assert self_check["velocity_direction_cosine"] == -1 and self_check["velocity_magnitude_ratio"] == 2
    result["paired_action_interface"]["analytic_scorer_fixture"] = self_check
    result["synthetic_boundary_id_sensitivity"] = difference(bc_field[-1], ref[-1], fluid)
    assert result["synthetic_boundary_id_sensitivity"]["velocity_vector_rms_m_s"] > 0
    return result, ref


def reload_shard(out, role, manifest, index, expected):
    """Read the entire forecast record from disk, validating every field against the export."""
    name = f"{role}.npz"
    if sha256_file(out/name) != manifest["shards_sha256"][name]:
        raise ValueError("candidate cache shard changed")
    with np.load(out/name, allow_pickle=False) as reader:
        if set(reader.files) != set(expected):
            raise ValueError("candidate cache keys changed")
        record = {key:reader[key] for key in reader.files}
    for key, value in expected.items():
        np.testing.assert_array_equal(record[key], value, err_msg=f"candidate cache {role}: {key}")
    for key in ("role", *CACHE_ID):
        record[key] = record[key].item()
    identity = index["segments"][role]
    if (record["role"] != role or record["case"] != identity["trajectory"]
            or record["ancestor"] != identity["ancestor"] or record["sha256"] != identity["source_sha256"]):
        raise ValueError("candidate cache split or identity mismatch")
    record["conditions"] = json.loads(record.pop("conditions_json").item())
    record["spacing_star"] = tuple(record["spacing_star"])
    for key in ("z_clean", "b"):
        record[key] = torch.from_numpy(record[key]).to(DEVICE)
    return record


def main():
    code_sha256 = sha256_file(Path(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", Path(__file__).resolve().parents[1] / "artifacts/model")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--resume-codec", type=Path, help="continue a matching single-frame Stage 1 training checkpoint for one epoch")
    args = parser.parse_args()
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(args.clip_weights.resolve())
    root = args.archive_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"verification.json").exists() or (out/"forecaster.pt").exists():
        raise FileExistsError("candidate outputs exist; choose a fresh output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(16)
    torch.manual_seed(1503)
    torch.cuda.manual_seed_all(1503)
    torch.cuda.reset_peak_memory_stats()
    bundle = root/"g2_tenstep_v1/head_b/cache"
    index = json.loads((bundle/"index.json").read_text())
    parent = json.loads((bundle/"cache_manifest.json").read_text())
    assert sha256_file(bundle/"index.json") == parent["cache_index_sha256"]
    split = json.loads((bundle/"downstream_split.json").read_text())
    assert sha256_file(bundle/"downstream_split.json") == index["downstream_split_sha256"]
    dataset = Path(split["dataset_dir"])
    train = load_case(dataset, index, "train")
    dev = load_case(dataset, index, "val")
    assert train["ancestor"] != dev["ancestor"]
    codec, frozen, weights, contract, codec_report = train_codec(bundle, train, dataset, out, args.resume_codec)
    shards = {}
    for role, segment in (("train", train), ("val", dev)):
        zi, bi, _ = encode(codec, segment)
        shards[role] = {"z_clean": zi.cpu().numpy(), "b": bi.cpu().numpy(),
                        "conditions_json": json.dumps(segment["conditions"], sort_keys=True, allow_nan=False),
                        "role": role, **{k:segment[k] for k in CACHE_ARRAYS + CACHE_ID}}
        np.savez_compressed(out/f"{role}.npz", **shards[role])
    store(out/"index.json", {"format": CACHE_FORMAT, "checkpoint_sha256": sha256_file(weights),
                             "contract_sha256": sha256_json(contract), "shards": ["train.npz", "val.npz"],
                             "segments": {k:{"trajectory":r["case"], "ancestor":r["ancestor"], "source_sha256":r["sha256"]}
                                          for k,r in (("train",train),("val",dev))}})
    manifest = out/"cache_manifest.json"
    frozen.create_frozen_manifest(weights, cache_index="index.json", output_path=manifest)
    saved = json.loads(manifest.read_text())
    if saved["cache_index_sha256"] != sha256_file(out/"index.json"):
        raise ValueError("candidate cache index changed")
    cache_index = json.loads((out/"index.json").read_text())
    if cache_index["format"] != CACHE_FORMAT or cache_index["checkpoint_sha256"] != saved["checkpoint_sha256"]:
        raise ValueError("candidate short-window cache is bound to a different codec")
    # SI observations feed only the standalone raw forecast and independent scoring.
    raw_history_fields, observed_future = np.split(dev["fields"], [4])
    del train, dev, zi, bi, segment
    train = reload_shard(out, "train", saved, cache_index, shards["train"])
    dev = reload_shard(out, "val", saved, cache_index, shards["val"])
    del shards
    if train["ancestor"] == dev["ancestor"]:
        raise ValueError("train and development shards share a solver ancestor")
    z, b = train.pop("z_clean"), train.pop("b")
    vz, vb = dev.pop("z_clean"), dev.pop("b")
    geo = torch.from_numpy(dev["geometry"][None]).to(DEVICE)
    model, training = train_fm(train, z, b)
    scores, single_prediction = evaluate_fm(model, codec, dev, vz, vb, geo, observed_future)
    # The encoder is frozen. The vocabulary contains prompt features without CFD targets.
    metadata = {"member_seeds": SEEDS, "ode_steps": model.ode_steps, "source_sigma": model.source_sigma,
                "history_length": 4, "cache_manifest_sha256": sha256_file(manifest), "purpose": "candidate wiring only"}
    save_flow_matching(model, out/"forecaster.pt", metadata)
    reload, _ = load_flow_matching(out/"forecaster.pt", device=DEVICE)
    reproduced, _ = sample(reload, codec, dev, vz, vb, geo, dev["conditions"], SEEDS[0])
    np.testing.assert_array_equal(reproduced, single_prediction)
    raw = out/"raw_history.npz"
    np.savez_compressed(raw, fields=raw_history_fields, geometry=dev["geometry"], trajectory_id=dev["case"],
                        conditions_json=json.dumps(dev["conditions"]), spacing_zyx_m=dev["spacing_m"],
                        **{k:dev[k][:4] for k in ("time_physical_s","time_nondim_ctu","step_indices")},
                        **predict_from_history._LAYOUT)
    args_cli = ["--history", str(raw), "--cache-manifest", str(manifest), "--model", str(out/"forecaster.pt"),
                "--flow-matching", "--latent-probe", "--horizon", "2", "--device", "cuda:0"]
    fast_checks = {}
    for name, members, extra in (("raw_cli", 1, ["--member-seed", str(SEEDS[0])]), ("ensemble", 2, [])):
        full_path, fast_path = out/f"{name}.npz", out/f"{name}_latent.npz"
        predict_from_history.main([*args_cli, *extra, "--output", str(full_path)])
        predict_from_history.main([*args_cli, *extra, "--latent-only", "--output", str(fast_path)])
        with np.load(full_path, allow_pickle=False) as full, np.load(fast_path, allow_pickle=False) as fast:
            if members == 1:
                np.testing.assert_array_equal(full["fields"], single_prediction)
            np.testing.assert_array_equal(full["target_step_indices"], dev["step_indices"][4:6])
            assert "fields" not in fast and "decoded_b" not in fast
            for key, dim in (("predicted_b", 6), ("probe_enstrophy_tilde", 1), ("probe_log_spectrum_tilde", 16)):
                assert fast[key].shape == (members, 2, dim)
                np.testing.assert_array_equal(full[key], fast[key])
            fast_checks[name] = {"members":members, "leads":2, "layout":str(fast["latent_probe_layout"]),
                                 "fast_matches_full":True, "decode_b_shape":list(full["decoded_b"].shape)}
    result = {"format": REPORT_FORMAT,
              "scope": "one codec update in this run, two FM updates from initialization; one development origin; held-out dynamics excluded",
              "codec": codec_report, "fm_train": training, "fm_eval": scores, "clip_weights_sha256": CLIP_SHA256,
              "code_sha256": code_sha256, "condition_sources": CONDITION_SOURCES,
              "cache_roundtrip": {"format": CACHE_FORMAT, "roles": ["train", "val"], "verified_all_values": True,
                                  "fields": ["role", "conditions_json", "z_clean", "b", *CACHE_ARRAYS, *CACHE_ID],
                                  "conditions_known_valid_masks": True,
                                  "fm_training_and_dev_use_restored_inputs": True, "raw_truth_external_to_shards": True},
              "clip_runtime": "OpenAI CLIP ViT-B/32 pretrained text tower, L2-normalized output, frozen",
              "clip_cached_prompts": list(model.conditions.clip_prompts.features), "raw_cli_exact_match": True, "fast_cli":fast_checks,
              "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated()/2**30, "sources": {}}
    for group, r in (("train", train), ("dev", dev)):
        result["sources"][group] = {k:r[k] for k in ("case", "source", "ancestor", "sha256")}
        result["sources"][group]["steps"] = r["step_indices"].tolist()
    result["hashes"] = {name:sha256_file(out/name) for name in (
        codec_report["training_protocol"]["trained_checkpoint"], weights.name, "forecaster.pt", "cache_manifest.json", "raw_history.npz", "raw_cli.npz", "train.npz", "val.npz")}
    store(out/"verification.json", result)
    print(json.dumps({"verified": str(out/"verification.json"), "peak_gib": result["peak_cuda_allocated_gib"]}), flush=True)


if __name__ == "__main__":
    main()
