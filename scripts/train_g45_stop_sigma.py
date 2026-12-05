"""Train the G44 B_off comparison with the direct SI-to-velocity-scale gradient stopped."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import PROJECT, check_sources, read
from scripts.train_g43_rollout import TrainingInputs, verified_checkpoint
from scripts.train_g44_feedback import ARCHIVE, BASE_CONFIG, train
from scripts.verify_candidate_resume import model_state_sha256

from flow3d.data.latent_cache import _model_from_payload
from stage1.io.checkpoint import CheckpointManager, sha256_file

ARM = "B_stop_sigma"
OUT = ARCHIVE / "g45_velocity_scale_gradient"
G44 = ARCHIVE / "g44_stage2_feedback"
CONTROL = G44 / "train/B_off/update540"
DESIGN = PROJECT / "configs/flow3d/g45_velocity_scale_gradient.yaml"


def stop_velocity_scale_gradient(background):
    """Preserve all six SI decoder inputs but stop the derivative for sigma_uvw."""
    if background.ndim != 2 or background.shape[1] != 6:
        raise ValueError("Expected the six-component predicted background [B,6]")
    return torch.cat(
        (background[:, :4], background[:, 4:5].detach(), background[:, 5:]), dim=1
    )


class TerminalCodec:
    """The G44 B trainer calls this decoder only for its terminal physical-field loss."""

    def __init__(self, codec):
        self.codec = codec

    def decode(self, latent, geometry, *, b, spacing_zyx):
        return self.codec.decode(
            latent, geometry, b=stop_velocity_scale_gradient(b), spacing_zyx=spacing_zyx
        )

    def parameters(self):
        return self.codec.parameters()

    def state_dict(self):
        return self.codec.state_dict()

    def __getattr__(self, name):
        return getattr(self.codec, name)


def write_json(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_first_forward(paths, cfg, data, codec, reference):
    # At identical weights, state and RNG, test the decoded field and both independent
    # decoder-input derivatives against G44 before taking an optimizer step.
    model, _, parent = verified_checkpoint(paths["forecaster"].parent, 270)
    model.history_secant = False
    model.cuda().train()
    row = reference["history"][0]
    z, b, si, hashes = data.batch(row["windows"], 2, True)
    assert hashes == row["terminal_target_si_sha256"]
    geometry = data.geo_device[[s for s, _, _ in row["windows"]]]
    conditions = [data.segments[s]["conditions"] for s, _, _ in row["windows"]]
    times = [data.segments[s]["time_physical_s"][i + 3] for s, i, _ in row["windows"]]
    from flow3d.training.rollout_objective import rollout_objective

    captured = []

    def capture(latent, background):
        field = codec.decode(latent, geometry, b=background, spacing_zyx=data.spacing)[
            "phys_fields"
        ]
        captured.append(field)
        return field

    rng = [
        torch.Generator(device="cuda").manual_seed(row[k])
        for k in ("supervised_seed", "rollout_seed")
    ]
    obj = rollout_objective(
        model,
        z.cuda(),
        b.cuda(),
        conditions,
        times,
        2,
        *rng,
        arm="B",
        decode_si=capture,
        target_si=si.cuda(),
        fluid_mask=geometry[:, 0],
        context_noise=cfg["fine_tuning"]["context_noise"],
        trace=True,
    )
    assert len(captured) == 1
    latent, background = obj.states[-1]
    for k in ("total", "cfm", "background", "physical", "velocity_mse", "pressure_mse"):
        torch.testing.assert_close(
            getattr(obj, k).detach().cpu(), torch.as_tensor(row[k]), rtol=0, atol=0
        )
    replacement = TerminalCodec(codec).decode(
        latent, geometry, b=background, spacing_zyx=data.spacing
    )["phys_fields"]
    assert torch.equal(captured[0], replacement)
    # Both decoder paths receive exactly the same dL/dfield supplied by the actual SI objective.
    (dfield,) = torch.autograd.grad(obj.physical, captured[0], retain_graph=True)
    dz, db = torch.autograd.grad(
        captured[0], (latent, background), dfield, retain_graph=True
    )
    dz_replaced, db_replaced = torch.autograd.grad(
        replacement, (latent, background), dfield
    )
    torch.testing.assert_close(dz_replaced, dz, rtol=2e-5, atol=2e-9)
    assert dz.norm() > 0 and (db.abs().amax(dim=0) > 0).all()
    keep = [0, 1, 2, 3, 5]
    assert (
        torch.equal(db_replaced[:, keep], db[:, keep])
        and torch.count_nonzero(db_replaced[:, 4]) == 0
    )
    (bg_grad,) = torch.autograd.grad(obj.background.mean(), background)
    assert (bg_grad[:, 4] != 0).any() and all(
        p.grad is None for p in codec.parameters()
    )
    assert parent["final_parameter_sha256"] == model_state_sha256(
        dict(model.named_parameters())
    )
    return {
        "native_first_batch": row["windows"],
        "identical_forward_and_original_losses": True,
        "pressure_and_mean_derivatives_preserved": True,
        "latent_derivative_max_abs_diff": (dz_replaced - dz).abs().max().item(),
        "endpoint_b_gradient_control": db.tolist(),
        "endpoint_b_gradient_candidate": db_replaced.tolist(),
        "background_target_gradient": bg_grad.tolist(),
        "cfm_and_fifo_code_unchanged": True,
        "optimizer_updates": 0,
    }


def verify(root, control, cfg):
    model, opt, row = verified_checkpoint(root / "train" / ARM / "update540", 540)
    _, reference_opt, orig = verified_checkpoint(CONTROL, 540)
    assert orig["checkpoint_sha256"] == control["checkpoint_sha256"]
    assert len(row["history"]) == row["optimizer_updates_this_arm"] == 270
    for k in (
        "actual_schedule_sha256",
        "exposures_this_arm",
        "frozen_calibrated_codec_state_sha256",
        "adamw_state_slots",
    ):
        assert row[k] == orig[k]
    assert row["adamw_state_slots"] == 67 and row["exposures_this_arm"] == 540
    bound = row["bindings"]
    for k in (
        "parent_checkpoint_sha256",
        "parent_optimizer_sha256",
        "parent_parameter_sha256",
        "seed",
        "nfe",
        "horizon",
        "schedule_sha256",
        "pressure_head_sha256",
        "training_secant",
        "objective_sha256",
        "fm_model_code_sha256",
        "fm_io_code_sha256",
        "shared_training_code_sha256",
        "loss_arm",
    ):
        assert bound[k] == orig["bindings"][k]
    assert (
        row["blind_used"] is False
        and row["metadata"]["training_arm"] == ARM
        and not model.history_secant
    )
    assert (
        opt["param_groups"] == reference_opt["param_groups"]
        and bound["stop_terminal_si_b_index"] == 4
    )
    assert bound["parent_checkpoint_sha256"] == cfg["sources"]["forecaster"]["sha256"]
    for step, (a, b) in enumerate(
        zip(row["history"], orig["history"], strict=True), 271
    ):
        assert a["optimizer_step"] == b["optimizer_step"] == step
        for key in (
            "archive_batch_1based",
            "windows",
            "terminal_target_si_sha256",
            "supervised_seed",
            "rollout_seed",
            "euler_nfe",
            "bridge_nfe",
        ):
            assert a[key] == b[key]
        assert (
            len(a["terminal_target_si_sha256"]) == 2
            and a["euler_nfe"] == 8
            and a["bridge_nfe"] == 2
        )
    for key in (
        "total",
        "physical",
        "velocity_mse",
        "pressure_mse",
        "cfm",
        "background",
    ):
        assert row["history"][0][key] == orig["history"][0][key]
    assert bound["registered_design_sha256"] == sha256_file(DESIGN)
    dest = root / "train/verification.json"
    write_json(
        dest,
        {
            "arm": ARM,
            "control": "G44/B_off",
            "complete": True,
            "verified_step_range": [271, 540],
            "same_windows": 540,
            "same_terminal_CFD_hashes": 540,
            "matched_noise_seed_pairs": 270,
            "optimizer_slots_at_540": 67,
            "hyperparameters_and_schedule_match_control": True,
            "gradient_check_sha256": sha256_file(root / "train/first_batch.json"),
            "checkpoint_sha256": row["checkpoint_sha256"],
            "optimizer_sha256": row["optimizer_sha256"],
            "control_checkpoint_sha256": orig["checkpoint_sha256"],
            "frozen_codec_state_sha256": row["frozen_calibrated_codec_state_sha256"],
            "bindings": bound,
            "training_s": row["elapsed_training_s"],
            "peak_gib": row["peak_cuda_allocated_bytes"] / 2**30,
            "clipped_batches": row["gradient_clipped_batches"],
            "blind_used": False,
        },
    )
    print(dest, flush=True)


def main(root):
    cfg = yaml.safe_load(BASE_CONFIG.read_bytes())
    control = read(CONTROL / "training_summary.json")
    control_receipt = read(G44 / "train/verification.json")["arms"]["B_off"]
    assert (
        sha256_file(CONTROL / "forecaster.pt")
        == control["checkpoint_sha256"]
        == control_receipt["checkpoint_sha256"]
    )
    bound = control["bindings"]
    sources = {
        "config_sha256": BASE_CONFIG,
        "training_code_sha256": PROJECT / "scripts/train_g44_feedback.py",
        "shared_training_code_sha256": PROJECT / "scripts/train_g43_rollout.py",
        "objective_sha256": PROJECT / "src/flow3d/training/rollout_objective.py",
        "fm_model_code_sha256": PROJECT / "src/flow3d/models/flow_matching.py",
        "fm_io_code_sha256": PROJECT / "src/flow3d/training/flow_matching.py",
    }
    for key, path in sources.items():
        assert sha256_file(path) == bound[key]
    bindings = {
        **bound,
        "control_training_code_sha256": bound["training_code_sha256"],
        "control_checkpoint_sha256": control["checkpoint_sha256"],
        "registered_design_sha256": sha256_file(DESIGN),
        "training_code_sha256": sha256_file(__file__),
        "stop_terminal_si_b_index": 4,
    }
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
    codec.head.p_proj.load_state_dict(
        torch.load(paths["pressure_head"], weights_only=True)
    )
    codec_hash = model_state_sha256(codec.state_dict())
    assert codec_hash == control["frozen_calibrated_codec_state_sha256"] and all(
        not p.requires_grad for p in codec.parameters()
    )
    with ExitStack() as stack:
        data = TrainingInputs(cfg, paths, stack, "cuda")
        stack.callback(data.close)
        (root / "train").mkdir(parents=True, exist_ok=True)
        audit = check_first_forward(paths, cfg, data, codec, control)
        write_json(root / "train/first_batch.json", audit)
        print("First forward and gradient check passed", flush=True)
        train(ARM, cfg, paths, data, TerminalCodec(codec), codec_hash, bindings, root)
    verify(root, control, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    main(parser.parse_args().root)
