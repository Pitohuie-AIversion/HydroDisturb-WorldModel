"""Replay the registered G44 batches with and without stopping terminal SI gradients to velocity scale."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import read
from scripts.train_g43_rollout import TrainingInputs, verified_checkpoint
from scripts.train_g44_feedback import ARCHIVE, BASE_CONFIG
from scripts.train_g44_feedback import OUTPUT as G44
from scripts.train_g45_stop_sigma import stop_velocity_scale_gradient
from scripts.verify_candidate_resume import model_state_sha256

from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file

ROOT = ARCHIVE / "g45_velocity_scale_gradient"
HERE = ROOT / "audit"
CANDIDATE = "B_stop_sigma"
ARMS = ("parent_off", "B_off", CANDIDATE)
OTHER = (0, 1, 2, 3, 5)


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(tensor):
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def grad(loss, x):
    (g,) = torch.autograd.grad(loss, x, allow_unused=True, retain_graph=True)
    return torch.zeros_like(x) if g is None else g


def replay(model, codec, batch, record, data, cfg, stop):
    windows = record["windows"]
    z, b, target, hashes = batch
    assert hashes == record["terminal_target_si_sha256"]
    conditions = [data.segments[s]["conditions"] for s, i, issue in windows]
    times = [data.segments[s]["time_physical_s"][i + 3] for s, i, issue in windows]
    geo = data.geo_device[[s for s, i, issue in windows]]
    fields = {}

    def decode(latent, background):
        codec_b = stop_velocity_scale_gradient(background) if stop else background
        assert torch.equal(codec_b, background)
        result = codec.decode(latent, geo, b=codec_b, spacing_zyx=data.spacing)[
            "phys_fields"
        ]
        fields["decoded_field_sha256"] = digest(result)
        return result

    rng = [
        torch.Generator(device="cuda").manual_seed(record[k])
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
        trace=True,
        decode_si=decode,
        target_si=target.cuda(),
        fluid_mask=geo[:, 0],
        context_noise=cfg["fine_tuning"]["context_noise"],
    )
    zz, bb = obj.states[-1]
    fields["z_b_states_sha256"] = [[digest(v) for v in pair] for pair in obj.states]
    fields["outputs"] = {
        k: getattr(obj, k).detach().cpu().tolist()
        for k in (
            "cfm",
            "background",
            "velocity_mse",
            "pressure_mse",
            "physical",
            "total",
        )
    }
    fields["sigma"] = bb[:, 4:].detach().double().cpu().numpy()
    fields["predicted_b"] = bb.detach().cpu().tolist()
    direct_z, direct_b = torch.autograd.grad(obj.physical, (zz, bb), retain_graph=True)
    grads = {
        "si": direct_b,
        "bg": grad(obj.background.mean(), bb),
        "cfm": grad(obj.cfm.mean(), bb),
        "total": grad(obj.total, bb),
    }
    # The total includes H1 supervision as well; test only H2's credit at H1's output.
    h2 = obj.physical + 0.5 * (obj.background[1] + obj.cfm[1])
    earlier = torch.autograd.grad(h2, obj.states[0], allow_unused=True)
    assert all(g is None or not torch.count_nonzero(g) for g in earlier)
    assert not grads["cfm"].count_nonzero()
    torch.testing.assert_close(
        grads["si"] + grads["bg"], grads["total"], rtol=3e-6, atol=1e-10
    )
    expected_bg = (fields["sigma"] - b[:, 5, 4:].double().numpy()) / (
        12 * b[:, 3, 4:].double().numpy() ** 2
    )
    np.testing.assert_allclose(
        grads["bg"][:, 4:].double().cpu().numpy(), expected_bg, atol=2e-10, rtol=3e-6
    )
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in codec.parameters())
    fields["b_grad"] = {k: g.cpu().numpy() for k, g in grads.items()}
    fields["z_grad_sha256"] = digest(direct_z)
    fields["z_grad_norm"] = direct_z.reshape(len(zz), -1).double().norm(dim=1).tolist()
    assert all(v > 0 for v in fields["z_grad_norm"])
    return fields


def check_pair(a, b):
    assert a["decoded_field_sha256"] == b["decoded_field_sha256"]
    assert a["z_b_states_sha256"] == b["z_b_states_sha256"]
    assert a["outputs"] == b["outputs"] and a["predicted_b"] == b["predicted_b"]
    assert b["z_grad_sha256"] == a["z_grad_sha256"]
    g1, g2 = a["b_grad"], b["b_grad"]
    for k in ("bg", "cfm"):
        np.testing.assert_array_equal(g2[k], g1[k])
    for k in ("si", "total"):
        np.testing.assert_array_equal(g2[k][:, OTHER], g1[k][:, OTHER])
    assert np.all(g2["si"][:, 4] == 0)
    np.testing.assert_array_equal(g2["total"][:, 4], g2["bg"][:, 4])


def run(arms):
    cfg = yaml.safe_load(BASE_CONFIG.read_bytes())
    paths = {k: Path(v["path"]) for k, v in cfg["sources"].items()}
    for k in ("forecaster", "codec", "pressure_head", "segments", "train_latents"):
        assert sha256_file(paths[k]) == cfg["sources"][k]["sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(
        ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    )
    flags = read(ARCHIVE / "g30_stage2_training_seeds/study_design.json")[
        "codec_precision"
    ]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(4)
    native = read(G44 / "audit/scale_gradients.json")
    control = read(G44 / "train/B_off/update540/training_summary.json")
    assert (
        not native["blind_used"]
        and not control["blind_used"]
        and len(control["history"]) == 270
    )
    indices = np.rint(np.linspace(0, 269, 12)).astype(int)
    assert [int(i) + 1 for i in indices] == native["phase1_batch_1based"]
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
        for arm in arms:
            folder = (
                paths["forecaster"].parent
                if arm == "parent_off"
                else (ROOT if arm == CANDIDATE else G44) / f"train/{arm}/update540"
            )
            model, _, receipt = verified_checkpoint(
                folder, 270 if arm == "parent_off" else 540
            )
            if arm != "parent_off":
                assert model.history_secant is False
            model.history_secant = False
            model.cuda().train()
            rows, batches = [], []
            for i in indices:
                record = control["history"][i]
                batch = data.batch(record["windows"], 2, True)
                ordinary, stopped = [
                    replay(model, codec, batch, record, data, cfg, flag)
                    for flag in (False, True)
                ]
                check_pair(ordinary, stopped)
                batches.append(
                    {
                        "phase1_batch_1based": int(i) + 1,
                        "archive_batch_1based": record["archive_batch_1based"],
                        **{
                            k: ordinary[k]
                            for k in (
                                "outputs",
                                "decoded_field_sha256",
                                "z_b_states_sha256",
                                "z_grad_sha256",
                                "z_grad_norm",
                            )
                        },
                    }
                )
                for j, w in enumerate(record["windows"]):
                    values = {}
                    for kind, packet in (("ordinary", ordinary), ("stopped", stopped)):
                        values[kind] = {
                            k: (
                                v[j, 4:].astype(np.float64) * packet["sigma"][j]
                            ).tolist()
                            for k, v in packet["b_grad"].items()
                        }
                    n = len(rows)
                    if arm in native["rows"]:
                        ref = native["rows"][arm][n]
                        assert (
                            ref["window"] == w
                            and ref["native_H2_sha256"] == batch[3][j]
                        )
                        for term in values["ordinary"]:
                            np.testing.assert_allclose(
                                values["ordinary"][term],
                                ref["dL_dlog_sigma_uvw_p"][term],
                                atol=3e-9,
                                rtol=4e-6,
                            )
                    rows.append(
                        {
                            "window": w,
                            "target_sha256": batch[3][j],
                            "dL_dlog_sigma_u_p": values,
                            "ordinary_si_dL_db": ordinary["b_grad"]["si"][j].tolist(),
                            "stopped_si_dL_db": stopped["b_grad"]["si"][j].tolist(),
                            "predicted_b": ordinary["predicted_b"][j],
                        }
                    )
            assert (
                model_state_sha256(dict(model.named_parameters()))
                == receipt["final_parameter_sha256"]
            )
            assert model_state_sha256(codec.state_dict()) == codec_hash
            summary = {}
            for k in ("ordinary", "stopped"):
                summary[k] = {}
                for term in ("si", "bg", "cfm", "total"):
                    array = np.array([r["dL_dlog_sigma_u_p"][k][term] for r in rows])
                    summary[k][term] = {
                        "mean_signed_u_p": array.mean(0).tolist(),
                        "positive_u_p": (array > 0).sum(0).tolist(),
                        "negative_u_p": (array < 0).sum(0).tolist(),
                        "zero_u_p": (array == 0).sum(0).tolist(),
                    }
            out = {
                "arm": arm,
                "model_sha256": receipt["checkpoint_sha256"],
                "codec_state_sha256": codec_hash,
                "preselected_phase1_batches_1based": native["phase1_batch_1based"],
                "batches": batches,
                "rows": rows,
                "summary": summary,
                "bitwise_equal_fields_states_losses": True,
                "bitwise_equal_direct_si_latent_gradient": True,
                "bitwise_equal_other_five_physical_channel_gradients": True,
                "zero_physical_velocity_scale_direct_gradient": True,
                "background_gradient_preserved_and_analytic": True,
                "fifo_H2_to_H1_cut": True,
                "cfm_direct_to_H2_b_zero": True,
                "model_parameters_unmodified": True,
                "native_G44_artifact_sha256": sha256_file(
                    G44 / "audit/scale_gradients.json"
                ),
                "audit_code_sha256": sha256_file(__file__),
                "selector_code_sha256": sha256_file(
                    Path(stop_velocity_scale_gradient.__code__.co_filename)
                ),
                "no_updates": True,
                "blind_used": False,
            }
            save(HERE / f"gradient_{arm}.json", out)
            print(arm, summary["stopped"], flush=True)
    if all((HERE / f"gradient_{arm}.json").exists() for arm in ARMS):
        checked = {arm: read(HERE / f"gradient_{arm}.json") for arm in ARMS}
        assert len({x["audit_code_sha256"] for x in checked.values()}) == 1
        assert len({x["selector_code_sha256"] for x in checked.values()}) == 1
        save(
            HERE / "gradient_paths.json",
            {"arms": checked, "all_checks_passed": True, "blind_used": False},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    run(parser.parse_args().arms)
