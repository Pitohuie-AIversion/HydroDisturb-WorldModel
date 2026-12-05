"""Trace optional Stage 1 curl/statistics supervision and a finite Helmholtz projection on one training CFD frame."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import torch

from flow3d.data.adapters import _grid_spacing
from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_div_h
from flow3d.training.field_losses import stat_consistency_loss, vorticity_loss
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.run_architecture_probe_pipeline import frame_sample, read, write
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


def exercise(root, output, device):
    old = read(root / "g9_stage1_stage2_continuation/stage1/run/training_summary.json")
    identity = old["split_identity"]
    bundle = root / "g13_forecast_lock/bundle"
    manifest = read(bundle / "cache_manifest.json")
    payload = CheckpointManager(bundle).verify_checkpoint(bundle / manifest["checkpoint"], manifest["checkpoint_sha256"])
    if payload["contract"]["split_sha256"] != sha256_json(identity):
        raise ValueError("unexpected A854 split identity")
    name, case, step = identity["splits"]["train"][0]
    if case not in {"re1m_wm_50steps", "re200k_wm_50steps", "re350k_wm_50steps"}:
        raise ValueError("expected an original Stage 1 train case")
    path = root / "g1_ab_plateau_20261123/data" / name
    if sha256_file(path) != identity["files"][name]:
        raise ValueError("source digest differs from the registered training file")
    cfg = deepcopy(old["config"])
    cfg["head"].update(helmholtz_projection=True, helmholtz_iters=8, helmholtz_method="jacobi", helmholtz_omega=.8)
    cfg["training"].update(ema=False, scheduler="constant", weight_decay=0., learning_rate=2e-5)
    cfg["runtime"].update(num_gpus=1 if device.type == "cuda" else 0, cpu_threads=16)
    cfg["loss"].update(reconstruction_weight=0., pressure_weight=0., divergence_weight=0., first_shell_velocity_weight=0.,
                       vorticity_weight=.01, stat_consistency_weight=.01)
    normalizer = Flow3DNormalizer(**cfg["normalizer"])
    with h5py.File(path, "r") as source:
        i, = np.flatnonzero(source["step_indices"][:] == step)
        spacing = _grid_spacing(source, source["flow_fields"].shape, source.attrs["cylinder_diameter_m"])
        batch = collate_flow3d_stage1([frame_sample(source, int(i), case, normalizer, spacing)])
    model = Flow3DStage1Autoencoder.from_config(cfg)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    trainer = Flow3DStage1Trainer(model, cfg, device=device, num_gpus=cfg["runtime"]["num_gpus"], amp=False,
                                  save_dir=output.parent)
    x, geom, b = (batch[k].to(device) for k in ("norm_field", "geometry", "b"))
    fluid, spacing = geom[:, :1] > .5, batch["spacing_star"]
    raw = []
    handle = model.head.proj.register_forward_hook(lambda mod, args, result: raw.append(result))
    try:
        out = model(x, geom, b=b, spacing_zyx=spacing)
    finally:
        handle.remove()
    predicted = out["norm_fields"]
    phi = out["head_aux"]["phi"]
    if phi is None or not phi.isfinite().all():
        raise ValueError("finite-iteration projection failed to produce a potential")
    phi_shape = list(phi.shape)
    m1 = torch_build_full_3d_stencil_mask(fluid[:, 0]).bool()
    def divergence_rms(field):
        divergence = torch_div_h(field[:,0], field[:,1], field[:,2], spacing, mask=fluid[:, 0])
        return float(divergence[m1].square().mean().sqrt().detach())

    before, after = divergence_rms(raw[0]), divergence_rms(predicted)
    if not 0 <= after < before:
        raise ValueError("expected reduced normalized divergence on this training frame")
    torch.testing.assert_close(raw[0][:, 3], predicted[:, 3], rtol=0, atol=0)
    pair = {"vorticity": vorticity_loss(predicted, x, fluid, spacing),
            "stat_consistency": stat_consistency_loss(predicted, fluid, b, *trainer.scale_floors)}
    results = {}
    for key, loss in pair.items():
        grads = torch.autograd.grad(loss, (model.encoder.stem_conv.weight, model.head.proj.weight), retain_graph=True)
        results[key] = {"loss": float(loss.detach()), "encoder_gradient_l2": float(grads[0].norm()),
                        "head_gradient_l2": float(grads[1].norm())}
        if any(not np.isfinite(v) or v <= 0 for v in results[key].values()):
            raise ValueError("disconnected or non-finite isolated physical supervision")
    field = out["phys_fields"][0].detach().cpu().numpy()
    recomputed = normalizer.fit_frame(field, batch["geometry"][0, 0].numpy()).as_array().astype(np.float64)
    true_stats = batch["b"][0].numpy().astype(np.float64)
    scales = true_stats[[4, 4, 4, 5, 4, 5]]
    si_reference = float(np.square((recomputed - true_stats) / scales).mean())
    np.testing.assert_allclose(results["stat_consistency"]["loss"], si_reference, rtol=1e-4, atol=1e-9)
    del pair, raw, predicted, out, phi, loss, grads
    w0 = model.encoder.stem_conv.weight.detach().clone()
    actual = trainer.train_step(batch)
    for k, value in results.items():
        np.testing.assert_allclose(actual.field_losses[k], value["loss"], rtol=2e-6)
    np.testing.assert_allclose(actual.total_loss, sum(cfg["loss"][k + "_weight"] * v["loss"] for k,v in results.items()), rtol=2e-6)
    change = float((model.encoder.stem_conv.weight.detach() - w0).norm())
    if not np.isfinite(change) or change <= 0 or trainer.global_step != 1:
        raise ValueError("production optimizer failed to update")
    write(output, {"scope": "connectivity on one original training frame using an in-memory A854 copy",
                   "case": case, "step": int(step), "split": "train", "hdf5_sha256": identity["files"][name],
                   "split_sha256": sha256_json(identity), "base_codec_sha256": manifest["checkpoint_sha256"],
                   "isolated_gradients": results, "independent_si_six_statistic_mse": si_reference,
                   "training": {"updates": 1, "total_loss": actual.total_loss, "encoder_weight_delta_l2": change,
                                "weights": {k: cfg["loss"][k + "_weight"] for k in results}},
                   "helmholtz": {"method": "jacobi", "iterations": 8, "omega": .8, "potential_shape": phi_shape,
                                 "stencil_cells": int(m1.sum()), "initial_rms_div_star": before, "projected_rms_div_star": after,
                                 "pressure_bitwise_equal": True}, "script_sha256": sha256_file(Path(__file__))})
    print(f"Verified both supervision gradients and projection on {case}, step {step}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    exercise(args.archive_root, args.output, torch.device(args.device))
