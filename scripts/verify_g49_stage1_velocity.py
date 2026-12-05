"""Verify the G49 paired training receipts and trace the supervised paths on one real training frame."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.field_losses import grid_harmonic_loss
from flow3d.training.probe import physics_probe_targets
from scripts.check_g43_rollout_design import resolve_repo_path
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.train_g49_stage1_velocity import DESIGN, SOURCE, SPEC


def check_gradients(checkpoint, frame):
    ckpt_path = Path(checkpoint)
    payload = CheckpointManager(ckpt_path.parent).verify_checkpoint(ckpt_path)
    model = Flow3DStage1Autoencoder.from_config(payload["config"]).eval().cuda()
    model.load_state_dict(payload["model_state_dict"])
    folder = SOURCE / "inputs"
    records = json.loads((folder/"index.json").read_bytes())
    item = next(r for r in records if r["row"] == frame and r["split"] == "train")
    field = torch.from_numpy(np.load(folder / (item["stem"]+".npy")))[None].cuda()
    geom = torch.from_numpy(np.load(folder / item["geometry"]))[None].cuda()
    spacing = item["meta"]["spacing_star"]
    mask = geom[:, :1] > .5
    torch.set_num_threads(2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.encode(field, geom)
        prediction = model.decode(z, geom, spacing_zyx=spacing)["norm_fields"]
        probe = model.probe(z)
    targets = physics_probe_targets(field, mask, spacing, spectrum_bins=16)
    features = {
        "encoder_stem": model.encoder.stem_conv.weight, "latent": z,
        "curl_projection": model.head.a_proj.weight, "pressure_projection": model.head.p_proj.weight,
    }
    loss = grid_harmonic_loss(prediction, field, mask)
    grads = torch.autograd.grad(loss, features.values(), retain_graph=True, allow_unused=True)
    norms = {k:0. if g is None else g.float().norm().item() for k,g in zip(features, grads, strict=True)}
    assert all(math.isfinite(norms[k]) and norms[k]>0 for k in ("encoder_stem", "latent", "curl_projection"))
    assert norms["pressure_projection"] == 0
    enstrophy = (probe["enstrophy_tilde"].float().log1p() - targets["enstrophy_tilde"].log1p()).square().mean()
    per_bin = (probe["log_spectrum_tilde"].float() - targets["log_spectrum_tilde"]).square().mean(0)
    terms = [("enstrophy", enstrophy, model.probe.enstrophy_head.weight)]
    terms.extend((f"spectrum_bin_{i}", term, model.probe.spectrum_head.weight) for i,term in enumerate(per_bin))
    audits = {}
    for name, term, head in terms:
        grads = torch.autograd.grad(term, (head, z, features["encoder_stem"]), retain_graph=True)
        audits[name] = {k:g.float().norm().item() for k,g in zip(("probe_head", "latent", "encoder_stem"), grads, strict=True)}
        assert all(math.isfinite(v) and v>0 for v in audits[name].values())
    return dict(training_frame=frame, field_loss_gradient_norms=norms, probe_gradient_norms=audits)


def run():
    root = resolve_repo_path(SPEC["root"])
    arms = {name:json.loads((root / "train" / name / "receipt.json").read_bytes())
            for name in ("control", "control_repeat", "harmonic")}
    for row in arms.values():
        assert row["design_sha256"] == sha256_file(DESIGN)
        assert row["parent_sha256"] == SPEC["sha256"]["parent"]
        assert sha256_file(row["checkpoint"]) == row["checkpoint_sha256"]
        assert row["train_only"] and row["updates"] == 12 and row["train_frames_seen"] == 270
        assert [s["step"] for s in row["steps"]] == list(range(229,241))
    for k in ("source_sha256","frame_data_sha256","schedule_sha256","optimizer_slots","learning_rate"):
        assert len({row[k] for row in arms.values()}) == 1
    new = arms["harmonic"]
    for name in ("loss_vel", "loss_press", "probe_enstrophy_loss", "probe_log_spectrum_loss"):
        assert all(row["steps"][0][name] == new["steps"][0][name] for row in arms.values())
    weight = new["calibration"]["weight"]
    initial = new["steps"][0]
    np.testing.assert_allclose(initial["total_loss"], arms["control"]["steps"][0]["total_loss"]
                               + weight*initial["field_losses"]["grid_harmonic"], rtol=1e-6)
    audit = dict(
        checkpoints={k:r["checkpoint_sha256"] for k,r in arms.items()}, shared_parent_sha256=new["parent_sha256"],
        matched_frame_data_sha256=new["frame_data_sha256"], matched_schedule_sha256=new["schedule_sha256"],
        first_batch_shared_individual_losses_bitwise=True, weight=weight,
        gradient_check=check_gradients(new["checkpoint"], new["calibration"]["frames"][0]["frame"]),
        internal_sha256=sha256_file(root/"internal/comparison.json"),
        development_sha256=sha256_file(root/"development/verification.json"))
    dest = root/"verification.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    temp.replace(dest)
    print(json.dumps(audit["gradient_check"]["field_loss_gradient_norms"]))


if __name__ == "__main__":
    run()
