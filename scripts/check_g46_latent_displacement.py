"""Compare paired H10-to-H45 latent displacements with the two encoded CFD endpoints."""
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g43_rollout import DEFAULT, DEVICE, PROJECT, encode_history, read, save
from flow3d.data.adapters import _grid_spacing
from scripts.score_g43_ensemble import digest, field, load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file

DESIGN = PROJECT / "configs/flow3d/g46_latent_amplification.yaml"


def displacement_metrics(members, truth):
    """Work in latent coordinates, without decoding or averaging member RMS values."""
    mean = members.mean(axis=0)
    total = np.mean(np.square(members))
    shared = np.mean(np.square(mean))
    scatter = np.mean(np.square(members - mean))
    target = np.mean(np.square(truth))
    np.testing.assert_allclose(total, shared + scatter, rtol=1e-12)
    return {
        "member_rms": np.sqrt(total),
        "mean_rms": np.sqrt(shared),
        "scatter_rms": np.sqrt(scatter),
        "shared_fraction_of_squared_displacement": shared / total,
        "truth_rms": np.sqrt(target),
        "amplitude_ratio": np.sqrt(shared / target),
        "cosine": np.mean(mean * truth) / np.sqrt(shared * target),
    }


def centered_velocity(field, mask):
    velocity = field[:3, mask].double()
    return velocity - velocity.mean(1, keepdim=True)


def shape_metrics(prediction, target):
    squared_norm = prediction.square().sum(0).mean()
    target_norm = target.square().sum(0).mean()
    return {
        "amplitude_ratio": (squared_norm / target_norm).sqrt().item(),
        "cosine": ((prediction * target).sum(0).mean() / (squared_norm * target_norm).sqrt()).item(),
    }


def endpoint_projection(codec, packet, lead, geometry, spacing, mask, truth, target):
    # The forecast has already ended. No projected value enters a later model input.
    assert codec.latent_norm.mode == "affine_free_rmsnorm"
    results = {}
    zs, bs = packet[f"z{lead}"], packet[f"b{lead}"]
    for label in ("native", "unit_token_rms"):
        norm_sum = torch.zeros_like(target)
        si_sum = torch.zeros_like(target)
        for z_np, b_np in zip(zs, bs, strict=True):
            z = torch.as_tensor(z_np[None], device=DEVICE)
            if label == "unit_token_rms":
                z = codec.latent_norm(z)
            b = torch.as_tensor(b_np[None], device=DEVICE)
            decoded = codec.decode(z, geometry, b=b, spacing_zyx=spacing)
            norm_sum += decoded["norm_fields"][0, :3][:, mask]
            si_sum += decoded["phys_fields"][0, :3][:, mask]
        norm_mean = norm_sum / len(zs)
        score = shape_metrics(norm_mean - norm_mean.mean(1, keepdim=True), target)
        score["velocity_rmse_m_s"] = ((si_sum / len(zs) - truth).square().sum(0).mean().sqrt().item())
        results[label] = score
    return results


@torch.inference_mode()
def run():
    design = yaml.safe_load(DESIGN.read_bytes())
    root = resolve_repo_path(design["archive"])
    base = yaml.safe_load(DEFAULT.read_bytes())
    cases = design["development"]["histories"]
    assert cases == base["development"]["origins"]
    arm = design["arm"]
    assert sha256_file(root / "train" / arm / "update540/forecaster.pt") == design["checkpoint_sha256"]
    flags = read(root.parent / "g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    codec = load_codec(base).eval().requires_grad_(False)
    codec_path = resolve_repo_path(base["sources"]["codec"]["path"])
    contract = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=base["sources"]["codec"]["sha256"]
    )["contract"]
    lo, hi = design["latent_displacement"]["interval"]
    rows = []
    means = {}
    for case, issues in cases.items():
        data = resolve_repo_path(base["sources"]["re3m_full_h5"]["path"]).with_name(f"{case}_wm_full_trajectory.h5")
        with h5py.File(data) as h5:
            diameter = float(h5.attrs["cylinder_diameter_m"])
            spacing = (np.asarray(_grid_spacing(h5, h5["flow_fields"].shape, diameter)) / diameter).tolist()
            for issue in issues:
                folder = root / "eval" / arm / case / f"issue{issue}"
                original = read(folder / "row.json")
                packet = folder / "endpoints.npz"
                assert (original["case"], original["issue"], original["arm"]) == (case, issue, arm)
                assert original["identity"]["model_sha256"] == design["checkpoint_sha256"]
                assert original["identity"]["codec_sha256"] == base["sources"]["codec"]["sha256"]
                assert sha256_file(packet) == original["endpoints_sha256"]
                true_latents = []
                reconstruction = {}
                projection = {}
                cfd_before = None
                for lead in (lo, hi):
                    truth, geometry = field(h5, issue + lead)
                    assert digest(truth) == original["target_sha256"][str(lead)]
                    segment = dict(geometry=geometry, fields=[truth])
                    encode_history(codec, contract, segment, DEVICE)
                    true_latents.append(segment["z_clean"][0].cpu().numpy().astype(np.float64))
                    geo = torch.as_tensor(geometry[None], device=DEVICE)
                    mask = geo[0, 0] > .5
                    cfd = centered_velocity(torch.as_tensor(truth, device=DEVICE), mask)
                    target = cfd / cfd.square().sum(0).mean().sqrt()
                    decoded = codec.decode(segment["z_clean"], geo, spacing_zyx=spacing)["norm_fields"][0]
                    reconstruction[str(lead)] = shape_metrics(centered_velocity(decoded, mask), target)
                    with np.load(packet) as archived:
                        si = torch.as_tensor(truth, device=DEVICE)[:3, mask].double()
                        projection[str(lead)] = endpoint_projection(codec, archived, lead, geo, spacing, mask, si, target)
                    np.testing.assert_allclose(projection[str(lead)]["native"]["velocity_rmse_m_s"],
                                               original["metrics"][str(lead)]["forecast"]["velocity_vector_rmse_m_s"],
                                               rtol=1e-9)
                    if lead == lo:
                        cfd_before = cfd
                    else:
                        reconstruction["CFD_H10_vs_CFD_H45_in_SI"] = shape_metrics(cfd_before, cfd)
                with np.load(packet) as z:
                    np.testing.assert_array_equal(z["seeds"], np.arange(9100, 9116))
                    displacement = np.subtract(z[f"z{hi}"], z[f"z{lo}"], dtype=np.float64)
                metrics = displacement_metrics(displacement, true_latents[1] - true_latents[0])
                rows.append(dict(case=case, issue=issue, metrics=metrics, reconstruction=reconstruction, projection=projection,
                                 packet_sha256=original["endpoints_sha256"]))
        metrics = [r["metrics"] for r in rows if r["case"] == case]
        means[case] = {name: np.mean([m[name] for m in metrics]) for name in metrics[0]}
    save(Path(design["output"]) / "audit/latent_displacement.json", dict(
        interval=[lo, hi], cases=means, origins=rows, design_sha256=sha256_file(DESIGN),
        code_sha256=sha256_file(__file__), codec_sha256=base["sources"]["codec"]["sha256"],
        forecaster_sha256=design["checkpoint_sha256"],
    ))


if __name__ == "__main__":
    run()
