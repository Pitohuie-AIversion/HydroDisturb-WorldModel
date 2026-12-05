"""Score per-voxel pressure and vector velocity distributions at the G43 development endpoints."""
import argparse
import hashlib
import json
import os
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
from flow3d.data.adapters import _grid_spacing
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from stage1.io.checkpoint import CheckpointManager, sha256_file


PROJECT = _PROJECT_ROOT
RUN = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model")) / "g43_rollout_design"
OLD = RUN.parent / "g42_representation_dynamics_paired"
ARMS = ("parent", "A", "B", "C", "C_K2", "C_K4")
MEMBERS = tuple(range(9100, 9116))


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def field(src, step):
    if src["step_indices"][step - 1] != step:
        raise ValueError(f"Missing native step {step}")
    star, geo = convert_h5_6channel_to_field_and_geometry(src["flow_fields"][step - 1], sdf_clip=8.0)
    attrs = src.attrs
    si = denormalize_star_to_si(star, attrs["u0_m_s"], attrs["density_kg_m3"], attrs.get("p_inf_pa", 0.0))
    si[:, geo[0] < .5] = 0.
    return si, geo


def scores(members, truth):
    """Return empirical and fair M-member scores. The observation axis consists only of fluid cells."""
    m, channels, cells = members.shape
    if channels != 4 or truth.shape != (4, cells) or m < 2 or not cells:
        raise ValueError("Expected multiple decoded members and a single matching fluid-domain target")
    factors = torch.arange(1 - m, m, 2, device=truth.device, dtype=torch.float64)
    sums = torch.zeros(5, dtype=torch.float64, device=truth.device)
    for start in range(0, cells, 16384):
        pts = members[:, :, start:start + 16384].double()
        obs = truth[:, start:start + 16384].double()
        p = pts[:, 3]
        u = pts[:, :3]
        # Sum over unordered member pairs, once for each voxel.
        p_dist = (factors[:, None] * p.sort(dim=0).values).sum()
        u_points = u.permute(2, 0, 1).contiguous()
        u_dist = .5 * torch.cdist(u_points, u_points, compute_mode="donot_use_mm_for_euclid_dist").sum()
        sums += torch.stack((
            (p - obs[3]).abs().sum() / m,
            torch.linalg.vector_norm(u - obs[:3], dim=1).sum() / m,
            p_dist, u_dist, (p.mean(0) - obs[3]).square().sum(),
        ))
    p_term, u_term, p_pairs, u_pairs, p_mean_mse = (sums / cells).tolist()
    return {
        "pressure_crps_pa": p_term - p_pairs / m**2,
        "velocity_energy_m_s": u_term - u_pairs / m**2,
        "fair_pressure_crps_pa": p_term - p_pairs / (m * (m - 1)),
        "fair_velocity_energy_m_s": u_term - u_pairs / (m * (m - 1)),
        "ensemble_mean_pressure_rmse_pa": p_mean_mse**.5,
    }


def load_codec(config):
    sources = config["sources"]
    codec_path = resolve_repo_path(sources["codec"]["path"])
    head_path = resolve_repo_path(sources["pressure_head"]["path"])
    if sha256_file(head_path) != sources["pressure_head"]["sha256"]:
        raise ValueError("Changed pressure_head")
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=sources["codec"]["sha256"]
    )
    model = _model_from_payload(payload, "cuda")
    model.head.p_proj.load_state_dict(torch.load(head_path, weights_only=True))
    return model


def score_origin(codec, src, case, issue, arm, archived, packet, config_sha):
    dest_dir = RUN / "probability" / ("parent_control" if archived else arm) / case
    dest = dest_dir / f"issue{issue}.json"
    fingerprint = sha256_file(packet)
    if dest.exists():
        old = json.loads(dest.read_bytes())
        if old["packet_sha256"] == fingerprint and old["config_sha256"] == config_sha and old["script_sha256"] == sha256_file(__file__):
            return
        raise ValueError(f"Different source or scoring code for existing {dest}")
    spacing = np.asarray(_grid_spacing(src, src["flow_fields"].shape, src.attrs["cylinder_diameter_m"]))
    spacing /= src.attrs["cylinder_diameter_m"]
    ref = json.loads((OLD / f"audit/calibration_g41_{case}_{issue}.json").read_bytes())["fm"] if arm == "parent" else None
    if archived and ref["endpoint_hash"] != fingerprint:
        raise ValueError("Parent packet is not the archived G42 endpoint")
    with np.load(packet, allow_pickle=False) as pack:
        if tuple(pack["seeds"].tolist()) != MEMBERS:
            raise ValueError("Unexpected member seeds or ordering")
        labels = ("100",) if archived else ("1", "10", "45", "100", "30" if case == "re40k" else "8", "teacher_H100")
        result = {}
        truth_sha = {}
        for label in labels:
            lead = 100 if label == "teacher_H100" else int(label)
            si, geometry = field(src, issue + lead)
            truth_sha[label] = digest(si)
            geo = torch.from_numpy(geometry[None]).cuda()
            mask = geo[0, 0] > .5
            y = torch.from_numpy(si).cuda()[:, mask]
            z, b = (pack[t] if archived else pack[f"{t}{label}"] for t in ("z", "b"))
            if len(z) != len(MEMBERS) or b.shape != (len(z), 6):
                raise ValueError("Invalid member axis")
            decoded = []
            for latent, background in zip(z, b, strict=True):
                physical = codec.decode(
                    torch.from_numpy(latent[None]).cuda(), geo, b=torch.from_numpy(background[None]).cuda(),
                    spacing_zyx=spacing.tolist(),
                )["phys_fields"][0]
                decoded.append(physical[:, mask])
            result[label] = scores(torch.stack(decoded), y)
            if label == "100" and ref:
                np.testing.assert_allclose(result[label]["ensemble_mean_pressure_rmse_pa"], ref["calibrated"], rtol=1e-7)
    write_json(dest, dict(case=case, issue=issue, arm=arm, config_sha256=config_sha, packet_sha256=fingerprint,
                          target_sha256=truth_sha, script_sha256=sha256_file(__file__), seeds=MEMBERS, scores=result))
    print(f"completed {dest}", flush=True)


@torch.inference_mode()
def run(args):
    cfg = yaml.safe_load(args.config.read_bytes())
    config_hash = sha256_file(args.config)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    codec = load_codec(cfg)
    data_dir = Path(cfg["sources"]["re3m_full_h5"]["path"]).parent
    for case, issues in cfg["development"]["origins"].items():
        if case not in {"re500k", "re40k"}:
            raise ValueError(f"Unexpected evaluation source {case}")
        with h5py.File(data_dir / f"{case}_wm_full_trajectory.h5") as src:
            for arm in args.arms:
                for issue in issues:
                    if args.archived_parent:
                        packet = OLD / f"eval/endpoints/g41/fm/{case}/{issue}/H100.npz"
                    else:
                        packet = RUN / f"eval/{arm}/{case}/issue{issue}/endpoints.npz"
                    if packet.exists():
                        score_origin(codec, src, case, issue, arm, args.archived_parent, packet, config_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT/"configs/flow3d/g43_rollout_design.yaml")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["A", "B", "C"])
    parser.add_argument("--archived-parent", action="store_true")
    args = parser.parse_args()
    if args.archived_parent and args.arms != ["parent"]:
        parser.error("--archived-parent requires --arms parent")
    run(args)
