"""Stage 1 floor audit, controlled Stage 2 training (baseline_h2 vs fixed_fm), and dev rollout evaluation (M4)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic
from typing import Any

import h5py
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_g52_stage2 import development_binding
from scripts.evaluate_g43_rollout import frame as read_h5_frame
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.metrics.rollout import aggregate_cross_re_rollout, score_rollout_frame_si
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.physics.readout import apply_decode_residual_anchoring
from flow3d.training.flow_matching import (
    _multi_step_loss,
    _two_step_loss,
    load_flow_matching,
    save_flow_matching,
)
from flow3d.training.forecast import _compute_latent_near_wall_weights
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file
from scripts.train_g45_stop_sigma import TerminalCodec


ARCHIVE_ROOT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT_ROOT / "artifacts/model"))
DEFAULT_CACHE = ARCHIVE_ROOT / "g52_stage2_full/cache"
DEFAULT_DATA = Path(os.environ.get("FLOW3D_DATASET_DIR", PROJECT_ROOT / "datasets/world_model"))
DEFAULT_G52_SELECTED = ARCHIVE_ROOT / "g52_stage2_full/convergence/epoch0001/forecaster.pt"
DEFAULT_CLIP = ARCHIVE_ROOT / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
DEFAULT_OUTPUT = ARCHIVE_ROOT / "stage2_fixed_eval_v2"
PROTECTED_BASELINE_DIR = ARCHIVE_ROOT / "stage2_fixed_eval"
DEFAULT_BASELINE_SUMMARY = PROTECTED_BASELINE_DIR / "summary.json"
ANCHOR_GAMMA_DEFAULT = 0.95
GAMMA_SWEEP_VALUES = (0.0, 0.90, 0.95, 0.97)

TRAIN_CASES = ("re300k", "re3m")
TRAIN_FRAME_COUNTS = (1251, 2001)
SELECTED_CODEC_PARENT = "8251fd86ec395bca421cafb768f5a6bff1747d73aee82e8ad3d6094a84863a81"

DEV_ORIGINS = {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
DEV_LEADS = {"re40k": [10, 30, 45, 100], "re500k": [8, 10, 45, 100]}
MEMBER_SEEDS = list(range(9100, 9116))
SWAP_KEYS = ("reynolds_number", "u0_m_s", "diameter_m", "viscosity_m2_s", "text_prompt")

STAGE1_AUDIT_CHECKPOINTS = {
    "g1_head_a_epoch60": PROJECT_ROOT / "checkpoints/g1_head_a_60ep/dcae3d_head_a_epoch_000060_step_000001080.pt",
    "g1_head_b_epoch60": PROJECT_ROOT / "checkpoints/g1_head_b_60ep/dcae3d_head_b_epoch_000060_step_000001080.pt",
    "g51_frozen_codec": DEFAULT_CACHE / "codec/dcae3d_rms_b_frozen_epoch_000137_step_000019557.pt",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_strict_json_finite(value: Any, path: str = "root") -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float {value!r} in JSON output at {path}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert_strict_json_finite(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            assert_strict_json_finite(v, f"{path}[{i}]")
        return
    raise TypeError(f"Unsupported JSON value type {type(value).__name__} at {path}")


def write_json(path: Path, value: Any) -> None:
    assert_strict_json_finite(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    json.loads(text)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def gib(num_bytes: int) -> float:
    return float(num_bytes) / float(1024**3)


def apply_precision_flags(manifest: dict[str, Any]) -> None:
    flags = manifest["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = bool(flags["matmul_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(flags["cudnn_tf32"])
    torch.backends.cudnn.benchmark = bool(flags["cudnn_benchmark"])
    torch.backends.cudnn.deterministic = bool(flags["cudnn_deterministic"])


def physical_target(normalized: torch.Tensor, stats: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
    scale = stats[:, [4, 4, 4, 5], None, None, None]
    target = normalized * scale + stats[:, :4, None, None, None]
    return torch.where(geometry[:, :1] > 0.5, target, 0.0)


class G52TrainInputs:
    """NumPy-mmap loader for the G52 Stage 2 cache (re300k + re3m only)."""

    def __init__(self, root: Path, device: torch.device) -> None:
        self.manifest = read_json(root / "manifest.json")
        self.segments = read_json(root / "segments.json")
        files = self.manifest["files"]
        if (
            self.manifest["segments_sha256"] != sha256_file(root / "segments.json")
            or self.manifest["blind_used"]
            or self.manifest["stage2_ancestors"] != 2
        ):
            raise ValueError("unexpected cache provenance")
        if len(self.segments) != 2 or len(files) != 2:
            raise ValueError("expected exactly the two complete train parents (re300k, re3m)")
        self.codec_path = Path(self.manifest["codec_path"])
        if (
            self.manifest["trained_checkpoint_sha256"] != SELECTED_CODEC_PARENT
            or sha256_file(self.codec_path) != self.manifest["codec_sha256"]
        ):
            raise ValueError("frozen G51 codec digest mismatch")

        self.z: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.field: list[np.ndarray] = []
        geometry_list: list[np.ndarray] = []
        for slot, (seg, row) in enumerate(zip(self.segments, files, strict=True)):
            n = TRAIN_FRAME_COUNTS[slot]
            if (
                row["slot"] != slot
                or row["frames"] != n
                or seg["split"] != "train"
                or seg["case_id"] != TRAIN_CASES[slot]
                or round(seg["conditions"]["reynolds_number"]) != (300000, 3000000)[slot]
            ):
                raise ValueError(f"unexpected training trajectory or split at slot {slot}")
            if row["codec"] != self.manifest["codec_sha256"] or row["source_sha256"] != seg["full_file_sha256"]:
                raise ValueError("inconsistent codec or native source in per-case cache")
            for key, checksum in (("z", "sha256"), ("b", "b_sha256"), ("geometry", "geometry_sha256")):
                if sha256_file(Path(row[key])) != row[checksum]:
                    raise ValueError(f"checksum mismatch for {key} in {TRAIN_CASES[slot]}")
            np.testing.assert_array_equal(seg["step_indices"], np.arange(1, n + 1))
            times = np.asarray(seg["time_physical_s"])
            if len(times) != n or not np.all(np.diff(times) > 0):
                raise ValueError("invalid native timestamps")
            for key, arrays in (("z", self.z), ("b", self.b), ("fields", self.field)):
                arr = np.load(row[key], mmap_mode="r")
                if len(arr) != n or arr.dtype != np.float32:
                    raise ValueError(f"invalid {key} cache for {TRAIN_CASES[slot]}")
                arrays.append(arr)
            geo = np.load(row["geometry"])
            if (
                self.z[-1].ndim != 5
                or self.z[-1].shape[1] != 256
                or self.b[-1].shape != (n, 6)
                or self.field[-1].shape[1:] != (4, *geo.shape[-3:])
            ):
                raise ValueError("inconsistent cached tensor grid or channels")
            geometry_list.append(geo)
        self.geometry_np = np.stack(geometry_list)
        self.geometry = torch.from_numpy(self.geometry_np).to(device)
        self.spacing = self.segments[0]["spacing_star"]
        np.testing.assert_array_equal(self.spacing, self.segments[1]["spacing_star"])

    def build_windows(self, horizon: int) -> list[tuple[int, int]]:
        length = 4 + horizon
        return [(slot, start) for slot, count in enumerate(TRAIN_FRAME_COUNTS) for start in range(count - length + 1)]

    def batch(
        self,
        windows: list[tuple[int, int]],
        horizon: int,
        *,
        include_terminal_field: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[dict[str, Any]], list[float]]:
        width = 4 + horizon

        def stack(rows):
            return torch.from_numpy(np.stack(rows)).pin_memory()

        z = stack([self.z[s][j : j + width] for s, j in windows])
        b = stack([self.b[s][j : j + width] for s, j in windows])
        y = stack([self.field[s][j + width - 1] for s, j in windows]) if include_terminal_field else None
        conditions = [self.segments[s]["conditions"] for s, _ in windows]
        origins = [float(self.segments[s]["time_physical_s"][j + 3]) for s, j in windows]
        return z, b, y, conditions, origins


def _load_stage1_codec(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    path = Path(path)
    payload = CheckpointManager(path.parent).verify_checkpoint(path)
    model = _model_from_payload(payload, device)
    contract = payload.get("contract") or {}
    if not contract or "normalization" not in contract:
        cfg = payload["config"]
        contract = {
            "normalization": dict(cfg["normalizer"]),
            "normalizer_version": cfg["normalizer_version"],
            "latent_shape": [256, 8, 12, 24],
            "spatial_shape_zyx": list(cfg["grid"]["spatial_shape_zyx"]),
        }
    del payload
    return model, contract


@torch.inference_mode()
def audit_stage1_floor(data_dir: Path, device: torch.device) -> dict[str, Any]:
    """Quick same-frame encode-decode noise floor check across G1 Head-A, G1 Head-B, and frozen G51."""
    audit_frames = {"re40k": DEV_ORIGINS["re40k"][0], "re500k": DEV_ORIGINS["re500k"][0]}
    frames_data: dict[str, dict[str, Any]] = {}
    for case, step in audit_frames.items():
        if case == "re100k":
            raise ValueError("blind case re100k must never be accessed")
        binding = development_binding(case)
        h5_path = data_dir / f"{case}_wm_full_trajectory.h5"
        with h5py.File(h5_path, "r") as src:
            if src["step_indices"][step - 1] != step:
                raise ValueError(f"unexpected step index at {case}:{step}")
            star, geom = convert_h5_6channel_to_field_and_geometry(src["flow_fields"][step - 1], sdf_clip=8.0)
            si_frame = denormalize_star_to_si(
                star, src.attrs["u0_m_s"], src.attrs["density_kg_m3"], src.attrs.get("p_inf_pa", 0.0)
            )
            si_frame[:, geom[0] < 0.5] = 0.0
        wall = prepare_cylinder_wall(*geom, binding["spacing_m"], binding["conditions"]["diameter_m"])
        frames_data[case] = {
            "step": step,
            "si": si_frame,
            "geom": geom,
            "binding": binding,
            "wall": wall,
        }

    results: dict[str, Any] = {}
    for label, ckpt_path in STAGE1_AUDIT_CHECKPOINTS.items():
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"missing Stage 1 checkpoint: {ckpt_path}")
        codec, contract = _load_stage1_codec(ckpt_path, device)
        norm = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
        case_scores: dict[str, Any] = {}
        for case, item in frames_data.items():
            geom = item["geom"]
            geo_t = torch.as_tensor(geom[None], device=device)
            norm_field, stats = norm.normalize_frame(item["si"], geom[0])
            z = codec.encode(torch.as_tensor(norm_field[None], device=device), geo_t)
            b_t = torch.as_tensor(stats.as_array()[None], device=device)
            recon = codec.decode(z, geo_t, b=b_t, spacing_zyx=item["binding"]["spacing_star"])["phys_fields"][0]
            recon_np = recon.float().cpu().numpy()
            scores = score_rollout_frame_si(
                recon_np,
                item["si"],
                geom[0],
                geometry=geom,
                u0_m_s=item["binding"]["conditions"]["u0_m_s"],
            )
            scores["wall_normal_velocity_rmse_m_s"] = float(
                item["wall"].measure(recon_np, reference_4ch=item["si"])["normal_velocity_rmse_m_s"]
            )
            case_scores[case] = {
                "step": item["step"],
                "velocity_vector_rmse_m_s": scores["velocity_vector_rmse_m_s"],
                "pressure_rmse_pa": scores["pressure_rmse_pa"],
                "velocity_vrmse": scores["velocity_vrmse"],
                "pressure_nrmse": scores["pressure_nrmse"],
                "first_shell_velocity_vector_rmse_m_s": scores["first_shell_velocity_vector_rmse_m_s"],
                "first_shell_velocity_vrmse": scores["first_shell_velocity_vrmse"],
                "wall_normal_velocity_rmse_m_s": scores["wall_normal_velocity_rmse_m_s"],
            }
        results[label] = {
            "checkpoint": str(ckpt_path),
            "sha256": sha256_file(ckpt_path),
            "cases": case_scores,
        }
        del codec
        gc.collect()
        torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def prepare_dev_panel(data_dir: Path, codec: torch.nn.Module, contract: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Load and encode the dev origin histories (re40k, re500k; strictly excluding re100k)."""
    panel: dict[str, Any] = {}
    for case, origins in DEV_ORIGINS.items():
        if case == "re100k":
            raise ValueError("re100k is strictly blind")
        binding = development_binding(case)
        leads = DEV_LEADS[case]
        h5_path = data_dir / f"{case}_wm_full_trajectory.h5"
        cond = binding["conditions"]
        assert not cond["action_schedule"]
        origins_data = []
        with h5py.File(h5_path, "r") as src:
            from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry

            _, geom = convert_h5_6channel_to_field_and_geometry(src["flow_fields"][origins[0] - 1], sdf_clip=8.0)
            wall = prepare_cylinder_wall(*geom, binding["spacing_m"], cond["diameter_m"])
            for issue in origins:
                history = [read_h5_frame(src, s, geom) for s in range(issue - 3, issue + 1)]
                issue_time_s = float(src["time_physical_s"][issue - 1])
                seg = {"geometry": geom, "fields": history.copy(), "spacing_star": binding["spacing_star"]}
                decode_residual = encode_history(codec, contract, seg, device, return_decode_residual=True)
                targets = {h: read_h5_frame(src, issue + h, geom) for h in leads}
                origins_data.append(
                    {
                        "issue": issue,
                        "issue_time_s": issue_time_s,
                        "history_last2": np.stack(history[-2:]).astype(np.float64),
                        "z_clean": seg["z_clean"].detach().clone(),
                        "b": torch.as_tensor(seg["b"], device=device, dtype=torch.float32),
                        "decode_residual": decode_residual,
                        "targets": targets,
                    }
                )
        panel[case] = {
            "binding": binding,
            "conditions": cond,
            "spacing_star": binding["spacing_star"],
            "geom_np": geom,
            "geom_t": torch.as_tensor(geom[None], device=device),
            "mask_np": geom[0],
            "wall": wall,
            "leads": leads,
            "origins": origins_data,
        }
    return panel


def _score_si_prediction(
    pred_np: np.ndarray,
    target_np: np.ndarray,
    case_data: dict[str, Any],
) -> dict[str, float | int | None]:
    scores = score_rollout_frame_si(
        pred_np,
        target_np,
        case_data["mask_np"],
        geometry=case_data["geom_np"],
        u0_m_s=case_data["conditions"]["u0_m_s"],
    )
    scores["wall_normal_velocity_rmse_m_s"] = float(
        case_data["wall"].measure(pred_np, reference_4ch=target_np)["normal_velocity_rmse_m_s"]
    )
    return scores


def evaluate_raw_baselines(panel: dict[str, Any]) -> dict[str, Any]:
    baselines = ("hold", "si_linear", "damped")
    by_method_cases: dict[str, dict[str, Any]] = {m: {} for m in baselines}
    records: dict[str, dict[str, list[dict[str, Any]]]] = {m: defaultdict(list) for m in baselines}
    for case, cdata in panel.items():
        leads = cdata["leads"]
        for m in baselines:
            by_method_cases[m][case] = {}
        for lead in leads:
            per_origin: dict[str, list[dict[str, Any]]] = {m: [] for m in baselines}
            for orig in cdata["origins"]:
                prev, last = orig["history_last2"][0], orig["history_last2"][1]
                diff = last - prev
                target = orig["targets"][lead]
                preds = {
                    "hold": last,
                    "si_linear": last + float(lead) * diff,
                    "damped": last + (2.0 * (1.0 - 0.5**lead)) * diff,
                }
                for m, field in preds.items():
                    scored = _score_si_prediction(field, target, cdata)
                    per_origin[m].append(scored)
                    records[m][case].append(
                        {"case": case, "issue": orig["issue"], "lead_steps": lead, "scores": {m: scored}}
                    )
            for m in baselines:
                by_method_cases[m][case][str(lead)] = pool_origin_scores(per_origin[m])
    return {
        m: {
            "cases": by_method_cases[m],
            "cross_re_h10": aggregate_cross_re_rollout(records[m], selection_horizon=10, method=m),
        }
        for m in baselines
    }


def pool_origin_scores(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    keys = (
        "velocity_vector_rmse_m_s",
        "pressure_rmse_pa",
        "velocity_vrmse",
        "velocity_fluct_vrmse",
        "pressure_nrmse",
        "velocity_rmse_over_u0",
        "first_shell_velocity_vector_rmse_m_s",
        "first_shell_velocity_vrmse",
        "near_wall_velocity_vector_rmse_m_s",
        "near_wall_velocity_vrmse",
        "wall_normal_velocity_rmse_m_s",
    )
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [
            float(r[k])
            for r in rows
            if r.get(k) is not None and isinstance(r[k], (int, float)) and math.isfinite(float(r[k]))
        ]
        if vals:
            out[k] = float(math.sqrt(math.fsum(v * v for v in vals) / len(vals)))
        else:
            out[k] = None
    return out


@torch.inference_mode()
def rollout_batched_members(
    model: FlowMatchingForecaster,
    hz: torch.Tensor,
    hb: torch.Tensor,
    cond: dict[str, Any],
    issue_time_s: float,
    leads: list[int],
    seeds: list[int],
    device: torch.device,
    *,
    clock_cap: bool = False,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Roll out all ensemble members in parallel via FlowMatchingForecaster.sample_step."""
    m = len(seeds)
    max_lead = max(leads)
    lead_set = set(leads)
    cur_z = hz[None].expand(m, *hz.shape).clone()
    cur_b = hb[None].expand(m, *hb.shape).clone()
    conds = [cond] * m
    origins = [issue_time_s] * m
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    cap_tensor = (
        (cur_z.new_tensor([cond["dt_ctu"]] * m)[:, None] * torch.arange(-2, 2, device=device))[..., None]
        if (clock_cap and model.candidate_conditions)
        else None
    )
    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hook = None
    try:
        for lead in range(1, max_lead + 1):
            if lead == 3 and cap_tensor is not None:
                hook = model.history_clock.register_forward_pre_hook(lambda _mod, _args: (cap_tensor,))
            next_z, next_b = model.sample_step(cur_z, cur_b, conds, origins, lead, generators)
            cur_z = torch.cat((cur_z, next_z[:, None]), dim=1)[:, -model.history_length :]
            cur_b = torch.cat((cur_b, next_b[:, None]), dim=1)[:, -model.history_length :]
            if lead in lead_set:
                outputs[lead] = (next_z.clone(), next_b.clone())
    finally:
        if hook is not None:
            hook.remove()
    return outputs


@torch.inference_mode()
def decode_ensemble_mean(
    zs: torch.Tensor,
    bs: torch.Tensor,
    codec: torch.nn.Module,
    geo_t: torch.Tensor,
    spacing_star: list[float],
    chunk_size: int = 4,
) -> np.ndarray:
    m = zs.shape[0]
    geo_batch = geo_t.expand(m, *geo_t.shape[1:])
    acc = None
    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        decoded = codec.decode(
            zs[start:end],
            geo_batch[start:end],
            b=bs[start:end],
            spacing_zyx=spacing_star,
        )["phys_fields"].double()
        chunk_sum = decoded.sum(dim=0)
        acc = chunk_sum if acc is None else (acc + chunk_sum)
    mean_field = (acc / float(m)).cpu().numpy()
    if not np.isfinite(mean_field).all():
        raise ValueError("decoded ensemble mean contains non-finite values")
    return mean_field


def compute_selection_score_v2(eval_result: dict[str, Any]) -> dict[str, float]:
    cr = eval_result["cross_re_h10"]
    h10_score = float(cr["selection_score"])
    h10_vrmse_gm = float(cr["h10_vrmse_geom_mean"])
    h10_nw_gm = float(cr["h10_near_wall_geom_mean"])
    h100_40 = float(eval_result["cases"]["re40k"]["100"]["velocity_vrmse"])
    h100_500 = float(eval_result["cases"]["re500k"]["100"]["velocity_vrmse"])
    h100_vrmse_gm = float(math.sqrt(h100_40 * h100_500))
    selection_score_v2 = float(h10_vrmse_gm + 0.10 * h10_nw_gm + 0.05 * h100_vrmse_gm)
    return {
        "h10_selection_score": h10_score,
        "h10_vrmse_geom_mean": h10_vrmse_gm,
        "h10_near_wall_geom_mean": h10_nw_gm,
        "h100_vrmse_geom_mean": h100_vrmse_gm,
        "selection_score_v2": selection_score_v2,
    }


@torch.inference_mode()
def evaluate_forecaster_on_dev(
    model: FlowMatchingForecaster,
    panel: dict[str, Any],
    codec: torch.nn.Module,
    device: torch.device,
    *,
    seeds: list[int] = MEMBER_SEEDS,
    leads_override: dict[str, list[int]] | None = None,
    clock_cap: bool = False,
    anchor_residual_gamma: float | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    try:
        cases_summary: dict[str, Any] = {}
        records_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case, cdata in panel.items():
            leads = leads_override[case] if leads_override is not None else cdata["leads"]
            fluid_mask = cdata["mask_np"] > 0.5
            per_lead: dict[int, list[dict[str, Any]]] = {h: [] for h in leads}
            for orig in cdata["origins"]:
                endpoints = rollout_batched_members(
                    model,
                    orig["z_clean"],
                    orig["b"],
                    cdata["conditions"],
                    orig["issue_time_s"],
                    leads,
                    seeds,
                    device,
                    clock_cap=clock_cap,
                )
                for h in leads:
                    zs, bs = endpoints[h]
                    mean_field = decode_ensemble_mean(
                        zs, bs, codec, cdata["geom_t"], cdata["spacing_star"]
                    )
                    if anchor_residual_gamma is not None:
                        mean_field = apply_decode_residual_anchoring(
                            mean_field,
                            orig["decode_residual"],
                            int(h),
                            float(anchor_residual_gamma),
                            fluid_mask=fluid_mask,
                        )
                    scored = _score_si_prediction(mean_field, orig["targets"][h], cdata)
                    per_lead[h].append(scored)
                    records_by_case[case].append(
                        {"case": case, "issue": orig["issue"], "lead_steps": h, "scores": {"mode_fm": scored}}
                    )
            cases_summary[case] = {str(h): pool_origin_scores(per_lead[h]) for h in leads}
        cross_re_h10 = aggregate_cross_re_rollout(records_by_case, selection_horizon=10, method="mode_fm")
        return {"cases": cases_summary, "cross_re_h10": cross_re_h10}
    finally:
        model.train(was_training)


@torch.inference_mode()
def evaluate_forecaster_gamma_sweep(
    model: FlowMatchingForecaster,
    panel: dict[str, Any],
    codec: torch.nn.Module,
    device: torch.device,
    *,
    gammas: tuple[float, ...] = GAMMA_SWEEP_VALUES,
    seeds: list[int] = MEMBER_SEEDS,
    leads_override: dict[str, list[int]] | None = None,
    clock_cap: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate a gamma sweep in a single rollout+decode pass for exact shared dynamics."""
    was_training = model.training
    model.eval()
    try:
        gamma_keys = [(float(g), f"{float(g):.2f}" if float(g) != 0.0 else "0.0") for g in gammas]
        cases_summary: dict[str, dict[str, Any]] = {gk: {} for _, gk in gamma_keys}
        records_by_case: dict[str, dict[str, list[dict[str, Any]]]] = {gk: defaultdict(list) for _, gk in gamma_keys}
        for case, cdata in panel.items():
            leads = leads_override[case] if leads_override is not None else cdata["leads"]
            fluid_mask = cdata["mask_np"] > 0.5
            per_lead: dict[str, dict[int, list[dict[str, Any]]]] = {
                gk: {h: [] for h in leads} for _, gk in gamma_keys
            }
            for orig in cdata["origins"]:
                endpoints = rollout_batched_members(
                    model,
                    orig["z_clean"],
                    orig["b"],
                    cdata["conditions"],
                    orig["issue_time_s"],
                    leads,
                    seeds,
                    device,
                    clock_cap=clock_cap,
                )
                for h in leads:
                    zs, bs = endpoints[h]
                    mean_field = decode_ensemble_mean(
                        zs, bs, codec, cdata["geom_t"], cdata["spacing_star"]
                    )
                    target = orig["targets"][h]
                    for g_val, gk in gamma_keys:
                        anchored = apply_decode_residual_anchoring(
                            mean_field,
                            orig["decode_residual"],
                            int(h),
                            g_val,
                            fluid_mask=fluid_mask,
                        )
                        scored = _score_si_prediction(anchored, target, cdata)
                        per_lead[gk][h].append(scored)
                        records_by_case[gk][case].append(
                            {"case": case, "issue": orig["issue"], "lead_steps": h, "scores": {"mode_fm": scored}}
                        )
            for _, gk in gamma_keys:
                cases_summary[gk][case] = {str(h): pool_origin_scores(per_lead[gk][h]) for h in leads}
        out: dict[str, dict[str, Any]] = {}
        for g_val, gk in gamma_keys:
            cross_re_h10 = aggregate_cross_re_rollout(records_by_case[gk], selection_horizon=10, method="mode_fm")
            res = {"cases": cases_summary[gk], "cross_re_h10": cross_re_h10}
            res["selection_v2"] = compute_selection_score_v2(res)
            out[gk] = res
        return out
    finally:
        model.train(was_training)


@torch.inference_mode()
def run_h10_condition_swap(
    model: FlowMatchingForecaster,
    panel: dict[str, Any],
    codec: torch.nn.Module,
    device: torch.device,
    *,
    seeds: list[int] = MEMBER_SEEDS,
    clock_cap: bool = False,
    anchor_residual_gamma: float | None = None,
) -> dict[str, Any]:
    """Paired closed-loop H10 sensitivity to swapping re40k <-> re500k static/text conditions."""
    was_training = model.training
    model.eval()
    try:
        cases_out: dict[str, Any] = {}
        for case in ("re40k", "re500k"):
            donor_case = "re500k" if case == "re40k" else "re40k"
            cdata = panel[case]
            fluid_mask = cdata["mask_np"] > 0.5
            cond = cdata["conditions"]
            donor_cond = panel[donor_case]["conditions"]
            swapped_cond = {**cond, **{k: donor_cond[k] for k in SWAP_KEYS}}
            rows_matched, rows_swapped, rows_between = [], [], []
            for orig in cdata["origins"]:
                m_end = rollout_batched_members(
                    model, orig["z_clean"], orig["b"], cond, orig["issue_time_s"], [10], seeds, device, clock_cap=clock_cap
                )[10]
                s_end = rollout_batched_members(
                    model, orig["z_clean"], orig["b"], swapped_cond, orig["issue_time_s"], [10], seeds, device, clock_cap=clock_cap
                )[10]
                mean_matched = decode_ensemble_mean(*m_end, codec, cdata["geom_t"], cdata["spacing_star"])
                mean_swapped = decode_ensemble_mean(*s_end, codec, cdata["geom_t"], cdata["spacing_star"])
                if anchor_residual_gamma is not None:
                    mean_matched = apply_decode_residual_anchoring(
                        mean_matched, orig["decode_residual"], 10, float(anchor_residual_gamma), fluid_mask=fluid_mask
                    )
                    mean_swapped = apply_decode_residual_anchoring(
                        mean_swapped, orig["decode_residual"], 10, float(anchor_residual_gamma), fluid_mask=fluid_mask
                    )
                target = orig["targets"][10]
                rows_matched.append(_score_si_prediction(mean_matched, target, cdata))
                rows_swapped.append(_score_si_prediction(mean_swapped, target, cdata))
                rows_between.append(_score_si_prediction(mean_swapped, mean_matched, cdata))
            agg_matched = pool_origin_scores(rows_matched)
            agg_swapped = pool_origin_scores(rows_swapped)
            agg_between = pool_origin_scores(rows_between)
            change_pct: dict[str, float | None] = {}
            for k, val_s in agg_swapped.items():
                val_m = agg_matched.get(k)
                if val_s is not None and val_m is not None and val_m > 0:
                    change_pct[k] = float((val_s / val_m - 1.0) * 100.0)
                else:
                    change_pct[k] = None
            cases_out[case] = {
                "donor_case": donor_case,
                "matched": agg_matched,
                "swapped": agg_swapped,
                "between_predictions": agg_between,
                "change_pct": change_pct,
            }
        return cases_out
    finally:
        model.train(was_training)


def verify_roundtrip_checkpoint(
    model: FlowMatchingForecaster,
    path: Path,
    metadata: dict[str, Any],
    device: torch.device,
) -> FlowMatchingForecaster:
    path.unlink(missing_ok=True)
    save_flow_matching(model, path, metadata)
    reloaded, loaded_meta = load_flow_matching(path, device=device)
    assert loaded_meta == metadata
    for attr in (
        "channels",
        "width",
        "history_length",
        "num_heads",
        "source_sigma",
        "ode_steps",
        "candidate_conditions",
        "structured_actions",
        "history_secant",
        "dt_normalized_momentum",
        "damping_alpha",
        "streamwise_conv",
        "b_conditioned_delta",
        "anti_shortcut",
        "history_regime_dropout",
        "history_clock_cap",
    ):
        if getattr(reloaded, attr) != getattr(model, attr):
            raise AssertionError(f"round-trip checkpoint attribute mismatch on {attr}")
    reloaded_state = reloaded.state_dict()
    for name, p in model.state_dict().items():
        if isinstance(p, torch.Tensor):
            torch.testing.assert_close(reloaded_state[name], p.to(device), rtol=0, atol=0)
        elif isinstance(p, dict) and "features" in p:
            other = reloaded_state[name]
            assert other.get("model_sha256") == p.get("model_sha256")
            assert set(other["features"]) == set(p["features"])
            for k, vec in p["features"].items():
                torch.testing.assert_close(other["features"][k], vec, rtol=0, atol=0)
        else:
            assert reloaded_state[name] == p
    return reloaded


def train_baseline_h2(
    data: G52TrainInputs,
    output_dir: Path,
    codec_digest: str,
    cache_manifest_sha: str,
    device: torch.device,
    seed: int = 42,
) -> tuple[FlowMatchingForecaster, dict[str, Any]]:
    torch.manual_seed(seed)
    model = FlowMatchingForecaster(
        256,
        4,
        width=64,
        num_heads=4,
        source_sigma=0.05,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
    ).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    ordering = torch.Generator().manual_seed(seed + 100)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 101)
    windows = data.build_windows(horizon=2)
    batch_size = 8
    epochs = 2
    torch.cuda.reset_peak_memory_stats(device)
    t_total = monotonic()
    history = []
    updates = 0
    for epoch in range(1, epochs + 1):
        t_ep = monotonic()
        perm = torch.randperm(len(windows), generator=ordering).tolist()
        batches = [[windows[idx] for idx in perm[i : i + batch_size]] for i in range(0, len(perm), batch_size)]
        cfm_sum = bg_sum = 0.0
        with ThreadPoolExecutor(max_workers=1) as loader:
            future = loader.submit(data.batch, batches[0], 2, include_terminal_field=False)
            for bi, group in enumerate(batches):
                z_cpu, b_cpu, _, conds, origins = future.result()
                if bi + 1 < len(batches):
                    future = loader.submit(data.batch, batches[bi + 1], 2, include_terminal_field=False)
                z = z_cpu.to(device, non_blocking=True)
                b = b_cpu.to(device, non_blocking=True)
                cfm, bg = _two_step_loss(model, z, b, conds, origins, 4, noise_rng, context_noise=0.01)
                loss = cfm + bg
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite baseline_h2 loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                cfm_sum += float(cfm.detach()) * len(group)
                bg_sum += float(bg.detach()) * len(group)
        ep_row = {
            "epoch": epoch,
            "rollout_steps": 2,
            "cfm_mse": cfm_sum / len(windows),
            "scaled_background_mse": bg_sum / len(windows),
            "seconds": monotonic() - t_ep,
        }
        history.append(ep_row)
        print(f"[baseline_h2] epoch={epoch}/2 cfm={ep_row['cfm_mse']:.6f} bg={ep_row['scaled_background_mse']:.6f} ({ep_row['seconds']:.1f}s)", flush=True)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    total_s = monotonic() - t_total
    meta = {
        "name": "baseline_h2",
        "codec_sha256": codec_digest,
        "cache_manifest_sha256": cache_manifest_sha,
        "ode_steps": model.ode_steps,
        "source_sigma": model.source_sigma,
        "member_seeds": MEMBER_SEEDS,
        "optimizer_updates": updates,
        "history_length": model.history_length,
    }
    ckpt_path = output_dir / "checkpoints/baseline_h2/forecaster.pt"
    reloaded = verify_roundtrip_checkpoint(model.eval(), ckpt_path, meta, device)
    return reloaded, {
        "checkpoint": str(ckpt_path),
        "history": history,
        "optimizer_updates": updates,
        "total_seconds": total_s,
        "peak_vram_gib": gib(peak_bytes),
    }


def train_fixed_fm(
    data: G52TrainInputs,
    codec: torch.nn.Module,
    panel: dict[str, Any],
    output_dir: Path,
    codec_digest: str,
    cache_manifest_sha: str,
    device: torch.device,
    seed: int = 42,
) -> tuple[FlowMatchingForecaster, dict[str, Any]]:
    torch.manual_seed(seed)
    model = FlowMatchingForecaster(
        256,
        4,
        width=64,
        num_heads=4,
        source_sigma=0.015,
        ode_steps=4,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=False,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.25,
        history_clock_cap=2,
    ).to(device).train()

    latent_zyx = tuple(int(v) for v in data.z[0].shape[2:])
    near_wall_w = torch.stack(
        [
            _compute_latent_near_wall_weights(
                data.geometry_np[s], latent_zyx, near_wall_weight=2.0, wall_sdf_tau=0.5
            ).to(device)
            for s in range(2)
        ]
    )  # [2, 1, Z_lat, Y_lat, X_lat]

    ordering = torch.Generator().manual_seed(seed + 200)
    rng_a = torch.Generator(device=device).manual_seed(seed + 201)
    context_noise = 0.003
    selection_leads = {"re40k": [10, 45, 100], "re500k": [8, 10, 45, 100]}

    # Stage A: 3 epochs at H=2 with decayed LR
    stage_a_schedule = ((2, 2e-4), (2, 1.5e-4), (2, 1e-4))
    batch_size_a = 8
    opt_a = torch.optim.AdamW(model.parameters(), lr=stage_a_schedule[0][1], weight_decay=1e-3)
    epoch_records: list[dict[str, Any]] = []
    updates = 0
    best_epoch = -1
    best_score_v2 = float("inf")
    best_h10_score = float("inf")
    best_ckpt_path: Path | None = None

    torch.cuda.reset_peak_memory_stats(device)
    t_stage_a_start = monotonic()
    for epoch_idx, (horizon, lr_ep) in enumerate(stage_a_schedule, 1):
        for group in opt_a.param_groups:
            group["lr"] = lr_ep
        model.train()
        t_ep = monotonic()
        windows = data.build_windows(horizon=horizon)
        perm = torch.randperm(len(windows), generator=ordering).tolist()
        batches = [[windows[idx] for idx in perm[i : i + batch_size_a]] for i in range(0, len(perm), batch_size_a)]
        cfm_sum = bg_sum = 0.0
        with ThreadPoolExecutor(max_workers=1) as loader:
            future = loader.submit(data.batch, batches[0], horizon, include_terminal_field=False)
            for bi, group in enumerate(batches):
                z_cpu, b_cpu, _, conds, origins = future.result()
                if bi + 1 < len(batches):
                    future = loader.submit(data.batch, batches[bi + 1], horizon, include_terminal_field=False)
                z = z_cpu.to(device, non_blocking=True)
                b = b_cpu.to(device, non_blocking=True)
                slot_idx = [s for s, _ in group]
                w_batch = near_wall_w[slot_idx]
                regime_mask = (
                    torch.rand(len(z), generator=rng_a, device=device) < model.history_regime_dropout
                )
                cfm, bg = _multi_step_loss(
                    model,
                    z,
                    b,
                    conds,
                    origins,
                    4,
                    rng_a,
                    rollout_steps=horizon,
                    context_noise=context_noise,
                    near_wall_weights=w_batch,
                    detach_feedback=True,
                    regime_drop_mask=regime_mask,
                )
                loss = cfm + bg
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite Stage A loss at epoch {epoch_idx}")
                opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt_a.step()
                updates += 1
                cfm_sum += float(cfm.detach()) * len(group)
                bg_sum += float(bg.detach()) * len(group)

        ep_seconds = monotonic() - t_ep
        ckpt_path = output_dir / f"checkpoints/fixed_fm/epoch{epoch_idx:02d}/forecaster.pt"
        meta = {
            "name": "fixed_fm",
            "stage": "A",
            "epoch": epoch_idx,
            "rollout_steps": horizon,
            "codec_sha256": codec_digest,
            "cache_manifest_sha256": cache_manifest_sha,
            "ode_steps": model.ode_steps,
            "source_sigma": model.source_sigma,
            "member_seeds": MEMBER_SEEDS,
            "optimizer_updates": updates,
            "history_length": model.history_length,
            "history_clock_cap": model.history_clock_cap,
        }
        ckpt_path.unlink(missing_ok=True)
        save_flow_matching(model.eval(), ckpt_path, meta)
        sel = evaluate_forecaster_on_dev(
            model,
            panel,
            codec,
            device,
            leads_override=selection_leads,
            clock_cap=False,
            anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
        )
        v2_scores = compute_selection_score_v2(sel)
        row = {
            "epoch": epoch_idx,
            "stage": "A",
            "horizon": horizon,
            "lr": lr_ep,
            "batch_size": batch_size_a,
            "eval_gamma": ANCHOR_GAMMA_DEFAULT,
            "cfm_mse": cfm_sum / len(windows),
            "scaled_background_mse": bg_sum / len(windows),
            "train_seconds": ep_seconds,
            "h10_selection_score": v2_scores["h10_selection_score"],
            "h10_vrmse_geom_mean": v2_scores["h10_vrmse_geom_mean"],
            "h10_near_wall_geom_mean": v2_scores["h10_near_wall_geom_mean"],
            "h100_vrmse_geom_mean": v2_scores["h100_vrmse_geom_mean"],
            "selection_score_v2": v2_scores["selection_score_v2"],
            "h10_per_case": sel["cross_re_h10"]["per_case"],
            "dev_panel_cases": sel["cases"],
            "checkpoint": str(ckpt_path),
        }
        epoch_records.append(row)
        print(
            f"[fixed_fm Stage A] epoch={epoch_idx}/{len(stage_a_schedule)} H={horizon} lr={lr_ep:.1e} "
            f"cfm={row['cfm_mse']:.6f} bg={row['scaled_background_mse']:.6f} "
            f"h10={row['h10_selection_score']:.4f} h100_gm={row['h100_vrmse_geom_mean']:.4f} "
            f"score_v2={row['selection_score_v2']:.4f} ({ep_seconds:.1f}s)",
            flush=True,
        )
        if row["selection_score_v2"] < best_score_v2:
            best_score_v2 = row["selection_score_v2"]
            best_h10_score = row["h10_selection_score"]
            best_epoch = epoch_idx
            best_ckpt_path = ckpt_path

    stage_a_seconds = monotonic() - t_stage_a_start
    stage_a_peak_bytes = torch.cuda.max_memory_allocated(device)

    # Audit best Stage A epoch, and start Stage B from the completed final Stage A checkpoint (epoch 3)
    assert best_ckpt_path is not None
    stage_a_best_epoch = best_epoch
    stage_a_best_score_v2 = best_score_v2
    stage_a_best_ckpt = best_ckpt_path

    stage_a_final_row = epoch_records[-1]
    stage_a_final_epoch = int(stage_a_final_row["epoch"])
    stage_a_final_score_v2 = float(stage_a_final_row["selection_score_v2"])
    stage_a_final_h10_score = float(stage_a_final_row["h10_selection_score"])
    stage_a_final_ckpt = Path(stage_a_final_row["checkpoint"])
    model, stage_a_meta = load_flow_matching(stage_a_final_ckpt, device=device)
    updates = int(stage_a_meta["optimizer_updates"])

    # Stage B: Frozen-G51 terminal SI + near-wall fine-tuning (H=4, batch_size=4, lr=2e-5, physical_weight=0.05, 1 epoch)
    terminal_codec = TerminalCodec(codec)
    horizon_b = 4
    batch_size_b = 4
    lr_b = 2e-5
    physical_weight_b = 0.05
    supervised_leads_b = (1, 2, 3, 4)
    opt_b = torch.optim.AdamW(model.parameters(), lr=lr_b, weight_decay=1e-3)
    windows_b = data.build_windows(horizon=horizon_b)
    perm_b = torch.randperm(len(windows_b), generator=ordering).tolist()
    batches_b = [[windows_b[idx] for idx in perm_b[i : i + batch_size_b]] for i in range(0, len(perm_b), batch_size_b)]

    torch.cuda.reset_peak_memory_stats(device)
    t_stage_b_start = monotonic()
    model.train()
    cfm_sum = bg_sum = phys_sum = vel_sum = press_sum = 0.0
    frozen_codec_grad_zero_verified = True
    with ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(data.batch, batches_b[0], horizon_b, include_terminal_field=True)
        for bi, group in enumerate(batches_b):
            z_cpu, b_cpu, y_cpu, conds, origins = future.result()
            if bi + 1 < len(batches_b):
                future = loader.submit(data.batch, batches_b[bi + 1], horizon_b, include_terminal_field=True)
            z = z_cpu.to(device, non_blocking=True)
            b = b_cpu.to(device, non_blocking=True)
            slot_idx = [s for s, _ in group]
            geo = data.geometry[slot_idx]
            target_si = physical_target(y_cpu.to(device, non_blocking=True), b[:, 4 + horizon_b - 1], geo)

            def decode_si(latent: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
                return terminal_codec.decode(latent, geo, b=background, spacing_zyx=data.spacing)["phys_fields"]

            sup_rng = torch.Generator(device=device).manual_seed(seed + 1000 + 2 * bi)
            roll_rng = torch.Generator(device=device).manual_seed(seed + 1001 + 2 * bi)
            regime_mask = (
                torch.rand(len(z), generator=sup_rng, device=device) < model.history_regime_dropout
            )
            obj = rollout_objective(
                model,
                z,
                b,
                conds,
                origins,
                horizon_b,
                sup_rng,
                roll_rng,
                arm="B",
                decode_si=decode_si,
                target_si=target_si,
                fluid_mask=geo[:, 0],
                context_noise=context_noise,
                supervised_leads=supervised_leads_b,
                near_wall_weight=2.0,
                wall_sdf_tau=0.5,
                sdf_over_d=geo[:, 1:2],
                regime_drop_mask=regime_mask,
                physical_weight=physical_weight_b,
            )
            if not torch.isfinite(obj.total):
                raise ValueError("nonfinite Stage B loss")
            opt_b.zero_grad(set_to_none=True)
            obj.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if any(p.requires_grad or p.grad is not None for p in codec.parameters()):
                frozen_codec_grad_zero_verified = False
                raise ValueError("gradient reached frozen G51 codec parameters")
            opt_b.step()
            updates += 1
            n_g = len(group)
            cfm_sum += float(obj.cfm.mean().detach()) * n_g
            bg_sum += float(obj.background.mean().detach()) * n_g
            phys_sum += float(obj.physical.detach()) * n_g
            vel_sum += float(obj.velocity_mse.detach()) * n_g
            press_sum += float(obj.pressure_mse.detach()) * n_g

    stage_b_seconds = monotonic() - t_stage_b_start
    stage_b_peak_bytes = torch.cuda.max_memory_allocated(device)

    epoch_b = len(stage_a_schedule) + 1
    ckpt_b_path = output_dir / f"checkpoints/fixed_fm/epoch{epoch_b:02d}/forecaster.pt"
    meta_b = {
        "name": "fixed_fm",
        "stage": "B",
        "epoch": epoch_b,
        "rollout_steps": horizon_b,
        "codec_sha256": codec_digest,
        "cache_manifest_sha256": cache_manifest_sha,
        "ode_steps": model.ode_steps,
        "source_sigma": model.source_sigma,
        "member_seeds": MEMBER_SEEDS,
        "optimizer_updates": updates,
        "history_length": model.history_length,
        "history_clock_cap": model.history_clock_cap,
    }
    ckpt_b_path.unlink(missing_ok=True)
    save_flow_matching(model.eval(), ckpt_b_path, meta_b)
    sel_b = evaluate_forecaster_on_dev(
        model,
        panel,
        codec,
        device,
        leads_override=selection_leads,
        clock_cap=False,
        anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
    )
    v2_b = compute_selection_score_v2(sel_b)
    row_b = {
        "epoch": epoch_b,
        "stage": "B",
        "horizon": horizon_b,
        "lr": lr_b,
        "batch_size": batch_size_b,
        "physical_weight": physical_weight_b,
        "supervised_leads": list(supervised_leads_b),
        "eval_gamma": ANCHOR_GAMMA_DEFAULT,
        "cfm_mse": cfm_sum / len(windows_b),
        "scaled_background_mse": bg_sum / len(windows_b),
        "physical_si_loss": phys_sum / len(windows_b),
        "velocity_si_mse": vel_sum / len(windows_b),
        "pressure_si_mse": press_sum / len(windows_b),
        "train_seconds": stage_b_seconds,
        "h10_selection_score": v2_b["h10_selection_score"],
        "h10_vrmse_geom_mean": v2_b["h10_vrmse_geom_mean"],
        "h10_near_wall_geom_mean": v2_b["h10_near_wall_geom_mean"],
        "h100_vrmse_geom_mean": v2_b["h100_vrmse_geom_mean"],
        "selection_score_v2": v2_b["selection_score_v2"],
        "h10_per_case": sel_b["cross_re_h10"]["per_case"],
        "dev_panel_cases": sel_b["cases"],
        "checkpoint": str(ckpt_b_path),
    }
    epoch_records.append(row_b)
    print(
        f"[fixed_fm Stage B] epoch={epoch_b} H={horizon_b} phys={row_b['physical_si_loss']:.6f} "
        f"h10={row_b['h10_selection_score']:.4f} h100_gm={row_b['h100_vrmse_geom_mean']:.4f} "
        f"score_v2={row_b['selection_score_v2']:.4f} ({stage_b_seconds:.1f}s)",
        flush=True,
    )
    # Select between converged curriculum endpoints: epoch 3 (Stage A final) vs epoch 4 (Stage B)
    best_epoch = stage_a_final_epoch
    best_score_v2 = stage_a_final_score_v2
    best_h10_score = stage_a_final_h10_score
    best_ckpt_path = stage_a_final_ckpt
    if row_b["selection_score_v2"] < best_score_v2:
        best_score_v2 = row_b["selection_score_v2"]
        best_h10_score = row_b["h10_selection_score"]
        best_epoch = epoch_b
        best_ckpt_path = ckpt_b_path

    assert best_ckpt_path is not None
    selected_model, selected_meta = load_flow_matching(best_ckpt_path, device=device)
    final_path = output_dir / "checkpoints/fixed_fm/selected_forecaster.pt"
    selected_model = verify_roundtrip_checkpoint(selected_model, final_path, selected_meta, device)
    return selected_model, {
        "selected_epoch": best_epoch,
        "selected_selection_score": best_score_v2,
        "selected_selection_score_v2": best_score_v2,
        "selected_h10_selection_score": best_h10_score,
        "selection_gamma": ANCHOR_GAMMA_DEFAULT,
        "selected_checkpoint": str(final_path),
        "stage_a_best_epoch": stage_a_best_epoch,
        "stage_a_best_selection_score_v2": stage_a_best_score_v2,
        "stage_a_best_checkpoint": str(stage_a_best_ckpt),
        "stage_a_final_epoch": stage_a_final_epoch,
        "stage_a_final_selection_score_v2": stage_a_final_score_v2,
        "stage_a_final_checkpoint": str(stage_a_final_ckpt),
        "epochs": epoch_records,
        "stage_a_seconds": stage_a_seconds,
        "stage_a_peak_vram_gib": gib(stage_a_peak_bytes),
        "stage_b_seconds": stage_b_seconds,
        "stage_b_peak_vram_gib": gib(stage_b_peak_bytes),
        "total_train_seconds": stage_a_seconds + stage_b_seconds,
        "peak_vram_gib": gib(max(stage_a_peak_bytes, stage_b_peak_bytes)),
        "frozen_codec_grad_zero_verified": frozen_codec_grad_zero_verified,
    }


def _grad_l2_norm(tensor: torch.Tensor | None) -> float:
    if tensor is None or tensor.grad is None:
        return 0.0
    grad = tensor.grad.detach().float()
    if not torch.isfinite(grad).all():
        raise ValueError("nonfinite gradient detected during R3 wiring probe")
    return float(grad.norm().item())


def run_r3_wiring_probe(
    model: FlowMatchingForecaster,
    data: G52TrainInputs,
    panel: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Verify R3 condition gradient flow and synthetic single-factor intervention sensitivity on fixed_fm."""
    was_training = model.training
    try:
        # 1. Gradient-flow verification on a real re300k + re3m training batch (no optimizer step)
        model.train()
        z_cpu, b_cpu, _, conds, origins = data.batch([(0, 0), (1, 0)], horizon=1, include_terminal_field=False)
        z = z_cpu.to(device)
        b = b_cpu.to(device)
        probe_rng = torch.Generator(device=device).manual_seed(777)
        no_drop = torch.zeros(len(z), dtype=torch.bool, device=device)

        model.zero_grad(set_to_none=True)
        cfm, bg = _multi_step_loss(
            model,
            z,
            b,
            conds,
            origins,
            4,
            probe_rng,
            rollout_steps=1,
            context_noise=0.0,
            regime_drop_mask=no_drop,
        )
        (cfm + bg).backward()
        real_batch_grad_norms = {
            "slot_0_text_proj": _grad_l2_norm(model.conditions.projections[0].weight),
            "slot_1_physics_proj": _grad_l2_norm(model.conditions.projections[1].weight),
            "slot_2_step_proj": _grad_l2_norm(model.conditions.projections[2].weight),
            "slot_3_action_proj": _grad_l2_norm(model.conditions.projections[3].weight),
            "slot_4_regime_proj": _grad_l2_norm(model.conditions.projections[4].weight),
            "dynamics_condition_in": _grad_l2_norm(model.dynamics.condition_in.weight),
            "dynamics_slot_embedding": _grad_l2_norm(model.dynamics.slot_embedding),
            "history_clock": _grad_l2_norm(model.history_clock.weight),
            "background_condition": _grad_l2_norm(model.background_condition.weight),
        }

        action_conds = []
        for idx, c in enumerate(conds):
            t0 = float(origins[idx])
            dt_p = float(c["dt_phys_s"])
            action_conds.append(
                {
                    **c,
                    "known_mask": {**c.get("known_mask", {}), "action_schedule": True},
                    "valid_mask": {**c.get("valid_mask", {}), "action_schedule": True},
                    "action_schedule": [0.0, 2.5],
                    "extra_metadata": {
                        "exogenous": True,
                        "action_channel": "cylinder_omega",
                        "action_unit": "rad/s",
                        "action_known_at_time_s": t0,
                        "action_times_s": [t0, t0 + dt_p],
                        "action_direction_xyz": [0.0, 0.0, 1.0],
                        "action_frequency_hz": 1.0,
                    },
                }
            )
        model.zero_grad(set_to_none=True)
        cfm_a, bg_a = _multi_step_loss(
            model,
            z,
            b,
            action_conds,
            origins,
            4,
            probe_rng,
            rollout_steps=1,
            context_noise=0.0,
            regime_drop_mask=no_drop,
        )
        (cfm_a + bg_a).backward()
        action_slot3_grad = _grad_l2_norm(model.conditions.projections[3].weight)
        model.zero_grad(set_to_none=True)

        all_active_real_slots_nonzero = all(
            real_batch_grad_norms[k] > 0.0
            for k in (
                "slot_0_text_proj",
                "slot_1_physics_proj",
                "slot_2_step_proj",
                "slot_4_regime_proj",
                "dynamics_condition_in",
                "dynamics_slot_embedding",
                "history_clock",
                "background_condition",
            )
        )
        action_slot_nonzero_when_present = action_slot3_grad > 0.0
        if not (all_active_real_slots_nonzero and action_slot_nonzero_when_present):
            raise RuntimeError("R3 gradient-flow verification failed on fixed_fm")

        # 2. Synthetic independent single-factor intervention probe
        model.eval()
        orig = panel["re40k"]["origins"][0]
        hz = orig["z_clean"][None]
        hb = orig["b"][None]
        base_cond = dict(panel["re40k"]["conditions"])
        origin_time_s = float(orig["issue_time_s"])
        eps_gen = torch.Generator(device=device).manual_seed(MEMBER_SEEDS[0])
        eps = torch.randn(hz[:, -1].shape, device=device, dtype=hz.dtype, generator=eps_gen)
        state = hz[:, -1] + model.source_sigma * eps
        tau = torch.tensor([0.5], device=device)

        with torch.no_grad():
            def eval_cond(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                tok = model.conditions(
                    [c], hz, hb, origin_times_s=[origin_time_s], target_times_s=[origin_time_s + float(c["dt_phys_s"])]
                )[0]
                ctx = model.context(hz, hb, [c], [origin_time_s], lead=1)
                vel = model.velocity(ctx, state, tau)[0]
                return tok, vel, ctx.next_b[0]

            base_tok, base_vel, base_nb = eval_cond(base_cond)
            v_rms = float(base_vel.pow(2).mean().sqrt().item())

            interventions_spec = {
                "Re_only": {
                    **base_cond,
                    "reynolds_number": 500_000.0,
                    "viscosity_m2_s": float(base_cond["u0_m_s"]) * float(base_cond["diameter_m"]) / 500_000.0,
                },
                "dt_ctu_only": {**base_cond, "dt_ctu": 0.5},
                "u0_only": {
                    **base_cond,
                    "u0_m_s": float(base_cond["u0_m_s"]) * 10.0,
                    "viscosity_m2_s": float(base_cond["viscosity_m2_s"]) * 10.0,
                },
                "text_only": {
                    **base_cond,
                    "text_prompt": panel["re500k"]["conditions"]["text_prompt"],
                },
                "action": {
                    **base_cond,
                    "known_mask": {**base_cond.get("known_mask", {}), "action_schedule": True},
                    "valid_mask": {**base_cond.get("valid_mask", {}), "action_schedule": True},
                    "action_schedule": [0.0, 2.5],
                    "extra_metadata": {
                        "exogenous": True,
                        "action_channel": "cylinder_omega",
                        "action_unit": "rad/s",
                        "action_known_at_time_s": origin_time_s,
                        "action_times_s": [origin_time_s, origin_time_s + float(base_cond["dt_phys_s"])],
                        "action_direction_xyz": [0.0, 0.0, 1.0],
                        "action_frequency_hz": 1.0,
                    },
                },
            }

            interventions: dict[str, Any] = {}
            for name, cond_mod in interventions_spec.items():
                tok, vel, nb = eval_cond(cond_mod)
                slot_diffs = [float((tok[s] - base_tok[s]).norm().item()) for s in range(5)]
                dv_rms = float((vel - base_vel).pow(2).mean().sqrt().item())
                db_max = float((nb - base_nb).abs().max().item())
                interventions[name] = {
                    "slot_l2_diffs": {
                        "slot_0_text": slot_diffs[0],
                        "slot_1_physics": slot_diffs[1],
                        "slot_2_step": slot_diffs[2],
                        "slot_3_action": slot_diffs[3],
                        "slot_4_regime": slot_diffs[4],
                    },
                    "dv_rms": dv_rms,
                    "dv_pct_of_v_rms": float(100.0 * dv_rms / v_rms) if v_rms > 0.0 else 0.0,
                    "db_max": db_max,
                }

        u0_probe = interventions["u0_only"]
        u0_invariant = (
            u0_probe["dv_rms"] == 0.0
            and u0_probe["db_max"] == 0.0
            and all(v == 0.0 for v in u0_probe["slot_l2_diffs"].values())
        )
        non_u0_sensitive = all(
            interventions[k]["dv_rms"] > 0.0 for k in ("Re_only", "dt_ctu_only", "text_only", "action")
        )
        if not (u0_invariant and non_u0_sensitive):
            raise RuntimeError("R3 synthetic intervention sensitivity probe failed on fixed_fm")

        return {
            "gradient_flow": {
                "real_batch_re300k_re3m": real_batch_grad_norms,
                "action_batch_slot_3_action_proj": action_slot3_grad,
                "all_active_real_slots_nonzero": all_active_real_slots_nonzero,
                "action_slot_nonzero_when_present": action_slot_nonzero_when_present,
            },
            "synthetic_interventions": {
                "base_v_rms": v_rms,
                "interventions": interventions,
                "u0_only_strictly_invariant": u0_invariant,
                "all_non_u0_interventions_sensitive": non_u0_sensitive,
            },
        }
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def build_baseline_comparison(baseline_path: Path, report: dict[str, Any]) -> dict[str, Any]:
    if not baseline_path.is_file():
        raise FileNotFoundError(f"missing baseline summary for before/after comparison: {baseline_path}")
    baseline = read_json(baseline_path)
    base_fx = baseline["evaluation"]["fixed_fm"]
    v2_fx = report["evaluation"]["fixed_fm"]

    specs = [
        ("re40k_h10_vel_rmse", ("cases", "re40k", "10", "velocity_vector_rmse_m_s"), "<", 0.02588),
        ("re40k_h10_first_shell_vel_rmse", ("cases", "re40k", "10", "first_shell_velocity_vector_rmse_m_s"), None, None),
        ("re40k_h10_pressure_rmse", ("cases", "re40k", "10", "pressure_rmse_pa"), None, None),
        ("re40k_h45_vel_rmse", ("cases", "re40k", "45", "velocity_vector_rmse_m_s"), None, None),
        ("re40k_h100_vel_rmse", ("cases", "re40k", "100", "velocity_vector_rmse_m_s"), "<", 0.07586),
        ("re500k_h8_vel_rmse", ("cases", "re500k", "8", "velocity_vector_rmse_m_s"), "<=", 0.08086),
        ("re500k_h10_vel_rmse", ("cases", "re500k", "10", "velocity_vector_rmse_m_s"), "<=", 0.09838),
        ("re500k_h10_first_shell_vel_rmse", ("cases", "re500k", "10", "first_shell_velocity_vector_rmse_m_s"), None, None),
        ("re500k_h45_vel_rmse", ("cases", "re500k", "45", "velocity_vector_rmse_m_s"), "<", 0.28040),
        ("re500k_h100_vel_rmse", ("cases", "re500k", "100", "velocity_vector_rmse_m_s"), "<", 0.56302),
        ("cross_re_h10_selection_score", ("cross_re_h10", "selection_score"), None, None),
    ]

    def get_path(root: dict[str, Any], path: tuple[str, ...]) -> float:
        cur: Any = root
        for key in path:
            cur = cur[key]
        return float(cur)

    metrics: dict[str, Any] = {}
    acceptance_checks: dict[str, bool] = {}
    for name, path, op, threshold in specs:
        before = get_path(base_fx, path)
        after = get_path(v2_fx, path)
        delta = after - before
        pct = ((after / before) - 1.0) * 100.0 if before > 0 else 0.0
        entry: dict[str, Any] = {
            "before": before,
            "after": after,
            "delta": delta,
            "pct_change": pct,
        }
        if op is not None and threshold is not None:
            passed = (after < threshold) if op == "<" else (after <= threshold)
            entry["target_op"] = op
            entry["target_threshold"] = threshold
            entry["passed"] = bool(passed)
            acceptance_checks[name] = bool(passed)
        metrics[name] = entry

    return {
        "baseline_summary_path": str(baseline_path),
        "baseline_summary_sha256": sha256_file(baseline_path),
        "metrics": metrics,
        "acceptance_checks": acceptance_checks,
        "all_acceptance_targets_passed": all(acceptance_checks.values()),
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.{digits}g}"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Stage 2 Flow3D World Model Verification & Rollout Evaluation Report (v2 / M3)")
    lines.append("")
    lines.append(f"- Blind `re100k` untouched: `{not report['blind_used']}`")
    lines.append(f"- Frozen Stage 1 G51 codec grad zero verified: `{report['training']['fixed_fm']['frozen_codec_grad_zero_verified']}`")
    lines.append(f"- Total runtime: `{report['total_wall_seconds']:.1f} s`")
    lines.append(f"- Overall peak CUDA VRAM: `{report['overall_peak_vram_gib']:.2f} GiB`")
    lines.append("")
    lines.append("## 1. Stage 1 Encode-Decode Noise Floor Audit")
    lines.append("")
    lines.append("| Checkpoint | Case (Step) | Vel RMSE (m/s) | Press RMSE (Pa) | Vel VRMSE | First-Shell Vel RMSE (m/s) | Wall Normal RMSE (m/s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for ckpt_name, ckpt_info in report["stage1_floor_audit"].items():
        for case, c in ckpt_info["cases"].items():
            lines.append(
                f"| `{ckpt_name}` | `{case}` ({c['step']}) | {_fmt(c['velocity_vector_rmse_m_s'])} | "
                f"{_fmt(c['pressure_rmse_pa'])} | {_fmt(c['velocity_vrmse'])} | "
                f"{_fmt(c['first_shell_velocity_vector_rmse_m_s'])} | {_fmt(c['wall_normal_velocity_rmse_m_s'])} |"
            )

    lines.append("")
    lines.append("## 2. Training Summary & Cross-Re H10/H100 Selection (`selection_score_v2` at `gamma=0.95`)")
    lines.append("")
    b2 = report["training"]["baseline_h2"]
    fx = report["training"]["fixed_fm"]
    lines.append(
        f"- `baseline_h2`: 2 epochs (`H=2`), `{b2['total_seconds']:.1f} s`, peak VRAM `{b2['peak_vram_gib']:.2f} GiB`, "
        f"final `cfm_mse={b2['history'][-1]['cfm_mse']:.6f}`."
    )
    lines.append(
        f"- `fixed_fm`: Stage A `H=2->2->2` (`{fx['stage_a_seconds']:.1f} s`, `{fx['stage_a_peak_vram_gib']:.2f} GiB`, "
        f"Stage A best epoch `{fx['stage_a_best_epoch']}` `score_v2={fx['stage_a_best_selection_score_v2']:.4f}`, "
        f"Stage A final epoch `{fx['stage_a_final_epoch']}` `score_v2={fx['stage_a_final_selection_score_v2']:.4f}`) + "
        f"Stage B `H=4` SI (`physical_weight=0.05`, `lr=2e-5`, `{fx['stage_b_seconds']:.1f} s`, `{fx['stage_b_peak_vram_gib']:.2f} GiB`), "
        f"selected epoch `{fx['selected_epoch']}` (`selection_score_v2={fx['selected_selection_score_v2']:.4f}` at `gamma={fx['selection_gamma']}`)."
    )
    lines.append("")
    lines.append("| Epoch | Stage | H | Train Loss (CFM / Phys) | H10 VRMSE Geom | H10 Near-Wall Geom | H100 VRMSE Geom | H10 Score | Selection Score v2 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for ep in fx["epochs"]:
        loss_str = (
            f"cfm={ep['cfm_mse']:.5f}"
            if ep["stage"] == "A"
            else f"cfm={ep['cfm_mse']:.5f}, phys={ep['physical_si_loss']:.5f}"
        )
        lines.append(
            f"| {ep['epoch']} | {ep['stage']} | {ep['horizon']} | {loss_str} | "
            f"{_fmt(ep['h10_vrmse_geom_mean'])} | {_fmt(ep['h10_near_wall_geom_mean'])} | "
            f"{_fmt(ep['h100_vrmse_geom_mean'])} | {_fmt(ep['h10_selection_score'])} | {_fmt(ep['selection_score_v2'])} |"
        )

    lines.append("")
    lines.append("## 3. Controlled Dev Rollout Comparison (16 FM Members, Pooled RMS over 3 Origins)")
    methods_order = [
        "hold",
        "si_linear",
        "damped",
        "g52_selected",
        "baseline_h2",
        "fixed_fm_unanchored",
        "fixed_fm",
        "fixed_fm_stage_b",
        "fixed_fm_uncapped_clock_diagnostic",
    ]
    for case in ("re40k", "re500k"):
        lines.append("")
        lines.append(f"### Case `{case}`")
        lines.append("")
        lines.append(
            "| Lead | Method | Vel RMSE (m/s) | Vel VRMSE | Press RMSE (Pa) | Press NRMSE | "
            "1st-Shell RMSE (m/s) | 1st-Shell VRMSE | Wall Normal RMSE (m/s) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for lead in DEV_LEADS[case]:
            lkey = str(lead)
            for m in methods_order:
                row = report["evaluation"][m]["cases"][case][lkey]
                lines.append(
                    f"| H{lead} | `{m}` | {_fmt(row['velocity_vector_rmse_m_s'])} | {_fmt(row['velocity_vrmse'])} | "
                    f"{_fmt(row['pressure_rmse_pa'])} | {_fmt(row['pressure_nrmse'])} | "
                    f"{_fmt(row['first_shell_velocity_vector_rmse_m_s'])} | {_fmt(row['first_shell_velocity_vrmse'])} | "
                    f"{_fmt(row['wall_normal_velocity_rmse_m_s'])} |"
                )

    lines.append("")
    lines.append("## 4. Decode Residual Anchoring `gamma` Sweep (`fixed_fm`)")
    lines.append("")
    lines.append("| `gamma` | re40k H10 Vel (1st-Shell) | re40k H100 Vel | re500k H8 Vel | re500k H10 Vel (1st-Shell) | re500k H45 Vel | re500k H100 Vel | Selection Score v2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for gk, g_res in report["gamma_sweep"].items():
        c40 = g_res["cases"]["re40k"]
        c500 = g_res["cases"]["re500k"]
        lines.append(
            f"| `{gk}` | {_fmt(c40['10']['velocity_vector_rmse_m_s'])} ({_fmt(c40['10']['first_shell_velocity_vector_rmse_m_s'])}) | "
            f"{_fmt(c40['100']['velocity_vector_rmse_m_s'])} | {_fmt(c500['8']['velocity_vector_rmse_m_s'])} | "
            f"{_fmt(c500['10']['velocity_vector_rmse_m_s'])} ({_fmt(c500['10']['first_shell_velocity_vector_rmse_m_s'])}) | "
            f"{_fmt(c500['45']['velocity_vector_rmse_m_s'])} | {_fmt(c500['100']['velocity_vector_rmse_m_s'])} | "
            f"{_fmt(g_res['selection_v2']['selection_score_v2'])} |"
        )

    lines.append("")
    lines.append("## 5. Cross-Re H10 Summary (`aggregate_cross_re_rollout`)")
    lines.append("")
    lines.append("| Method | re40k H10 VRMSE | re500k H10 VRMSE | Geom Mean VRMSE | Geom Mean 1st-Shell VRMSE | Selection Score |")
    lines.append("|---|---|---|---|---|---|")
    for m in ("g52_selected", "baseline_h2", "fixed_fm_unanchored", "fixed_fm", "fixed_fm_stage_b"):
        cr = report["evaluation"][m]["cross_re_h10"]
        lines.append(
            f"| `{m}` | {_fmt(cr['per_case']['re40k']['velocity_vrmse'])} | "
            f"{_fmt(cr['per_case']['re500k']['velocity_vrmse'])} | "
            f"{_fmt(cr['h10_vrmse_geom_mean'])} | {_fmt(cr['h10_near_wall_geom_mean'])} | {_fmt(cr['selection_score'])} |"
        )

    lines.append("")
    lines.append("## 6. Before/After Comparison vs `stage2_fixed_eval` (`fixed_fm`)")
    lines.append("")
    lines.append("| Metric | Before (`stage2_fixed_eval`) | After (`stage2_fixed_eval_v2`) | Change (%) | Target | Status |")
    lines.append("|---|---:|---:|---:|---|---|")
    for name, entry in report["baseline_comparison"]["metrics"].items():
        target_str = f"`{entry['target_op']} {entry['target_threshold']}`" if "target_threshold" in entry else "-"
        status_str = "PASS" if entry.get("passed", True) else "FAIL"
        if "target_threshold" not in entry:
            status_str = "-"
        lines.append(
            f"| `{name}` | {_fmt(entry['before'], 5)} | {_fmt(entry['after'], 5)} | "
            f"{entry['pct_change']:+.2f}% | {target_str} | {status_str} |"
        )

    lines.append("")
    lines.append("## 7. H10 Condition-Swap Ablation & R3 Wiring / Gradient-Flow Probes")
    lines.append("")
    lines.append("### 7.1 H10 Condition-Swap Ablation (`re40k` <-> `re500k` Static + Text Conditions)")
    lines.append("")
    lines.append("| Model | Case | Matched Vel RMSE | Swapped Vel RMSE | Change (%) | Between-Pred Vel RMSE (m/s) | Between-Pred Press RMSE (Pa) |")
    lines.append("|---|---|---|---|---|---|---|")
    for m in ("g52_selected", "baseline_h2", "fixed_fm", "fixed_fm_stage_b"):
        for case in ("re40k", "re500k"):
            c = report["condition_swap_h10"][m][case]
            lines.append(
                f"| `{m}` | `{case}` | {_fmt(c['matched']['velocity_vector_rmse_m_s'])} | "
                f"{_fmt(c['swapped']['velocity_vector_rmse_m_s'])} | {_fmt(c['change_pct']['velocity_vector_rmse_m_s'])}% | "
                f"{_fmt(c['between_predictions']['velocity_vector_rmse_m_s'])} | "
                f"{_fmt(c['between_predictions']['pressure_rmse_pa'])} |"
            )

    lines.append("")
    lines.append("### 7.2 R3 Gradient-Flow Verification (`fixed_fm`)")
    lines.append("")
    gf = report["r3_wiring_probe"]["gradient_flow"]
    lines.append("| Parameter | Grad L2 Norm (Real `re300k+re3m` Batch) |")
    lines.append("|---|---:|")
    for k, v in gf["real_batch_re300k_re3m"].items():
        lines.append(f"| `{k}` | {_fmt(v)} |")
    lines.append(f"| `slot_3_action_proj` (Synthetic Action Batch) | {_fmt(gf['action_batch_slot_3_action_proj'])} |")

    lines.append("")
    lines.append("### 7.3 R3 Synthetic Single-Factor Intervention Sensitivity (`fixed_fm`)")
    lines.append("")
    lines.append("| Intervention | Slot Diffs (Text / Phys / Step / Action / Regime) | `dv_rms` | `dv_rms / v_rms` (%) | `db_max` |")
    lines.append("|---|---|---:|---:|---:|")
    for name, row in report["r3_wiring_probe"]["synthetic_interventions"]["interventions"].items():
        sd = row["slot_l2_diffs"]
        sd_str = f"{_fmt(sd['slot_0_text'])} / {_fmt(sd['slot_1_physics'])} / {_fmt(sd['slot_2_step'])} / {_fmt(sd['slot_3_action'])} / {_fmt(sd['slot_4_regime'])}"
        lines.append(
            f"| `{name}` | {sd_str} | {_fmt(row['dv_rms'])} | {_fmt(row['dv_pct_of_v_rms'])}% | {_fmt(row['db_max'])} |"
        )

    lines.append("")
    lines.append("## 8. Diagnostic Summary & Acceptance Status")
    lines.append("")
    fx_cr = report["evaluation"]["fixed_fm"]["cross_re_h10"]
    fx_40_10 = report["evaluation"]["fixed_fm"]["cases"]["re40k"]["10"]
    fx_40_100 = report["evaluation"]["fixed_fm"]["cases"]["re40k"]["100"]
    fx_500_8 = report["evaluation"]["fixed_fm"]["cases"]["re500k"]["8"]
    fx_500_10 = report["evaluation"]["fixed_fm"]["cases"]["re500k"]["10"]
    fx_500_45 = report["evaluation"]["fixed_fm"]["cases"]["re500k"]["45"]
    fx_500_100 = report["evaluation"]["fixed_fm"]["cases"]["re500k"]["100"]
    uncap_500_100 = report["evaluation"]["fixed_fm_uncapped_clock_diagnostic"]["cases"]["re500k"]["100"]
    lines.append(
        f"- **All SPEC Acceptance Targets Passed**: `{report['baseline_comparison']['all_acceptance_targets_passed']}`"
    )
    lines.append(
        f"- **`fixed_fm` (`gamma=0.95`, built-in `history_clock_cap=2`)**: "
        f"`re40k` H10 `{_fmt(fx_40_10['velocity_vector_rmse_m_s'], 5)}`, H100 `{_fmt(fx_40_100['velocity_vector_rmse_m_s'], 5)}`; "
        f"`re500k` H8 `{_fmt(fx_500_8['velocity_vector_rmse_m_s'], 5)}`, H10 `{_fmt(fx_500_10['velocity_vector_rmse_m_s'], 5)}`, "
        f"H45 `{_fmt(fx_500_45['velocity_vector_rmse_m_s'], 5)}`, H100 `{_fmt(fx_500_100['velocity_vector_rmse_m_s'], 5)}` "
        f"(H10 selection score `{_fmt(fx_cr['selection_score'], 5)}`)."
    )
    lines.append(
        f"- **Built-in `history_clock_cap=2` Diagnostic**: Uncapping `history_clock_cap = None` degrades `re500k` H100 from "
        f"`{_fmt(fx_500_100['velocity_vector_rmse_m_s'], 5)}` to `{_fmt(uncap_500_100['velocity_vector_rmse_m_s'], 5)} m/s`."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--g52-selected", type=Path, default=DEFAULT_G52_SELECTED)
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.output.resolve() == PROTECTED_BASELINE_DIR.resolve():
        raise ValueError(f"Refusing to overwrite protected baseline directory: {PROTECTED_BASELINE_DIR}")

    t_overall = monotonic()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 2 training and evaluation")

    manifest = read_json(args.cache / "manifest.json")
    apply_precision_flags(manifest)
    torch.set_num_threads(8)

    if not args.clip_weights.is_file() or sha256_file(args.clip_weights) != manifest["clip_weights_sha256"]:
        raise ValueError("CLIP ViT-B/32 weights missing or sha256 mismatch")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(args.clip_weights.resolve())

    args.output.mkdir(parents=True, exist_ok=True)

    print("=== 1. Stage 1 Encode-Decode Floor Audit ===", flush=True)
    stage1_floor = audit_stage1_floor(args.data_dir, device)

    print("=== 2. Loading G52 Cache & Frozen G51 Codec & Dev Panel ===", flush=True)
    data = G52TrainInputs(args.cache, device)
    codec, contract = _load_stage1_codec(data.codec_path, device)
    codec_digest = manifest["codec_sha256"]
    cache_manifest_sha = sha256_file(args.cache / "manifest.json")
    panel = prepare_dev_panel(args.data_dir, codec, contract, device)

    print("=== 3. Evaluating Raw Baselines (hold, si_linear, damped) ===", flush=True)
    raw_eval = evaluate_raw_baselines(panel)

    print("=== 4. Evaluating Archived g52_selected ===", flush=True)
    g52_model, _ = load_flow_matching(args.g52_selected, device=device)
    g52_eval = evaluate_forecaster_on_dev(g52_model, panel, codec, device, clock_cap=True)
    g52_swap = run_h10_condition_swap(g52_model, panel, codec, device, clock_cap=True)
    del g52_model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== 5. Training & Evaluating baseline_h2 ===", flush=True)
    base_model, base_train = train_baseline_h2(
        data, args.output, codec_digest, cache_manifest_sha, device, seed=args.seed
    )
    base_eval = evaluate_forecaster_on_dev(base_model, panel, codec, device, clock_cap=True)
    base_swap = run_h10_condition_swap(base_model, panel, codec, device, clock_cap=True)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== 6. Training & Evaluating fixed_fm (M3 Stage A H=2 + Stage B H=4 + R1 Anchoring + R3 Probes) ===", flush=True)
    fixed_model, fixed_train = train_fixed_fm(
        data, codec, panel, args.output, codec_digest, cache_manifest_sha, device, seed=args.seed
    )
    gamma_sweep = evaluate_forecaster_gamma_sweep(
        fixed_model,
        panel,
        codec,
        device,
        gammas=GAMMA_SWEEP_VALUES,
        clock_cap=False,
    )
    fixed_eval_unanchored = {
        "cases": gamma_sweep["0.0"]["cases"],
        "cross_re_h10": gamma_sweep["0.0"]["cross_re_h10"],
    }
    fixed_eval = {
        "cases": gamma_sweep["0.95"]["cases"],
        "cross_re_h10": gamma_sweep["0.95"]["cross_re_h10"],
    }
    fixed_swap = run_h10_condition_swap(
        fixed_model,
        panel,
        codec,
        device,
        clock_cap=False,
        anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
    )
    r3_wiring_probe = run_r3_wiring_probe(fixed_model, data, panel, device)

    prev_clock_cap = fixed_model.history_clock_cap
    try:
        fixed_model.history_clock_cap = None
        fixed_eval_uncapped = evaluate_forecaster_on_dev(
            fixed_model,
            panel,
            codec,
            device,
            clock_cap=False,
            anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
        )
    finally:
        fixed_model.history_clock_cap = prev_clock_cap
    assert fixed_model.history_clock_cap == 2

    del fixed_model
    stage_b_ckpt = Path(fixed_train["epochs"][-1]["checkpoint"])
    stage_b_model, _ = load_flow_matching(stage_b_ckpt, device=device)
    fixed_stage_b_eval = evaluate_forecaster_on_dev(
        stage_b_model,
        panel,
        codec,
        device,
        clock_cap=False,
        anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
    )
    fixed_stage_b_swap = run_h10_condition_swap(
        stage_b_model,
        panel,
        codec,
        device,
        clock_cap=False,
        anchor_residual_gamma=ANCHOR_GAMMA_DEFAULT,
    )
    del stage_b_model
    gc.collect()
    torch.cuda.empty_cache()

    total_wall_seconds = monotonic() - t_overall
    overall_peak_gib = max(
        base_train["peak_vram_gib"],
        fixed_train["peak_vram_gib"],
        gib(torch.cuda.max_memory_allocated(device)),
    )

    report = {
        "format": "flow3d.m4.stage2_improvements.v2",
        "blind_used": False,
        "train_cases": list(TRAIN_CASES),
        "dev_origins": DEV_ORIGINS,
        "dev_leads": DEV_LEADS,
        "member_seeds": MEMBER_SEEDS,
        "anchor_residual_gamma_default": ANCHOR_GAMMA_DEFAULT,
        "codec_path": str(data.codec_path),
        "codec_sha256": codec_digest,
        "g52_selected_path": str(args.g52_selected),
        "g52_selected_sha256": sha256_file(args.g52_selected),
        "total_wall_seconds": total_wall_seconds,
        "overall_peak_vram_gib": overall_peak_gib,
        "stage1_floor_audit": stage1_floor,
        "training": {
            "baseline_h2": base_train,
            "fixed_fm": fixed_train,
        },
        "evaluation": {
            **raw_eval,
            "g52_selected": g52_eval,
            "baseline_h2": base_eval,
            "fixed_fm_unanchored": fixed_eval_unanchored,
            "fixed_fm": fixed_eval,
            "fixed_fm_stage_b": fixed_stage_b_eval,
            "fixed_fm_uncapped_clock_diagnostic": fixed_eval_uncapped,
        },
        "gamma_sweep": gamma_sweep,
        "condition_swap_h10": {
            "g52_selected": g52_swap,
            "baseline_h2": base_swap,
            "fixed_fm": fixed_swap,
            "fixed_fm_stage_b": fixed_stage_b_swap,
        },
        "r3_wiring_probe": r3_wiring_probe,
    }
    report["baseline_comparison"] = build_baseline_comparison(args.baseline_summary, report)

    report_json = args.output / "report.json"
    summary_json = args.output / "summary.json"
    report_md = args.output / "report.md"
    write_json(report_json, report)
    write_json(summary_json, report)
    report_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"Saved reports to {report_json}, {summary_json}, {report_md}", flush=True)


if __name__ == "__main__":
    main()
