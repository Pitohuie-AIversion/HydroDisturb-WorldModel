"""Encode a history-only SI observation archive and forecast future 3D fields."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flow3d.cli.forecast import (
    add_increment_factor_argument, decode_frame, forecast_fm_window, forecast_window, mode_res_prediction_options,
    write_prediction,
)
from flow3d.contracts import ACTION_METADATA_KEYS, Flow3DConditions, condition_cadence
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import SI_NORMALIZER_VERSION, Flow3DNormalizer
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.readout import (
    apply_decode_residual_anchoring, apply_shell_velocity_residual, compute_decode_residual,
    mix_si_linear, residual_weight, shell_velocity_residual,
)
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.forecast import load_forecaster
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json


_LAYOUT = {
    "axis_order": "T,C,Z,Y,X", "channels": ["u", "v", "w", "p"], "units": ["m/s", "m/s", "m/s", "Pa"],
    "geometry_channels": ["fluid_mask", "sdf_over_d"],
}
_NUMERIC = {"reynolds_number", "u0_m_s", "diameter_m", "viscosity_m2_s", "dt_phys_s", "dt_ctu"}
_OPTIONAL_PHYSICS = {"density_kg_m3", "geometry_id", "boundary_condition_id", "reference_velocity_m_s"}
_SLOTS = _NUMERIC | _OPTIONAL_PHYSICS | {"action_schedule", "text_prompt", "history_regime_hint"}


def _conditions(row, origin):
    if not isinstance(row, dict) or set(row) - (_SLOTS | {"known_mask", "valid_mask", "extra_metadata"}):
        raise ValueError("unsupported condition keys")
    row = dict(row)
    for mask in ("known_mask", "valid_mask"):
        flags = row.get(mask)
        if not isinstance(flags, dict) or set(flags) - _SLOTS or any(type(v) is not bool for v in flags.values()):
            raise ValueError(f"{mask} must map recognized conditions to booleans")
        if any(name not in flags for name in _NUMERIC | {"text_prompt", "action_schedule"}):
            raise ValueError(f"{mask} must declare numeric, text and action availability explicitly")
    for name in _OPTIONAL_PHYSICS.intersection(row.keys() | row["known_mask"].keys() | row["valid_mask"].keys()):
        if name not in row["known_mask"] or name not in row["valid_mask"]:
            raise ValueError(f"{name} requires explicit known and valid flags")
        if not (row["known_mask"][name] and row["valid_mask"][name]):
            row[name] = None
        elif name in ("density_kg_m3", "reference_velocity_m_s"):
            if type(row.get(name)) not in (int, float) or not np.isfinite(row[name]) or row[name] <= 0:
                raise ValueError(f"{name} must be positive and finite")
        elif not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"invalid {name}")
    for name in _NUMERIC:
        if row["known_mask"][name] and row["valid_mask"][name]:
            value = row.get(name)
            if name == "dt_ctu" and value is None:
                continue  # The validated physical cadence can establish the CTU cadence.
            if type(value) not in (int, float) or not np.isfinite(value) or (name != "u0_m_s" and value <= 0):
                raise ValueError(f"missing or invalid condition {name}")
        else:
            row[name] = None
    if row.get("diameter_m") is None:
        raise ValueError("a known, valid diameter_m is required for normalized geometry spacing")
    for key in ("dt_phys_s", "dt_ctu"):
        condition_cadence(row, key, required=True)
    if not isinstance(row.get("text_prompt", ""), str) or not isinstance(row.get("history_regime_hint", ""), str):
        raise ValueError("text conditions must be strings")
    schedule, extra = row.get("action_schedule", []), row.get("extra_metadata", {})
    if not isinstance(schedule, list) or not isinstance(extra, dict):
        raise ValueError("invalid action metadata")
    if set(extra).difference(ACTION_METADATA_KEYS):
        raise ValueError("unknown action metadata")
    if row["known_mask"]["action_schedule"] and row["valid_mask"]["action_schedule"]:
        issued = extra.get("action_known_at_time_s")
        if (extra.get("exogenous") is not True or type(issued) not in (int, float)
                or not np.isfinite(issued) or issued > origin):
            raise ValueError("action must be exogenous and known by the forecast origin")
        times, values = np.asarray(extra.get("action_times_s")), np.asarray(schedule)
        if (times.ndim != 1 or not times.size or times.shape != values.shape
                or any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (times, values))
                or not np.all(np.diff(times.astype(np.float64)) > 0)
                or not all(isinstance(extra.get(k), str) and extra[k].strip() for k in ("action_channel", "action_unit"))):
            raise ValueError("invalid action schedule coordinates, values or channel units")
    elif schedule or extra:
        raise ValueError("masked action must have an empty schedule and metadata")
    return Flow3DConditions(**row).to_dict()


def load_history(path, length, spatial_shape):
    """Validate exactly the observed frames, metadata and static geometry supplied by the caller."""
    keys = set(_LAYOUT) | {"fields", "geometry", "spacing_zyx_m", "trajectory_id", "time_physical_s",
                           "time_nondim_ctu", "step_indices", "conditions_json"}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != keys or len(archive.files) != len(keys):
            raise ValueError("history archive must contain exactly the documented observation keys")
        for name, expected in _LAYOUT.items():
            if archive[name].tolist() != expected:
                raise ValueError(f"unsupported {name} in observation archive")
        segment = {k: archive[k] for k in keys - set(_LAYOUT)}
    fields, geometry = segment["fields"], segment["geometry"]
    if fields.dtype != np.float32 or fields.shape != (length, 4, *spatial_shape):
        raise ValueError("fields must be float32 SI observations [history,4,Z,Y,X] on the frozen grid")
    if geometry.dtype != np.float32 or geometry.shape != (2, *spatial_shape) or not np.isfinite(geometry).all():
        raise ValueError("geometry must be finite float32 [2,Z,Y,X]")
    mask, sdf = geometry
    fluid = mask == 1
    if not np.all(fluid | (mask == 0)) or not fluid.any() or (sdf[fluid] < 0).any() or (sdf[~fluid] > 0).any():
        raise ValueError("geometry requires a binary, nonempty fluid mask and matching SDF/D signs")
    geometry[1] = np.clip(sdf, -8, 8)  # Same input transform as the Stage 1 HDF5 adapter.
    name = segment["trajectory_id"].tolist()
    if not isinstance(name, str) or not name.strip():
        raise ValueError("trajectory_id must be a nonempty string")
    segment["trajectory_id"] = name
    spacing = segment.pop("spacing_zyx_m")
    if spacing.shape != (3,) or spacing.dtype.kind != "f" or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("spacing_zyx_m must be three positive finite spacings (dz,dy,dx) in metres")
    steps = segment["step_indices"]
    if steps.dtype.kind != "i" or steps.shape != (length,) or length < 2:
        raise ValueError("step_indices must be signed integer observed solver steps")
    step_list = steps.tolist()
    stride = step_list[1] - step_list[0]
    if stride < 1 or any(b - a != stride for a, b in zip(step_list, step_list[1:])):
        raise ValueError("observed solver steps must have constant positive stride")
    for key in ("time_physical_s", "time_nondim_ctu"):
        axis = segment[key]
        if (axis.shape != (length,) or axis.dtype.kind != "f"
                or not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0)):
            raise ValueError(f"{key} must be increasing finite observed timestamps")
    cond = _conditions(json.loads(segment.pop("conditions_json").item()), float(segment["time_physical_s"][-1]))
    for name, key in (("time_physical_s", "dt_phys_s"), ("time_nondim_ctu", "dt_ctu")):
        axis = segment[name].astype(np.float64)
        dt = condition_cadence(cond, key, required=True)
        # CFD timestamps may have been serialized in FP32. Bound the roundoff by their scale.
        atol = 2 * np.finfo(np.float32).eps * max(1., float(np.abs(axis).max()))
        if not np.allclose(np.diff(axis), dt, rtol=1e-4, atol=atol):
            raise ValueError(f"{name} does not match the declared {key}")
    segment.update(conditions=cond, spacing_m=spacing, spacing_star=tuple(spacing / cond["diameter_m"]))
    return segment


def _is_sha256_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_stage1_contract(contract, payload_contract_sha256, *, expected_original_sha256=None):
    if not isinstance(contract, dict):
        raise ValueError("invalid frozen Stage 1 contract for SI observation forecasting")
    expected_contract_sha256 = sha256_json(contract)
    if (
        payload_contract_sha256 != expected_contract_sha256
        or contract.get("latent_layout") != "B,T,C,Z,Y,X"
        or contract.get("normalizer_version") != SI_NORMALIZER_VERSION
        or not _is_sha256_hex(contract.get("dataset_manifest_sha256"))
    ):
        raise ValueError("invalid frozen Stage 1 contract for SI observation forecasting")
    if expected_original_sha256 is not None and contract.get("original_checkpoint_sha256") != expected_original_sha256:
        raise ValueError("invalid frozen Stage 1 contract for Stage 2 codec manifest")
    return expected_contract_sha256


def load_encoder(manifest_path, fingerprint, device):
    """Load the authenticated cache encoder without reading latent shards or CFD."""
    manifest_path = Path(manifest_path)
    if sha256_file(manifest_path) != fingerprint:
        raise ValueError("forecaster and supplied frozen cache manifest do not match")
    manifest = json.loads(manifest_path.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("invalid frozen checkpoint path or manifest version")
    manifest_dir = manifest_path.resolve().parent
    if "manifest_version" in manifest or "checkpoint" in manifest:
        if manifest.get("manifest_version") != 2 or not isinstance(manifest.get("checkpoint"), str):
            raise ValueError("invalid frozen checkpoint path or manifest version")
        path = (manifest_path.parent / manifest["checkpoint"]).resolve()
        if not path.is_relative_to(manifest_dir):
            raise ValueError("invalid frozen checkpoint path or manifest version")
        codec_sha256 = manifest["checkpoint_sha256"]
        payload = CheckpointManager(path.parent).verify_checkpoint(path, codec_sha256)
        contract = payload.get("contract")
        contract_sha256 = _validate_stage1_contract(contract, payload.get("contract_sha256"))
        identity = {
            "latent_source": "z_clean",
            "export_mode": "eval",
            "latent_layout": "B,T,C,Z,Y,X",
            "normalizer_version": SI_NORMALIZER_VERSION,
            "contract_sha256": contract_sha256,
        }
        bound = ("latent_layout", "normalizer_version", "dataset_manifest_sha256")
        if any(manifest.get(k) != v for k, v in identity.items()) or any(contract.get(k) != manifest.get(k) for k in bound):
            raise ValueError("invalid frozen Stage 1 contract for SI observation forecasting")
        return _model_from_payload(payload, device), contract, codec_sha256, path
    if {"codec_path", "codec_sha256"} <= manifest.keys():
        raw_codec = manifest["codec_path"]
        codec_sha256 = manifest["codec_sha256"]
        if not isinstance(raw_codec, str) or not raw_codec.strip() or not _is_sha256_hex(codec_sha256):
            raise ValueError("invalid Stage 2 codec manifest")
        codec_ref = Path(raw_codec)
        path = (codec_ref if codec_ref.is_absolute() else manifest_path.parent / codec_ref).resolve()
        if not codec_ref.is_absolute() and not path.is_relative_to(manifest_dir):
            raise ValueError("invalid frozen checkpoint path or manifest version")
        payload = CheckpointManager(path.parent).verify_checkpoint(path, codec_sha256)
        contract = payload.get("contract")
        _validate_stage1_contract(
            contract,
            payload.get("contract_sha256"),
            expected_original_sha256=manifest.get("trained_checkpoint_sha256"),
        )
        return _model_from_payload(payload, device), contract, codec_sha256, path
    raise ValueError("invalid frozen checkpoint path or manifest version")


def _load_history_encoder(manifest_path, metadata, forecaster_path, device):
    """Raw observations can be re-encoded with the jointly trained checkpoint."""
    parent, contract, parent_digest, parent_path = load_encoder(manifest_path, metadata["cache_manifest_sha256"], device)
    expected = metadata.get("codec_sha256")
    if expected is None or expected == parent_digest:
        return parent, contract, parent_digest, (parent_path,)

    del parent
    paired_path = Path(forecaster_path).resolve().with_name("codec.pt")
    if not _is_sha256_hex(expected) or not paired_path.is_file():
        raise ValueError("forecaster codec_sha256 requires a matching codec.pt beside the forecaster")
    paired = CheckpointManager(paired_path.parent).verify_checkpoint(paired_path, expected, contract)
    _validate_stage1_contract(paired.get("contract"), paired.get("contract_sha256"))
    extra = paired.get("extra_state")
    if not isinstance(extra, dict) or extra.get("source_frozen_codec_sha256") != parent_digest:
        raise ValueError("paired codec does not identify the training cache encoder as its parent")
    return _model_from_payload(paired, device), paired["contract"], expected, (parent_path, paired_path)


@torch.inference_mode()
def encode_history(autoencoder, contract, segment, device, *, residual_shell=None, return_decode_residual=False):
    """Encode all observations. Optionally return the last frame's SI velocity or full decode residual."""
    norm = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    geometry = torch.as_tensor(segment["geometry"][None], device=device)
    zs, bs = [], []
    for frame in segment.pop("fields"):
        field, stats = norm.normalize_frame(frame, segment["geometry"][0])
        z = autoencoder.encode(torch.as_tensor(field[None], device=device), geometry)[0].float()
        if list(z.shape) != contract["latent_shape"] or not z.isfinite().all():
            raise ValueError("encoder produced an invalid history latent")
        zs.append(z)
        bs.append(stats.as_array())
    segment.update(z_clean=torch.stack(zs), b=np.stack(bs))
    reconstructed = None
    if residual_shell is not None or return_decode_residual:
        reconstructed = decode_frame(autoencoder, zs[-1], torch.as_tensor(bs[-1]), geometry,
                                     segment["spacing_star"], device)
    residual = None
    if residual_shell is not None:
        residual = shell_velocity_residual(frame, reconstructed, residual_shell)
        if not np.isfinite(residual).all():
            raise ValueError("non-finite velocity residual on the observed first fluid shell")
    decode_res = None
    if return_decode_residual:
        decode_res = compute_decode_residual(reconstructed, frame, fluid_mask=segment["geometry"][0] > 0.5)
    if residual_shell is not None and return_decode_residual:
        return residual, decode_res
    if return_decode_residual:
        return decode_res
    if residual_shell is not None:
        return residual
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "cache-manifest", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--flow-matching", action="store_true")
    add_increment_factor_argument(parser)
    parser.add_argument("--origin-residual", choices=["shell-velocity"],
                        help="add the last observed frame's SI velocity reconstruction residual on the first fluid shell")
    parser.add_argument("--residual-half-life-s", type=float, metavar="SECONDS",
                        help="decay the origin residual with this positive physical half-life (default: constant)")
    parser.add_argument("--si-model-weight", type=float, metavar="W",
                        help="deterministic SI readout: weight of the decoded forecast in [0,1]; "
                             "the remaining weight goes to the last two observations' linear extrapolation")
    parser.add_argument("--anchor-residual-gamma", type=float, metavar="GAMMA",
                        help="decay factor in [0, 1] for origin decode residual anchoring on decoded SI fields")
    parser.add_argument("--member-seed", type=int, help="one FM member (defaults to the registered 16-member mean)")
    parser.add_argument("--latent-probe", action="store_true",
                        help="read the frozen physics probe and predicted_b per forecast member; "
                             "with SI decoding, decoded_b measures each raw member and forecast_field_b "
                             "measures the exported fields after averaging and any readout corrections")
    parser.add_argument("--latent-only", action="store_true",
                        help="skip SI decoding and write predicted six-component statistics plus any requested probe")
    args = parser.parse_args(argv)
    if args.horizon < 1 or (args.member_seed is not None and not args.flow_matching):
        parser.error("horizon must be positive and --member-seed requires --flow-matching")
    if args.flow_matching and args.increment_factor is not None:
        parser.error("--increment-factor requires Clean/Query Mode-Res")
    if args.residual_half_life_s is not None:
        if args.origin_residual is None:
            parser.error("--residual-half-life-s requires --origin-residual")
        if not np.isfinite(args.residual_half_life_s) or args.residual_half_life_s <= 0:
            parser.error("--residual-half-life-s must be finite and positive")
    if args.flow_matching and args.origin_residual:
        parser.error("--origin-residual requires Clean/Query Mode-Res")
    if args.latent_only and (args.origin_residual or args.si_model_weight is not None or args.anchor_residual_gamma is not None):
        parser.error("field readout corrections require decoded SI fields")
    if args.anchor_residual_gamma is not None:
        if not math.isfinite(args.anchor_residual_gamma) or not (0.0 <= args.anchor_residual_gamma <= 1.0):
            parser.error("--anchor-residual-gamma must be finite and in [0, 1]")
        if args.origin_residual == "shell-velocity":
            parser.error("--anchor-residual-gamma cannot be combined with --origin-residual shell-velocity")
    if args.si_model_weight is not None:
        if args.flow_matching or not 0 <= args.si_model_weight <= 1:
            parser.error("--si-model-weight requires a deterministic forecast and a finite weight in [0,1]")
    device = torch.device(args.device)
    if args.flow_matching:
        from flow3d.training.flow_matching import load_flow_matching
        model, metadata = load_flow_matching(args.model, device=device)
        seeds = metadata["member_seeds"] if args.member_seed is None else (args.member_seed,)
    else:
        model, metadata = load_forecaster(args.model, device=device)
        options = mode_res_prediction_options(model, args.increment_factor)
        if args.origin_residual and not isinstance(model, ConditionedForecaster):
            raise ValueError("--origin-residual requires a Clean/Query Mode-Res checkpoint")
    encoder, contract, digest, codec_paths = _load_history_encoder(args.cache_manifest, metadata, args.model, device)
    protected = (args.history, args.model, args.cache_manifest, *codec_paths)
    if args.output.resolve() in {path.resolve() for path in protected}:
        raise ValueError("output cannot overwrite model files or history")
    length = metadata["history_length"]
    if length < 2 or length != model.history_length:
        raise ValueError("unexpected forecaster history_length")
    history = load_history(args.history, length, tuple(contract["spatial_shape_zyx"]))
    probe_options = {}
    if args.latent_probe or args.latent_only:
        if args.latent_probe and getattr(encoder, "probe", None) is None:
            parser.error("--latent-probe requires a matching Stage 1 checkpoint with a physics probe")
        normalizer = Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
        probe_data = {"predicted_b": []}
        if args.latent_probe:
            probe_data.update(probe_enstrophy_tilde=[], probe_log_spectrum_tilde=[])
        if not args.latent_only:
            probe_data["decoded_b"] = []

        @torch.inference_mode()
        def observe_decoded(z, b, si_field):
            if args.latent_probe:
                outputs = encoder.probe(z[None].to(device))
                for key, tensor in outputs.items():
                    values = tensor[0].float().cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError(f"non-finite forecast physics probe output: {key}")
                    probe_data["probe_" + key].append(values)
            probe_data["predicted_b"].append(b.detach().float().cpu().numpy())
            if si_field is not None:
                probe_data["decoded_b"].append(normalizer.fit_frame(si_field, history["geometry"][0]).as_array())

        probe_options.update(observe_decoded=observe_decoded, decode_fields=not args.latent_only)
    shell = first_fluid_shell_mask(history["geometry"][0]) if args.origin_residual else None
    if args.si_model_weight is not None and args.si_model_weight < 1:
        previous, latest = torch.from_numpy(history["fields"][-2:])
        fluid_mask = torch.from_numpy(history["geometry"][0] > 0.5)
    anchor_gamma = args.anchor_residual_gamma
    fluid_mask_bool = np.asarray(history["geometry"][0]) > 0.5 if anchor_gamma is not None else None
    encoded = encode_history(
        encoder, contract, history, device, residual_shell=shell, return_decode_residual=anchor_gamma is not None,
    )
    if anchor_gamma is not None:
        residual, decode_res = None, encoded
    else:
        residual, decode_res = encoded, None
    origin = length - 1
    leads = np.arange(1, args.horizon + 1)
    steps = history["step_indices"]
    stride = int(steps[-1]) - int(steps[-2])
    if int(steps[-1]) + args.horizon * stride > np.iinfo(np.int64).max:
        raise ValueError("requested forecast solver steps exceed int64")
    provenance = {"history_sha256": sha256_file(args.history), "model_sha256": sha256_file(args.model),
                  "stage1_sha256": digest, "cache_manifest_sha256": metadata["cache_manifest_sha256"],
                  "history_step_indices": steps, "origin_time_ctu": history["time_nondim_ctu"][origin],
                  "target_step_indices": int(steps[-1]) + leads * stride}
    if args.flow_matching:
        fields = forecast_fm_window(model, encoder, history, origin, length, args.horizon, device, seeds, **probe_options)
        statistic = "SI ensemble mean" if len(seeds) > 1 else "single SI member"
        provenance.update(member_seeds=np.asarray(seeds), forecast_statistic=statistic)
        if anchor_gamma is not None:
            weights = [float(anchor_gamma) ** int(lead) for lead in leads]
            for idx, lead in enumerate(leads):
                fields[idx] = apply_decode_residual_anchoring(
                    fields[idx], decode_res, int(lead), anchor_gamma, fluid_mask=fluid_mask_bool
                )
            provenance.update(anchor_residual_gamma=float(anchor_gamma), anchor_residual_lead_weights=weights)
    else:
        fields = forecast_window(model, encoder, history, 0, length, args.horizon, device, **options, **probe_options)
        provenance.update(forecast_statistic="deterministic SI forecast", **options)
        if residual is not None:
            dt_s = condition_cadence(history["conditions"], "dt_phys_s", required=True)
            weights = [residual_weight(lead * dt_s, args.residual_half_life_s) for lead in leads]
            for field, weight in zip(fields, weights, strict=True):
                apply_shell_velocity_residual(field, shell, residual, weight)
                if not np.isfinite(field[:3, shell]).all():
                    raise ValueError("origin residual produced a non-finite shell velocity in SI units")
            provenance.update(origin_residual=args.origin_residual, residual_lead_weights=weights)
            if args.residual_half_life_s is not None:
                provenance["residual_half_life_s"] = args.residual_half_life_s
        if anchor_gamma is not None:
            weights = [float(anchor_gamma) ** int(lead) for lead in leads]
            for idx, lead in enumerate(leads):
                fields[idx] = apply_decode_residual_anchoring(
                    fields[idx], decode_res, int(lead), anchor_gamma, fluid_mask=fluid_mask_bool
                )
            provenance.update(anchor_residual_gamma=float(anchor_gamma), anchor_residual_lead_weights=weights)
        if args.si_model_weight is not None:
            provenance["si_model_weight"] = args.si_model_weight
            if args.si_model_weight < 1:
                for lead, field in zip(leads, fields, strict=True):
                    # load_history verifies constant cadence, so this lead is in observation intervals.
                    field[:] = mix_si_linear(torch.from_numpy(field), previous, latest, elapsed_over_last_dt=float(lead),
                                             model_weight=args.si_model_weight, fluid_mask=fluid_mask).numpy()
    if probe_options:
        axes = (len(seeds), args.horizon) if args.flow_matching else (args.horizon,)
        provenance.update({key: np.stack(values).reshape(*axes, -1) for key, values in probe_data.items()})
        provenance["latent_probe_layout"] = "member,lead,feature" if args.flow_matching else "lead,feature"
        provenance["b_components"] = ["mu_u", "mu_v", "mu_w", "mu_p", "sigma_uvw", "sigma_p"]
        provenance["b_units"] = ["m/s", "m/s", "m/s", "Pa", "m/s", "Pa"]
        if fields is not None:
            # Member spreads do not average linearly. Measure the actual exported SI field.
            provenance["forecast_field_b"] = np.stack([
                normalizer.fit_frame(field, history["geometry"][0]).as_array() for field in fields
            ])
            provenance["forecast_field_b_layout"] = "lead,feature"
        if args.latent_only:
            provenance["forecast_statistic"] = "per-member latent readout" if args.flow_matching else "deterministic latent readout"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "prediction.npz"
        write_prediction(staged, fields, history, origin, leads, sampling=provenance)
        staged.replace(args.output)
    print(f"{history['trajectory_id']} observation {steps[-1]} -> {args.horizon} future snapshots in {args.output}")


if __name__ == "__main__":
    main()
