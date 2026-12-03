"""Compare two development forecasts at the same convective history span and lead."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from flow3d.cli.forecast import forecast_window
from flow3d.cli.predict_from_history import encode_history
from flow3d.data.latent_cache import load_latent_cache
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.training.forecast import load_forecaster
from stage1.io.manifest import sha256_file


def interpolate(file, times, target):
    right = int(np.searchsorted(times, target))
    if right == len(times) or target < times[0]:
        raise ValueError("requested time is outside the available CFD brackets")
    left = right if target == times[right] else right - 1
    weight = 0. if left == right else float((target - times[left]) / (times[right] - times[left]))

    def read(index):
        star, _ = convert_h5_6channel_to_field_and_geometry(file["flow_fields"][index], sdf_clip=8.)
        return denormalize_star_to_si(star, file.attrs["u0_m_s"], file.attrs["density_kg_m3"], file.attrs.get("p_inf_pa", 0.))

    first = read(left)
    result = first if left == right else (1. - weight) * first + weight * read(right)
    return result.astype(np.float32), {"indices": [left, right], "right_weight": weight}


@torch.inference_mode()
def evaluate(root, device):
    locked = root / "g13_forecast_lock"
    lock = json.loads((locked / "lock.json").read_text())
    dev = {"re40k_wm_50steps", "re500k_wm_50steps"}
    files = json.loads((locked / "replay_inputs/inputs.json").read_text())["cases"]
    mp = Path(lock["cache_manifest"]["path"])
    wp = locked / "bundle/forecaster.pt"
    if sha256_file(mp) != lock["cache_manifest"]["sha256"] or sha256_file(wp) != lock["bundle_sha256"]["bundle/forecaster.pt"]:
        raise ValueError("the G13 model/cache pair has changed")
    cache = load_latent_cache(mp)
    codec = cache.load_model(device).eval()
    model, meta = load_forecaster(wp, device=device)
    if meta["cache_manifest_sha256"] != sha256_file(mp) or set(files) != dev:
        raise ValueError("unexpected cache or development cohort")
    cadence, horizon = .09, 10
    result = {}
    for seq in cache.sequences("val"):
        case = seq["trajectory_id"]
        info = files[case]
        if case not in dev or info["split"] != "val" or sha256_file(info["source"]) != info["source_sha256"]:
            raise ValueError("development source mismatch")
        with h5py.File(info["source"], "r") as file:
            times = file["time_nondim_ctu"][:].astype(np.float64)
            issue = int(np.searchsorted(times, times[0] + 3 * cadence))
            offsets = cadence * np.arange(-3, 1)
            # Restrict all observation interpolation brackets to data known at this issue.
            observed = [interpolate(file, times[:issue+1], times[issue] + dt) for dt in offsets]
            conditions = dict(seq["conditions"])
            seconds_per_ctu = conditions["diameter_m"] / abs(conditions["u0_m_s"])
            conditions.update(dt_phys_s=cadence * seconds_per_ctu, dt_ctu=cadence)
            obs_time = float(file["time_physical_s"][issue])
            fields = np.stack([frame for frame, _ in observed])
            history = dict(geometry=seq["geometry"], fields=fields, spacing_star=seq["spacing_star"],
                           conditions=conditions, time_physical_s=obs_time + offsets * seconds_per_ctu)
            encode_history(codec, cache.contract, history, device)
            forecast = forecast_window(model, codec, history, 0, 4, horizon, device)
            linear = fields[-1].astype(np.float64) + horizon * (fields[-1].astype(np.float64) - fields[-2])
            target, target_bracket = interpolate(file, times, times[issue] + horizon * cadence)
            mask = seq["geometry"][0]
            result[case] = dict(source_sha256=info["source_sha256"], origin_step=int(file["step_indices"][issue]),
                                history_brackets=[bracket for _, bracket in observed], target_bracket=target_bracket,
                                history_s=3*cadence*seconds_per_ctu, lead_s=horizon*cadence*seconds_per_ctu,
                                model=score_forecast_frame_si(forecast[-1], target, mask),
                                si_linear=score_forecast_frame_si(linear, target, mask))
    if set(result) != dev:
        raise ValueError("expected both development ancestors")
    return dict(cadence_ctu=cadence, history_ctu=3*cadence, lead_ctu=horizon*cadence,
                method="linear interpolation of archived SI fields on each native time axis", cases=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(16)
    record = evaluate(args.archive_root, torch.device("cuda:0"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
