"""Independently decode G44 two- and hundred-step members to verify RMSE and score their distributions."""

import argparse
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
from scripts.evaluate_g43_rollout import read, save
from scripts.score_g43_ensemble import MEMBERS, digest, field, load_codec, scores

from flow3d.data.adapters import _grid_spacing
from stage1.io.checkpoint import sha256_file

PROJECT = _PROJECT_ROOT
CONFIG = PROJECT / "configs/flow3d/g44_stage2_feedback.yaml"


@torch.inference_mode()
def main(arms):
    cfg = yaml.safe_load(CONFIG.read_bytes())
    ref = PROJECT / cfg["reference"]
    assert sha256_file(ref) == cfg["reference_sha256"]
    base = yaml.safe_load(ref.read_bytes())
    root = resolve_repo_path(cfg["output"])
    data = resolve_repo_path(base["sources"]["re3m_full_h5"]["path"]).parent
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False
    if not set(arms) <= cfg["new_arms"].keys():
        raise ValueError("Unknown model")
    codec = None
    for case, origins in cfg["development"]["histories"].items():
        with h5py.File(data / f"{case}_wm_full_trajectory.h5") as native:
            spacing = np.asarray(
                _grid_spacing(
                    native,
                    native["flow_fields"].shape,
                    native.attrs["cylinder_diameter_m"],
                )
            )
            spacing /= native.attrs["cylinder_diameter_m"]
            for issue in origins:
                for arm in arms:
                    prefix = root / "eval" / arm / case / f"issue{issue}"
                    if not (prefix / "row.json").is_file():
                        continue
                    row = read(prefix / "row.json")
                    target = root / "probability" / arm / case / f"issue{issue}.json"
                    packet = prefix / "endpoints.npz"
                    identity = {
                        "arm": arm,
                        "case": case,
                        "issue": issue,
                        "packet_sha256": sha256_file(packet),
                        "config_sha256": sha256_file(CONFIG),
                        "code_sha256": sha256_file(__file__),
                    }
                    assert (
                        row["endpoints_sha256"] == identity["packet_sha256"]
                        and not row["blind_used"]
                    )
                    if target.exists():
                        assert read(target)["identity"] == identity
                        continue
                    if codec is None:
                        codec = load_codec(base)
                    by_lead = {}
                    with np.load(packet, allow_pickle=False) as members:
                        assert (
                            members["seeds"].tolist() == list(MEMBERS) == row["seeds"]
                        )
                        for lead in ("2", "100"):
                            truth, geometry = field(native, issue + int(lead))
                            assert digest(truth) == row["target_sha256"][lead]
                            geo = torch.from_numpy(geometry[None]).cuda()
                            mask = geo[0, 0] > 0.5
                            array = []
                            for z, b in zip(
                                members["z" + lead], members["b" + lead], strict=True
                            ):
                                pred = codec.decode(
                                    torch.from_numpy(z[None]).cuda(),
                                    geo,
                                    b=torch.from_numpy(b[None]).cuda(),
                                    spacing_zyx=spacing.tolist(),
                                )
                                array.append(pred["phys_fields"][0, :, mask])
                            assert len(array) == len(MEMBERS)
                            by_lead[lead] = scores(
                                torch.stack(array),
                                torch.from_numpy(truth).cuda()[:, mask],
                            )
                            np.testing.assert_allclose(
                                by_lead[lead]["ensemble_mean_pressure_rmse_pa"],
                                row["metrics"][lead]["forecast"]["pressure_rmse_pa"],
                                rtol=1e-7,
                            )
                    save(
                        target,
                        {
                            "identity": identity,
                            "seeds": list(MEMBERS),
                            "scores": by_lead,
                        },
                    )
                    print(arm, case, issue, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", choices=["A_off", "B_off", "B_balanced"])
    main(p.parse_args().arms)
