"""Score G45 ensembles and exchange the final velocity scale between paired forecasts."""

import json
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
from scripts.evaluate_g21_stage2 import scores as spatial_scores
from scripts.evaluate_g43_rollout import mean_rms, save
from scripts.score_g43_ensemble import MEMBERS, digest, field, load_codec, scores

from flow3d.data.adapters import _grid_spacing
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from stage1.io.checkpoint import sha256_file

PROJECT = _PROJECT_ROOT
CONFIG = PROJECT / "configs/flow3d/g45_velocity_scale_gradient.yaml"
CONTROL = "B_off"
CANDIDATE = "B_stop_sigma"


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def run():
    design = yaml.safe_load(CONFIG.read_bytes())
    reference = PROJECT / design["reference"]
    assert sha256_file(reference) == design["reference_sha256"]
    base = yaml.safe_load(reference.read_bytes())
    root = resolve_repo_path(design["output"])
    old = resolve_repo_path(design["control"]["root"])
    models = {CONTROL: old, CANDIDATE: root}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False
    codec = None
    summaries = {}
    for case, origins in design["development"]["histories"].items():
        rows = []
        source = resolve_repo_path(base["sources"]["re3m_full_h5"]["path"]).with_name(
            f"{case}_wm_full_trajectory.h5"
        )
        with h5py.File(source) as native:
            spacing = np.asarray(
                _grid_spacing(
                    native,
                    native["flow_fields"].shape,
                    native.attrs["cylinder_diameter_m"],
                )
            )
            diameter = native.attrs["cylinder_diameter_m"]
            for issue in origins:
                dirs = {
                    a: p / "eval" / a / case / f"issue{issue}"
                    for a, p in models.items()
                }
                if not (dirs[CANDIDATE] / "row.json").is_file():
                    continue
                receipts = {a: read(d / "row.json") for a, d in dirs.items()}
                ids = {a: v["endpoints_sha256"] for a, v in receipts.items()}
                binding = {
                    "packets": ids,
                    "config_sha256": sha256_file(CONFIG),
                    "script_sha256": sha256_file(__file__),
                }
                dest = root / f"audit/scale_exchange/{case}/issue{issue}.json"
                if dest.is_file():
                    row = read(dest)
                    assert row["binding"] == binding
                    rows.append(row)
                    continue
                assert (
                    receipts[CONTROL]["history_cache_sha256"]
                    == receipts[CANDIDATE]["history_cache_sha256"]
                )
                assert (
                    receipts[CONTROL]["target_sha256"]
                    == receipts[CANDIDATE]["target_sha256"]
                )
                if codec is None:
                    codec = load_codec(base)
                for arm, folder in dirs.items():
                    assert (
                        sha256_file(folder / "endpoints.npz") == ids[arm]
                        and not receipts[arm]["blind_used"]
                    )
                    assert receipts[arm]["seeds"] == list(MEMBERS)
                distributions, terminal = {}, {}
                with (
                    np.load(dirs[CONTROL] / "endpoints.npz") as cp,
                    np.load(dirs[CANDIDATE] / "endpoints.npz") as xp,
                ):
                    packets = {CONTROL: cp, CANDIDATE: xp}
                    for pack in packets.values():
                        np.testing.assert_array_equal(pack["seeds"], MEMBERS)
                    for lead in ("2", "100"):
                        truth, geometry = field(native, issue + int(lead))
                        assert digest(truth) == receipts[CONTROL]["target_sha256"][lead]
                        geo = torch.from_numpy(geometry[None]).cuda()
                        mask = geo[0, 0] > 0.5
                        target = torch.from_numpy(truth).cuda()[:, mask]
                        by_arm = {}
                        for arm, pack in packets.items():
                            other = CANDIDATE if arm == CONTROL else CONTROL
                            zs, bs = pack["z" + lead], pack["b" + lead]
                            other_bs = packets[other]["b" + lead]
                            assert len(zs) == len(
                                MEMBERS
                            ) and other_bs.shape == bs.shape == (len(MEMBERS), 6)
                            pts = []
                            native_sum = torch.zeros_like(
                                torch.from_numpy(truth),
                                device="cuda",
                                dtype=torch.float64,
                            )
                            swapped_sum = torch.zeros_like(native_sum)
                            for z, b, other_b in zip(zs, bs, other_bs, strict=True):
                                zz, bb = (
                                    torch.from_numpy(z[None]).cuda(),
                                    torch.from_numpy(b[None]).cuda(),
                                )
                                y = codec.decode(
                                    zz,
                                    geo,
                                    b=bb,
                                    spacing_zyx=(spacing / diameter).tolist(),
                                )["phys_fields"][0]
                                pts.append(y[:, mask])
                                if lead == "100":
                                    native_sum.add_(y)
                                    swapped = bb.clone()
                                    swapped[:, 4] = float(other_b[4])
                                    alt = codec.decode(
                                        zz,
                                        geo,
                                        b=swapped,
                                        spacing_zyx=(spacing / diameter).tolist(),
                                    )["phys_fields"][0]
                                    torch.testing.assert_close(
                                        alt[3], y[3], rtol=0, atol=0
                                    )
                                    swapped_sum.add_(alt)
                            by_arm[arm] = scores(torch.stack(pts), target)
                            np.testing.assert_allclose(
                                by_arm[arm]["ensemble_mean_pressure_rmse_pa"],
                                receipts[arm]["metrics"][lead]["forecast"][
                                    "pressure_rmse_pa"
                                ],
                                rtol=1e-7,
                            )
                            if lead == "100":
                                shell = first_fluid_shell_mask(geometry[0])
                                wall = prepare_cylinder_wall(
                                    *geometry, spacing, diameter
                                )
                                terminal[arm] = {}
                                for key, total in (
                                    ("original", native_sum),
                                    ("swapped_sigma_u", swapped_sum),
                                ):
                                    avg = (total / len(MEMBERS)).cpu().numpy()
                                    terminal[arm][key] = spatial_scores(
                                        avg, truth, geometry[0], shell, wall
                                    )
                                for k, value in terminal[arm]["original"].items():
                                    np.testing.assert_allclose(
                                        value,
                                        receipts[arm]["metrics"][lead]["forecast"][k],
                                        rtol=1e-7,
                                    )
                        historic = read(
                            old / f"probability/{CONTROL}/{case}/issue{issue}.json"
                        )["scores"][lead]
                        for k, value in historic.items():
                            np.testing.assert_allclose(
                                by_arm[CONTROL][k], value, rtol=1e-9
                            )
                        distributions[lead] = by_arm
                row = {
                    "case": case,
                    "issue": issue,
                    "binding": binding,
                    "scores": distributions,
                    "h100": terminal,
                    "seeds": list(MEMBERS),
                    "blind_used": False,
                }
                save(dest, row)
                rows.append(row)
                print(case, issue, flush=True)
        if len(rows) == len(origins):
            summaries[case] = {
                "h100": {
                    a: {
                        k: mean_rms([r["h100"][a][k] for r in rows])
                        for k in rows[0]["h100"][a]
                    }
                    for a in models
                },
                "scores": {
                    h: {
                        a: {
                            k: float(np.mean([r["scores"][h][a][k] for r in rows]))
                            for k in rows[0]["scores"][h][a]
                            if k != "ensemble_mean_pressure_rmse_pa"
                        }
                        for a in models
                    }
                    for h in ("2", "100")
                },
            }
    if set(summaries) == set(design["development"]["histories"]):
        save(
            root / "audit/scale_exchange/summary.json",
            {"cases": summaries, "blind_used": False, "complete": True},
        )


if __name__ == "__main__":
    run()
