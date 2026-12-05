"""Register native H50/H100 observations on the existing Re=500k public development ancestor."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.cli.train_flow_matching import publish


CASE = "re500k_wm_50steps"
FULL = "re500k_wm_full_trajectory.h5"
ANCESTOR = "e:/codex_comsol_takeover/20261113/cpu_fill/results/re500k_mesh1_pilot/b2_rtol5e4_max005/b2_rtol5e4_max005.mph"
SPLIT_SHA = "ea02a9ef779f49a6d9e5b164ae203eadaba2b1e737888be8c440e9437d3b61bc"
CACHE_INDEX_SHA = "80e3429be517ad4df0aa867b98163100aaf38726600ae441c956ac75f0a200a3"
CODEC_SHA = "5500dc4fb8954b51f28bac9a98c9535da33e820a6e2fffbfbbca5c17390149d1"
DIAGRAM_SHA = "e727c2d55a18a8903183ec912b6a8dd746c1e846933ded027841cbe1a13b2cfc"
HISTORY = 4
LEADS = (50, 100)
METRICS = ("velocity_vector_rmse_m_s", "pressure_rmse_pa",
           "first_shell_velocity_vector_rmse_m_s", "wall_normal_velocity_rmse_m_s")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def development_role(split, cache_index, prospective):
    name = CASE + ".h5"
    case, = [s for s in split["trajectories"] if s["file_name"] == name]
    cached, = [s for s in cache_index["segments"] if s["file_name"] == name]
    if (case["split"] != "val" or cached["split"] != "val" or case["ancestor_id"] != ANCESTOR
            or cached["ancestor_id"] != ANCESTOR or name not in split["splits"]["val"]
            or name in (*split["splits"]["train"], *split["splits"]["test"])
            or ANCESTOR in split["stage1_ancestor_ids"]
            or any(s["ancestor_id"] == ANCESTOR and s["file_name"] != name for s in split["trajectories"])
            or cache_index["split_identity"]["files"][name] != case["source_sha256"]
            or name in prospective["candidate_roles_if_original_evidence_and_G0_pass"]
            or prospective["prior_split_sha256"] != SPLIT_SHA):
        raise ValueError("requested ancestor is not exclusive to the registered public development split")
    return case, cached


def select_origins(tail, full_last_step):
    """Take the first, lower-middle and last native target frame without looking at physical values."""
    if (len(tail) != 50 or tail != list(range(tail[0], tail[0]+50))
            or tail[-1] != full_last_step):
        raise ValueError("expected 50 consecutive registered frames at the end of the original solution")
    positions = (0, (len(tail)-1)//2, len(tail)-1)
    origins = []
    for pos in positions:
        issue = tail[pos] - max(LEADS)
        history = list(range(issue - HISTORY + 1, issue + 1))
        if history[0] < 1:
            raise ValueError("no causal four-frame native history for a selected target")
        origins.append({"issue_step": issue, "history_steps": history, "target_steps": {str(h): issue+h for h in LEADS}})
    return origins


def registration(root):
    paths = {
        "split": root/"g2_tenstep_v1/data/split_manifest.json",
        "cache_index": root/"g20_matched_head_pair/rms_b/cache/index.json",
        "prospective_roles": root/"g6_dataset_intake/prospective_roles.json",
        "g13_lock": root/"g13_forecast_lock/lock.json",
        "g20_summary": root/"g20_matched_head_pair/rms_b/dynamics/training_summary.json",
        "g22_one_step_summary": root/"g22_mode_res_feedback/one_step/training_summary.json",
        "diagram": Path(__file__).resolve().parents[1]/"docs/FlowWorld3D_V1_3_2_技术路线修订版.drawio",
    }
    for key, expected in (("split", SPLIT_SHA), ("cache_index", CACHE_INDEX_SHA), ("diagram", DIAGRAM_SHA)):
        if digest(paths[key]) != expected:
            raise ValueError(f"changed G26 registration input {key}")
    split, idx = read(paths["split"]), read(paths["cache_index"])
    paths["upstream_catalog_copy"] = Path(split["dataset_dir"])/"world_model_dataset_catalog_v2.json"
    role, cached = development_role(split, idx, read(paths["prospective_roles"]))
    source, = [row for row in read(paths["upstream_catalog_copy"])["cases"] if row["h5_name"] == FULL]
    if (source["steps"] != 1201 or source["re"] != 500000 or source["time_physical_range_s"] != [0.,18.]
            or idx["checkpoint_sha256"] != CODEC_SHA):
        raise ValueError("unexpected long trajectory or registered codec")
    dt = (source["time_physical_range_s"][1] - source["time_physical_range_s"][0])/(source["steps"]-1)
    cond = cached["conditions"]
    dt_ctu = dt*cond["u0_m_s"]/cond["diameter_m"]
    steps = role["step_indices"]
    if (steps != [f["time_idx"] for f in cached["frames"]] or not math.isclose(dt, cond["dt_phys_s"], rel_tol=2e-6)
            or not math.isclose(dt_ctu, cond["dt_ctu"], rel_tol=2e-6) or any(
                abs(frame["time_phys_s"]-(step-1)*dt)>2e-6 or abs(frame["time_ctu"]-(step-1)*dt_ctu)>2e-5
                for step,frame in zip(steps,cached["frames"],strict=True))):
        raise ValueError("registered and native training-free development clocks disagree")
    origins = select_origins(steps, source["steps"])
    known = set(steps)
    required = {s for row in origins for s in (*row["history_steps"], *row["target_steps"].values())}
    legacy = read(paths["g13_lock"])["bundle_sha256"]
    g20 = read(paths["g20_summary"])
    one_step = read(paths["g22_one_step_summary"])
    return {
        "format":"flow3d.g26.public_long_rollout.v1", "case":CASE, "split":"val", "ancestor_id":ANCESTOR,
        "full_file":FULL, "registered_tail_file":CASE+".h5", "registered_tail_sha256":role["source_sha256"],
        "source_split_sha256":SPLIT_SHA, "codec_sha256":CODEC_SHA, "full_frame_count":source["steps"],
        "registered_tail_range":[steps[0],steps[-1]], "native_dt_s":dt, "native_dt_ctu":dt_ctu,
        "history":HISTORY, "leads":list(LEADS), "origins":origins,
        "selection":"Use the first, lower middle, and last of the 50 registered development steps as H100 targets. "
                    "Subtract 100 to set each issue. Use its four native history frames and score the same issue at H50 and H100.",
        "source_frames_outside_registered_tail":sorted(required-known), "targets_in_registered_tail":sorted(required & known),
        "source_verification":"Before inference, verify full-file solver ancestry, field layout, grid coordinates, physical units, "
                              "all native clocks and exact six-channel overlap against the registered tail. Per-frame evidence must "
                              "authenticate the selected observations and targets. Use no other trajectories.",
        "models":{
            "persistence":{"input":"latest observed SI field"},
            "si_linear":{"input":"two latest observed SI fields using native cadence"},
            "g13":{"codec_sha256":legacy["bundle/dcae3d_head_a_frozen_epoch_000854_step_000015036.pt"],
                   "forecaster_sha256":legacy["bundle/forecaster.pt"], "increment_factor":0.75},
            "g20":{"codec_sha256":CODEC_SHA, "forecaster_sha256":g20["checkpoint_sha256"], "members":1,
                   "member_seed":9100,"ode_steps":4,"source_sigma":0.05},
            "g22_one_step":{"codec_sha256":CODEC_SHA,"forecaster_sha256":one_step["checkpoint_sha256"],"increment_factor":1.0},
        },
        "metrics":list(METRICS), "rollout":"One uninterrupted 100-step free forecast from each four-frame observed origin. "
                "Extract H50/H100 from the same forecast. No observed refresh or target interpolation.",
        "aggregation":"Retain per-origin scores and root mean square of the three RMSEs by method, lead and metric. "
                      "Compare each method with each raw SI baseline. No selection or update of locked models.",
        "scope":"Longer temporal coverage on the existing Re=500000 public development ancestor. "
                "The three overlapping origins are correlated; one solver ancestor and one initial condition. "
                "Does not alter G21 scoring or evaluate the Re=100000 confirmation trajectory.",
        "inputs_sha256":{k:digest(p) for k,p in paths.items()}, "registration_script_sha256":digest(Path(__file__)),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    default_archive = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
    parser.add_argument("--archive-root", type=Path, default=default_archive)
    args=parser.parse_args()
    root=args.archive_root.resolve()
    out=root/"g26_public_long_rollout/study_design.json"
    out.parent.mkdir(exist_ok=True)
    plan=registration(root)
    if out.exists():
        if read(out)!=plan:
            raise ValueError("existing G26 registration differs")
    else:
        publish(out,plan)
    print(out)


if __name__=="__main__":
    main()
