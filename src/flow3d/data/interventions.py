"""G0 preflight for explicitly scheduled paired CFD branches."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from flow3d.contracts import PhysicsContractError, action_descriptors

HISTORY_FRAMES = 4


def _validate_history_frames(history_frames: int) -> int:
    if isinstance(history_frames, bool) or not isinstance(history_frames, int) or history_frames < 1:
        raise PhysicsContractError("history_frames must be an integer >= 1")
    return history_frames


def validated_intervention(
    row: dict,
    times_s: np.ndarray,
    *,
    history_frames: int = HISTORY_FRAMES,
) -> dict | None:
    _validate_history_frames(history_frames)
    if "intervention" not in row:
        return None
    spec = row["intervention"]
    if not isinstance(spec, dict) or spec.get("exogenous") is not True:
        raise PhysicsContractError("intervention must be declared exogenous")
    for key in ("pair_id", "branch_id", "channel", "unit"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise PhysicsContractError(f"intervention requires nonempty {key}")
    if not row.get("ancestor_id") or times_s.size <= history_frames:
        raise PhysicsContractError("intervention requires an explicit ancestor_id and a post-history target")
    known_at = spec.get("known_at_time_s")
    if (
        isinstance(known_at, bool)
        or not isinstance(known_at, (int, float))
        or not np.isfinite(known_at)
        or known_at > float(times_s[history_frames - 1])
    ):
        raise PhysicsContractError("schedule must be known by the forecast origin")
    for key in ("times_s", "values"):
        vector = np.asarray(spec.get(key))
        if vector.shape != times_s.shape or vector.dtype.kind not in "ifu" or not np.isfinite(vector).all():
            raise PhysicsContractError(f"intervention {key} must contain one finite number per frame")
    if not np.array_equal(np.asarray(spec["times_s"], dtype=times_s.dtype), times_s):
        raise PhysicsContractError("intervention times_s differ from the recorded physical time axis")
    plan = {key: spec[key] for key in ("pair_id", "branch_id", "channel", "unit", "known_at_time_s", "values", "exogenous")}
    return {**plan, **action_descriptors(spec)}


def paired_branch_report(
    rows: list[dict],
    eligible: list[dict],
    *,
    history_frames: int = HISTORY_FRAMES,
) -> dict[str, Any]:
    _validate_history_frames(history_frames)
    declared = defaultdict(list)
    admitted = {r["file_name"]: r for r in eligible if "intervention" in r}
    for row in rows:
        spec = row.get("intervention")
        if isinstance(spec, dict) and isinstance(spec.get("pair_id"), str):
            declared[spec["pair_id"]].append(row.get("file_name"))

    available, unmatched = [], []
    for pair_id, files in declared.items():
        branches = [admitted[name] for name in files if name in admitted]
        specs = [r["intervention"] for r in branches]
        identities = [s["branch_id"] for s in specs]
        # Compare the applied amplitudes on the common timeline. Equal samples with
        # different frequency labels alone do not establish a distinct CFD forcing.
        directed = any("action_direction_xyz" in s for s in specs)

        def forcing(spec, interval):
            values = spec["values"][interval]
            if not directed:
                return tuple(values)
            if "action_direction_xyz" in spec:
                return tuple(tuple(v * d for d in spec["action_direction_xyz"]) for v in values)
            if not any(values):
                return ((0., 0., 0.),) * len(values)
            return None

        common = {
            (
                r["ancestor_id"],
                s["channel"],
                s["unit"],
                s["history_and_grid_sha256"],
                forcing(s, slice(None, history_frames)),
            )
            for r, s in zip(branches, specs)
        }
        future = {forcing(s, slice(history_frames, None)) for s in specs}
        if len(branches) != len(files) or len(branches) < 2:
            reason = "fewer than two branches or declared branch failed admission"
        elif len(set(identities)) != len(identities):
            reason = "branch_id must be unique within pair"
        elif directed and any("action_direction_xyz" not in s and any(s["values"]) for s in specs):
            reason = "active branches must declare comparable action directions"
        elif len(common) != 1:
            reason = "ancestor, physics, grid, time, history or action units differ"
        elif len(future) < 2:
            reason = "no distinct future schedules"
        else:
            available.append(
                {
                    "pair_id": pair_id,
                    "branch_ids": identities,
                    "file_names": files,
                    "ancestor_id": branches[0]["ancestor_id"],
                    "horizon": branches[0]["num_steps"] - history_frames,
                }
            )
            continue
        unmatched.append({"pair_id": pair_id, "file_names": files, "reason": reason})
    return {
        "history_frames": history_frames,
        "available_pair_count": len(available),
        "available_pairs": available,
        "unmatched_pairs": unmatched,
    }
