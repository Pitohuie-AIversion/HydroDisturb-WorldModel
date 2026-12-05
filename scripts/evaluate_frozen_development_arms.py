"""Compare matched short-trajectory forecasters on the registered public CFD clocks."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path

import torch

from scripts.evaluate_g21_stage2 import (
    ARMS, CONTROLS, development_rows, load_control_models, pool_cases, read, registered_study,
    replay_native, scoring_protocol, sha256_file, verify_control_replay,
)


@torch.inference_mode()
def evaluate_arms(archive_root, methods):
    """Score named callbacks using only the four observed frames and the frozen G20 codec."""
    if not methods or set(methods).intersection((*CONTROLS, *ARMS)):
        raise ValueError("each additional forecast needs a unique name outside the frozen controls and G21 arms")
    if any(not isinstance(name, str) or not name or not callable(predict) for name, predict in methods.items()):
        raise ValueError("expected named forecast functions")

    root = Path(archive_root)
    run = root / "g21_stage2_horizon_noise"
    plan, study_sha = registered_study(run)
    controls_path = run / "development_controls.json"
    previous = read(controls_path)
    cache, dataset, codecs, models, hashes = load_control_models(root)
    hashes["study_design_sha256"] = study_sha
    if (plan["scoring"] != scoring_protocol() or plan["codec_sha256"] != hashes["g20"]["codec_sha256"]
            or previous["hashes"] != hashes):
        raise ValueError("development study, codec or frozen controls changed")
    rows = development_rows(cache, dataset, codecs, models, methods)
    replay_native(rows, root)
    verify_control_replay(rows, previous)
    hashes["development_controls_sha256"] = sha256_file(controls_path)
    return {
        "format": "flow3d.matched_development_arms.v1",
        "scoring": {**scoring_protocol(), "methods": [*CONTROLS, *methods]},
        "hashes": hashes,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "shared_scoring_sha256": sha256_file(Path(__file__).with_name("evaluate_g21_stage2.py")),
        "rows": rows, "cases": pool_cases(rows),
    }
