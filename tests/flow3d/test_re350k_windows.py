import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.data import re350k_windows as windows


def test_h8_training_windows_leave_registered_validation_at_h2(tmp_path, monkeypatch):
    grid = (1, 1, 2)
    monkeypatch.setattr(windows, "_GRID", grid)
    steps = windows._SPLITS["train"] + windows._SPLITS["val"]
    (tmp_path / "split_manifest.json").write_text(json.dumps({
        "source": "re350k_wm_full_trajectory.h5",
        "reynolds_number": 350000,
        "source_step_count": 1251,
        "source_shape": [1251, 6, *grid],
        "splits": windows._SPLITS,
        "loaded_steps": steps,
        "loaded_counts": {"train": 1231, "val": 6},
        "time_s_by_loaded_step": [(step - 1) * .02 for step in steps],
        "dt_s": .02,
        "fluid_cells": 2,
    }))
    monkeypatch.setattr(windows, "_load_array", lambda _archive, _manifest, _name, shape: np.ones(shape, np.float32))

    train, val, _ = windows.load_re350k_windows(tmp_path, history=4, horizon=8)

    assert train.horizon == 8 and len(train) == 1220
    assert train[0]["target_steps"].tolist() == list(range(5, 13))
    assert train[-1]["target_steps"].tolist() == list(range(1224, 1232))
    assert val.horizon == 2 and len(val) == 1
    assert val[0]["target_steps"].tolist() == [1240, 1241]
    assert val[0]["target_si"].shape == (2, 4, *grid)


def test_direct_training_windows_read_two_sampled_targets_and_resample_each_epoch():
    steps = np.arange(1, 1232)
    norm = steps.astype(np.float32).reshape(-1, 1, 1, 1, 1)
    background = np.tile(steps.astype(np.float32)[:, None], (1, 6))
    train = windows.Re350kWindows(
        norm, background, torch.ones(2, 1, 1, 1), steps.tolist(), (steps - 1) * .02,
        history=4, horizon=100, lead_bands=windows.DIRECT_LEAD_BANDS,
    )

    assert len(train) == 1128
    for index in (0, 95, len(train) - 1):
        item = train[index]
        short, long = item["lead_steps"].tolist()
        assert 1 <= short <= 8 and 9 <= long <= 100
        issue = index + 4
        targets = item["target_steps"].tolist()
        assert targets == [issue + short, issue + long]
        assert item["norm"].flatten().tolist() == [*range(issue - 3, issue + 1), *targets]
        assert item["b"][:, 0].tolist() == item["norm"].flatten().tolist()

    original = [train[index]["lead_steps"].tolist() for index in range(8)]
    train.set_epoch(1)
    assert [train[index]["lead_steps"].tolist() for index in range(8)] != original
    train.set_epoch(0)
    assert [train[index]["lead_steps"].tolist() for index in range(8)] == original
