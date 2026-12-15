import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.data import re350k_windows as windows


def test_stratified_lead_bands_cover_the_horizon():
    assert windows.build_stratified_lead_bands(60, 4) == ((1, 5), (6, 18), (19, 38), (39, 60))
    for horizon, count in ((1, 1), (4, 4), (7, 6), (73, 3), (180, 4)):
        bands = windows.build_stratified_lead_bands(horizon, count)
        assert len(bands) == count and all(lo <= hi for lo, hi in bands)
        assert [lead for lo, hi in bands for lead in range(lo, hi + 1)] == list(range(1, horizon + 1))
    early, *_, late = windows.build_stratified_lead_bands(180)
    assert early[1] - early[0] < late[1] - late[0]


@pytest.mark.parametrize("horizon, count", [(3, 4), (4, 0), (60.0, 4), (60, True)])
def test_stratified_lead_bands_require_valid_integer_sizes(horizon, count):
    with pytest.raises(ValueError, match="max_horizon >= num_bands >= 1"):
        windows.build_stratified_lead_bands(horizon, count)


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


def test_held_out_windows_use_only_registered_source_frames_and_true_si(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    grid = (1, 1, 3)
    monkeypatch.setattr(windows, "_GRID", grid)
    source = tmp_path / "re350k_wm_full_trajectory.h5"
    shape = (1251, 6, *grid)
    native_steps = np.arange(1, 1252)
    times = (native_steps - 1) * .02
    loaded = windows._SPLITS["train"] + windows._SPLITS["val"]
    test_steps = windows._SPLITS["test_held_out"]
    geometry = np.asarray([1, 1, 0, 1, 2, -1], dtype=np.float32).reshape(2, *grid)
    with h5py.File(source, "w") as h5:
        h5["step_indices"] = native_steps
        h5["time_physical_s"] = times
        fields = h5.create_dataset("flow_fields", shape=shape, dtype=np.float32, fillvalue=np.nan)
        for step in test_steps:
            fields[step - 1] = np.asarray([
                step, step + 2, np.nan,
                0, 0, np.nan,
                0, 0, np.nan,
                1, 3, np.nan,
                1, 2, -1,
                0, 0, 1,
            ], dtype=np.float32).reshape(6, *grid)
    geometry_path = tmp_path / "data" / "geometry.npy"
    geometry_path.parent.mkdir()
    np.save(geometry_path, geometry)
    manifest = {
        "source": str(source), "file_size_bytes": source.stat().st_size, "source_shape": shape,
        "source_step_count": len(native_steps), "reynolds_number": 350000,
        "splits": windows._SPLITS, "loaded_steps": loaded,
        "loaded_counts": {"train": 1231, "val": 6}, "time_s_by_loaded_step": times[np.asarray(loaded) - 1].tolist(),
        "dt_s": .02, "fluid_cells": 2, "sdf_clip": 8., "u0_m_s": 2., "density_kg_m3": 3., "p_inf_pa": 4.,
        "normalizer": windows.Flow3DNormalizer().version,
        "prepared": {"geometry.npy": {"path": "data/geometry.npy", "sha256": windows.sha256_file(geometry_path)}},
    }
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest))

    test, _ = windows.load_re350k_held_out_windows(tmp_path)

    assert (len(test), test.horizon, test.max_forecast_horizon, test.first_issue_step) == (1, 2, 2, 1249)
    example = test[0]
    assert example["target_steps"].tolist() == [1250, 1251]
    assert example["origin_s"].item() == times[1248]
    assert example["norm"][-1, 0].flatten().tolist() == [-1., 1., 0.]
    assert example["b"][-1].tolist() == [2504., 0., 0., 28., 2., 12.]
    assert example["target_si"][-1, 3].flatten().tolist() == [16., 40., 0.]
    assert torch.equal(test.geometry, torch.from_numpy(geometry))
    with pytest.raises(ValueError, match="at least one future frame"):
        windows.load_re350k_held_out_windows(tmp_path, history=6)


def _frame_arrays(steps):
    values = np.asarray(steps, dtype=np.float32)
    return values.reshape(-1, 1, 1, 1, 1), np.repeat(values[:, None], 6, axis=1)


def _windows_for_steps(steps, *, history=4, horizon=2, **kwargs):
    norm, background = _frame_arrays(steps)
    return windows.Re350kWindows(
        norm, background, torch.ones(2, 1, 1, 1), list(steps), (np.asarray(steps) - 1) * .02,
        history, horizon, physical=norm * 10, **kwargs,
    )


def test_random_paired_band_preserves_band_mass_and_native_stride():
    bands = windows.build_stratified_lead_bands(60)
    options = dict(horizon=60, lead_bands=bands, cadence_stride=3)
    plain = _windows_for_steps(range(1, 500), **options)
    paired = _windows_for_steps(range(1, 500), **options, random_paired_band=True)

    def sampled(epoch):
        plain.set_epoch(epoch, seed=95)
        paired.set_epoch(epoch, seed=95)
        selections, edges = [], []
        for index, window in enumerate(paired):
            leads = window["lead_steps"]
            pair = window["lead_pair_indices"]
            weights = window["lead_weights"]
            assert leads.shape == (5,) and leads.dtype == pair.dtype == torch.int64
            assert weights.dtype == torch.float32 and weights.sum() == 1
            assert torch.equal(leads[:4], plain[index]["lead_steps"])
            assert ((1 <= leads) & (leads <= 60)).all()
            left, right = pair.tolist()
            assert leads[right] - leads[left] == 1
            assert window["target_steps"][right] - window["target_steps"][left] == 3
            band = min(left, right)
            expected = torch.full((4,), .25)
            expected[band] = .125
            torch.testing.assert_close(weights, torch.cat((expected, torch.tensor([.125]))))
            if leads[band] == 60:
                assert pair.tolist() == [4, band] and leads[pair].tolist() == [59, 60]
                edges.append(index)
            selections.append((band, leads.tolist()))
        assert {band for band, _ in selections} == set(range(4)) and edges
        return selections

    assert sampled(0) != sampled(1)
    assert sampled(0) == sampled(0)
    with pytest.raises(ValueError, match="horizon"):
        _windows_for_steps(range(1, 10), horizon=1, lead_bands=((1, 1),), random_paired_band=True)


def test_stride_three_rollouts_slide_by_one_native_frame():
    rollouts = _windows_for_steps(range(101, 121), cadence_stride=3)

    assert (rollouts.cadence_stride, len(rollouts), rollouts.first_issue_step, rollouts.max_forecast_horizon) == (
        3, 5, 110, 3,
    )
    for index, issue in enumerate(range(110, 115)):
        item = rollouts[index]
        expected_frames = list(range(issue - 9, issue + 7, 3))
        targets = expected_frames[4:]
        assert item["norm"].flatten().tolist() == expected_frames
        assert item["b"][:, 0].tolist() == expected_frames
        assert item["target_steps"].tolist() == targets
        assert item["target_si"].flatten().tolist() == [step * 10 for step in targets]
        assert item["origin_s"].item() == pytest.approx((issue - 1) * .02)
        assert "lead_steps" not in item
    assert rollouts[-1]["target_steps"].tolist() == [117, 120]
    with pytest.raises(IndexError):
        rollouts[len(rollouts)]


def test_stride_three_direct_leads_sample_strided_targets_and_physical_fields():
    train = _windows_for_steps(range(1, 317), horizon=100, cadence_stride=3, lead_bands=windows.DIRECT_LEAD_BANDS)

    assert len(train) == 7
    for index in (0, 1, len(train) - 1):
        item = train[index]
        short, long = item["lead_steps"].tolist()
        assert 1 <= short <= 8 and 9 <= long <= 100
        issue = index + 10
        targets = [issue + 3 * short, issue + 3 * long]
        frames = [*range(issue - 9, issue + 1, 3), *targets]
        assert item["target_steps"].tolist() == targets
        assert item["norm"].flatten().tolist() == frames
        assert item["b"][:, 0].tolist() == frames
        assert item["target_si"].flatten().tolist() == [step * 10 for step in targets]
        assert item["origin_s"].item() == pytest.approx((issue - 1) * .02)


def test_native_cadence_preserves_direct_lead_item_keys_with_physical_fields():
    train = _windows_for_steps(range(1, 8), lead_bands=((1, 2),))

    assert set(train[0]) == {"norm", "b", "origin_s", "target_steps", "lead_steps"}


def test_stride_three_forecast_observations_use_native_issue_and_strided_horizon():
    rollouts = _windows_for_steps(range(101, 121), cadence_stride=3)
    observed, background, origin_s = rollouts.forecast_observations(issue=111, horizon=3)

    assert observed.flatten().tolist() == [102, 105, 108, 111]
    assert background[:, 0].tolist() == [102, 105, 108, 111, 114, 117, 120]
    assert origin_s == pytest.approx(2.2)
    for issue, horizon in ((109, 1), (112, 3), (111, 0)):
        with pytest.raises(ValueError, match="contiguous and in one split"):
            rollouts.forecast_observations(issue, horizon)
    missing_step = _windows_for_steps([*range(101, 111), *range(112, 121)], cadence_stride=3)
    with pytest.raises(ValueError, match="contiguous and in one split"):
        missing_step.forecast_observations(issue=111, horizon=2)


@pytest.mark.parametrize("stride", [True, False, 0, -1, 3.0, "3"])
def test_cadence_stride_must_be_a_positive_integer(stride, tmp_path):
    with pytest.raises(ValueError, match="cadence_stride must be a positive int"):
        _windows_for_steps(range(1, 21), cadence_stride=stride)
    with pytest.raises(ValueError, match="cadence_stride must be a positive int"):
        windows.load_re350k_windows(tmp_path, history=4, horizon=8, cadence_stride=stride)
    with pytest.raises(ValueError, match="cadence_stride must be a positive int"):
        windows.load_re350k_held_out_windows(tmp_path, cadence_stride=stride)
    with pytest.raises(ValueError, match="cadence_stride must be a positive int"):
        windows.load_re350k_temporal_windows(tmp_path, cadence_stride=stride)


def test_windows_require_a_full_strided_history_and_forecast():
    with pytest.raises(ValueError, match="requires 16 native frames.*got 15"):
        _windows_for_steps(range(1, 16), cadence_stride=3)
    assert len(_windows_for_steps(range(1, 17), cadence_stride=3)) == 1


def test_stride_three_requires_a_longer_split_for_four_frame_histories(tmp_path):
    with pytest.raises(ValueError, match="6-frame.*--temporal-80-20.*cadence_stride=1"):
        windows.load_re350k_windows(tmp_path, history=4, horizon=8, cadence_stride=3)
    with pytest.raises(ValueError, match="held-out.*at least one future frame.*cadence_stride=3"):
        windows.load_re350k_held_out_windows(tmp_path, cadence_stride=3)


@pytest.fixture
def temporal_archive(tmp_path, monkeypatch):
    train_steps = windows._SPLITS["train"]
    loaded_steps = train_steps + windows._SPLITS["val"]
    norm, background = _frame_arrays(loaded_steps)
    geometry = torch.ones(2, 1, 1, 1)
    times = np.arange(1251) * .02
    manifest = {"source_step_count": 1251}
    tail_norm, tail_b = _frame_arrays(range(train_steps[-1] + 1, 1252))
    monkeypatch.setattr(
        windows, "_load_prepared",
        lambda _archive: (norm, background, geometry, times[np.asarray(loaded_steps) - 1], manifest),
    )
    monkeypatch.setattr(windows, "_load_temporal_tail", lambda *_: (tail_norm, tail_b, times))
    return tmp_path


def test_temporal_windows_record_and_sample_explicit_stratified_bands(temporal_archive):
    bands = [[1, 5], [6, 18], [19, 38], [39, 60]]
    train, test, _, metadata = windows.load_re350k_temporal_windows(
        temporal_archive, prediction_horizon=60, cadence_stride=3, lead_bands=bands,
    )

    assert metadata["train_lead_bands"] == bands
    assert train.lead_bands == tuple(tuple(band) for band in bands)
    assert test.lead_bands is None
    item = train[-1]
    leads = item["lead_steps"].tolist()
    assert len(leads) == 4
    assert all(lo <= lead <= hi for (lo, hi), lead in zip(bands, leads, strict=True))
    assert item["target_steps"].tolist() == [820 + 3 * lead for lead in leads]


@pytest.mark.parametrize("bands", [
    (), (1, 5), ((1,),), ((1, 5), (7, 12)), ((1, 5), (5, 12)), ((1, 13),), ((0, 5),), ((1, 5.0),),
])
def test_temporal_windows_reject_invalid_explicit_lead_bands(temporal_archive, bands):
    with pytest.raises(ValueError, match="contiguous integer ranges"):
        windows.load_re350k_temporal_windows(temporal_archive, prediction_horizon=12, lead_bands=bands)


@pytest.mark.parametrize("stride, train_count, test_count", [(1, 897, 240), (3, 691, 218)])
def test_temporal_windows_preserve_split_and_read_across_the_archive_tail(temporal_archive, stride, train_count, test_count):
    train, test, _, metadata = windows.load_re350k_temporal_windows(temporal_archive, cadence_stride=stride)

    expected_metadata = {
        "strategy": "temporal_80_20",
        "train_native_steps": [1, 1000], "test_native_steps": [1001, 1251],
        "train_frames": 1000, "test_frames": 251,
        "train_windows": train_count, "test_windows": test_count,
        "training_horizon": 100, "test_horizon": 8, "train_lead_bands": [[1, 8], [9, 100]],
    }
    if stride == 3:
        expected_metadata["cadence_stride"] = 3
    assert metadata == expected_metadata
    assert train.cadence_stride == test.cadence_stride == stride
    assert train.first_issue_step == 1 + 3 * stride
    assert test.first_issue_step == 1001 + 3 * stride
    assert train.lead_bands == windows.DIRECT_LEAD_BANDS
    leads = train[-1]["lead_steps"].tolist()
    assert train[-1]["target_steps"].tolist() == [1000 - (100 - lead) * stride for lead in leads]

    last_start = 1251 - 11 * stride
    for start in (min(1226, last_start - 1), last_start):
        item = test[start - 1001]
        frames = list(range(start, start + 12 * stride, stride))
        assert item["target_steps"].tolist() == frames[4:]
        assert item["norm"].flatten().tolist() == frames
        assert item["b"][:, 0].tolist() == frames
    for start in (1229, 1230, 1232):
        frames = list(range(start, start + 5 * stride, stride))
        history, background, _ = test.forecast_observations(frames[3], horizon=1)
        assert history.flatten().tolist() == frames[:4]
        assert background[:, 0].tolist() == frames
    assert test[-1]["target_steps"][-1].item() == 1251


@pytest.mark.parametrize("sparse_targets", [False, True])
def test_temporal_test_horizon_is_capped_by_the_strided_test_split(temporal_archive, sparse_targets):
    train, test, _, metadata = windows.load_re350k_temporal_windows(
        temporal_archive, prediction_horizon=10, sparse_targets=sparse_targets, cadence_stride=25,
    )

    assert train.horizon == 10
    assert train.lead_bands == (((1, 8), (9, 10)) if sparse_targets else None)
    assert len(test) == 1
    assert test.horizon == test.max_forecast_horizon == metadata["test_horizon"] == 7
    assert test[0]["target_steps"].tolist() == list(range(1101, 1252, 25))


def test_temporal_windows_reject_unsupported_strided_horizons(tmp_path, temporal_archive):
    with pytest.raises(ValueError, match="training windows.*1–1000.*maximum.*330"):
        windows.load_re350k_temporal_windows(tmp_path, prediction_horizon=331, cadence_stride=3)
    with pytest.raises(ValueError, match="test windows.*1001–1251"):
        windows.load_re350k_temporal_windows(temporal_archive, prediction_horizon=1, cadence_stride=63)
