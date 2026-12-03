import importlib.util
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("torch")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_cylinder_wall_flux.py"
spec = importlib.util.spec_from_file_location("wall_flux_archive", SCRIPT)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def test_wall_evaluation_rejects_unregistered_file_before_open(tmp_path):
    case = "re40k_wm_50steps"
    name = f"{case}.h5"
    source = dict(case=case, source=str(tmp_path / name), ancestor="solver", sha256="digest")
    row = dict(trajectory_id=case, file_name=name, ancestor_id="solver", split="val", source_sha256="digest")
    plan = dict(dataset_dir=str(tmp_path), trajectories=[row], splits={"val": [name]})
    assert scorer.development_source(plan, source)[0] == tmp_path / name
    with pytest.raises(ValueError, match="public development"):
        scorer.development_source(plan, dict(source, case="re100k_wm_50steps"))
    with pytest.raises(ValueError, match="registered file"):
        scorer.development_source(plan, dict(source, source=str(tmp_path / "other.h5")))
    with pytest.raises(ValueError, match="registration"):
        scorer.development_source(plan, dict(source, ancestor="different solver"))


@pytest.fixture
def existing_fields(tmp_path, monkeypatch):
    dims = (3, 3, 3)
    geometry = np.ones((2, *dims), np.float32)
    steps = np.arange(301, 307, dtype=np.int64)
    times = np.arange(6, dtype=np.float32) * .5
    grid = (.1, .1, .1)
    # Distinguish pressure and velocity conversion and every time slice in SI.
    raw = np.zeros((6, 6, *dims), np.float32)
    for i in range(6):
        raw[i, :4] = i
    raw[:, 4] = 1.
    si = raw[:, :4].copy()
    si[:, :3] *= 2.
    si[:, 3] = si[:, 3] * 12. + 10.
    case = "re40k_wm_50steps"
    history = dict(trajectory_id=case, fields=si[:4], geometry=geometry, conditions={"diameter_m": .3},
                   spacing_m=grid, step_indices=steps[:4], time_physical_s=times[:4], time_nondim_ctu=times[:4]*4)
    monkeypatch.setattr(scorer, "load_history", lambda *args: history)
    pred = dict(trajectory_id=np.array(case), fields=si[4:].copy(), lead_steps=np.array([1, 2]),
                target_step_indices=steps[4:], history_step_indices=steps[:4], origin_step=steps[3],
                origin_time_s=times[3], origin_time_ctu=times[3]*4, time_physical_s=times[4:],
                time_nondim_ctu=times[4:]*4, channels=np.array(["u","v","w","p"]),
                units=np.array(["m/s","m/s","m/s","Pa"]), axis_order=np.array("T,C,Z,Y,X"),
                spacing_zyx_m=grid, fluid_mask=geometry[0].astype(bool))
    with h5py.File(tmp_path / "example.h5", "w") as h5:
        h5.attrs.update(cylinder_diameter_m=.3, u0_m_s=2., density_kg_m3=3., p_inf_pa=10.)
        h5["flow_fields"] = raw
        h5["time_physical_s"], h5["time_nondim_ctu"], h5["step_indices"] = times, times*4, steps
        group = h5.create_group("coordinates")
        for axis in ("x_stream_m", "y_cross_m", "z_span_m"):
            group[axis] = np.arange(3)*.1
        yield h5, pred, None, dict(case=case, steps=steps.tolist()), dict(step_indices=steps.tolist())


def test_archive_wall_pairs_same_time_and_grid_with_persistence(existing_fields, monkeypatch):
    paired = []
    class Diagnostics:
        def to_dict(self):
            return {"cylinder_wall_flux": {"status": "estimated"}}

    def observe(field, mask, sdf, spacing, *, reference_4ch, cylinder_diameter_m):
        assert cylinder_diameter_m == .3 and np.all(mask == 1) and np.all(sdf == 1)
        assert spacing == pytest.approx((.1,) * 3)
        paired.append((field[0, 0, 0, 0], reference_4ch[0, 0, 0, 0], reference_4ch[3, 0, 0, 0]))
        return Diagnostics()

    monkeypatch.setattr(scorer.boundary, "evaluate_cylinder_boundary_conditions", observe)
    rows = scorer.score_frames(*existing_fields)
    assert [r["target_step"] for r in rows] == [305, 306]
    assert paired == [(8, 8, 58), (6, 8, 58), (10, 10, 70), (6, 10, 70)]


@pytest.mark.parametrize("key,change,message", [
    ("target_step_indices", np.array([304, 305]), "solver steps"),
    ("time_physical_s", np.array([2.01, 2.5]), "time_physical_s"),
    ("units", np.array(["1"]*4), "SI four-field"),
])
def test_misaligned_archived_forecasts_are_rejected(existing_fields, key, change, message):
    existing_fields[1][key] = change
    with pytest.raises(ValueError, match=message):
        scorer.score_frames(*existing_fields)


def test_same_frame_cache_binds_statistics_geometry_and_physical_time(existing_fields):
    h5, pred, _, source, _ = existing_fields
    source.update(source="development.h5", sha256="registered-hash", ancestor="public-solver")
    history = np.asarray(source["steps"])
    geom = np.ones((2, *h5["flow_fields"].shape[-3:]), np.float32)
    spacing = np.asarray(pred["spacing_zyx_m"])
    target = {"target_step": int(history[-1]), "target_time_s": float(h5["time_physical_s"][-1]),
              "target_time_ctu": float(h5["time_nondim_ctu"][-1])}
    normalizer = scorer.Flow3DNormalizer()
    b = np.zeros((len(history), 6), np.float32)
    b[-1] = normalizer.fit_frame(pred["fields"][-1], geom[0]).as_array()
    shard = {k: np.array(source[k]) for k in ("case", "ancestor", "source", "sha256")}
    shard.update(role=np.array("val"), step_indices=history, time_physical_s=h5["time_physical_s"][:],
                 time_nondim_ctu=h5["time_nondim_ctu"][:], spacing_m=spacing, spacing_star=spacing/.3,
                 geometry=geom, b=b, z_clean=np.arange(len(history), dtype=np.float32)[:, None])
    z, stats, _, truth, *_ = scorer.cached_target(shard, h5, source, target, normalizer)
    np.testing.assert_array_equal(z, shard["z_clean"][-1])
    np.testing.assert_array_equal(truth, pred["fields"][-1])
    np.testing.assert_array_equal(stats, b[-1])

    for key, value, error in (
        ("role", np.array("train"), "case, ancestor"),
        ("time_nondim_ctu", shard["time_nondim_ctu"] + .1, "time_nondim_ctu"),
        ("geometry", -geom, "grid or mask"),
        ("spacing_star", spacing, "grid or mask"),
        ("b", b[::-1], "background statistics"),
    ):
        with pytest.raises(ValueError, match=error):
            scorer.cached_target({**shard, key: value}, h5, source, target, normalizer)
