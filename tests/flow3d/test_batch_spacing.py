import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.contracts import PhysicsContractError
from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.training.trainer import Flow3DStage1Trainer


def frame():
    fields = torch.zeros(4, 5, 5, 5)
    fields[0] = torch.arange(5)
    return dict(norm_field=fields, phys_field=fields, geometry=torch.ones_like(fields[:2]),
                b=torch.ones(6), spacing_m=(.02, .04, .06), spacing_star=(.1, .2, .3),
                case_id="fixture", reynolds_number=2, u0_m_s=1, time_physical_s=0,
                time_nondim_ctu=0, step_index=0)


@pytest.mark.parametrize("key", ["spacing_m", "spacing_star"])
def test_collate_rejects_two_equal_shapes_on_different_grids(key):
    first, second = frame(), frame()
    # Change only one axis on one of the two grids.
    dz, dy, dx = second[key]
    second[key] = (dz, dy * 2, dx)
    with pytest.raises(PhysicsContractError, match=f"mixed {key}"):
        collate_flow3d_stage1([first, second])


@pytest.mark.parametrize("spacing", [(1, 1), (1, 0, 1), (1, float("inf"), 1)])
def test_collate_checks_spacing_even_for_a_single_frame(spacing):
    with pytest.raises(PhysicsContractError, match="spacing_star"):
        collate_flow3d_stage1([{**frame(), "spacing_star": spacing}])


def test_collate_accepts_the_same_grid_stored_at_different_precision():
    first, second = frame(), frame()
    for key in ("spacing_m", "spacing_star"):
        second[key] = np.asarray(first[key], dtype=np.float32)
    result = collate_flow3d_stage1([first, second])
    assert result["spacing_star"] == first["spacing_star"]
    assert result["spacing_m"] == first["spacing_m"]


class RecordingModel(torch.nn.Module):
    default_spacing_zyx = (.1, .2, .3)
    default_diameter_m = .2

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(()))
        self.used_spacing = None

    def forward(self, field, geometry, b, spacing_zyx):
        self.used_spacing = tuple(spacing_zyx)
        return {"norm_fields": field + self.offset, "phys_fields": field}


@pytest.mark.parametrize(("grid", "overrides", "star", "metres"), [
    ({}, {}, (.1, .2, .3), (.02, .04, .06)),
    ({"spacing_zyx_m": (.04, .08, .12), "cylinder_diameter_m": .4}, {}, (.1, .2, .3), (.04, .08, .12)),
    ({"cylinder_diameter_m": .5}, {"spacing_m": (.04, .08, .12)}, (.08, .16, .24), (.04, .08, .12)),
    ({}, {"cylinder_diameter_m": .4}, (.05, .1, .15), (.02, .04, .06)),
    ({}, {"spacing_star": (.2, .4, .6), "cylinder_diameter_m": .5}, (.2, .4, .6), (.1, .2, .3)),
    ({}, {"spacing_star": (.2, .4, .6), "spacing_m": (.1, .2, .3)}, (.2, .4, .6), (.1, .2, .3)),
])
def test_train_and_evaluate_use_the_same_physical_grid(tmp_path, grid, overrides, star, metres):
    model = RecordingModel()
    trainer = Flow3DStage1Trainer(model, {"grid": grid, "runtime": {"cpu_threads": 2}},
                                  device="cpu", amp=False, num_gpus=0, save_dir=tmp_path)
    batch = collate_flow3d_stage1([frame()])
    del batch["spacing_m"], batch["spacing_star"]
    batch.update(overrides)
    trainer.train_step(batch)
    assert model.used_spacing == pytest.approx(star)
    model.used_spacing = None
    result = trainer.evaluate([batch])
    assert model.used_spacing == pytest.approx(star)
    # u increases by one velocity unit per x cell. Only the 3×3×3 interior has a full stencil,
    # so div_rms_phys_s_inv averages over those 27 interior stencil cells: sqrt(27 / 27) / metres[2].
    assert result.div_rms_phys_s_inv == pytest.approx(1.0 / metres[2], rel=1e-6)


@pytest.mark.parametrize(("override", "message"), [
    ({"spacing_star": np.ones((1, 3))}, "three positive finite"),
    ({"spacing_m": (0., .04, .06)}, "three positive finite"),
    ({"spacing_star": (.1, float("nan"), .3)}, "three positive finite"),
    ({"spacing_m": (.02, .02, .06)}, "must equal"),
    ({"cylinder_diameter_m": .3}, "must equal"),
])
def test_direct_batch_checks_both_spacings_before_forward(tmp_path, override, message):
    model = RecordingModel()
    trainer = Flow3DStage1Trainer(model, {"runtime": {"cpu_threads": 2}},
                                  device="cpu", amp=False, num_gpus=0, save_dir=tmp_path)
    batch = collate_flow3d_stage1([frame()])
    batch.update(override)
    with pytest.raises(PhysicsContractError, match=message):
        trainer.train_step(batch)
    with pytest.raises(PhysicsContractError, match=message):
        trainer.evaluate([batch])
    assert model.used_spacing is None and trainer.global_step == 0


def test_direct_batch_preserves_both_measured_grid_values(tmp_path):
    model = RecordingModel()
    trainer = Flow3DStage1Trainer(model, {"runtime": {"cpu_threads": 2}},
                                  device="cpu", amp=False, num_gpus=0, save_dir=tmp_path)
    star, metres = (.2, .4, .6), (.1, .2, .30000001)
    assert trainer._batch_spacings({"spacing_star": star, "spacing_m": metres}) == (star, metres)
