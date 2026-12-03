"""The G23 intervention changes only the text content in every train and evaluation context."""
import importlib
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def g23(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("run_g23_matched_clip_text")


def conditions():
    return {"text_prompt": "3D cylinder wake Re=300000", "reynolds_number": 300000.,
            "known_mask": {"text_prompt": True}, "valid_mask": {"text_prompt": True},
            "dt_ctu": .1, "dt_phys_s": .02, "action_schedule": []}


def test_only_native_clip_projection_changes_and_all_five_slots_remain(g23):
    from flow3d.models.conditions import ConditionEncoder

    original = conditions()
    before = deepcopy(original)
    empty = g23.arm_conditions(original, "empty")
    assert original == before == g23.arm_conditions(original, "template")
    assert {k for k in empty if empty[k] != original[k]} == {"text_prompt"} and empty["text_prompt"] == ""
    module = ConditionEncoder(8, candidate_conditions=True, structured_actions=True)
    module.clip_prompts.features[original["text_prompt"]] = torch.nn.functional.normalize(torch.ones(512), dim=0)
    vector = module.clip_prompts([""], "cpu", torch.float32)
    assert vector.shape == (1, 513) and torch.count_nonzero(vector) == 0
    z, b = torch.randn(1, 4, 2, 3), torch.ones(1, 4, 6)
    kwargs = {"origin_times_s": [1.], "target_times_s": [1.02]}
    baseline, ablated = (module([c], z, b, **kwargs) for c in (original, empty))
    assert baseline.shape == ablated.shape == (1, 5, 8)
    assert not torch.equal(baseline[:, 0], ablated[:, 0])
    torch.testing.assert_close(baseline[:, 1:], ablated[:, 1:], rtol=0, atol=0)
    torch.testing.assert_close(ablated[:, 0], module.projections[0](vector), rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["known_mask", "valid_mask", "text_prompt"])
def test_nonregistered_prompt_or_availability_rejected(g23, mutation):
    c = conditions()
    if mutation == "text_prompt":
        c[mutation] = "3D cylinder wake Re=40000"
    else:
        c[mutation]["text_prompt"] = False
    with pytest.raises(ValueError, match="Reynolds template"):
        g23.arm_conditions(c, "empty")


def test_rollout_uses_the_same_intervention_and_fixed_origin_seed(g23):
    class Forecast:
        def rollout_member(self, z, b, condition, origin, horizon, *, seed):
            return [z, b, condition, origin, horizon, seed]

    history = {"conditions": conditions(), "time_physical_s": [0, .02, .04, .06],
               "z_clean": object(), "b": object()}
    pred = g23.forecaster(Forecast(), "empty")(history, "cpu")
    assert pred == [history["z_clean"], history["b"], g23.arm_conditions(history["conditions"], "empty"), .06, 10, 9100]
    assert history["conditions"]["text_prompt"] == "3D cylinder wake Re=300000"


def test_report_contrast_sign_and_per_origin_pairing(g23):
    scores = {"empty": {"velocity": 3., "pressure": 1.}, "g20": {"velocity": 2., "pressure": 2.}}
    result = {"cases": {"regime": {"common_h10": scores}}, "rows": [{"scores": scores}]}
    effects = g23.contrast(result)
    assert effects["regime"]["common_h10"] == result["rows"][0]["empty_minus_template"] == {"velocity": 1., "pressure": -1.}
