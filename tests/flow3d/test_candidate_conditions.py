import io

import pytest

torch = pytest.importorskip("torch")

from flow3d.models.clip_text import FrozenCLIPPrompts
from flow3d.models.conditions import ConditionEncoder


def test_candidate_prompt_cache_masks_and_extended_physics(monkeypatch):
    prompts = []

    class TextFixture:
        def encode_text(self, tokens):
            return torch.nn.functional.one_hot(tokens, num_classes=512).float()

    def tokenize(texts, truncate):
        prompts.extend(texts)
        return torch.tensor([sum(s.encode()) % 512 for s in texts])

    monkeypatch.setattr("flow3d.models.clip_text._load_clip", lambda path: (tokenize, TextFixture()))
    encoder = ConditionEncoder(dim=16, candidate_conditions=True)
    z = torch.zeros(1, 4, 2, 1, 1, 1)
    b = torch.ones(1, 4, 6)
    def tokens(record):
        return encoder([record], z, b, origin_times_s=[1.], target_times_s=[1.1])

    base = tokens({})
    torch.testing.assert_close(tokens({"text_prompt": "An unregistered narrative."}), base)
    known = {"known_mask": {"text_prompt": True}, "valid_mask": {"text_prompt": True}}
    a = tokens({**known, "text_prompt": "A cylinder wake."})
    assert prompts == ["A cylinder wake."]
    assert not torch.equal(a[0, 0], base[0, 0])
    torch.testing.assert_close(a[:, 1:], base[:, 1:])
    phys = {"density_kg_m3": 1000., "geometry_id": "cylinder", "boundary_condition_id": "no_slip"}
    flags = dict.fromkeys(phys, True)
    torch.testing.assert_close(tokens(phys), base)
    update = tokens({**phys, "known_mask": flags, "valid_mask": flags})
    assert not torch.equal(update[0, 1], base[0, 1])
    torch.testing.assert_close(update[:, 2:], base[:, 2:])

    buf = io.BytesIO()
    torch.save(encoder.state_dict(), buf)
    restored = ConditionEncoder(dim=16, candidate_conditions=True)
    buf.seek(0)
    restored.load_state_dict(torch.load(buf, weights_only=True))
    assert set(restored.clip_prompts.features) == {"A cylinder wake."}
    monkeypatch.setattr("flow3d.models.clip_text._load_clip", lambda path: pytest.fail("cache miss"))
    repeated = restored([{**known, "text_prompt": "A cylinder wake."}], z, b, origin_times_s=[1.], target_times_s=[1.1])
    torch.testing.assert_close(repeated, a)


def test_candidate_rejects_corrupt_frozen_prompt_features():
    obj = FrozenCLIPPrompts()
    state = obj.get_extra_state()
    state["features"] = {"A cylinder wake.": torch.zeros(512)}
    with pytest.raises(ValueError, match="stored CLIP"):
        obj.set_extra_state(state)


def test_structured_actions_are_visible_only_at_published_scheduled_times():
    encoder = ConditionEncoder(dim=16, candidate_conditions=True, structured_actions=True)
    z, b = torch.zeros(1, 2, 2, 2), torch.ones(1, 2, 6)
    flags = {"action_schedule": True}
    metadata = {"action_channel": "inlet", "action_unit": "m/s", "exogenous": True,
                "action_known_at_time_s": 1., "action_times_s": [2., 3.],
                "action_frequency_hz": 2., "action_direction_xyz": [1., 0., 0.]}
    plan = {"known_mask": flags, "valid_mask": flags, "action_schedule": [.25, .25], "extra_metadata": metadata}

    def tokens(row, target=2.):
        return encoder([row], z, b, origin_times_s=[1.], target_times_s=[target])

    reference = tokens(plan)
    for change in ({"action_direction_xyz": [0., 1., 0.]}, {"action_frequency_hz": 3.}):
        changed = tokens({**plan, "extra_metadata": {**metadata, **change}})
        torch.testing.assert_close(changed[:, [0, 1, 2, 4]], reference[:, [0, 1, 2, 4]], rtol=0, atol=0)
        assert not torch.equal(reference[:, 3], changed[:, 3])
    assert not torch.equal(reference[:, 3], tokens(plan, target=3.)[:, 3])
    assert not torch.equal(reference[:, 3], tokens({**plan, "action_schedule": [.5, .25]})[:, 3])
    assert not torch.equal(tokens({**plan, "extra_metadata": {**metadata, "action_frequency_hz": 0.}})[:, 3],
                           tokens({**plan, "extra_metadata": {k: v for k, v in metadata.items()
                                                              if k != "action_frequency_hz"}})[:, 3])
    missing = tokens({})
    for hidden in ({**plan, "valid_mask": {"action_schedule": False}},
                   {**plan, "extra_metadata": {**metadata, "exogenous": False}},
                   {**plan, "extra_metadata": {**metadata, "action_known_at_time_s": 1.5}}):
        torch.testing.assert_close(tokens(hidden), missing, rtol=0, atol=0)
    torch.testing.assert_close(tokens(plan, target=2.7), missing, rtol=0, atol=0)
