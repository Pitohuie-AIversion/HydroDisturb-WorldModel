import numpy as np
import pytest

from flow3d.data.dataset import _normalize_frame


@pytest.mark.parametrize("density", [0, 0.7, 1])
def test_normalize_frame_matches_channel_formula_without_mutating_source(density):
    rng = np.random.default_rng(17)
    frame = rng.normal(size=(4, 5, 8, 14)).astype(np.float32)[..., ::2]
    original = frame.copy()
    stats = np.array([-1, 0.002, 3, 1000, 0.07, 20], dtype=np.float32)
    fluid = rng.random(frame.shape[1:]) < density
    expected = np.stack([
        np.where(fluid, (frame[c] - float(stats[c])) / float(stats[4 + (c == 3)]), 0.0)
        for c in range(4)
    ])
    result = _normalize_frame(frame, stats, ~fluid)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(frame, original)
    assert not np.shares_memory(frame, result)
