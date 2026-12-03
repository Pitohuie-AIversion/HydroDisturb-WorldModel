from tempfile import TemporaryFile

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli.evaluate_g3 import MemberFields, ensemble_scores, evaluate, summarize
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.training.forecast import ModeResForecaster


def test_chunked_fair_scores_match_reference_and_valid_sample_variance():
    rng = np.random.default_rng(411)
    mem = rng.normal(size=(16,4,2,3,5)).astype(np.float32)
    obs = rng.normal(size=mem.shape[1:]).astype(np.float32)
    valid = rng.random(obs.shape[1:]) > 0.30
    mem[:, :, ~valid] = np.nan
    obs[:, ~valid] = np.inf
    expected = score_forecast_frame_si(mem, obs, valid)
    actual = ensemble_scores(mem, obs, valid, "cpu", chunk_size=3)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value)
    var = mem.astype(np.float64).var(axis=0)
    np.testing.assert_allclose(actual["velocity_member_spread_rms_m_s"], np.sqrt(var[:3,valid].sum(0).mean() * 16/15))
    np.testing.assert_allclose(actual["pressure_member_spread_rms_pa"], np.sqrt(var[3,valid].mean() * 16/15))
    collapsed = np.broadcast_to(mem[0], mem.shape)
    assert ensemble_scores(collapsed,obs,valid,"cpu")["velocity_member_spread_rms_m_s"] == 0
    obs[:,valid] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ensemble_scores(mem, obs, valid, "cpu")


def test_fair_crps_for_two_opposite_outcomes_and_missing_member_guards():
    mem = np.zeros((2,4,1,1,1), np.float32)
    mem[0, [0,3],0,0,0] = -1
    mem[1, [0,3],0,0,0] = 1
    # Opposite members and endpoint truth give 1 - 1 = 0 under fair pair correction.
    assert ensemble_scores(mem, mem[0], np.ones((1,1,1)), "cpu")["pressure_crps_pa"] == 0
    with TemporaryFile() as f:
        with pytest.raises(ValueError, match="unique seeds"):
            MemberFields(f,(1,10),(7,7), (1,1,1))
        fields = MemberFields(f,(1,10),(7,9), (1,1,1))
        fields.put(10,1,mem[1]); fields.put(10,0,mem[0]); fields.put(1,0,mem[0])
        np.testing.assert_array_equal(fields.members(10), mem)
        with pytest.raises(ValueError, match="unfilled"):
            fields.members(1)
        with pytest.raises(ValueError, match="duplicate"):
            fields.put(1,0,mem[1])


def test_prefix_only_fm_and_grouping_use_independent_persistent_member_streams():
    history, horizon, n = 4, 3, 7
    valid = np.ones((2,1,1,1), np.float32)
    b = np.ones((n,6), np.float32)
    z = np.arange(n,dtype=np.float32)[:,None,None,None,None]
    z[history:] = np.nan  # Any consultation of future latent truth poisons the fake predictor.
    segment = {"b":b, "z_clean":z, "geometry":valid, "spacing_star":(1,1,1),"time_physical_s":list(range(n)),
               "time_nondim_ctu":list(range(n)), "step_indices":list(range(n)),
               "trajectory_id":"trajectory","ancestor_id":"ancestor","conditions":{"dt_ctu":1}}

    class Cache:
        def sequences(self, split):
            assert split == "val"
            yield segment

        def targets_si(self, seg, directory, indices):
            assert set(indices)=={2,3,4,6}
            truth = np.arange(n, dtype=np.float32)[:,None,None,None,None]
            return np.broadcast_to(truth[indices], (len(indices),4,1,1,1))

    class FM:
        def sample_step(self, state, back, conditions, origins, lead, generators):
            assert len(set(id(g) for g in generators))==len(generators)
            assert origins == [3.0]*len(state)
            random = torch.stack([torch.randn((1,1,1,1),generator=g) for g in generators])
            return state[:, -1]+random, back[:, -1]

    class Decoder:
        def decode(self, state, geometry, **kw):
            # Nonlinearity distinguishes the decoded member mean from decoding the mean latent.
            return {"phys_fields": state.square().expand(-1,4,-1,-1,-1)}

    args = (Cache(),None,FM(),ModeResForecaster(1),Decoder(),"val",horizon,[1,3],2,(3,9,12,15))
    single, grouped = [evaluate(*args,batch,"cpu") for batch in (1,3)]
    assert single == grouped and len(grouped) == 2
    for row in grouped:
        assert row["scores"]["mode_fm"]["ensemble_size"] == 4
        assert row["scores"]["si_linear"]["pressure_rmse_pa"] == 0
    members = []
    for seed in args[-1]:
        rng=torch.Generator().manual_seed(seed)
        last=torch.tensor(3.)
        for _ in range(3):
            last += torch.randn((1,),generator=rng).item()
        members.append(last.square().item())
    assert grouped[-1]["scores"]["mode_fm"]["pressure_rmse_pa"] == pytest.approx(abs(np.mean(members)-6))
    _, _, macro, gates = summarize(grouped)
    assert set(macro)=={1,3} and not gates[3]["all_comparators"]["point_pass"]
