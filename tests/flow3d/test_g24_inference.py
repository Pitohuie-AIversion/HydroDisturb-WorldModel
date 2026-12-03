"""Fair method timing boundaries and per-member physical scores for G24."""
import importlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def g24(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("benchmark_g24_inference")


def test_raw_methods_materialize_every_physical_lead(g24):
    obs = np.broadcast_to(np.arange(4,dtype="f4")[:,None,None,None,None], (4,4,2,2,2)).copy()
    for name in ("persistence","si_linear"):
        fields, point = g24.make_forecast(name, {"fields":obs}, None,None,None,None,"cpu")
        assert fields.shape == (1,10,4,2,2,2) and point.flags.c_contiguous
        for k in range(10):
            np.testing.assert_array_equal(point[k], 3 if name=="persistence" else 4+k)
    assert all(set(g24.method_order(i, j)) == set(g24.METHODS) for i in range(6) for j in range(4))


def test_fm_members_decode_each_step_and_share_seeds_across_nfe(g24,monkeypatch):
    calls,decoded = [],[]
    def encode(codec,contract,history,device):
        history.pop("fields")
        history.update(z_clean=torch.ones(4,1), b=np.ones((4,6),"f4"))
    def decode(codec,z,b,geometry,spacing,device):
        decoded.append(z.item())
        return np.full((4,1,1,1),z.item()**2,dtype="f4")
    class FakeFM:
        ode_steps=4
        def rollout_member(self,z,b,conditions,origin,horizon,*,seed):
            calls.append((seed,self.ode_steps))
            return torch.arange(horizon).float()+seed-9100, torch.ones(horizon,6)
    fm=FakeFM()
    monkeypatch.setattr(g24,"encode_history",encode)
    monkeypatch.setattr(g24.inference,"decode_frame",decode)
    history={"fields":np.zeros((4,4,1,1,1),"f4"),"time_physical_s":[0,1,2,3],
             "conditions":{"dt_ctu":1.},"geometry":np.ones((2,1,1,1),"f4"),"spacing_star":(1,1,1)}
    for nfe in (1,2,4):
        fields,point=g24.make_forecast(f"fm_nfe{nfe}",history,None,None,None,fm,"cpu")
        assert fm.ode_steps==4 and calls[-4:]==[(s,nfe) for s in g24.SEEDS]
        assert len(decoded)==40*len(calls)//4
        assert len(history["fields"])==4
        expected=np.arange(4.)**2
        np.testing.assert_array_equal(fields[:,0,0,0,0,0],expected)
        assert point[0,0,0,0,0]==expected.mean()
        metrics=g24.field_scores(fields[:,0],point[0],np.zeros((4,1,1,1)),np.ones((1,1,1)))
        assert metrics["pressure_rmse_pa"]==expected.mean()
        assert metrics["pressure_crps_pa"]<metrics["pressure_rmse_pa"]
