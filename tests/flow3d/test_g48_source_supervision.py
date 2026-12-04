"""Verify the added label uses the existing terminal source and preserves the paired rollout."""
import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.rollout_objective import rollout_objective


def test_g48_supervises_the_first_h2_euler_query(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    objective = importlib.import_module("train_g48_source_supervision").h2_objective
    torch.manual_seed(12)
    model = FlowMatchingForecaster(8,width=12,num_heads=2,candidate_conditions=True,history_secant=False)
    z = torch.randn(2,6,8,1,2,2)
    b = torch.rand(2,6,6)+1
    target = torch.randn(2,4,1,2,2)
    mask = torch.ones_like(target[:,0])
    cond = [dict(dt_phys_s=.05,dt_ctu=.125)]*2
    times = [0.,.2]
    def decode(z,b):
        return z[:,:4]+b[:,:4,None,None,None]
    def rng():
        return (torch.Generator().manual_seed(81),torch.Generator().manual_seed(82))
    original_rng = rng()
    native = rollout_objective(model,z,b,cond,times,2,*original_rng,arm="B",trace=True,decode_si=decode,
                               target_si=target,fluid_mask=mask)
    calls = []
    velocity = model.velocity
    def observed(ctx,state,tau):
        v = velocity(ctx,state,tau)
        calls.append((state,tau,v))
        return v
    monkeypatch.setattr(model,"velocity",observed)
    current_rng = rng()
    base,aux,total = objective(model,z,b,cond,times,current_rng,trace=True,decode_si=decode,target_si=target,mask=mask)
    assert len(calls)==10 and torch.equal(calls[6][1],torch.zeros(2))
    source,_,first = calls[6]
    torch.testing.assert_close(aux, (first-(z[:,5]-source).detach()).square().mean(),rtol=0,atol=0)
    for key in ("total","physical","background","cfm"):
        torch.testing.assert_close(getattr(native,key),getattr(base,key),rtol=0,atol=0)
    for actual,expected in zip(base.states,native.states,strict=True):
        for u,v in zip(actual,expected,strict=True):
            assert torch.equal(u,v)
    assert all(torch.equal(a.get_state(),b.get_state()) for a,b in zip(original_rng,current_rng,strict=True))
    assert torch.equal(total,base.total+.5*aux)
    assert all(g is None for g in torch.autograd.grad(aux,base.states[0],allow_unused=True,retain_graph=True))
    g, = torch.autograd.grad(aux,model.dynamics.latent_rate[-1].weight)
    assert torch.isfinite(g).all() and g.norm()>0
