"""Four-frame isolation, one continuous rollout and paired physical scoring on the G26 grid."""
from copy import deepcopy
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def g26(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("evaluate_g26_long_rollout")


def data(g26):
    origin = {"issue_step": 5, "history_steps": [2, 3, 4, 5], "target_steps": {"50": 55, "100": 105}}
    study = {"origins": [origin], "ancestor_id": "solver", "registered_tail_sha256": "tail",
             "native_dt_s": .015, "native_dt_ctu": .099075}
    rows = [{"step": s, "time_s": (s-1)*.015, "ctu": (s-1)*.099075,
             "array_sha256": str(s), "raw_six_sha256": str(s), "geometry_source_sha256": "geom"} for s in (2,3,4,5,55,105)]
    manifest = {"format": "flow3d.g26.public_sparse_source.v1", "trajectory_id": g26.CASE, "split": "val",
                "ancestor_id": "solver", "registered_tail_sha256": "tail", "geometry_source_sha256": "geom", "frames": rows}
    return origin, study, manifest, {"frames": {str(row["step"]): row.copy() for row in rows}}


def test_reject_future_in_history_and_unauthenticated_frame_time(g26):
    origin, study, manifest, upstream = data(g26)
    assert len(g26.frame_index(manifest, study, upstream)) == 6
    bad = deepcopy(study)
    bad["origins"][0]["history_steps"][-1] = 55
    with pytest.raises(ValueError, match="four native"):
        g26.frame_index(manifest, bad, upstream)
    manifest["frames"][0]["ctu"] += .099075
    with pytest.raises(ValueError, match="clocks differ"):
        g26.frame_index(manifest, study, upstream)


def test_targets_never_enter_model_and_h50_is_reused_from_a_single_h100_call(g26, monkeypatch):
    torch = g26.torch
    origin, study, manifest, upstream = data(g26)
    rows = g26.frame_index(manifest, study, upstream)
    geom = np.ones((2,1,1,1), dtype="f4")
    fields = {s: np.full((4,1,1,1), s, dtype="f4") for s in rows}
    bindings = {"conditions": {"dt_ctu": .099075}, "spacing_star": [1,1,1]}
    encoded, forecasts = [], []

    def encode(codec, contract, h, device):
        encoded.append(h["fields"].copy())
        h["z_clean"] = torch.arange(4.)
        h["b"] = torch.ones(4,6)

    def residual(model, h, start, history, horizon, device):
        assert len(h["z_clean"]) == history == 4 and start == 0
        forecasts.append((model,horizon))
        return torch.arange(horizon), torch.ones(horizon,6)

    class FM:
        def rollout_member(self, z, b, cond, t, horizon, *, seed):
            assert len(z) == len(b) == 4 and t == rows[5]["time_s"] and seed == 9100
            forecasts.append(("fm",horizon))
            return torch.arange(horizon),torch.ones(horizon,6)

    monkeypatch.setattr(g26,"encode_history",encode)
    monkeypatch.setattr(g26,"forecast_latents",residual)
    monkeypatch.setattr(g26,"decode_frame",lambda decoder,z,b,g,s,d: float(z))
    codecs = {k:(k,{}) for k in ("g13","g20")}
    models = {"g13":"locked", "g20":FM(), "g22_one_step":"one"}
    for replacement in (0., -3e6):
        for future in (55,105):
            fields[future].fill(replacement)
        history = g26.sparse_history(origin, rows, fields, geom, bindings)
        p = g26.predict(history,codecs,models,torch.device("cpu"))
        assert all(np.array_equal(x[:,0,0,0,0],[2,3,4,5]) for x in encoded)
        assert forecasts == [("locked",100),("fm",100),("one",100)]
        for h in (50,100):
            assert p[h]["g13"] == p[h]["g20"] == p[h]["g22_one_step"] == h-1
            assert np.all(p[h]["persistence"] == 5) and np.all(p[h]["si_linear"] == 5+h)
        forecasts.clear()


def test_authenticated_npy_and_rms_pairing(g26, tmp_path):
    field = np.zeros((4,1,2,2),dtype="<f4")
    p = tmp_path/"step_5.npy"
    np.save(p,field)
    row = {"relpath":p.name,"npy_sha256":g26.sha256_file(p),"array_sha256":g26.tensor_digest(field)}
    assert np.array_equal(g26.checked_field(tmp_path,row,(1,2,2),np.ones((1,2,2),dtype=bool)),field)
    row["array_sha256"]="other"
    with pytest.raises(ValueError,match="SI array"):
        g26.checked_field(tmp_path,row,(1,2,2),np.ones((1,2,2),dtype=bool))
    issues = [5,10,15]
    origins = [{"issue_step":s} for s in issues]
    rows = [{"issue_step":s,"lead":h,"target_step":s+h,
             "scores":{name:{k:value for k in g26.METRICS} for name in g26.METHODS}}
            for value,s in enumerate(issues,1) for h in g26.LEADS]
    pooled = g26.pool(rows,origins)
    assert pooled["h100"]["g13"][g26.METRICS[0]] == pytest.approx(np.sqrt(14/3))
    rows[-1]["target_step"] -= 1
    with pytest.raises(ValueError,match="mismatched"):
        g26.pool(rows,origins)
