"""G26 origin registration and exclusion of overlapping or reserved ancestries."""
from copy import deepcopy
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return importlib.import_module("register_g26_long_rollout")


def test_shared_origins_and_maximum_authenticated_tail_reuse(study):
    tail = list(range(1152,1202))
    origins = study.select_origins(tail,1201)
    assert [o["issue_step"] for o in origins] == [1052,1076,1101]
    used = set()
    for o in origins:
        issue = o["issue_step"]
        assert o["history_steps"] == list(range(issue-3,issue+1))
        assert o["target_steps"] == {"50":issue+50,"100":issue+100}
        assert issue+100 in tail and issue+50 not in tail
        used.update([*o["history_steps"],issue+50,issue+100])
    assert len(used)==18 and len(used-set(tail))==15
    with pytest.raises(ValueError,match="50 consecutive"):
        study.select_origins([*tail[:-1],1202],1202)
    with pytest.raises(ValueError,match="causal"):
        study.select_origins(list(range(1,51)),50)


def test_development_role_rejects_shared_stage1_and_locked_sources(study):
    name = study.CASE+".h5"
    row = {"file_name":name,"ancestor_id":study.ANCESTOR,"split":"val","source_sha256":"raw"}
    split = {"trajectories":[row],"splits":{"train":[],"val":[name],"test":[]},"stage1_ancestor_ids":[]}
    cache = {"segments":[row],"split_identity":{"files":{name:"raw"}}}
    pros = {"candidate_roles_if_original_evidence_and_G0_pass":{},"prior_split_sha256":study.SPLIT_SHA}
    study.development_role(split,cache,pros)
    for mutator in [lambda d:d["stage1_ancestor_ids"].append(study.ANCESTOR),
                    lambda d:d["splits"]["test"].append(name),
                    lambda d:d["trajectories"].append({"file_name":"different-volume","ancestor_id":study.ANCESTOR})]:
        changed = deepcopy(split)
        mutator(changed)
        with pytest.raises(ValueError,match="exclusive"):
            study.development_role(changed,cache,pros)
    pros["candidate_roles_if_original_evidence_and_G0_pass"][name] = "blind"
    with pytest.raises(ValueError,match="exclusive"):
        study.development_role(split,cache,pros)
