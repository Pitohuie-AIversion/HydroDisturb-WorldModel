"""G27 uses the same solver and optimizer slots while changing Re200k time coverage."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from g27_stage1_training import PREFIX, TAIL, ScheduledFrames, schedule
from run_g27_temporal_coverage import METRICS, legacy_inputs, paired
from verify_matched_head_budget import expected_frame_orders


def original():
    return [[f'{case}.h5',case,step] for case in ('re1m_wm_50steps',Path(TAIL).stem,'re350k_wm_50steps')
            for step in range(627,657)]


@pytest.mark.parametrize('seed',[42,43,44])
def test_epoch_exposures_and_observed_sampler_rows(seed):
    old = original()
    baseline = expected_frame_orders(old,60,seed)
    orders = schedule(old,seed)
    assert schedule(old,seed)==orders
    population = old+[[PREFIX,Path(PREFIX).stem,s] for s in range(1,627)]
    trainer = SimpleNamespace(current_epoch=0)
    sampler = ScheduledFrames(population,orders,trainer)
    for epoch,(expected,actual) in enumerate(zip(baseline,orders),1):
        trainer.current_epoch = epoch
        assert [population[i] for i in sampler]==actual
        assert all(a==b for a,b in zip(expected,actual) if a[0]!=TAIL)
        assert Counter(row[0] for row in actual)[TAIL]==15
        assert Counter(row[0] for row in actual)[PREFIX]==15
        assert len({tuple(row) for row in actual})==90
    seen = Counter(row[2] for ep in orders for row in ep if row[0]==PREFIX)
    assert set(seen)==set(range(1,627))
    assert Counter(seen.values())=={1:352,2:274}
    assert Counter(row[2] for ep in orders for row in ep if row[0]==TAIL)=={s:30 for s in range(627,657)}
    trainer.current_epoch=0
    with pytest.raises(ValueError,match='unregistered training epoch'):
        list(sampler)


def test_tail_rows_cannot_be_substituted_from_holdout():
    old=original()
    old[30][2]=661
    with pytest.raises(ValueError,match='unbalanced'):
        schedule(old,42)


def test_paired_native_scores_and_both_raw_controls():
    controls={p:{name:{m:value for m in METRICS} for name,value in (('persistence',2.),('si_linear',3.))}
              for p in ('h10','h45')}
    old={'raw':{p:{m:4. for m in METRICS} for p in controls},'persistence':{p:v['persistence'] for p,v in controls.items()}}
    old['raw']['reconstruction']={m:1. for m in METRICS}
    expanded=deepcopy(old)
    expanded['raw']['h45'][METRICS[0]]=6.
    result=paired(old,expanded,controls)
    assert result['expanded_minus_tail']['h45'][METRICS[0]]==2.
    assert result['expanded_relative_to_tail']['h45'][METRICS[0]]==.5
    assert result['error_minus_raw_baseline']['h45']['si_linear']['expanded'][METRICS[0]]==3.
    expanded['persistence']['h10'][METRICS[1]]=.5
    with pytest.raises(ValueError,match='persistence'):
        paired(old,expanded,controls)


def test_input_view_points_to_g27_package_and_fails_on_alias_change(tmp_path):
    data=tmp_path/'data'
    (data/'stage1').mkdir(parents=True)
    (data/'downstream_split.json').write_text('{}')
    (data/'g0_audit.json').write_text('{}')
    view=legacy_inputs(tmp_path)
    alias=view/'g2_tenstep_v1/data/split_manifest.json'
    assert alias.resolve()==(data/'downstream_split.json')
    assert legacy_inputs(tmp_path)==view
    alias.unlink()
    alias.symlink_to(data/'g0_audit.json')
    with pytest.raises(ValueError,match='alias'):
        legacy_inputs(tmp_path)
