"""Reproducibility summaries and preemption for the G25 Stage 1 seed repeats."""
import importlib
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    return importlib.import_module('run_g25_stage1_seed_repeats')


def test_error_ranges_and_paired_persistence_for_each_seed(study):
    per_seed = {}
    for seed in study.SEEDS:
        raw = {m:seed/40 for m in study.METRICS}
        zero = study.METRICS[-1]
        baseline = {m:0.0 if m == zero else 1.0 for m in study.METRICS}
        scores = study.extract_scores({
            'same_frame_reconstruction':raw, 'h10_forecast':raw,'h10_persistence':baseline,
            'long_rollout':{'lead_scores':{str(i):{'forecast':raw,'persistence':baseline} for i in (20,45)}}})
        assert scores['relative_change']['h10'][zero] is None
        assert scores['forecast_minus_persistence']['h45'][zero] == raw[zero]
        per_seed[str(seed)] = {'cases':{case:{arm:scores for arm in study.ARMS} for case in study.DEV_CASES}}
    ranges = study.ranges(per_seed)
    values = ranges[study.DEV_CASES[0]]['gn_a']
    assert values['raw']['h10'][study.METRICS[0]] == {'min':42/40, 'max':44/40}
    assert values['relative_change']['h20'][study.METRICS[0]] == pytest.approx({'min':.05,'max':.1})
    assert values['relative_change']['h10'][zero] is None


def test_preemption_checks_both_inputs_and_live_runner_and_does_not_launch(study,tmp_path,monkeypatch):
    run = tmp_path/study.G25
    run.mkdir()
    g21 = tmp_path/'g21_stage2_horizon_noise'
    (g21/'execution').mkdir(parents=True)
    (g21/'sources').mkdir()
    status = g21/'execution/status.json'
    status.write_text(json.dumps({'pid':os.getpid(),'stage':'waiting_for_inputs'}))
    files = [tmp_path/'train_a',tmp_path/'train_b']
    monkeypatch.setattr(study,'read_source_paths',lambda _: [(p,4) for p in files])
    (g21/'sources/upstream_sha256.json').write_text('{}')
    files[0].write_bytes(b'CFD!')
    assert not study.g21_ready(tmp_path)
    files[1].write_bytes(b'C')
    assert not study.g21_ready(tmp_path)
    files[1].write_bytes(b'CFD!')
    assert study.g21_ready(tmp_path)
    with pytest.raises(study.YieldToG21):
        study.launch(tmp_path,run,run/'seed_43/gn_a',43,'stage1','never-start.py',[],0)
    assert json.loads((run/'status.json').read_text())['status'] == 'yield_to_g21'
    status.write_text(json.dumps({'pid':os.getpid(),'stage':'complete'}))
    assert not study.g21_ready(tmp_path)
    status.write_text(json.dumps({'pid':2**30,'stage':'encoding_full_sources'}))
    assert not study.g21_ready(tmp_path)
