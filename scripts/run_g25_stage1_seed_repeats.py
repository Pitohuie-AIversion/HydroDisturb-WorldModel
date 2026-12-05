"""Repeat the G17 normalization/readout comparison with two new Stage 1 seeds."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

import torch

from flow3d.data.stage1_sources import PROJECT_SOURCES
from flow3d.models.clip_text import CLIP_SHA256
from scripts.run_architecture_probe_pipeline import DEV_CASES, TRAIN_CASES, read, write
from scripts.run_matched_architecture import METRICS, history_signature, protocol, verify_equal_training
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.train_g22_mode_res import register
from scripts.train_matched_stage1 import ARMS, G17_TRAINER_SHA256, TEMPLATE, arm_config, initial_model
from scripts.verify_matched_head_budget import expected_fm_schedule, expected_frame_orders, registered_fm_inputs, verify_fm, verify_stage1

REPO = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
G17 = 'g17_matched_architecture'
G25 = 'g25_stage1_seed_repeats'
G17_RESULT = '4b0897e3a6168492eca1f128b403ea4105bd63b0c221638c17c702e56a060821'
FILES = ('scripts/run_g25_stage1_seed_repeats.py', 'scripts/train_matched_stage1.py',
         'scripts/train_matched_dynamics.py', 'scripts/evaluate_matched_stage1.py',
         'scripts/check_candidate_development.py', 'scripts/run_matched_architecture.py',
         'scripts/verify_matched_head_budget.py', 'src/flow3d/models/dc_ae3d.py',
         'src/flow3d/models/spatial_transformer.py', 'src/flow3d/models/heads.py', 'src/flow3d/models/probe.py',
         'src/flow3d/models/clip_text.py', 'src/flow3d/training/trainer.py', 'src/flow3d/data/latent_cache.py')
FM_ARM_BINDINGS = {'cache_manifest_sha256', 'stage1_original_checkpoint_sha256', 'protocol_sha256'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def registration(root):
    previous = root/G17
    result_path = previous/'comparison.json'
    check(sha256_file(result_path) == G17_RESULT and read(previous/'protocol.json') == protocol(),
          'G17 reference or V1.3.2 drawing changed')
    result = read(result_path)
    bench = read(previous/'benchmark.json')
    check(result['batch_size'] == bench['selected_batch'] == 24 and result['blind_trajectory_used'] is False
          and set(result['evidence_sha256']) == set(ARMS), 'G17 hardware budget or population changed')
    spec = read(previous/'protocol.json')
    for name in ARMS:
        for path, digest in result['evidence_sha256'][name].items():
            check(sha256_file(previous/name/path) == digest, f'G17 evidence changed at {name}/{path}')
    initial = {}
    for seed in SEEDS:
        initial[str(seed)] = {}
        for arm in ARMS:
            model, identity = initial_model(arm_config(arm,24,epochs=60,seed=seed),seed)
            del model
            initial[str(seed)][arm] = identity
        for key in ('backbone_and_probe_sha256','readout_kernels_sha256'):
            check(len({v[key] for v in initial[str(seed)].values()}) == 1,'unmatched arm initializers')
    for arm in ARMS:
        check(initial['42'][arm] == read(previous/arm/'stage1_evidence.json')['initialization'],
              f'seed-42 initialization changed for {arm}')
    check(len({initial[str(s)]['gn_a']['backbone_and_probe_sha256'] for s in SEEDS}) == len(SEEDS),
          'seed repeats use identical initial backbone weights')
    fm = read(previous/'gn_a/dynamics/training_summary.json')['metadata']
    check(all(sha256_file(REPO/'src/flow3d'/path) == value for path,value in fm['sources_sha256'].items()),
          'current flow-matching implementation differs from the frozen G17 implementation')
    return {'format':'flow3d.g25.stage1_seed_design.v1', 'design_sha256':spec['design_sha256'],
            'g17_comparison_sha256':G17_RESULT, 'g17_benchmark_sha256':sha256_file(previous/'benchmark.json'),
            'stage1_seeds':list(SEEDS), 'new_stage1_seeds':list(SEEDS[1:]), 'reference_seed':42,
            'arms':spec['arms'], 'stage1':{**spec['stage1'],'seed':list(SEEDS),'global_batch':24},
            'stage2':spec['stage2'], 'initialization':initial,
            'template_sha256':sha256_file(TEMPLATE),
            'source_sha256':{p:sha256_file(REPO/p) for p in FILES},
            'fixed_fm_metadata':{k:v for k,v in fm.items() if k not in FM_ARM_BINDINGS},
            'clip_sha256':CLIP_SHA256, 'train_split_sha256':read(PROJECT_SOURCES)['registration_sha256'],
            'development_cases':list(DEV_CASES), 'history_frames':4, 'start_frame_indices':[0,14,28],
            'primary':'Same-frame reconstruction and native H10 RMSE on the original G17 CFD masks. Fixed final epoch.',
            'secondary':'First-origin native H20 and H45, compared with persistence on the same target.',
            'metrics':list(METRICS), 'aggregation':'Report each seed and min/max over Stage 1 seeds, separately by '
                       'case, architecture, endpoint and metric. Forecast-minus-persistence in SI and relative '
                       'change (forecast/persistence - 1). Seed variation includes initialization and frame order.',
            'interpretation':'One independent CFD trajectory per development case. Seeds share CFD, geometry, '
                             'temporal model seed and issue frames. Ranges describe training variation only.',
            'blind_used':False}


def raw_sources(root, design):
    source = read(PROJECT_SOURCES)
    split = root/source['registration']
    check(sha256_file(split) == design['train_split_sha256'],'source split changed')
    plan = read(split)
    identity = read(root/'g9_stage1_stage2_continuation/stage1/run/training_summary.json')['split_identity']
    check(sha256_json(identity) == plan['stage1_split_identity_sha256'] and identity['files'] == plan['stage1_files']
          and len(identity['splits']['train']) == 90 and len(identity['splits']['val']) == 18,'Stage 1 split differs')
    for name,digest in identity['files'].items():
        check(sha256_file(root/'g1_ab_plateau_20261123/data'/name) == digest == source['stage1'][name]['sha256'],
              f'training input changed: {name}')
    inputs = registered_fm_inputs(plan,design['stage2']['training_cases'])
    budget = expected_fm_schedule([len(i['steps']) for i in inputs], design['stage2'])
    check((budget['windows'],budget['updates']) == (90,270),'expected G17 temporal sample budget')
    return identity, inputs, budget


def arm_path(root, seed, arm):
    return root/G17/arm if seed == 42 else root/G25/f'seed_{seed}'/arm


def check_stage1(directory, arm, seed, design, identity, orders):
    stage = read(directory/'stage1_evidence.json')
    cfg = read(directory/'stage1_protocol.json')
    expected_cfg = arm_config(arm,24,epochs=60,seed=seed)
    expected_cfg['training'].update(split_sha256=sha256_json(identity),save_dir=cfg['config']['training']['save_dir'])
    check(cfg['config'] == expected_cfg and stage['training_config'] == expected_cfg['training']
          and stage['runtime'] == expected_cfg['runtime'] and stage['loss'] == expected_cfg['loss']
          and stage['probe'] == expected_cfg['probe'] and stage['head_config'] == expected_cfg['head']
          and stage['initialization'] == design['initialization'][str(seed)][arm]
          and (stage['latent_norm'],stage['head']) == ARMS[arm]
          and (stage['seed'],stage['epochs'],stage['global_batch'],stage['optimizer_updates'],stage['sample_exposures'])
              == (seed,60,24,240,5400), 'Stage 1 settings or budget differs')
    check([r['frames'] for r in read(directory/'train_order.json')] == orders
          and sha256_file(Path(stage['trained_checkpoint'])) == stage['new_checkpoint_sha256']
          and sha256_file(directory/'stage1'/Path(stage['trained_checkpoint']).name) == stage['new_checkpoint_sha256'],
          'Stage 1 actual inputs or final weights changed')
    grads = stage['gradients_from_each_supervised_loss']
    check(set(grads) == {'spectrum','enstrophy'} and all(math.isfinite(row[k]) and row[k] > 0 for row in grads.values()
          for k in ('encoder_stem_grad_norm','probe_head_grad_norm')), 'latent supervision gradient missing')
    current = design['source_sha256']['scripts/train_matched_stage1.py']
    check(cfg['script_sha256'] == current or (seed == 42 and cfg['script_sha256'] == G17_TRAINER_SHA256),
          'unrecognized Stage 1 implementation')
    return {'source_hashes':{'initializer_sha256':cfg['script_sha256'],'template_sha256':design['template_sha256']},
            'initialization':design['initialization'][str(seed)]}


def verify_weights(directory, arm, seed, design, sources, orders):
    identity, inputs, budget = sources
    preflight = check_stage1(directory,arm,seed,design,identity,orders)
    first = verify_stage1(directory,arm,{**design['stage1'],'seed':seed},24,identity,orders,preflight)
    fm = verify_fm(directory,design['train_split_sha256'],inputs,budget,design['stage2'],first)
    record = read(directory/'dynamics/training_summary.json')
    check(record['clip_weights_sha256'] == CLIP_SHA256
          and {k:v for k,v in record['metadata'].items() if k not in FM_ARM_BINDINGS} == design['fixed_fm_metadata']
          and record['script_sha256'] == design['source_sha256']['scripts/train_matched_dynamics.py'],
          'temporal or frozen CLIP implementation differs from G17')
    manifest = read(directory/'cache/cache_manifest.json')
    check(all(Path(k).name == k and sha256_file(directory/'cache'/k) == v for k,v in manifest['shards_sha256'].items()),
          'cache shard changed')
    return {'stage1':first,'stage2':fm,'fm_initial_sha256':record['initial_state_sha256'],
            'stage1_order_sha256':sha256_json(orders),'fm_schedule_sha256':record['batch_schedule_sha256'],
            'cache_manifest_sha256':sha256_file(directory/'cache/cache_manifest.json')}


def extract_scores(row):
    raw = {'reconstruction':row['same_frame_reconstruction'],'h10':row['h10_forecast']}
    persistence = {'h10':row['h10_persistence']}
    for lead in (20,45):
        value = row['long_rollout']['lead_scores'][str(lead)]
        raw[f'h{lead}'],persistence[f'h{lead}'] = value['forecast'],value['persistence']
    raw = {group:{m:values[m] for m in METRICS} for group,values in raw.items()}
    persistence = {group:{m:values[m] for m in METRICS} for group,values in persistence.items()}
    check(all(math.isfinite(v) and v >= 0 for block in (raw,persistence)
              for values in block.values() for v in values.values()),'nonfinite physical metric')
    delta,relative = {},{}
    for group,base in persistence.items():
        delta[group] = {m:raw[group][m]-v for m,v in base.items()}
        relative[group] = {m:raw[group][m]/v-1 if v else None for m,v in base.items()}
    return {'raw':raw,'persistence':persistence,'forecast_minus_persistence':delta,'relative_change':relative}


def verify_development(directory, anchor, weights, design):
    path = directory/'development/verification.json'
    d = read(path)
    h = d['hashes']
    expected = {'stage1_checkpoint_sha256':weights['stage1']['checkpoint_sha256'],'codec_sha256':weights['stage1']['frozen_codec_sha256'],
                'forecaster_sha256':weights['stage2']['checkpoint_sha256'],'cache_manifest_sha256':weights['cache_manifest_sha256'],
                'independent_probe_sha256':sha256_file(directory/'development/independent_probe.pt'),
                'stage1_evidence_sha256':sha256_file(directory/'stage1_evidence.json'),
                'dynamics_summary_sha256':sha256_file(directory/'dynamics/training_summary.json'),
                'source_split_sha256':design['train_split_sha256'],
                'evaluation_script_sha256':design['source_sha256']['scripts/evaluate_matched_stage1.py'],
                'development_metrics_script_sha256':design['source_sha256']['scripts/check_candidate_development.py']}
    check(all(h[k] == v for k,v in expected.items()) and d['arm'] == directory.name and not d.get('wall_comparison')
          and d['blind_trajectory_used'] is False and d['sampling'] == anchor['sampling']
          and d['frozen_probe']['codec_sha256'] == h['codec_sha256'] and d['frozen_probe']['training_frames'] == 100
          and set(d['frozen_probe']['training_cases']) == set(TRAIN_CASES)
          and set(d['development']) == set(DEV_CASES), 'development outputs, weights or common sampling differ')
    check(set(d['raw_cache_encoding']) == set(anchor['raw_cache_encoding']) and
          all(r['frames'] == 50 and r['source_sha256'] == anchor['raw_cache_encoding'][k]['source_sha256']
              for k,r in d['raw_cache_encoding'].items()),'development cache source differs')
    cases = {}
    for case,row in d['development'].items():
        base = anchor['development'][case]
        check(all(row[k] == base[k] for k in ('ancestor','source_sha256','frame_count','fluid_cells_per_frame',
                  'first_shell_cells_per_frame','h10_persistence')) and history_signature(row) == history_signature(base)
              and row['long_rollout']['target_steps'] == base['long_rollout']['target_steps'],
              'development origin, CFD masks or physical target changed')
        for lead in (20,45):
            check(row['long_rollout']['lead_scores'][str(lead)]['persistence']
                  == base['long_rollout']['lead_scores'][str(lead)]['persistence'],'secondary persistence baseline changed')
        for m in METRICS:
            observed = [o['leads'][-1]['forecast'][m] for o in row['origins']]
            check(len(observed)==3 and math.isclose(math.sqrt(sum(v*v for v in observed)/3),row['h10_forecast'][m],
                                                   rel_tol=1e-10,abs_tol=1e-12),'H10 differs from observed origins')
        cases[case]=extract_scores(row)
    return cases


def ranges(per_seed):
    output = {}
    for case in DEV_CASES:
        output[case] = {}
        for arm in ARMS:
            first = per_seed['42']['cases'][case][arm]
            output[case][arm] = {}
            for block,points in first.items():
                by_endpoint = {}
                for endpoint,metrics in points.items():
                    by_metric = {}
                    for metric in metrics:
                        values = [per_seed[str(seed)]['cases'][case][arm][block][endpoint][metric] for seed in SEEDS]
                        by_metric[metric] = None if any(v is None for v in values) else {'min':min(values),'max':max(values)}
                    by_endpoint[endpoint] = by_metric
                output[case][arm][block] = by_endpoint
    return output


def g21_ready(root):
    g21 = root/'g21_stage2_horizon_noise'
    path = g21/'execution/status.json'
    if not path.is_file():
        return False
    info = read(path)
    try:
        proc = Path(f"/proc/{int(info['pid'])}/stat").read_text().rsplit(')',1)[1].split()[0]
    except (FileNotFoundError,ProcessLookupError):
        return False
    if proc == 'Z' or info['stage'] in ('failed','complete'):
        return False
    if info['stage'] != 'waiting_for_inputs':
        return True
    locations = read_source_paths(g21)
    return (g21/'sources/upstream_sha256.json').is_file() and (
        (g21/'data/manifest.json').is_file() or all(path.is_file() and path.stat().st_size == size for path,size in locations))


def read_source_paths(g21):
    raw = g21.parent.parent/'datasets/world_model'
    return [(raw/'re300k_wm_full_trajectory.h5',24191679847),(raw/'re3m_wm_full_trajectory.h5',38781127628)]


class YieldToG21(Exception):
    pass


def launch(root, run, directory, seed, stage, script, flags, fd):
    event = {'seed':seed,'arm':directory.name,'stage':stage,'log':str(directory/(stage+'.log'))}
    if g21_ready(root):
        write(run/'status.json',{**event,'status':'yield_to_g21'})
        raise YieldToG21
    env = {**os.environ,'PYTHONPATH':os.pathsep.join(str(REPO/p) for p in ('src','scripts')),
           'OMP_NUM_THREADS':'16','MKL_NUM_THREADS':'16','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'}
    with (directory/(stage+'.log')).open('a') as log:
        with subprocess.Popen([sys.executable,'-u',str(REPO/'scripts'/script),*map(str,flags)],
                              cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,)) as child:
            write(run/'status.json',{**event,'status':'running','child_pid':child.pid})
            while child.poll() is None:
                if g21_ready(root):
                    child.terminate()
                    child.wait()
                    write(run/'status.json',{**event,'status':'yield_to_g21'})
                    raise YieldToG21
                sleep(2)
            if child.returncode:
                raise RuntimeError(f'{stage} failed for seed {seed} {directory.name}; see {event["log"]}')


def execute(root, run, design, fd):
    sources = raw_sources(root,design)
    anchor = read(root/G17/'gn_a/development/verification.json')
    reference = read(root/G17/'comparison.json')
    clip = root/'g15_architecture_pipeline/candidates/clip/ViT-B-32.pt'
    check(sha256_file(clip) == CLIP_SHA256,'frozen CLIP differs')
    per_seed = {}
    for seed in SEEDS:
        orders = expected_frame_orders(sources[0]['splits']['train'],60,seed)
        cases = {c:{} for c in DEV_CASES}
        evidence = {}
        for arm in ARMS:
            d = arm_path(root,seed,arm)
            d.mkdir(parents=True,exist_ok=True)
            args = ['--archive-root',root,'--arm-dir',d,'--clip-weights',clip]
            if not (d/'stage1_evidence.json').is_file():
                check(seed!=42,'G17 reference Stage 1 missing')
                flags = ['--archive-root',root,'--output',d,'--arm',arm,'--seed',seed,'--epochs',60,'--batch-size',24]
                if (d/'stage1_protocol.json').is_file():
                    flags.append('--resume')
                launch(root,run,d,seed,'stage1','train_matched_stage1.py',flags,fd)
            check_stage1(d,arm,seed,design,sources[0],orders)
            if not (d/'dynamics/training_summary.json').is_file():
                check(seed!=42,'G17 frozen FM missing')
                launch(root,run,d,seed,'dynamics','train_matched_dynamics.py',[*args,'--epochs',6],fd)
            weights = verify_weights(d,arm,seed,design,sources,orders)
            if not (d/'development/verification.json').is_file():
                check(seed!=42,'G17 development evidence missing')
                launch(root,run,d,seed,'development','evaluate_matched_stage1.py',args,fd)
            measured = verify_development(d,anchor,weights,design)
            for case in DEV_CASES:
                cases[case][arm] = measured[case]
                if seed == 42:
                    for metric in METRICS:
                        old = reference['cases'][case][metric]
                        check(measured[case]['raw']['h10'][metric] == old['h10'][arm] and
                              measured[case]['raw']['reconstruction'][metric] == old['reconstruction'][arm],
                              'historical seed differs from locked G17 comparison')
            evidence[arm] = {**weights,'directory':str(d),'development_sha256':sha256_file(d/'development/verification.json')}
        verify_equal_training(arm_path(root,seed,'gn_a').parent)
        per_seed[str(seed)] = {'cases':cases,'evidence':evidence}
        if seed != 42:
            register(run/f'seed_{seed}'/'comparison.json',per_seed[str(seed)])
    for key in ('fm_initial_sha256','fm_schedule_sha256'):
        check(len({arm[key] for record in per_seed.values() for arm in record['evidence'].values()})==1,
              'temporal initialization or sample ordering changed across Stage 1 seeds')
    for stage in ('stage1','stage2'):
        check(len({arm[stage]['tensor_sha256'] for record in per_seed.values() for arm in record['evidence'].values()})==12,
              'unexpected shared model tensors across different arms/seeds')
    result = {'format':'flow3d.g25.stage1_seed_repeats.v1','seeds':list(SEEDS),'study_sha256':sha256_file(run/'study_design.json'),
              'per_seed':per_seed,'ranges':ranges(per_seed),'interpretation':design['interpretation'],'blind_used':False}
    register(run/'development.json',result)
    write(run/'status.json',{'status':'complete','development_sha256':sha256_file(run/'development.json')})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run'))
    p.add_argument('--archive-root',type=Path,default=Path(os.environ.get('FLOW3D_ARCHIVE_ROOT', Path(__file__).resolve().parents[1] / 'artifacts/model')))
    args=p.parse_args(argv)
    torch.set_num_threads(2)
    root=args.archive_root.resolve()
    run=root/G25
    run.mkdir(exist_ok=True)
    with (run/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        design=registration(root)
        path=run/'study_design.json'
        if args.action=='prepare':
            register(path,design)
            print(path)
            return 0
        check(path.is_file() and read(path)==design,'registered G25 experiment differs')
        try:
            execute(root,run,design,lock.fileno())
        except YieldToG21:
            return 75
        except Exception as exc:
            previous=read(run/'status.json') if (run/'status.json').is_file() else {}
            write(run/'status.json',{**previous,'status':'failed','error':str(exc)})
            raise
        return 0


if __name__=='__main__':
    raise SystemExit(main())
