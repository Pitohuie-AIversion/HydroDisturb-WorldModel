"""Compare extended Re200k Stage 1 time coverage against the three matched tail-only codecs."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import fcntl
import math
from pathlib import Path

import torch

from scripts.g27_stage1_training import ARM, PREFIX, configuration, protocol, schedule, train
from flow3d.training.artifact import build_stage1_contract
from scripts.run_architecture_probe_pipeline import DEV_CASES, read, write
from scripts.run_g25_stage1_seed_repeats import (G17, G17_RESULT, G25, REPO, SEEDS, YieldToG21, arm_path,
    check, launch, raw_sources, verify_development, verify_weights)
from scripts.run_matched_architecture import METRICS
from stage1.io.checkpoint import sha256_file, sha256_json
from scripts.train_g22_mode_res import register
from scripts.train_matched_stage1 import initial_model
from scripts.verify_matched_head_budget import expected_frame_orders, verify_fm, verify_stage1_weights

G27 = 'g27_stage1_temporal_coverage'
G25_STUDY = 'de57f25328385dc03f8c3aed1bdc1e35ba4992396196b1330b36a145c9e6e021'
AUDIT = 'c20fa5d940244569fa0175b39bffbf1e811b96acd713cdd1e29cab92964d2cad'
RAW_CONTROLS = '545c5a7b31699029d9d0518819b0c760063e44bd96c8ce7c951c3100605f03a8'
PREFIX_SHA = 'c0b7c294ab3b928ed8f5cea82f3dd4e218b5d085f09e8853cddc758951737845'
SOURCE_FILES = ('scripts/run_g27_temporal_coverage.py','scripts/g27_stage1_training.py','scripts/g27_raw_baselines.py',
                'scripts/run_architecture_probe_pipeline.py','src/flow3d/training/artifact.py','src/flow3d/data/dataset.py')
POINTS = ('h10','h45')


def sources(root):
    run = root/G27
    data = run/'data'
    identity_path = data/'stage1_identity.json'
    plan_path = data/'downstream_split.json'
    identity, plan, receipt = read(identity_path),read(plan_path),read(data/'receipt.json')
    old = read(root/'g9_stage1_stage2_continuation/stage1/run/training_summary.json')['split_identity']
    parent_plan = read(root/'g2_tenstep_v1/data/split_manifest.json')
    tail = old['splits']['train']
    expected = {**old['splits'],'train':[*tail,*[[PREFIX,Path(PREFIX).stem,s] for s in range(1,627)]]}
    check(sha256_file(run/'source_audit.json')==receipt['source_audit_sha256']==AUDIT
          and receipt['format']=='flow3d.g27.data.v1' and receipt['prefix_sha256']==identity['files'][PREFIX]==PREFIX_SHA
          and identity['files']=={**old['files'],PREFIX:receipt['prefix_sha256']}
          and identity['splits']==expected and len(tail)==90 and len(old['splits']['val'])==18,
          'dataset differs from qualified prefix, original folds, or other Stage 1 ancestors')
    check(receipt['stage1_identity_sha256']==sha256_json(identity)==plan['stage1_split_identity_sha256']
          and receipt['stage1_identity_file_sha256']==sha256_file(identity_path)
          and receipt['downstream_split_sha256']==sha256_file(plan_path)
          and plan['stage1_files']==identity['files'] and receipt['g0_audit_sha256']==sha256_file(data/'g0_audit.json')
          and all(sha256_file(data/'stage1'/name)==digest for name,digest in receipt['stage1_admission_sha256'].items()),
          'expanded data package identity, downstream plan or sidecar changed')
    check(all(plan[key]==parent_plan[key] for key in ('splits','trajectories','dataset_dir','stage1_ancestor_ids','admission_sha256'))
          and sha256_json(old)==parent_plan['stage1_split_identity_sha256']
          and parent_plan['stage1_split_identity_sha256']!=plan['stage1_split_identity_sha256'],
          'expanded study must preserve downstream assignments and issue a new upstream split identity')
    contract = build_stage1_contract(configuration(run/'seed_42'/ARM,42,identity),identity,data/'stage1')
    check(contract==read(data/'stage1_contract.json') and sha256_json(contract)==receipt['contract_sha256']
          and receipt['stage1_solver_count']==3 and receipt['prefix_stationary_certified'] is False
          and receipt['prefix_native_steps']==[1,626] and receipt['stage1_training_rows_inherited']==90,
          'expanded codec contract or source qualification differs')
    return old,identity,receipt


def legacy_inputs(run):
    """The locked FM and scorer locate inputs relative to archive-root. Map just their data paths."""
    view = run/'input_paths'
    for alias,target in (('g1_ab_plateau_20261123/data','data/stage1'),
                         ('g2_tenstep_v1/data/split_manifest.json','data/downstream_split.json'),
                         ('g2_tenstep_v1/data/g0_audit.json','data/g0_audit.json')):
        path = view/alias
        target = run/target
        check(target.exists(),'G27 input view target missing')
        if not path.is_symlink():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.symlink_to(target,target_is_directory=target.is_dir())
        check(path.resolve()==target.resolve(),'existing G27 input alias differs from the expanded registration')
    return view


def registration(root):
    run = root/G27
    old,identity,receipt = sources(root)
    ref_path = root/G25/'study_design.json'
    check(sha256_file(ref_path)==G25_STUDY and sha256_file(root/G17/'comparison.json')==G17_RESULT
          and sha256_file(run/'raw_baselines.json')==RAW_CONTROLS, 'tail references or native raw baselines changed')
    ref = read(ref_path)
    check(all(sha256_file(REPO/name)==digest for name,digest in ref['source_sha256'].items()),
          'G17/G25 locked source code changed')
    init = {}
    schedules = {}
    for seed in SEEDS:
        d = run/f'seed_{seed}'/ARM
        net, init[str(seed)] = initial_model(configuration(d,seed,identity),seed)
        del net
        check(init[str(seed)]==ref['initialization'][str(seed)][ARM],'different initialization from original arm')
        orders = schedule(old['splits']['train'],seed)
        counts = Counter(row[2] for epoch in orders for row in epoch if row[0]==PREFIX)
        schedules[str(seed)] = {'path':f'schedule_seed_{seed}.json','frames_sha256':sha256_json(orders),'baseline_frames_sha256':
            sha256_json(expected_frame_orders(old['splits']['train'],60,seed)),
            'new_native_steps_seen_once':sum(v==1 for v in counts.values()),
            'new_native_steps_seen_twice':sum(v==2 for v in counts.values())}
    return {'format':'flow3d.g27.stage1_temporal_coverage_design.v1','arm':ARM,'seeds':list(SEEDS),
        'design_sha256':ref['design_sha256'],'reference_study_sha256':G25_STUDY,'g17_comparison_sha256':G17_RESULT,
        'source_audit_sha256':AUDIT,'data_receipt_sha256':sha256_file(run/'data/receipt.json'),
        'stage1_split_sha256':receipt['stage1_identity_sha256'],'downstream_split_sha256':receipt['downstream_split_sha256'],
        'raw_baselines_sha256':RAW_CONTROLS,'source_sha256':{n:sha256_file(REPO/n) for n in SOURCE_FILES},
        'reference_source_sha256':ref['source_sha256'],'initialization':init,'schedules':schedules,
        'study_arm':'Affine-free RMSNorm, pure curl Head-B, joint enstrophy and spectrum probe. One expanded arm per seed.',
        'stage1':{'eligible_train_frames':716,'validation_frames':18,'slots_per_ancestor':30,'slots_per_epoch':90,
           'epochs':60,'exposures':5400,'updates':240,'batch':24,'amp':'bf16','cpu_threads':16,'loader_workers':0,
           're200k_new_per_epoch':15,'re200k_original_per_epoch':15,'expanded_sampling':
           'Keep original slot permutations; alternate parity of original native index each epoch. Split 1..626 into 15 contiguous strata, permute each with private torch generator seed 27, visit one per stratum per epoch cyclically.'},
        'stage2':ref['stage2'],'clip_sha256':ref['clip_sha256'],'development_cases':list(DEV_CASES),
        'endpoints':{'h10':{'history':4,'starts':[0,14,28],'aggregation':'pooled RMSE'},
                     'h45':{'history':4,'starts':[0],'aggregation':'single origin'}},
        'scores':list(METRICS),'reference':'Existing G17 seed42 and G25 seed43/44 rms_b development verification',
        'report':'Paired expanded minus tail in native SI, scores relative to persistence and raw SI linear at each endpoint.',
        'interpretation':'One intervention combines earlier transient and later time coverage within the original Re200k ancestor. '
                         'Three training seeds share CFD and the two public development trajectories. Steady shedding is uncertified.',
        'blind_used':False}


def training_evidence(directory,run,seed,study,identity,orders):
    check(read(directory/'stage1_protocol.json')==protocol(directory,run,seed,study,identity),'Stage 1 registration mismatch')
    stage = read(directory/'stage1_evidence.json')
    summary = read(directory/'stage1/training_summary.json')
    cfg = configuration(directory,seed,identity)
    expected_orders = [{'epoch':i,'updates':4,'frames':frames} for i,frames in enumerate(orders,1)]
    check(read(directory/'train_order.json')==expected_orders and sha256_json(orders)==stage['train_order_sha256']
          ==study['schedules'][str(seed)]['frames_sha256'] and sha256_file(directory/'train_order.json')==stage['train_order_file_sha256']
          and stage['train_ancestor_ids']==read(run/'data/downstream_split.json')['stage1_ancestor_ids']
          and stage['train_files']==identity['files'] and stage['initialization']==study['initialization'][str(seed)]
          and stage['study_sha256']==sha256_file(run/'study_design.json') and stage['split_sha256']==sha256_json(identity)
          and (stage['head'],stage['latent_norm'],stage['seed'],stage['optimizer_updates'],stage['sample_exposures'],
               stage['global_batch'],stage['epochs'],stage['slots_per_epoch'])==('head_b','affine_free_rmsnorm',seed,240,5400,24,60,90),
          'observed Stage 1 sources, initialization, frame order or optimization budget differs')
    grads = stage['gradients_from_each_supervised_loss']
    history = summary['history']
    check(summary['config']==cfg and summary['split_identity']==identity
          and [r['global_step'] for r in history]==list(range(4,241,4)) and [r['epoch'] for r in history if 'val_loss' in r]==[60]
          and history[-1]['stop_reason']=='MAX_EPOCHS' and history[-1]['val_loss']==summary['best_val_loss']
          and set(grads)=={'spectrum','enstrophy'} and all(math.isfinite(x[k]) and x[k]>0 for x in grads.values()
                for k in ('probe_head_grad_norm','encoder_stem_grad_norm'))
          and sha256_file(Path(stage['trained_checkpoint']))==stage['new_checkpoint_sha256'],
          'actual Stage 1 final epoch, selection, latent probe gradients or checkpoint mismatch')
    return cfg,stage,history


def paired(tail,expanded,controls):
    raw = {arm:{p:result['raw'][p] for p in POINTS} for arm,result in (('tail',tail),('expanded',expanded))}
    diffs,relative,by_control = {},{},{}
    for p in POINTS:
        diffs[p],relative[p],by_control[p] = {},{},{}
        for m in METRICS:
            old,new = raw['tail'][p][m],raw['expanded'][p][m]
            diffs[p][m] = new-old
            relative[p][m] = new/old-1 if old else None
            for result in (tail,expanded):
                check(math.isclose(result['persistence'][p][m],controls[p]['persistence'][m],rel_tol=2e-6,abs_tol=1e-10),
                      'development persistence baseline does not reproduce paired raw CFD')
        for baseline,values in controls[p].items():
            by_control[p][baseline] = {arm:{m:r[p][m]-values[m] for m in METRICS} for arm,r in raw.items()}
    reconstruction = {arm:scores['raw']['reconstruction'] for arm,scores in (('tail',tail),('expanded',expanded))}
    reconstruction['expanded_minus_tail'] = {m:reconstruction['expanded'][m]-reconstruction['tail'][m] for m in METRICS}
    return {**raw,'same_frame_reconstruction':reconstruction,'expanded_minus_tail':diffs,'expanded_relative_to_tail':relative,'raw_baselines':controls,
            'error_minus_raw_baseline':by_control}


def execute(root,run,study,fd):
    old,identity,_ = sources(root)
    view = legacy_inputs(run)
    design = read(root/G25/'study_design.json')
    g25 = read(root/G25/'development.json')
    check(g25['study_sha256']==G25_STUDY and not g25['blind_used'],'G25 references incomplete')
    ref_sources = raw_sources(root,design)
    check(ref_sources[0]==old,'original reference sources changed')
    _,inputs,budget = ref_sources
    dev_design = {**design,'train_split_sha256':study['downstream_split_sha256']}
    anchor = read(root/G17/'gn_a/development/verification.json')
    clip = root/'g15_architecture_pipeline/candidates/clip/ViT-B-32.pt'
    check(sha256_file(clip)==study['clip_sha256'],'CLIP weights differ')
    controls = read(run/'raw_baselines.json')['cases']
    per_seed = {}
    for seed in SEEDS:
        s = str(seed)
        directory = run/f'seed_{seed}'/ARM
        directory.mkdir(parents=True,exist_ok=True)
        reference = arm_path(root,seed,ARM)
        old_order = expected_frame_orders(old['splits']['train'],60,seed)
        old_weights = verify_weights(reference,ARM,seed,design,ref_sources,old_order)
        ref_record = g25['per_seed'][s]['evidence'][ARM]
        check(all(ref_record[k]==v for k,v in old_weights.items())
              and ref_record['development_sha256']==sha256_file(reference/'development/verification.json')
              and old_weights['stage1_order_sha256']==study['schedules'][s]['baseline_frames_sha256'],
              'tail reference differs from the G25 verified tensor, schedule or scores')
        old_scores = verify_development(reference,anchor,old_weights,design)
        orders = schedule(old['splits']['train'],seed)
        check(read(run/study['schedules'][s]['path'])==orders,'published native optimizer slots changed')
        if not (directory/'stage1_evidence.json').exists():
            launch(root,run,directory,seed,'stage1','run_g27_temporal_coverage.py',
                   ['stage1','--archive-root',root,'--seed',seed],fd)
        cfg,stage,history = training_evidence(directory,run,seed,study,identity,orders)
        args = ['--archive-root',view,'--arm-dir',directory,'--clip-weights',clip]
        if not (directory/'dynamics/training_summary.json').exists():
            launch(root,run,directory,seed,'dynamics','train_matched_dynamics.py',args,fd)
        first = verify_stage1_weights(directory,ARM,stage,cfg,240,history)
        fm = verify_fm(directory,study['downstream_split_sha256'],inputs,budget,study['stage2'],first)
        cache = read(directory/'cache/cache_manifest.json')
        fm_summary = read(directory/'dynamics/training_summary.json')
        check(all(sha256_file(directory/'cache'/name)==digest and Path(name).name==name for name,digest in cache['shards_sha256'].items())
              and fm_summary['clip_weights_sha256']==study['clip_sha256']
              and fm_summary['initial_state_sha256']==old_weights['fm_initial_sha256']
              and fm_summary['batch_schedule_sha256']==old_weights['fm_schedule_sha256']
              and fm_summary['script_sha256']==study['reference_source_sha256']['scripts/train_matched_dynamics.py']
              and fm['training_input_sha256']==old_weights['stage2']['training_input_sha256']
              and all(fm_summary['metadata'][k]==v for k,v in design['fixed_fm_metadata'].items() if k!='downstream_split_sha256'),
              'G27 cached cohort, frozen CLIP, initialization or training schedule differs from registration')
        weights = {'stage1':first,'stage2':fm,'cache_manifest_sha256':sha256_file(directory/'cache/cache_manifest.json'),
                   'study_sha256':sha256_file(run/'study_design.json'),'fm_schedule_sha256':fm_summary['batch_schedule_sha256'],
                   'fm_initial_sha256':fm_summary['initial_state_sha256'],'observed_stage1_order_sha256':stage['train_order_sha256']}
        if not (directory/'development/verification.json').exists():
            launch(root,run,directory,seed,'development','evaluate_matched_stage1.py',args,fd)
        expanded_scores = verify_development(directory,anchor,weights,dev_design)
        cases = {c:paired(old_scores[c],expanded_scores[c],controls[c]) for c in DEV_CASES}
        for case in DEV_CASES:
            check(g25['per_seed'][s]['cases'][case][ARM]==old_scores[case], 'historical native H10 or H45 changed')
        per_seed[s] = {'cases':cases,'evidence':{'tail':ref_record,'expanded':{**weights,'directory':str(directory),
                      'development_sha256':sha256_file(directory/'development/verification.json')}}}
        register(directory.parent/'comparison.json',per_seed[s])
    result = {'format':'flow3d.g27.temporal_coverage.v1','seeds':list(SEEDS),'per_seed':per_seed,
              'study_sha256':sha256_file(run/'study_design.json'),'g25_development_sha256':sha256_file(root/G25/'development.json'),
              'raw_baselines_sha256':RAW_CONTROLS,'interpretation':study['interpretation'],'blind_used':False}
    register(run/'development.json',result)
    write(run/'status.json',{'status':'complete','development_sha256':sha256_file(run/'development.json')})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','stage1'))
    p.add_argument('--archive-root',type=Path,default=Path(__import__('os').environ.get('FLOW3D_ARCHIVE_ROOT', Path(__file__).resolve().parents[1] / 'artifacts/model')))
    p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args(argv)
    torch.set_num_threads(2)
    root=args.archive_root.resolve()
    run=root/G27
    if args.action=='stage1':
        if args.seed is None:
            p.error('stage1 worker requires the registered seed')
        study=registration(root)
        check(read(run/'study_design.json')==study,'G27 worker does not match study')
        old,identity,_=sources(root)
        directory=run/f'seed_{args.seed}'/ARM
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/'.stage1.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            train(directory,run,args.seed,study,identity,schedule(old['splits']['train'],args.seed))
        return 0
    with (run/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study=registration(root)
        path=run/'study_design.json'
        if args.action=='prepare':
            legacy_inputs(run)
            old,_,_ = sources(root)
            for seed in SEEDS:
                register(run/study['schedules'][str(seed)]['path'], schedule(old['splits']['train'],seed))
            register(path,study)
            print(path,sha256_file(path),flush=True)
            return 0
        check(path.exists() and read(path)==study,'G27 registered study changed')
        try:
            execute(root,run,study,lock.fileno())
        except YieldToG21:
            return 75
        except Exception as exc:
            info=read(run/'status.json') if (run/'status.json').exists() else {}
            write(run/'status.json',{**info,'status':'failed','error':str(exc)})
            raise
    return 0


if __name__=='__main__':
    raise SystemExit(main())
