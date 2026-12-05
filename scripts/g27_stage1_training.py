"""Stage 1 training of the registered G27 prefix arm on the G17 optimizer-slot schedule."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from collections import Counter
import math
from pathlib import Path
from time import monotonic

import torch
from torch.utils.data import DataLoader, Sampler

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.trainer import Flow3DStage1Trainer
from scripts.run_architecture_probe_pipeline import isolated_gradients, read, stage1_samples, write
from scripts.run_g25_stage1_seed_repeats import check
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g22_mode_res import register
from scripts.train_matched_stage1 import TEMPLATE, arm_config, initial_model
from scripts.verify_candidate_resume import model_state_sha256
from scripts.verify_matched_head_budget import expected_frame_orders

ARM = 'rms_b'
TAIL = 're200k_wm_50steps.h5'
PREFIX = 're200k_wm_prefix_1_626.h5'


def schedule(original, seed):
    baseline = expected_frame_orders(original, 60, seed)
    # Cover the full native range in 15 strata. Use the same prefix samples per epoch for all seeds.
    rng = torch.Generator().manual_seed(27)
    strata = []
    for group in torch.tensor_split(torch.arange(1, 627), 15):
        strata.append(group[torch.randperm(len(group), generator=rng)].tolist())
    orders = []
    for epoch, frame_order in enumerate(baseline):
        new_order = []
        for row in frame_order:
            slot = row[2] - 627
            if row[0] == TAIL and slot % 2 == epoch % 2:
                group = strata[(slot//2 + epoch) % len(strata)]
                new_order.append([PREFIX, Path(PREFIX).stem, group[epoch % len(group)]])
            else:
                new_order.append(row)
        orders.append(new_order)
    coverage = Counter(row[2] for frames in orders for row in frames if row[0] == PREFIX)
    retained = Counter(row[2] for frames in orders for row in frames if row[0] == TAIL)
    check(set(coverage) == set(range(1,627)) and set(coverage.values()) == {1,2}
          and sum(coverage.values()) == 900 and retained == Counter({s:30 for s in range(627,657)}),
          'unbalanced Re200k replacement schedule')
    for old, new in zip(baseline, orders, strict=True):
        check(len(new)==90 and sum(a!=b for a,b in zip(old,new,strict=True))==15
              and sum(x[0]==TAIL for x in new)==15 and sum(x[0]==PREFIX for x in new)==15
              and all(a==b or (a[0]==TAIL and b[0]==PREFIX) for a,b in zip(old,new,strict=True)),
              'non-prefix optimizer slot or frame budget changed')
    return orders


class ScheduledFrames(Sampler):
    def __init__(self, rows, orders, trainer):
        index = {tuple(row): i for i, row in enumerate(rows)}
        self.epochs = [[index[tuple(row)] for row in epoch] for epoch in orders]
        self.trainer = trainer

    def __iter__(self):
        epoch = self.trainer.current_epoch
        check(1 <= epoch <= len(self.epochs), 'unregistered training epoch')
        return iter(self.epochs[epoch-1])

    def __len__(self):
        return 90


def configuration(directory, seed, identity):
    cfg = arm_config(ARM,24,epochs=60,seed=seed)
    cfg['training'].update(eligible_files=sorted(identity['files']), split_sha256=sha256_json(identity),
                           save_dir=str(directory/'stage1'))
    return cfg


def protocol(directory, run, seed, study, identity):
    return {'format':'flow3d.g27.stage1.v1','arm':ARM,'config':configuration(directory,seed,identity),
            'stage1_template_sha256':sha256_file(TEMPLATE),'study_sha256':sha256_file(run/'study_design.json'),
            'script_sha256':sha256_file(Path(__file__)),'split_sha256':sha256_json(identity),
            'schedule_sha256':study['schedules'][str(seed)]['frames_sha256'],'final_epoch':60,
            'source':'matched random initialization; three Stage 1 solver ancestors; added same-ancestor prefix',
            'checkpoint_selection':'fixed epoch 60; Stage 1 internal validation only at the final epoch'}


def train(directory, run, seed, study, identity, orders):
    registration = protocol(directory,run,seed,study,identity)
    register(directory/'stage1_protocol.json',registration)
    cfg = registration['config']
    save_dir = directory/'stage1'
    torch.set_num_threads(16)
    torch.manual_seed(seed)
    model, initial = initial_model(cfg,seed)
    check(initial==study['initialization'][str(seed)],'prefix arm did not start from its tail comparator weights')
    # The same G17 reader preloads registered train/val frames and computes the per-frame SI normalizer.
    data = run/'data/stage1'
    samples = stage1_samples(data,identity)
    rows = identity['splits']['train']
    lookup = {(r[1],r[2]):r for r in rows}
    check(len(samples['train'])==len(lookup)==716 and len(samples['val'])==18,'incorrect Stage 1 source population')
    contract = build_stage1_contract(cfg,identity,data)
    manager = CheckpointManager(save_dir,model_name='dcae3d_'+ARM,contract=contract)
    trainer = Flow3DStage1Trainer(model,cfg,device='cuda:0',num_gpus=1,amp=True,amp_dtype='bf16',
                                  clip_grad_norm=cfg['training']['clip_grad_norm'],checkpoint_manager=manager,save_dir=save_dir)
    grads = isolated_gradients(model,samples['train'][0])
    consumed = []
    def collate(items):
        batch = collate_flow3d_stage1(items,include_phys_field=False)
        consumed.extend(lookup[(m['case_id'],m['step_index'])] for m in batch['meta'])
        return batch
    loader = DataLoader(samples['train'],sampler=ScheduledFrames(rows,orders,trainer),batch_size=24,pin_memory=True,
                        collate_fn=collate,generator=torch.Generator().manual_seed(seed))
    val = DataLoader(samples['val'],batch_size=24,pin_memory=True,collate_fn=collate_flow3d_stage1)
    saved = sorted(save_dir.glob(f'{manager.model_name}_epoch_??????_step_?????????.pt'))
    if saved:
        trainer.resume(saved[-1],loader)
    order_path = directory/'train_order.json'
    records = read(order_path) if order_path.exists() else []
    records = records[:trainer.current_epoch]
    expected = [{'epoch':i,'updates':4,'frames':frames} for i,frames in enumerate(orders,1)]
    check(records==expected[:trainer.current_epoch], 'resume checkpoint disagrees with actual consumed frame history')

    def check_step(step,metrics):
        check(all(math.isfinite(v) for v in (metrics.total_loss,metrics.grad_norm,metrics.probe_enstrophy_loss,
                                               metrics.probe_log_spectrum_loss)),f'nonfinite Stage 1 update {step}')
        if step % 4 == 0:
            record = {'epoch':trainer.current_epoch,'updates':4,'frames':consumed.copy()}
            check(step==trainer.current_epoch*4 and record==expected[trainer.current_epoch-1],
                  'observed optimizer inputs disagree with preregistered schedule')
            records.append(record)
            consumed.clear()
            write(order_path,records)

    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    history = trainer.fit(loader,val,epochs=60,eval_interval=60,save_interval=cfg['training']['save_interval'],
                          step_callback=check_step,log_callback=lambda r: print('epoch',r['epoch'],'step',r['global_step'],flush=True))
    check(records==expected and trainer.global_step==240 and [r['epoch'] for r in history if 'val_loss' in r]==[60],
          'incomplete Stage 1 budget')
    best = read(manager.best_pointer_path)
    checkpoint = manager.verify_checkpoint(save_dir/best['checkpoint'],best['sha256'],contract)
    final_sha = model_state_sha256(checkpoint['model_state_dict'])
    check(checkpoint['epoch']==60 and checkpoint['global_step']==240 and final_sha==model_state_sha256(model.state_dict())
          and final_sha!=initial['model_sha256'],'wrong final model')
    write(save_dir/'training_summary.json',{'config':cfg,'split_identity':identity,'history':history,'best_val_loss':trainer.best_val_loss})
    write(directory/'stage1_evidence.json',{
        'arm':ARM,'seed':seed,'head':cfg['head']['type'],'latent_norm':cfg['latent_norm']['type'],'initialization':initial,
        'gradients_from_each_supervised_loss':grads,'new_checkpoint_sha256':best['sha256'],'final_model_sha256':final_sha,
        'trained_checkpoint':str(save_dir/best['checkpoint']),'split_sha256':sha256_json(identity),
        'train_ancestor_ids':read(run/'data/downstream_split.json')['stage1_ancestor_ids'],'train_files':identity['files'],
        'study_sha256':registration['study_sha256'],'train_frames':716,'slots_per_epoch':90,'validation_frames':18,
        'epochs':60,'global_batch':24,'optimizer_updates':240,'sample_exposures':5400,'train_order_sha256':sha256_json(orders),
        'train_order_file_sha256':sha256_file(order_path),'fit_seconds_this_invocation':monotonic()-start,
        'epoch_train_seconds':sum(r['epoch_time_s'] for r in history),'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'final_metrics':history[-1],'training_config':cfg['training'],'runtime':cfg['runtime'],'loss':cfg['loss'],
        'probe':cfg['probe'],'head_config':cfg['head']})
