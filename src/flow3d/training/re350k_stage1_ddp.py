"""Train Stage 1 over the registered frame order on one or two GPUs."""

from contextlib import nullcontext
from functools import partial
import gc
import math

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.training.tensorboard import DEFAULT_STEP_INTERVAL, Stage1TensorBoard
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, CheckpointManager


class _RankFrames:
    def __init__(self, frames, orders, trainer, rank, world_size, per_gpu_batch_size):
        self.frames, self.orders, self.trainer, self.rank = frames, orders, trainer, rank
        self.world_size = world_size
        self.global_batch_size = world_size * per_gpu_batch_size
        self.generator = None
        self.sampler = None
        if not orders or not orders[0] or any(len(order) != len(orders[0]) for order in orders):
            raise ValueError("Expected equally sized registered frame orders")

    def __len__(self):
        return (len(self.orders[0]) + self.global_batch_size - 1) // self.global_batch_size

    def __iter__(self):
        order = self.orders[self.trainer.current_epoch - 1]
        if self.world_size == 1:
            for offset in range(0, len(order), self.global_batch_size):
                native_steps = order[offset:offset + self.global_batch_size]
                yield collate_flow3d_stage1([self.frames[step - 1] for step in native_steps], include_phys_field=False)
            return
        for offset in range(0, len(order), 2):
            is_tail = offset + 1 == len(order)
            # Both ranks enter the final collective, but only rank zero contributes its frame.
            native = order[offset if is_tail else offset + self.rank]
            batch = collate_flow3d_stage1([self.frames[native - 1]], include_phys_field=False)
            batch["_gradient_weight"] = (2.0 if self.rank == 0 else 0.0) if is_tail else 1.0
            yield batch


class _DistributedStage1(Flow3DStage1Trainer):
    def _forward_model(self, norm_field, geometry, b_stats, spacing_star, model=None):
        if model is None:
            return self.parallel(norm_field, geometry, b=b_stats, spacing_zyx=spacing_star)
        return super()._forward_model(norm_field, geometry, b_stats, spacing_star, model=model)

    def train_step(self, batch):
        self.gradient_weight = batch["_gradient_weight"]
        result = super().train_step(batch)
        names = ("total_loss", "loss_vel", "loss_press", "loss_aux")
        values = torch.tensor([getattr(result, name) for name in names], device=self.device)
        values.mul_(self.gradient_weight / 2)
        dist.all_reduce(values)
        for name, value in zip(names, values.tolist(), strict=True):
            setattr(result, name, value)
        if not math.isfinite(result.total_loss) or not math.isfinite(result.grad_norm):
            raise FloatingPointError(f"Nonfinite Stage 1 update {self.global_step}")
        return result

    def evaluate(self, val_loader, *, diagnostics=None):
        metrics = [super().evaluate(val_loader, diagnostics=diagnostics) if self.rank == 0 else None]
        dist.broadcast_object_list(metrics, src=0, device=self.device)
        return metrics[0]

    def _save_epoch(self, train_loader, record, is_best):
        if self.rank == 0:
            super()._save_epoch(train_loader, record, is_best)
        dist.barrier()


def _reduce_gradients(trainer, bucket):
    bucket.buffer().mul_(trainer.gradient_weight)
    return allreduce_hook(dist.group.WORLD, bucket)


def fit_stage1(ae, optimizer, train_frames, val_frames, orders, manifest, config, output, *,
               device, rank, world_size, per_gpu_batch_size=1, tensorboard_run_dir=None):
    if world_size not in (1, 2) or per_gpu_batch_size < 1 or (world_size == 2 and per_gpu_batch_size != 1):
        raise ValueError("Stage 1 supports one GPU with any positive batch size, or two GPUs with one frame per rank")
    contract = {
        "schema": "flow3d.stage1.re350k.dc_conv.ddp.v1", "codec": "dc_ae",
        "latent_shape": [256, 8, 12, 24], "split_sha256": config["training"]["split_sha256"],
        "source_sha256": manifest["source_sha256"], "normalizer_version": config["normalizer_version"],
    }
    manager = CheckpointManager(output / "checkpoints", "dc_ae_head_a_ddp", contract=contract)
    trainer_cls = _DistributedStage1 if world_size == 2 else Flow3DStage1Trainer
    trainer = trainer_cls(
        ae, config, optimizer=optimizer, checkpoint_manager=manager, device=device,
        num_gpus=1, amp=True, amp_dtype="bf16", clip_grad_norm=config["training"]["clip_grad_norm"],
        save_dir=output,
    )
    if world_size == 2:
        trainer.rank = rank
        trainer.gradient_weight = 1.0
        trainer.parallel = DistributedDataParallel(ae, device_ids=[device.index], broadcast_buffers=False)
        trainer.parallel.register_comm_hook(trainer, _reduce_gradients)
    train_loader = _RankFrames(train_frames, orders, trainer, rank, world_size, per_gpu_batch_size)
    val_loader = DataLoader(val_frames, batch_size=2, pin_memory=True,
                            collate_fn=partial(collate_flow3d_stage1, include_phys_field=True))
    run_name = "dc-ae-stage1-ddp" if world_size == 2 else "dc-ae-stage1"
    tensorboard = Stage1TensorBoard(
        output / "tensorboard", run_name, run_dir=tensorboard_run_dir,
        phase="stage1" if tensorboard_run_dir is not None else None,
    ) if rank == 0 else nullcontext()
    with tensorboard as tb:
        def log_step(step, metrics):
            if step == 1 or step % DEFAULT_STEP_INTERVAL == 0:
                tb.log_step(step, metrics)
                tb.writer.flush()
                print(f"Stage 1 update {step}/{len(train_loader) * len(orders)} loss={metrics.total_loss:.6g}",
                      flush=True)

        trainer.fit(
            train_loader, val_loader, epochs=len(orders), eval_interval=1,
            save_interval=config["training"].get("save_interval", DEFAULT_CHECKPOINT_INTERVAL),
            log_callback=tb.log_epoch if tb is not None else None,
            step_callback=log_step if tb is not None else None,
            diagnostic_interval=1 if tb is not None else 0,
            diagnostic_callback=tb.log_diagnostics if tb is not None else None,
        )
    if trainer.global_step != len(train_loader) * len(orders):
        raise RuntimeError("Stage 1 stopped before its registered budget")
    final = manager.save_dir / f"{manager.model_name}_epoch_{trainer.current_epoch:06d}_step_{trainer.global_step:09d}.pt"
    if world_size == 2:
        del trainer.parallel
    del train_loader, trainer
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    if world_size == 2:
        dist.barrier()
    return final
