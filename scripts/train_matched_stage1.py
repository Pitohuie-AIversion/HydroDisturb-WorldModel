"""Train one arm of the registered V1.3.2 Stage 1 normalization/readout comparison."""
import argparse
from copy import deepcopy
import fcntl
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Sampler

from flow3d.data.dataset import collate_flow3d_stage1
from flow3d.data.schema import load_yaml_or_json_config
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.training.artifact import build_stage1_contract
from flow3d.training.trainer import Flow3DStage1Trainer
from stage1.io.checkpoint import DEFAULT_CHECKPOINT_INTERVAL, CheckpointManager, sha256_file, sha256_json
from run_architecture_probe_pipeline import isolated_gradients, read, stage1_samples, write
from verify_candidate_resume import model_state_sha256


TEMPLATE = Path(__file__).resolve().parents[1] / "configs/flow3d/stage1.blackwell.yaml"
ARMS = {
    "gn_a": ("group_norm", "head_a"), "rms_a": ("affine_free_rmsnorm", "head_a"),
    "gn_b": ("group_norm", "head_b"), "rms_b": ("affine_free_rmsnorm", "head_b"),
}
SUPPORTED_ARMS = {**ARMS, "rms_b_expanded": ARMS["rms_b"]}
G17_TRAINER_SHA256 = "0008cb762b046aa02084c967d857dbe0fd6d4370b9ac91c1e256ed7e3eadf2ab"
PREVIOUS_MATCHED_TRAINER_SHA256 = "a1c0cc52d89a51acc4097ed97980e9455333082095bc37269ac4cff129163875"
PREVIOUS_BLACKWELL_TEMPLATE_SHA256 = "4916eba69ac3e59b65f28d8567b58802d494d06e6cfc73a351344ffaa95c7e6a"
STAGE1_FILES = {"re1m_wm_50steps.h5", "re200k_wm_50steps.h5", "re350k_wm_50steps.h5"}


def arm_config(arm, batch_size, *, epochs=60, seed=42, save_interval=DEFAULT_CHECKPOINT_INTERVAL):
    if min(batch_size, epochs) < 1:
        raise ValueError("positive batch size and epoch budget required")
    cfg = load_yaml_or_json_config(TEMPLATE)
    norm, head = SUPPORTED_ARMS[arm]
    expanded = arm == "rms_b_expanded"
    cfg["latent_norm"]["type"] = norm
    cfg["head"].update(type=head, use_potential_branch=expanded, separate_mean_potential=expanded,
                       helmholtz_projection=False)
    cfg["probe"].update(enabled=True, loss_weight=.01)
    for term in cfg["loss"]:
        cfg["loss"][term] = 1. if term in ("reconstruction_weight", "pressure_weight") else 0.
    cfg["runtime"].update(per_gpu_batch_size=batch_size, num_gpus=1, num_workers=0, cpu_threads=16)
    cfg["training"].update(seed=seed, batch_size=batch_size, max_epochs=epochs, amp=True, amp_dtype="bf16",
                           min_epochs=epochs, scheduler="constant", ema=False, learning_rate=2e-4,
                           betas=[.9, .95], weight_decay=1e-4, optimizer="AdamW",
                           eligible_files=sorted(STAGE1_FILES), eval_interval=epochs,
                           save_interval=save_interval)
    return cfg


def initial_model(cfg, seed=42):
    """Use the same seeded feature extractor, probe and four readout kernels for every arm."""
    anchor_cfg = deepcopy(cfg)
    anchor_cfg["latent_norm"]["type"] = "group_norm"
    anchor_cfg["head"]["type"] = "head_a"
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(seed)
        anchor = Flow3DStage1Autoencoder.from_config(anchor_cfg)
        model = Flow3DStage1Autoencoder.from_config(cfg)
        for name in ("encoder", "spatial_transformer", "decoder", "probe"):
            getattr(model, name).load_state_dict(getattr(anchor, name).state_dict())
        if cfg["latent_norm"]["type"] == "group_norm":
            model.latent_norm.load_state_dict(anchor.latent_norm.state_dict())
        elif list(model.latent_norm.parameters()):
            raise ValueError("RMSNorm must have no learned scale or bias")
        direct = anchor.head.proj
        if cfg["head"]["type"] == "head_a":
            model.head.proj.load_state_dict(direct.state_dict())
            kernels = model.head.proj.state_dict()
        else:
            for key in ("weight", "bias"):
                getattr(model.head.a_proj, key).copy_(getattr(direct, key)[:3])
                getattr(model.head.p_proj, key).copy_(getattr(direct, key)[3:])
            kernels = {key: torch.cat([getattr(model.head.a_proj, key), getattr(model.head.p_proj, key)])
                       for key in ("weight", "bias")}
            # Start the paired arms at the same function. Both additions are single
            # affine maps of decoder features, so their zero weights can receive a gradient.
            for branch in (model.head.phi_proj, model.head.mean_head):
                if branch is not None:
                    branch.weight.zero_()
                    branch.bias.zero_()
    shared = {k: v for k, v in model.state_dict().items() if not k.startswith(("head.", "latent_norm."))}
    hashes = {"backbone_and_probe_sha256": model_state_sha256(shared),
              "readout_kernels_sha256": model_state_sha256(kernels),
              "head_sha256": model_state_sha256(model.head.state_dict()),
              "model_sha256": model_state_sha256(model.state_dict())}
    return model, hashes


class EpochOrder(Sampler):
    """The permutation for an epoch depends only on its number, seed and sequence length."""

    def __init__(self, length, seed, trainer):
        self.length, self.seed, self.trainer = length, seed, trainer

    def indices(self, epoch):
        gen = torch.Generator().manual_seed(self.seed + epoch)
        return torch.randperm(self.length, generator=gen).tolist()

    def __iter__(self):
        return iter(self.indices(self.trainer.current_epoch))

    def __len__(self):
        return self.length


def archived_save_interval(registration, trainer_hashes=(G17_TRAINER_SHA256, PREVIOUS_MATCHED_TRAINER_SHA256)):
    """Return the original cadence only for registrations from the known older trainers."""
    if (registration.get("script_sha256") not in trainer_hashes
            or registration.get("stage1_template_sha256") != PREVIOUS_BLACKWELL_TEMPLATE_SHA256):
        return None
    training = registration["config"]["training"]
    interval = math.ceil(training["max_epochs"] / 4)
    return interval if interval > 0 and training["save_interval"] == interval else None


def check_resume_registration(saved, requested):
    """Validate the original run settings and preserve its trainer provenance on resume."""
    if saved == requested:
        return None
    # This revision only adds a separately named Head-B variant. Original G17 arms
    # retain exactly their configuration, initial weights, input schedule, and optimizer.
    if (saved["arm"] in ARMS and saved["script_sha256"] == G17_TRAINER_SHA256
            and saved == {**requested, "script_sha256": G17_TRAINER_SHA256}):
        return {"registered_script_sha256": G17_TRAINER_SHA256, "resume_script_sha256": requested["script_sha256"]}
    saved_interval = archived_save_interval(saved)
    if saved_interval is not None:
        previous = deepcopy(requested)
        previous["config"]["training"]["save_interval"] = saved_interval
        previous["stage1_template_sha256"] = PREVIOUS_BLACKWELL_TEMPLATE_SHA256
        previous["script_sha256"] = saved["script_sha256"]
        if saved == previous:
            return {"registered_script_sha256": saved["script_sha256"], "resume_script_sha256": requested["script_sha256"]}
    raise ValueError("existing registration requires identical settings and a compatible trainer")


def train(args, root, out):
    cfg = arm_config(args.arm, args.batch_size, epochs=args.epochs, seed=args.seed)
    data = root / "g1_ab_plateau_20261123/data"
    plan = read(root / "g2_tenstep_v1/data/split_manifest.json")
    identity = read(root / "g9_stage1_stage2_continuation/stage1/run/training_summary.json")["split_identity"]
    split_digest = sha256_json(identity)
    if (set(identity["files"]) != STAGE1_FILES or split_digest != plan["stage1_split_identity_sha256"]
            or identity["files"] != plan["stage1_files"]):
        raise ValueError("unexpected dedicated Stage 1 training split")
    run = out / "stage1"
    cfg["training"].update(split_sha256=split_digest, save_dir=str(run))
    protocol = {"format": "flow3d.matched-stage1.v1", "arm": args.arm, "config": cfg,
                "split_sha256": split_digest, "stage1_template_sha256": sha256_file(TEMPLATE),
                "script_sha256": sha256_file(Path(__file__)), "final_epoch": args.epochs,
                "source": "seeded random initialization, no pretrained weights",
                "checkpoint_selection": "fixed final epoch; original Stage 1 validation scored only then"}
    registration = out / "stage1_protocol.json"
    if registration.exists():
        if not args.resume:
            raise ValueError("existing registration requires --resume")
        registered = read(registration)
        transition = check_resume_registration(registered, protocol)
        if transition is not None:
            receipt = out / "stage1_resume_source.json"
            if receipt.is_file():
                previous = read(receipt)
                prior_g17_resume = registered["script_sha256"] == G17_TRAINER_SHA256 and previous == {
                    "registered_script_sha256": G17_TRAINER_SHA256,
                    "resume_script_sha256": PREVIOUS_MATCHED_TRAINER_SHA256,
                }
                if previous != transition and not prior_g17_resume:
                    raise ValueError("continuation trainer differs from the registered migration")
                if prior_g17_resume:
                    checkpoint_interval_receipt = out / "stage1_checkpoint_interval_resume_source.json"
                    if checkpoint_interval_receipt.is_file() and read(checkpoint_interval_receipt) != transition:
                        raise ValueError("continuation trainer differs from the checkpoint-interval migration")
                    if not checkpoint_interval_receipt.exists():
                        write(checkpoint_interval_receipt, transition)
            else:
                write(receipt, transition)
        cfg = registered["config"]
        protocol = registered
    else:
        if run.exists() or (out / "stage1_evidence.json").exists():
            raise FileExistsError("existing training outputs without matching registration")
        write(registration, protocol)
    torch.set_num_threads(cfg["runtime"]["cpu_threads"])
    torch.manual_seed(args.seed)
    model, initial = initial_model(cfg, args.seed)
    samples = stage1_samples(data, identity)
    frame_rows = identity["splits"]["train"]
    if len(samples["train"]) != 90 or len(samples["val"]) != 18:
        raise ValueError("registered Stage 1 comparison requires 90 training and 18 internal validation frames")
    lookup = {(case, step): [filename, case, step] for filename, case, step in frame_rows}
    if len(lookup) != len(frame_rows):
        raise ValueError("ambiguous Stage 1 input identity")
    contract = build_stage1_contract(cfg, identity, data)
    manager = CheckpointManager(run, model_name="dcae3d_" + args.arm, contract=contract)
    trainer = Flow3DStage1Trainer(model, cfg, device="cuda:0", num_gpus=1, amp=True, amp_dtype="bf16",
                                  clip_grad_norm=cfg["training"]["clip_grad_norm"], checkpoint_manager=manager,
                                  save_dir=run)
    grads = isolated_gradients(model, samples["train"][0])
    order = EpochOrder(len(frame_rows), args.seed, trainer)
    consumed = []
    order_path = out / "train_order.json"
    orders = read(order_path) if order_path.exists() else []
    num_updates = math.ceil(len(frame_rows) / args.batch_size)
    def collate(items):
        batch = collate_flow3d_stage1(items, include_phys_field=False)
        consumed.extend(lookup[(m["case_id"], m["step_index"])] for m in batch["meta"])
        return batch

    loader = DataLoader(samples["train"], sampler=order, batch_size=args.batch_size, pin_memory=True,
                        collate_fn=collate, generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(samples["val"], batch_size=args.batch_size, pin_memory=True, collate_fn=collate_flow3d_stage1)
    saved = sorted(run.glob(f"{manager.model_name}_epoch_??????_step_?????????.pt"))
    if args.resume and saved:
        trainer.resume(saved[-1], loader)
    if len(orders) < trainer.current_epoch:
        raise ValueError("checkpoint is missing consumed training-frame evidence")
    orders = orders[:trainer.current_epoch]
    for epoch, record in enumerate(orders, 1):
        expected = [frame_rows[i] for i in order.indices(epoch)]
        if record["epoch"] != epoch or record["frames"] != expected or record["updates"] != num_updates:
            raise ValueError("saved input order disagrees with the registered run")

    def check_step(step, metrics):
        if not all(math.isfinite(x) for x in (metrics.total_loss, metrics.grad_norm,
                                               metrics.probe_enstrophy_loss, metrics.probe_log_spectrum_loss)):
            raise FloatingPointError(f"non-finite training update {step}")
        if step % num_updates:
            return
        epoch = trainer.current_epoch
        expected = [frame_rows[i] for i in order.indices(epoch)]
        if consumed != expected or step != epoch * num_updates:
            raise ValueError("actual optimized frame order or optimizer update count changed")
        orders.append({"epoch": epoch, "updates": num_updates, "frames": consumed.copy()})
        consumed.clear()
        write(order_path, orders)

    def progress(record):
        print(f"{args.arm} epoch {record['epoch']}/{args.epochs} step {record['global_step']} "
              f"loss {record['train_loss']:.6f}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    history = trainer.fit(loader, val, epochs=args.epochs, eval_interval=args.epochs,
                          save_interval=cfg["training"]["save_interval"], step_callback=check_step,
                          log_callback=progress)
    elapsed = time.monotonic() - start
    if (len(orders) != args.epochs or trainer.global_step != args.epochs * num_updates
            or [r["epoch"] for r in history if "val_loss" in r] != [args.epochs]):
        raise ValueError("incomplete fixed training budget or unexpected selection from validation")
    best = read(manager.best_pointer_path)
    checkpoint = manager.verify_checkpoint(run / best["checkpoint"], best["sha256"], contract)
    if checkpoint["global_step"] != trainer.global_step or checkpoint["epoch"] != args.epochs:
        raise ValueError("export pointer does not refer to the fixed final update")
    final_sha = model_state_sha256(checkpoint["model_state_dict"])
    if final_sha != model_state_sha256(model.state_dict()) or initial["model_sha256"] == final_sha:
        raise ValueError("trained model does not match its final checkpoint")
    write(run / "training_summary.json", {"config": cfg, "split_identity": identity, "history": history,
                                          "best_val_loss": trainer.best_val_loss})
    evidence = {
        "arm": args.arm, "head": cfg["head"]["type"], "latent_norm": cfg["latent_norm"]["type"],
        "source": protocol["source"], "initialization": initial, "final_model_sha256": final_sha,
        "new_checkpoint_sha256": best["sha256"], "trained_checkpoint": str(run / best["checkpoint"]),
        "checkpoint_selection": protocol["checkpoint_selection"], "split_sha256": split_digest,
        "train_ancestor_ids": plan["stage1_ancestor_ids"], "train_files": identity["files"],
        "train_frames": len(frame_rows), "validation_frames": len(samples["val"]),
        "epochs": args.epochs, "global_batch": args.batch_size, "seed": args.seed,
        "optimizer_updates": trainer.global_step, "sample_exposures": len(frame_rows) * args.epochs,
        "train_order_sha256": sha256_json([r["frames"] for r in orders]),
        "train_order_file_sha256": sha256_file(order_path),
        "gradients_from_each_supervised_loss": grads, "fit_seconds_this_invocation": elapsed,
        "epoch_train_seconds": sum(r["epoch_time_s"] for r in history),
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "training_config": cfg["training"], "runtime": cfg["runtime"], "loss": cfg["loss"],
        "probe": cfg["probe"], "head_config": cfg["head"], "final_metrics": history[-1],
    }
    write(out / "stage1_evidence.json", evidence)
    print(f"Verified {args.arm}: {trainer.global_step} optimizer updates, {evidence['sample_exposures']} training frames",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(SUPPORTED_ARMS), required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="continue the latest matching saved epoch")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".stage1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, args.archive_root.resolve(), out)
