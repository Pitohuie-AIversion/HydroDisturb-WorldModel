"""Matched G45 fine-tuning with a second target for the actual H2 source velocity."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import PROJECT, check_sources, resolve_repo_path
from scripts.evaluate_g43_rollout import DEFAULT, read, save
from flow3d.data.latent_cache import _model_from_payload
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.rollout_objective import rollout_objective
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.train_g43_rollout import TrainingInputs, save_checkpoint, verified_checkpoint
from scripts.train_g45_stop_sigma import TerminalCodec
from scripts.verify_candidate_resume import model_state_sha256

DESIGN = PROJECT / "configs/flow3d/g48_h2_source_supervision.yaml"
SPEC = yaml.safe_load(DESIGN.read_bytes())
ROOT = resolve_repo_path(SPEC["output"])
CONTROL = resolve_repo_path(SPEC["control"]["root"])
ARM = SPEC["candidate"]["arm"]
OLD = SPEC["control"]["arm"]
WEIGHT = float(SPEC["candidate"]["h2_source_weight"])


class _EulerSource:
    """Expose the first velocity from the last integration without a second model call."""
    def __init__(self, model):
        self.model = model
        self.context = model.context
        self.history_length = model.history_length
        self.source_sigma = model.source_sigma
        self.ode_steps = model.ode_steps
        self.candidate_conditions = model.candidate_conditions
        self.first = False

    def velocity(self, ctx, state, tau):
        value = self.model.velocity(ctx, state, tau)
        if self.first:
            self.source, self.initial_velocity = state, value
            self.first = False
        return value

    def integrate(self, ctx, source):
        self.first = True
        return FlowMatchingForecaster.integrate(self, ctx, source)

    def __getattr__(self, name):
        return getattr(self.model, name)


def h2_objective(model, z, b, conditions, times, generators, *, decode_si, target_si, mask,
                 weight=WEIGHT, context_noise=.01, trace=False):
    recorded = _EulerSource(model)
    base = rollout_objective(recorded, z, b, conditions, times, 2, *generators, arm="B",
                             decode_si=decode_si, target_si=target_si, fluid_mask=mask,
                             context_noise=context_noise, trace=trace)
    target = (z[:, 5] - recorded.source).detach()
    source_loss = F.mse_loss(recorded.initial_velocity, target)
    return base, source_loss, base.total + weight * source_loss


def setup():
    source = SPEC["control"]
    control_dir = CONTROL / "train" / OLD / "update540"
    assert sha256_file(CONTROL/"train/verification.json") == source["training_receipt_sha256"]
    assert sha256_file(control_dir/"forecaster.pt") == source["checkpoint_sha256"]
    reference = read(control_dir/"training_summary.json")
    assert reference["checkpoint_sha256"] == source["checkpoint_sha256"]
    cfg = yaml.safe_load(DEFAULT.read_bytes())
    study = read(ROOT.parent/"g30_stage2_training_seeds/study_design.json")
    clip = ROOT.parent/"g15_architecture_pipeline/candidates/clip/ViT-B-32.pt"
    assert sha256_file(clip) == study["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(clip)
    flags = study["codec_precision"]
    assert torch.__version__ == flags["torch"] and torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    torch.set_num_threads(cfg["fine_tuning"]["cpu_threads"])
    return cfg, reference


def train(cfg, ref, paths, data, wrapped, codec_hash):
    tuning = cfg["fine_tuning"]
    model, original_opt, parent = verified_checkpoint(paths["forecaster"].parent, 270)
    assert model.history_secant and parent["optimizer_sha256"] == ref["bindings"]["parent_optimizer_sha256"]
    assert parent["checkpoint_sha256"] == ref["bindings"]["parent_checkpoint_sha256"]
    model.history_secant = False
    clock_cap = tuning.get("history_clock_cap", 2)
    if clock_cap is not None:
        model.history_clock_cap = int(clock_cap)
    bindings = {**ref["bindings"], "arm": ARM, "registered_design_sha256": sha256_file(DESIGN),
                "training_code_sha256": sha256_file(__file__), "control_checkpoint_sha256": ref["checkpoint_sha256"],
                "control_training_code_sha256": ref["bindings"]["training_code_sha256"], "h2_source_weight": WEIGHT}
    for key, file in [("objective_sha256","src/flow3d/training/rollout_objective.py"),
                      ("fm_model_code_sha256","src/flow3d/models/flow_matching.py"),
                      ("control_training_code_sha256","scripts/train_g45_stop_sigma.py"),
                      ("shared_training_code_sha256","scripts/train_g43_rollout.py")]:
        assert sha256_file(PROJECT/file) == bindings[key]
    dest = ROOT / "train" / ARM
    dest.mkdir(parents=True, exist_ok=True)
    meta = {**ref["metadata"], "format":"flow3d.g48.source_supervision.v1", "training_arm": ARM,
            "h2_source_weight": WEIGHT, "history_secant": False, "history_clock_cap": model.history_clock_cap}
    records, prior_secs, peak = [], 0., 0
    with (dest/".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = dest/"update540"
        if final.exists():
            verified_checkpoint(final, 540, bindings)
            return
        for step in range(495,270,-45):
            path = dest/"progress"/f"update{step}"
            if path.is_dir():
                model, original_opt, resume = verified_checkpoint(path, step, bindings)
                records = resume["history"]
                assert len(records) == step-270
                prior_secs, peak = resume["elapsed_training_s"], resume["peak_cuda_allocated_bytes"]
                break
        model.cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=tuning["learning_rate"], weight_decay=tuning["weight_decay"])
        opt.load_state_dict(original_opt)
        assert len(opt.state) == 67 and all(s["step"].item() == 270+len(records) for s in opt.state.values())
        assert all(g["lr"] == tuning["learning_rate"] and g["weight_decay"] == tuning["weight_decay"] for g in opt.param_groups)
        del original_opt
        history = ref["history"]
        assert len(history) == 270 and sha256_json([r["windows"] for r in history]) == ref["actual_schedule_sha256"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        with ThreadPoolExecutor(max_workers=1) as loader:
            future = loader.submit(data.batch, history[len(records)]["windows"], 2, True)
            for i in range(len(records), len(history)):
                start_batch = monotonic()
                r = history[i]
                windows = r["windows"]
                z,b,si,hashes = future.result()
                if i+1 < len(history):
                    future = loader.submit(data.batch, history[i+1]["windows"], 2, True)
                assert r["terminal_target_si_sha256"] == hashes and len(windows) == 2
                geo = data.geo_device[[s for s,j,issue in windows]]
                cond = [data.segments[s]["conditions"] for s,j,issue in windows]
                times = [data.segments[s]["time_physical_s"][j+3] for s,j,issue in windows]
                rng = [torch.Generator(device="cuda").manual_seed(r[k]) for k in ("supervised_seed","rollout_seed")]
                def decode(zp,bp):
                    return wrapped.decode(zp,geo,b=bp,spacing_zyx=data.spacing)["phys_fields"]
                opt.zero_grad(set_to_none=True)
                base, auxiliary, total = h2_objective(model,z.cuda(),b.cuda(),cond,times,rng,decode_si=decode,
                        target_si=si.cuda(),mask=geo[:,0],context_noise=tuning["context_noise"])
                if i == 0:
                    for key in ("cfm","background","total","physical","pressure_mse","velocity_mse"):
                        torch.testing.assert_close(getattr(base,key).detach().cpu(), torch.as_tensor(r[key]),rtol=0,atol=0)
                    grad, = torch.autograd.grad(auxiliary, model.dynamics.latent_rate[-1].weight, retain_graph=True)
                    assert grad.norm() > 0 and all(p.grad is None for p in wrapped.parameters())
                    save(ROOT/"train/first_batch.json",dict(g45_base_losses_bitwise=True, source_cfm=auxiliary.item(),
                            latent_rate_gradient_norm=grad.norm().item(), control_loss=r["total"],
                            total=total.item(), weight=WEIGHT, windows=windows))
                total.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(),tuning["gradient_clip_norm"],error_if_nonfinite=True)
                assert all(p.grad is None for p in wrapped.parameters())
                opt.step()
                step = 271+i
                records.append(dict(optimizer_step=step, archive_batch_1based=r["archive_batch_1based"],windows=windows,
                        supervised_seed=r["supervised_seed"],rollout_seed=r["rollout_seed"],terminal_target_si_sha256=hashes,
                        cfm=base.cfm.detach().tolist(), background=base.background.detach().tolist(),
                        physical=base.physical.item(), pressure_mse=base.pressure_mse.item(), velocity_mse=base.velocity_mse.item(),
                        source_cfm=auxiliary.item(),base_loss=base.total.item(),total=total.item(),
                        gradient_norm_before_clipping=grad.item(),euler_nfe=8,bridge_nfe=2,elapsed_s=monotonic()-start_batch))
                del z,b,si,total,auxiliary,base,grad
                if step % 45 == 0:
                    assert model_state_sha256(wrapped.state_dict()) == codec_hash
                    path = final if step == 540 else dest/"progress"/f"update{step}"
                    save_checkpoint(path, model, opt, dict(meta,optimizer_updates=step),bindings,records,codec_hash,
                                    max(peak,torch.cuda.max_memory_allocated()),prior_secs+monotonic()-start)


def verify(ref):
    model,opt,row = verified_checkpoint(ROOT/"train"/ARM/"update540",540)
    assert not model.history_secant and row["metadata"]["training_arm"] == ARM and not row["blind_used"]
    assert len(row["history"]) == len(ref["history"]) == 270
    for k in ("actual_schedule_sha256","frozen_calibrated_codec_state_sha256","adamw_state_slots","exposures_this_arm"):
        assert row[k] == ref[k]
    assert len(opt["state"]) == 67 and all(s["step"].item() == 540 for s in opt["state"].values())
    for a,b in zip(row["history"],ref["history"],strict=True):
        for k in ("optimizer_step","archive_batch_1based","windows","supervised_seed","rollout_seed",
                  "terminal_target_si_sha256","euler_nfe","bridge_nfe"):
            assert a[k] == b[k]
        np.testing.assert_allclose(a["total"], a["base_loss"] + WEIGHT*a["source_cfm"],rtol=1e-7)
    save(ROOT/"train/verification.json",dict(complete=True,checkpoint_sha256=row["checkpoint_sha256"],
         control_checkpoint_sha256=ref["checkpoint_sha256"],same_windows=540,matched_updates=270,
         frozen_codec_state_sha256=row["frozen_calibrated_codec_state_sha256"],design_sha256=sha256_file(DESIGN),
         parent_model_sha256=row["bindings"]["parent_checkpoint_sha256"],parent_optimizer_sha256=row["bindings"]["parent_optimizer_sha256"],
         optimizer_slots=67,euler_nfe_per_update=8,bridge_nfe_per_update=2,blind_used=False))


def main():
    cfg, ref = setup()
    paths = check_sources(cfg)
    codec_payload = CheckpointManager(paths["codec"].parent).verify_checkpoint(
        paths["codec"], expected_sha256=cfg["sources"]["codec"]["sha256"]
    )
    codec = _model_from_payload(codec_payload, "cuda")
    codec.head.p_proj.load_state_dict(torch.load(paths["pressure_head"],map_location="cpu",weights_only=True))
    codec_hash = model_state_sha256(codec.state_dict())
    assert codec_hash == ref["frozen_calibrated_codec_state_sha256"] and all(not p.requires_grad for p in codec.parameters())
    with ExitStack() as stack:
        data = TrainingInputs(cfg,paths,stack,"cuda")
        stack.callback(data.close)
        train(cfg,ref,paths,data,TerminalCodec(codec),codec_hash)
    verify(ref)


if __name__ == "__main__":
    main()
