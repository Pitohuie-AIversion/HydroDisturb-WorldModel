"""Paired G52 continuation with frozen-decoder fluctuation energy at free leads 2 and 4."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
from time import monotonic

import numpy as np
import torch

from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
from scripts.train_g52_stage2 import (
    ARCHIVE, CLIP, FRAME_COUNTS, ROOT, STUDY, Inputs, TerminalCodec, h2_objective,
    physical_target, read, schedule,
)
from scripts.verify_candidate_resume import model_state_sha256
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json

PARENT = ROOT / "train/checkpoints/update00000676"
SELECTED = "b45859bab09ba26cf445e7ea69dd49972f505de6418ce579b051752be8b669c6"
ADAM = "fc09fc78fd1771f6fb1b6d7b61b753a40c8735a8fbd52468a0abe3eaef5388dc"
OUT = ARCHIVE / "v132_repair/g56_energy"
UPDATES, BATCH, MICRO = 12, 8, 2
LEADS = (2, 4)
WEIGHTS = {"control": 0., "energy": .1}


def fluctuation_energy(field, fluid):
    """Per sample, half the summed velocity variances on valid fluid cells."""
    velocity = field[:, :3].float()
    fluid = fluid > .5
    count = fluid.sum(dim=(-3, -2, -1), keepdim=True)
    if (count == 0).any():
        raise ValueError("empty fluid mask")
    mean = torch.where(fluid, velocity, 0.).sum(dim=(-3, -2, -1), keepdim=True) / count
    delta = torch.where(fluid, velocity - mean, 0.)
    return .5 * delta.square().sum(dim=(1, 2, 3, 4)) / count.flatten()


def energy_loss(predicted, target, fluid):
    # Both velocities use the same true target scale. Its square cancels in the ratio.
    predicted_e = fluctuation_energy(predicted, fluid)
    target_e = fluctuation_energy(target.detach(), fluid)
    floor = 1e-10  # in units of the true target velocity scale squared
    log_ratio = predicted_e.clamp_min(floor).log() - target_e.clamp_min(floor).log()
    return log_ratio.square().mean(), predicted_e.detach(), target_e.detach()


def free_endpoints(model, z, b, conditions, times, generator):
    """Advance the actual free source FIFO. Only terminal z gets same-step credit."""
    hz, hb = z[:, :4].detach(), b[:, :4].detach()
    for lead in range(1, max(LEADS) + 1):
        with torch.set_grad_enabled(lead in LEADS):
            ctx = model.context(hz, hb, conditions, times, lead)
            noise = torch.randn(ctx.last.shape, device=z.device, generator=generator)
            zp = model.integrate(ctx, ctx.last + model.source_sigma * noise)
            bp = ctx.next_b
        if lead in LEADS:
            yield lead, zp, bp
        hz = torch.cat((hz[:, 1:], zp.detach()[:, None]), 1)
        hb = torch.cat((hb[:, 1:], bp.detach()[:, None]), 1)


def seed_streams(update, offset):
    first = 560000 + 3 * (update * BATCH + offset)
    return [torch.Generator(device="cuda").manual_seed(first + i) for i in range(3)]


def protocol():
    # Select without replacement from the next registered native epoch, excluding
    # the last two H2-eligible starts per case where H4 truth is unavailable.
    eligible = [w for batch in schedule(2, BATCH) for w in batch if w[1] + 7 < FRAME_COUNTS[w[0]]]
    batches = [[list(w) for w in eligible[i:i+BATCH]] for i in range(0, UPDATES*BATCH, BATCH)]
    return dict(format="flow3d.g56.energy-pair.v1", arms=WEIGHTS, updates=UPDATES,
                parent_step=676, parent_sha256=SELECTED, parent_optimizer_sha256=ADAM,
                optimizer="restore complete parent AdamW state, lr=2e-5", global_batch=BATCH,
                microbatch=MICRO, history_clock_cap=2, history_length=4, schedule=batches,
                cache=str(ROOT / "cache"), cache_sha256=sha256_file(ROOT / "cache/manifest.json"),
                train_cases=["re300k", "re3m"], development_used=False, blind_used=False,
                base="registered G52 H1/H2 bridge, background, H2 SI and 0.5 H2 source",
                auxiliary="mean H2,H4 squared log ratio of single member and CFD spatially "
                          "demeaned turbulent kinetic energy over all fluid cells using true "
                          "target velocity scale for both fields; dimensionless floor 1e-10",
                rollout="separate native free pass with exact clean issued history and independent "
                        "source draws at each lead; every feedback z,b detached; true normalized "
                        "velocity target used only in loss; frozen G51 with normalized readout",
                rng="base supervised, base rollout, energy rollout seeds 560000+3*(update0*8+micro_offset0)+[0,1,2]",
                budget="same H2/H4 energy forward and backward in both arms, fixed coefficients 0/0.1",
                output={arm: str(OUT / arm / "forecaster.pt") for arm in WEIGHTS},
                training_code_sha256=sha256_file(__file__))


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def gradient_audit(loss, z, b, model):
    checked = [z, b, model.dynamics.latent_rate[-1].weight,
               *model.dynamics.background_rate.parameters(), *model.background_condition.parameters()]
    grads = torch.autograd.grad(loss, checked, allow_unused=True, retain_graph=True)
    values = [None if g is None else g.norm().item() for g in grads]
    if not (values[0] > 0 and values[2] > 0 and all(v is None for v in [values[1], *values[3:]])):
        raise ValueError(f"unexpected energy gradient path: {values}")
    return dict(z_norm=values[0], latent_rate_weight_norm=values[2], predicted_b=values[1],
                background_head_and_projection=values[3:])


def update_step(model, optimizer, codec, data, windows, index, weight, study):
    start = monotonic()
    optimizer.zero_grad(set_to_none=True)
    records, audits = [], {}
    for offset in range(0, BATCH, MICRO):
        rows = windows[offset:offset+MICRO]
        rng_base, rng_roll, rng_energy = seed_streams(index, offset)
        z, b, y2, cond, times = data.batch(rows, True)
        z, b, y2 = z.cuda(), b.cuda(), y2.cuda()
        geo = data.geometry[[s for s, _ in rows]]
        target_si = physical_target(y2, b[:, 5], geo)
        def decode(latent, background):
            return codec.decode(latent, geo, b=background, spacing_zyx=data.spacing)["phys_fields"]
        base, source, common = h2_objective(model, z, b, cond, times, [rng_base, rng_roll],
                                decode_si=decode, target_si=target_si, mask=geo[:, 0],
                                context_noise=study["context_noise"])
        factor = len(rows) / BATCH
        (common * factor).backward()
        record = {"base": common.item(), "cfm": base.cfm.mean().item(), "background": base.background.mean().item(),
                  "physical": base.physical.item(), "source": source.item()}
        del common, base, source, target_si
        for lead, zp, bp in free_endpoints(model, z, b, cond, times, rng_energy):
            y = y2 if lead == 2 else torch.from_numpy(np.stack([data.field[s][j+3+lead] for s, j in rows])).cuda()
            norm = codec.codec.decode(zp, geo, b=None, spacing_zyx=data.spacing)["norm_fields"]
            loss, predicted, actual = energy_loss(norm, y, geo[:, :1])
            if index == offset == 0:
                audits[str(lead)] = gradient_audit(loss, zp, bp, model)
            (loss * (weight * factor / len(LEADS))).backward()
            record.update({f"h{lead}_energy_loss": loss.item(), f"h{lead}_predicted_energy": predicted.mean().item(),
                           f"h{lead}_target_energy": actual.mean().item()})
            del loss, norm
        records.append(record)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), study["gradient_clip_norm"], error_if_nonfinite=True)
    if any(p.grad is not None for p in codec.parameters()):
        raise ValueError("frozen G51 received a gradient")
    optimizer.step()
    metrics = {k: float(np.mean([r[k] for r in records])) for k in records[0]}
    return dict(update=index+1, windows=windows, **metrics, gradient_norm=norm.item(), audits=audits,
                seconds=monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())


def train_arm(arm, plan, data, codec, study):
    destination = OUT / arm
    if destination.exists():
        summary = read(destination / "training.json")
        if (summary["protocol_sha256"] != sha256_json(plan)
                or any(sha256_file(destination / k) != v for k, v in summary["files"].items())):
            raise ValueError(f"existing run incompatible with protocol at {destination}")
        return
    model, meta = load_flow_matching(PARENT / "forecaster.pt", "cuda")
    model.train()
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(torch.load(PARENT / "optimizer.pt", map_location="cpu", weights_only=True))
    if (meta["batch_size"] != BATCH or model.history_clock_cap != 2 or model.history_secant
            or meta["learning_rate"] != opt.param_groups[0]["lr"] or meta["learning_rate"] != 2e-5
            or meta["cache_manifest_sha256"] != plan["cache_sha256"]
            or {int(s["step"]) for s in opt.state.values()} != {676}
            or len(opt.state) != 67):
        raise ValueError("parent optimizer, training cache or architecture mismatch")
    rows = []
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        staging = Path(temp) / "checkpoint"
        staging.mkdir()
        for index, windows in enumerate(plan["schedule"]):
            row = update_step(model, opt, codec, data, windows, index, WEIGHTS[arm], study)
            rows.append(row)
            print(f"{arm} {index+1}/{UPDATES} base={row['base']:.5g} energy_H4={row['h4_energy_loss']:.5g} "
                  f"seconds={row['seconds']:.1f} peak_GiB={row['peak_allocated_bytes']/2**30:.2f}", flush=True)
        if {int(s["step"]) for s in opt.state.values()} != {676+UPDATES}:
            raise ValueError("unexpected number of Adam updates")
        meta = dict(meta, format="flow3d.g56.stage2.energy.v1", parent_sha256=SELECTED, training_arm=arm,
                    optimizer_updates=676+UPDATES, additional_updates=UPDATES, protocol_sha256=sha256_json(plan),
                    energy_leads=list(LEADS), energy_weight=WEIGHTS[arm], epoch_complete=False, batch_in_epoch=UPDATES,
                    epoch=2, source_code={**meta["source_code"], Path(__file__).name:sha256_file(__file__)})
        save_flow_matching(model, staging / "forecaster.pt", meta)
        torch.save(opt.state_dict(), staging / "optimizer.pt")
        files = {k: sha256_file(staging / k) for k in ("forecaster.pt", "optimizer.pt")}
        atomic_json(staging / "training.json", dict(protocol_sha256=sha256_json(plan), files=files, rows=rows,
                    weights_sha256=model_state_sha256(dict(model.named_parameters()))))
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = protocol()
        path = OUT / "protocol.json"
        if path.exists() and read(path) != plan:
            raise ValueError("existing preregistration differs")
        if not path.exists():
            atomic_json(path, plan)
        if args.register_only:
            return
        if sha256_file(PARENT / "forecaster.pt") != SELECTED or sha256_file(PARENT / "optimizer.pt") != ADAM:
            raise ValueError("selected G52 parent changed")
        study = read(STUDY)
        if sha256_file(CLIP) != study["clip_weights_sha256"]:
            raise ValueError("frozen CLIP changed")
        os.environ["FLOW3D_CLIP_WEIGHTS"] = str(CLIP)
        torch.set_num_threads(16)
        flags = study["codec_precision"]
        torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
        torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
        torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
        data = Inputs(ROOT / "cache", "cuda")
        payload = CheckpointManager(data.codec_path.parent).verify_checkpoint(
            data.codec_path, expected_sha256=data.manifest["codec_sha256"])
        codec = TerminalCodec(_model_from_payload(payload, "cuda"))
        del payload
        before = model_state_sha256(codec.state_dict())
        for arm in WEIGHTS:
            train_arm(arm, plan, data, codec, study)
            torch.cuda.empty_cache()
        if before != model_state_sha256(codec.state_dict()):
            raise ValueError("frozen G51 codec state changed")
        first_a, first_b = [read(OUT / arm / "training.json")["rows"][0] for arm in WEIGHTS]
        compared = ("base", "source", "cfm", "background", "physical", "h2_energy_loss", "h4_energy_loss")
        for key in compared:
            np.testing.assert_allclose(first_a[key], first_b[key], rtol=1e-5, atol=1e-7)
        atomic_json(OUT / "pair.json", dict(protocol_sha256=sha256_json(plan), frozen_codec_state_sha256=before,
                    first_common_metrics={k:[first_a[k], first_b[k]] for k in compared},
                    parent_sha256_after=sha256_file(PARENT / "forecaster.pt"),
                    optimizer_sha256_after=sha256_file(PARENT / "optimizer.pt")))


if __name__ == "__main__":
    main()
