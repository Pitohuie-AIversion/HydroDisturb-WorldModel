"""Query four flow times on the supervised sources of 12 recorded two-window G45 training batches."""
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from scripts.check_g45_gradient_paths import digest as tensor_hash
from scripts.diagnose_g47_euler_paths import ARM, CHECKPOINT_SHA, DESIGN, G45, OUT, load_frozen, profile_euler
from scripts.evaluate_g43_rollout import DEFAULT, read, save
from flow3d.models.flow_matching import straight_bridge
from stage1.io.checkpoint import sha256_file
from scripts.train_g43_rollout import TrainingInputs


@torch.no_grad()
def run():
    model, _ = load_frozen()
    model.train()
    cfg = yaml.safe_load(DEFAULT.read_bytes())
    paths = {k: Path(s["path"]) for k, s in cfg["sources"].items()}
    for k in ("segments", "train_latents"):
        assert sha256_file(paths[k]) == cfg["sources"][k]["sha256"]
    design_path = G45 / "audit/gradient_B_stop_sigma.json"
    assert sha256_file(design_path) == "771a35e594529c2e6aaf71d393c04613a0eb0da160801b2dcce417e7549c2ef2"
    audit = read(design_path)
    path = G45 / "train" / ARM / "update540/training_summary.json"
    training = read(path)
    assert training["checkpoint_sha256"] == audit["model_sha256"] == CHECKPOINT_SHA
    records = []
    with ExitStack() as stack:
        data = TrainingInputs(cfg, paths, stack, "cuda")
        stack.callback(data.close)
        for archived in audit["batches"]:
            batch_number = archived["phase1_batch_1based"]
            record = training["history"][batch_number-1]
            assert record["archive_batch_1based"] == archived["archive_batch_1based"]
            windows = record["windows"]
            z, b, _, hashes = data.batch(windows, 2, True)
            assert hashes == record["terminal_target_si_sha256"]
            z, b = z.cuda(), b.cuda()
            zh, bh = z[:, :4], b[:, :4]
            conditions = [data.segments[s]["conditions"] for s, i, h in windows]
            times = [data.segments[s]["time_physical_s"][i+3] for s, i, h in windows]
            sup, rollout = (torch.Generator(device="cuda").manual_seed(record[k])
                            for k in ("supervised_seed", "rollout_seed"))
            for h in (1, 2):
                def draw(shape, rng):
                    return torch.randn(shape, dtype=z.dtype, device=z.device, generator=rng)
                ctx = model.context(zh, bh, conditions, times, h,
                                    clean_input=zh + cfg["fine_tuning"]["context_noise"] * draw(zh.shape, sup))
                source_noise = model.source_sigma * draw(ctx.last.shape, sup)
                src = ctx.last + source_noise
                target = z[:, 3+h]
                tau = torch.rand(len(z), device=z.device, generator=sup)
                br, tangent = straight_bridge(src, target, tau)
                loss = F.mse_loss(model.velocity(ctx, br, tau), tangent).item()
                assert loss == archived["outputs"]["cfm"][h-1], (batch_number, h, loss, archived["outputs"]["cfm"])
                end, _, scores = profile_euler(model, ctx, src, target, z[:, 2+h])
                if h == 2:
                    # Isolate the source-center change on this same training window.
                    # Keep the noisy historical conditioning, tau grid, and noise fixed.
                    true_h1 = z[:, 4]
                    _, _, recentered = profile_euler(model, ctx._replace(last=true_h1),
                                                     true_h1+source_noise, target, true_h1)
                # Training H1 feeds back a second source drawn from the rollout RNG.
                if h == 1:
                    end = model.integrate(ctx, ctx.last + model.source_sigma * draw(ctx.last.shape, rollout))
                    zh = torch.cat((zh[:, 1:], end[:, None]), 1)
                    bh = torch.cat((bh[:, 1:], ctx.next_b[:, None]), 1)
                verified = [tensor_hash(v) for v in (end, ctx.next_b)]
                assert verified == archived["z_b_states_sha256"][h-1], (batch_number,h)
                for j, score in enumerate(scores):
                    records.append(dict(batch=batch_number, archive_batch=record["archive_batch_1based"],
                                        window=windows[j], reynolds=round(conditions[j]["reynolds_number"]), h=h,
                                        original_tau=tau[j].item(), original_batch_cfm=loss,
                                        archived_state_sha256=verified, profile=score))
                    if h == 2:
                        records[-1]["true_center_only"] = recentered[j]
    save(OUT / "train_reference/rows.json", dict(records=records, design_sha256=sha256_file(DESIGN),
         source_sha256=sha256_file(__file__), profile_sha256=sha256_file(Path(__file__).with_name("diagnose_g47_euler_paths.py")),
         audit_sha256=sha256_file(design_path), checkpoint_sha256=CHECKPOINT_SHA,
         readout="Fixed-grid velocities at the recorded supervised sources. Original random tau loss and batched FIFO hashes replayed separately."))
    print("verified", len(records), "window-leads", flush=True)


if __name__ == "__main__":
    run()
