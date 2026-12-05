"""Paired G58 forecast of the last Re300k time block with 4 or 32 observed frames."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import monotonic

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]
from scripts import evaluate_g52_stage2 as g52
from scripts.evaluate_stage2_improvements import apply_precision_flags, read_json, write_json
from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json

ARCHIVE = Path(os.getenv("FLOW3D_ARCHIVE_ROOT", "/root/autodl-tmp/model"))
OUTPUT = ARCHIVE / "g58_history/evaluation"
CACHE = ARCHIVE / "g52_stage2_full/cache"
EXPERIMENT = ARCHIVE / "g58_history/experiment.json"
LEADS = (1, 4, 10, 30, 55, 100)
DT = .02


def read_panel(path):
    design = read_json(path)
    panel = design["periodic_trajectory_test"]
    splits = {key: design[src] for key, src in
              [("train_frames", "train"), ("val_frames", "validation"), ("test_frames", "test")]}
    train, val, test = splits.values()
    issues, seeds = panel["paired_last_observed_frames"], panel["ensemble_seeds"]
    if (design["case"] != "re300k" or panel["horizon"] != max(LEADS)
            or not (0 <= train[0] < train[1] <= val[0] < val[1] <= test[0] < test[1] <= 1251)
            or not issues or sorted(set(issues)) != issues
            or any(i - 31 < test[0] or i + max(LEADS) >= test[1] for i in issues)
            or not seeds or len(set(seeds)) != len(seeds)):
        raise ValueError("invalid Re300k time blocks, paired origins or ensemble seeds")
    return splits, issues, seeds


def select_probe(src, geometry):
    coords = src["coordinates"]
    axes = [("z_star", "z_span_m", 2.), ("y_star", "y_cross_m", 0.), ("x_star", "x_stream_m", 2.)]
    index = tuple(int(np.abs(coords[k][:] - v).argmin()) for k, _, v in axes)
    if geometry[(0, *index)] < .5:
        raise ValueError("registered wake probe falls outside fluid")
    info = {"index_zyx": list(index), "channel": "v_cross", "unit": "m/s"}
    for (k, km, v), i in zip(axes, index, strict=True):
        info[k], info[km] = float(coords[k][i]), float(coords[km][i])
    return index, info


def probe_truth(fields, bg, frames, point):
    # Undo the cached frame normalization at one native fluid voxel.
    return fields[(frames, 1, *point)] * bg[frames, 4] + bg[frames, 1]


def reference_frequency(training_wave):
    """Train-only Hann spectrum with zero padding, suppress DC and one-cycle drifts."""
    y = np.asarray(training_wave, dtype=np.float64)
    t = np.arange(len(y), dtype=np.float64)
    detrended = y - np.polyval(np.polyfit(t, y, 1), t)
    nfft = 8 * len(y)
    power = np.abs(np.fft.rfft(np.hanning(len(y)) * detrended, n=nfft)) ** 2
    frequencies = np.fft.rfftfreq(nfft, DT)
    eligible = frequencies >= 3 / (len(y) * DT)
    peak = np.flatnonzero(eligible)[np.argmax(power[eligible])]
    if not np.isfinite(power[peak]) or power[peak] <= 0:
        raise ValueError("training probe lacks a finite frequency reference")
    return float(frequencies[peak])


def harmonic(wave, t, hz):
    # Peak phase of a*cos(wt) + b*sin(wt) is atan2(b, a).
    lin = np.column_stack([np.ones_like(t), t - t.mean()])
    linear_fit = lin @ np.linalg.lstsq(lin, wave, rcond=None)[0]
    design = np.column_stack([lin, np.cos(2*np.pi*hz*t), np.sin(2*np.pi*hz*t)])
    coeff = np.linalg.lstsq(design, wave, rcond=None)[0]
    base = float(np.square(wave - linear_fit).sum())
    residual = float(np.square(wave - design @ coeff).sum())
    r2 = max(0., 1 - residual / base) if base > 1.e-12 else 0.
    return dict(half_range_m_s=float(np.ptp(wave) / 2), amplitude_fit_m_s=float(np.hypot(*coeff[2:])),
                peak_phase_rad=float(np.arctan2(coeff[3], coeff[2])), harmonic_partial_r2=r2)


def waveform_scores(truth, pred, times, hz, train_scale):
    truth, pred = np.asarray(truth), np.asarray(pred)
    a, b = harmonic(truth, times, hz), harmonic(pred, times, hz)
    eligible = ((times[-1] - times[0]) * hz >= 1.25 and
                min(a["harmonic_partial_r2"], b["harmonic_partial_r2"]) >= .5 and
                a["amplitude_fit_m_s"] > .1 * train_scale and
                b["amplitude_fit_m_s"] > .1 * a["amplitude_fit_m_s"])
    phase = float(np.angle(np.exp(1j*(b["peak_phase_rad"] - a["peak_phase_rad"])))) if eligible else None
    return dict(rmse_m_s=float(np.sqrt(np.mean(np.square(pred - truth)))),
                half_range_m_s=b["half_range_m_s"], truth_half_range_m_s=a["half_range_m_s"],
                half_range_error_m_s=b["half_range_m_s"] - a["half_range_m_s"],
                fitted_amplitude_m_s=b["amplitude_fit_m_s"], truth_fitted_amplitude_m_s=a["amplitude_fit_m_s"],
                harmonic_partial_r2=b["harmonic_partial_r2"], truth_harmonic_partial_r2=a["harmonic_partial_r2"],
                phase_identifiable=bool(eligible), phase_lag_deg=None if phase is None else float(np.degrees(phase)),
                fitted_peak_lag_s=None if phase is None else phase / (2*np.pi*hz))


def decode(codec, z, b, geometry, spacing):
    return codec.decode(z, geometry.expand(len(z), -1, -1, -1, -1), b=b, spacing_zyx=spacing)["phys_fields"]


def rollout(model, z_obs, b_obs, condition, issue_s, codec, geometry, spacing, point, seeds, chunk):
    """Only the registered observation prefix, known conditions and noise enter this loop."""
    dev, m, length = geometry.device, len(seeds), model.history_length
    if len(z_obs) != length or len(b_obs) != length:
        raise ValueError("history length differs from the selected checkpoint")
    z = torch.as_tensor(z_obs.copy(), device=dev).expand(m, -1, -1, -1, -1, -1)
    b = torch.as_tensor(b_obs.copy(), device=dev).expand(m, -1, -1)
    rngs = [torch.Generator(device=dev).manual_seed(seed) for seed in seeds]
    probes, snapshots = [], {}
    for h in range(1, max(LEADS) + 1):
        next_z, next_b = model.sample_step(z, b, [condition]*m, [issue_s]*m, h, rngs)
        samples = []
        for i in range(0, m, chunk):
            out = decode(codec, next_z[i:i+chunk], next_b[i:i+chunk], geometry, spacing)
            samples.append(out[(slice(None), 1, *point)].clone())
            del out
        probes.append(torch.cat(samples))
        if h in LEADS:
            snapshots[h] = next_z.cpu(), next_b.cpu()
        z = torch.cat([z[:, 1:], next_z[:, None]], dim=1)
        b = torch.cat([b[:, 1:], next_b[:, None]], dim=1)
    waves = torch.stack(probes, dim=1).cpu().numpy()
    if not np.isfinite(waves).all():
        raise ValueError("nonfinite ensemble waveform in native free rollout")
    return waves, snapshots


def score_snapshot(states, floor, target, hold, hold_energy, score_args, codec, geometry, spacing, chunk):
    dev, mask = geometry.device, geometry[0, 0] > .5
    shell, wall, spectrum, geometry_np = score_args
    def measure(field):
        return g52.si_scores(field, target, geometry_np[0], shell, wall)

    energies, metrics, total = [], [], None
    for z, b in zip(states[0].split(chunk), states[1].split(chunk), strict=True):
        fields = decode(codec, z.to(dev), b.to(dev), geometry, spacing)
        for field in fields:
            total = field.double() if total is None else total.add_(field)
            energies.append(g52.energy(field, mask, spectrum))
            metrics.append(measure(field.cpu().numpy()))
    mean = total.div_(len(metrics))
    zt, bt = (torch.as_tensor(value.copy(), device=dev).unsqueeze(0) for value in floor)
    reconstruction = decode(codec, zt, bt, geometry, spacing)[0]
    return dict(ensemble_metrics=measure(mean.cpu().numpy()), members_metrics=metrics,
                hold_metrics=measure(hold), codec_metrics=measure(reconstruction.cpu().numpy()),
                truth=g52.energy(torch.as_tensor(target, device=dev), mask, spectrum), hold=hold_energy,
                codec=g52.energy(reconstruction, mask, spectrum), mean_field=g52.energy(mean, mask, spectrum),
                mean_members=g52.average(energies), target_sha256=g52.native.digest(target))


def row_path(root, length, issue):
    return root / f"L{length}" / f"issue{issue}.json"


@torch.inference_mode()
def evaluate(args):
    k = args.history
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or args.decode_batch < 1:
        raise ValueError("evaluation requires a visible GPU and positive --decode-batch")
    splits, issues, seeds = read_panel(args.experiment)
    protocol = read_json(args.checkpoint.parent / "protocol.json")
    if any(protocol.get(key) != val for key, val in splits.items()):
        raise ValueError("training protocol uses different time blocks")
    receipt = read_json(args.checkpoint.parent / "progress.json")
    if receipt["status"] != "complete" or sha256_file(args.checkpoint) != receipt["best_sha256"]:
        raise ValueError("use the completed run's validation-selected best checkpoint")
    registered = read_json(PROJECT / "configs/flow3d/g56_energy_development.json")
    m = read_json(args.cache / "manifest.json")
    manifest_sha = sha256_file(args.cache / "manifest.json")
    if (manifest_sha != registered["g52_cache_manifest_sha256"] or m["codec_sha256"] != registered["frozen_g51_sha256"]
            or sha256_file(args.cache / "segments.json") != m["segments_sha256"]):
        raise ValueError("expected frozen G51 on the registered G52 cache")
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(args.clip)
    if sha256_file(args.clip) != m["clip_weights_sha256"]:
        raise ValueError("CLIP digest mismatch")
    model, meta = load_flow_matching(args.checkpoint, device)
    if (model.history_length != k or model.history_clock_cap is not None or
            meta["cache_manifest_sha256"] != manifest_sha or meta["codec_sha256"] != m["codec_sha256"]):
        raise ValueError("checkpoint disagrees with evaluation history, clock or frozen codec")
    if (meta.get("protocol_sha256") != sha256_json(protocol) or meta.get("epoch") != receipt["best_epoch"]
            or meta.get("name") != f"g58_history_L{k}" or any(meta.get(key) != val for key, val in protocol.items())):
        raise ValueError("best checkpoint metadata, selection epoch and external training protocol disagree")
    ck = Path(m["codec_path"])
    payload = CheckpointManager(ck.parent).verify_checkpoint(ck, m["codec_sha256"])
    codec = _model_from_payload(payload, device).eval().requires_grad_(False)
    del payload
    model.eval().requires_grad_(False)
    apply_precision_flags(m)
    entry, = [r for r in m["files"] if r["case_id"] == "re300k"]
    seg, = [r for r in read_json(args.cache / "segments.json") if r["case_id"] == "re300k"]
    if (entry["source_sha256"] != seg["full_file_sha256"] or entry["codec"] != m["codec_sha256"] or
            seg["conditions"]["action_schedule"] or round(seg["conditions"]["reynolds_number"]) != 300000):
        raise ValueError("unexpected Re300k source, codec or actions")
    for key, checksum in [("z", "sha256"), ("b", "b_sha256"), ("geometry", "geometry_sha256")]:
        if sha256_file(entry[key]) != entry[checksum]:
            raise ValueError(f"cache digest mismatch for {key}")
    z, b, fields, geo_np = (np.load(entry[key], mmap_mode="r") for key in ("z", "b", "fields", "geometry"))
    geo = torch.as_tensor(geo_np.copy(), device=device).unsqueeze(0)
    mask = geo[0, 0] > .5
    spectrum = g52.Spectrum(mask, seg["spacing_m"])
    score_args = (g52.first_fluid_shell_mask(geo_np[0]),
                  g52.prepare_cylinder_wall(*geo_np, seg["spacing_m"], seg["conditions"]["diameter_m"]),
                  spectrum, geo_np)
    identity = dict(history_length=k, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256_file(args.checkpoint),
                    trainer_protocol_sha256=sha256_file(args.checkpoint.parent / "protocol.json"),
                    cache_manifest_sha256=manifest_sha, codec_sha256=m["codec_sha256"], source_sha256=entry["source_sha256"],
                    sampler_sigma=model.source_sigma, ode_steps=model.ode_steps, seeds=seeds, decode_batch=args.decode_batch,
                    experiment_sha256=sha256_file(args.experiment), selected_epoch=receipt["best_epoch"],
                    native_clock_cap=model.history_clock_cap, evaluator_sha256=sha256_file(__file__))
    with h5py.File(entry["source_path"], "r") as src:
        times = src["time_physical_s"][:].astype(np.float64)
        np.testing.assert_allclose(times, seg["time_physical_s"], atol=1.e-7, rtol=0)
        np.testing.assert_array_equal(src["step_indices"][:], np.arange(1, 1252))
        np.testing.assert_allclose(np.diff(times), DT, atol=2.e-6, rtol=0)
        point, probe = select_probe(src, geo_np)
        lo, hi = splits["train_frames"]
        reference_block = [(lo + hi) // 2, hi]
        train = probe_truth(fields, b, slice(*reference_block), point)
        hz, scale = reference_frequency(train), float(np.std(train))
        training_fit = harmonic(train, np.arange(len(train))*DT, hz)
        reference_info = dict(train_reference_zero_based_half_open=reference_block, n=len(train),
                              fourier_resolution_hz=1/(DT*len(train)), zero_padded_bin_spacing_hz=1/(8*DT*len(train)),
                              frequency_hz=hz, period_frames=1/(DT*hz), harmonic_partial_r2=training_fit["harmonic_partial_r2"])
        oracle_wave_by_frame = {}
        for issue in issues:
            path = row_path(args.output, k, issue)
            if path.exists():
                saved = read_json(path)
                if saved["identity"] != identity or saved["issue_zero_based"] != issue:
                    raise ValueError(f"existing results differ in provenance: {path}")
                continue
            start = monotonic()
            lo, hi = splits["test_frames"]
            if issue - 31 < lo or issue + max(LEADS) >= hi:
                raise ValueError("origin crosses the held-out block")
            obs = slice(issue - k + 1, issue + 1)
            waves, snapshots = rollout(model, z[obs], b[obs], seg["conditions"], float(times[issue]), codec,
                                       geo, seg["spacing_star"], point, seeds, args.decode_batch)
            future = slice(issue + 1, issue + max(LEADS) + 1)
            relative_times = times[future] - times[issue]
            truth_wave = probe_truth(fields, b, future, point)
            # Same-frame codec reconstruction is an oracle for scoring only. Cache overlapping probe frames.
            needed = [j for j in range(future.start, future.stop) if j not in oracle_wave_by_frame]
            for pos in range(0, len(needed), args.decode_batch):
                ids = needed[pos:pos+args.decode_batch]
                zp, bp = (torch.as_tensor(array[ids], device=device) for array in (z, b))
                recon = decode(codec, zp, bp, geo, seg["spacing_star"])
                vals = recon[(slice(None), 1, *point)].cpu().tolist()
                oracle_wave_by_frame.update(zip(ids, vals, strict=True))
                del recon
            oracle_wave = np.asarray([oracle_wave_by_frame[j] for j in range(future.start, future.stop)])
            hold = g52.native.frame(src, issue + 1, geo_np)
            hold_v = float(hold[(1, *point)])
            hold_energy = g52.energy(torch.as_tensor(hold, device=device), mask, spectrum)
            leads = {}
            for h, state in snapshots.items():
                target = g52.native.frame(src, issue + h + 1, geo_np)
                np.testing.assert_allclose(target[(1, *point)], truth_wave[h-1], atol=2e-6)
                leads[str(h)] = score_snapshot(state, (z[issue+h], b[issue+h]), target, hold, hold_energy,
                                               score_args, codec, geo, seg["spacing_star"], args.decode_batch)
            mean_wave = waves.mean(0, dtype=np.float64)
            def score(pred):
                return waveform_scores(truth_wave, pred, relative_times, hz, scale)
            row = dict(identity=identity, case="re300k", issue_zero_based=issue, issue_s=float(times[issue]),
                       observed_zero_based_half_open=[obs.start, obs.stop],
                       future_zero_based_half_open=[future.start, future.stop], probe=probe,
                       reference_frequency_hz=hz, frequency_reference=reference_info, relative_times_s=relative_times.tolist(),
                       k_edges_rad_m=spectrum.edges.tolist(), leads=leads, truth_v_m_s=truth_wave.tolist(),
                       hold_v_m_s=hold_v, codec_v_m_s=oracle_wave.tolist(), members_v_m_s=waves.tolist(), mean_v_m_s=mean_wave.tolist(),
                       wave_scores=dict(ensemble=score(mean_wave), codec=score(oracle_wave), members=[score(w) for w in waves],
                                        hold=score(np.full_like(truth_wave, hold_v))),
                       elapsed_s=monotonic()-start)
            write_json(path, row)
            print(f"L{k} issue {issue}: H100 {leads['100']['ensemble_metrics']}, probe {row['wave_scores']['ensemble']}", flush=True)


def pool_wave(rows):
    identified = [r for r in rows if r["phase_identifiable"]]
    return dict(rmse_m_s=float(np.sqrt(np.mean([r["rmse_m_s"]**2 for r in rows]))),
                mean_half_range_m_s=float(np.mean([r["half_range_m_s"] for r in rows])),
                truth_mean_half_range_m_s=float(np.mean([r["truth_half_range_m_s"] for r in rows])),
                half_range_mae_m_s=float(np.mean([abs(r["half_range_error_m_s"]) for r in rows])),
                phase_identifiable_count=len(identified), total_count=len(rows),
                phase_mae_deg=float(np.mean([abs(r["phase_lag_deg"]) for r in identified])) if identified else None,
                fitted_peak_time_mae_s=float(np.mean([abs(r["fitted_peak_lag_s"]) for r in identified])) if identified else None)


def pool_lead(snapshots):
    result = {name: g52.native.mean_rms([s[name] for s in snapshots])
              for name in ("ensemble_metrics", "hold_metrics", "codec_metrics")}
    result["pooled_member_metrics"] = g52.native.mean_rms([r for s in snapshots for r in s["members_metrics"]])
    for name in ("truth", "hold", "codec", "mean_field", "mean_members"):
        result[name] = g52.average([s[name] for s in snapshots])
    target = np.asarray(result["truth"]["shell_energy_m2_s2"])
    for name in ("hold", "codec", "mean_field", "mean_members"):
        shell = np.asarray(result[name]["shell_energy_m2_s2"])
        result[name]["relative_shell_l1_error"] = float(np.abs(shell - target).sum() / target.sum())
    return result


def plot_waves(pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    count = len(pairs)
    fig, axes = plt.subplots((count+1)//2, 2, figsize=(12, 2.9*((count+1)//2)), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for ax, (short, long) in zip(axes.flat, pairs):
        t = short["relative_times_s"]
        ax.plot(t, short["truth_v_m_s"], color="black", linewidth=1.8, label="CFD")
        ax.plot(t, short["codec_v_m_s"], color="#64518A", linewidth=1., linestyle="--", label="G51 same-frame")
        ax.axhline(short["hold_v_m_s"], color=".45", linestyle=":", label="Last frame")
        for row, color in [(short, "#006AA7"), (long, "#BA4A00")]:
            members = np.asarray(row["members_v_m_s"])
            ax.fill_between(t, members.min(0), members.max(0), color=color, alpha=.12)
            ax.plot(t, row["mean_v_m_s"], color=color, label=f"L{row['identity']['history_length']} mean")
        ax.set_title(f"Origin {short['issue_zero_based']}  |  {short['issue_s']:.2f} s")
        ax.grid(alpha=.22)
    for unused in list(axes.flat)[count:]:
        unused.set_visible(False)
    axes.flat[0].legend(fontsize=8, ncol=2)
    probe = pairs[0][0]["probe"]
    fig.suptitle(f"Re = 300,000    |    Wake probe at (x, y, z) = "
                 f"({probe['x_stream_m']:.4f}, {probe['y_cross_m']:.4f}, {probe['z_span_m']:.4f}) m")
    fig.supxlabel("Time after last observed frame (s)")
    fig.supylabel("Cross-stream velocity (m/s)")
    temp = path.with_suffix(".tmp.png")
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    temp.replace(path)


def merge(args):
    splits, issues, seeds = read_panel(args.experiment)
    rows = {k: [read_json(row_path(args.output, k, i)) for i in issues] for k in (4, 32)}
    design_sha = sha256_file(args.experiment)
    pairs = list(zip(rows[4], rows[32], strict=True))
    for i, (short, long) in zip(issues, pairs, strict=True):
        for k, row in [(4, short), (32, long)]:
            if (row["issue_zero_based"] != i or row["identity"] != rows[k][0]["identity"]
                    or row["identity"]["history_length"] != k or row["identity"]["experiment_sha256"] != design_sha
                    or row["identity"]["evaluator_sha256"] != sha256_file(__file__) or row["identity"]["seeds"] != seeds
                    or row["observed_zero_based_half_open"] != [i-k+1, i+1]
                    or row["future_zero_based_half_open"] != [i+1, i+101]):
                raise ValueError(f"unmatched arm identity at {i}")
        for name in ("sampler_sigma", "ode_steps", "native_clock_cap", "source_sha256", "cache_manifest_sha256",
                     "codec_sha256", "decode_batch"):
            if short["identity"][name] != long["identity"][name]:
                raise ValueError(f"unmatched {name} at {i}")
        for name in ("issue_s", "relative_times_s", "probe", "k_edges_rad_m", "reference_frequency_hz",
                     "truth_v_m_s", "hold_v_m_s", "frequency_reference"):
            if short[name] != long[name]:
                raise ValueError(f"unpaired {name} at {i}")
        if any(short["leads"][str(h)]["target_sha256"] != long["leads"][str(h)]["target_sha256"] for h in LEADS):
            raise ValueError(f"unmatched native target at {i}")
        np.testing.assert_allclose(short["codec_v_m_s"], long["codec_v_m_s"], atol=1.e-4, rtol=2.e-3)
    first = pairs[0][0]
    summary = dict(time_blocks_zero_based_half_open=splits, paired_last_observed_zero_based=issues, seeds=seeds,
                   metric_scope="Same Re300k native trajectory; overlapping test windows, descriptive paired errors. Full trajectory used for split design.",
                   feature_scope="Frozen G51 used to generate observed z/b. Same-frame codec metric uses true future z/b only for scoring.",
                   sampling="Contiguous native observations; FIFO predicted z/b updates. Curves show member mean and min-max range.",
                   spatial="Within the fluid mask, velocity-vector, pressure, first-shell velocity and sidewall-normal RMSE. "
                           "Pool squared errors across origins. Members pooled over both origins and seeds.",
                   energy_spectrum="Specific kinetic energy and spatial-mean-subtracted fluctuation energy in m2/s2. "
                                   "3D Hann window and mask, 48 radial shells, velocity spectrum in m2/s2 per shell.",
                   phase_rule="Reference is strongest Hann PSD frequency over the latter half of training, with at least three cycles. "
                              "Fit bias, trend, sine and cosine on each forecast. Positive lag = later fitted peak. "
                              "Report phase and wrapped peak-time lag only for >=1.25 cycles and harmonic partial R2 >=0.5 "
                              "in both curves, true amplitude >10% of train SD, forecast amplitude >10% of truth. "
                              "Half-range amplitude is descriptive at every origin.",
                   codec_sha256=first["identity"]["codec_sha256"], probe=first["probe"], relative_dt_s=DT,
                   k_edges_rad_m=first["k_edges_rad_m"], frequency_reference=first["frequency_reference"], arms={})
    for k, records in rows.items():
        scores = [r["wave_scores"] for r in records]
        summary["arms"][f"L{k}"] = dict(identity=records[0]["identity"],
            probe=dict(ensemble=pool_wave([s["ensemble"] for s in scores]),
                       members=pool_wave([m for s in scores for m in s["members"]]),
                       hold=pool_wave([s["hold"] for s in scores]),
                       same_frame_codec=pool_wave([s["codec"] for s in scores])),
            leads={str(h): pool_lead([r["leads"][str(h)] for r in records]) for h in LEADS})
    plot_waves(pairs, args.output / "wake_probe.png")
    write_json(args.output / "summary.json", summary)
    for name, arm in summary["arms"].items():
        print(name, arm["probe"]["ensemble"], arm["leads"]["100"]["ensemble_metrics"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    arm = commands.add_parser("arm", help="Evaluate a validation-selected checkpoint on the test panel")
    arm.add_argument("--checkpoint", type=Path, required=True)
    arm.add_argument("--history", type=int, choices=(4, 32), required=True)
    arm.add_argument("--cache", type=Path, default=CACHE)
    arm.add_argument("--clip", type=Path, default=ARCHIVE / "g15_architecture_pipeline/candidates/clip/ViT-B-32.pt")
    arm.add_argument("--decode-batch", type=int, default=4)
    report = commands.add_parser("merge", help="Verify paired targets, write numerical scores and plot")
    for p in [arm, report]:
        p.add_argument("--output", type=Path, default=OUTPUT)
        p.add_argument("--experiment", type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    if args.command == "arm":
        evaluate(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
