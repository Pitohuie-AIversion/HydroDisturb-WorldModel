"""Monitor a G55 native codec/forecaster on the registered selection or confirmation windows."""
import argparse
import fcntl
import os
from pathlib import Path

import h5py
import numpy as np
import torch

import evaluate_g53_encoder_pair as paired
import score_g53_codec_retention as reconstruction


official, v2 = paired.official, paired.v2
ROOT = Path("/root/autodl-tmp/model/g55_joint_convergence")
G55 = ROOT.parent / "g55_end_to_end"
MONITOR_LEADS = [10, 45, 100]
SPATIAL_LEADS = [0, 45, 100]


def checkpoint_paths(root, epoch):
    if epoch == 0:
        source = v2.read_json(paired.RUN / "source/report.json")
        return Path(source["codec_path"]), paired.RUN / "source/forecaster.pt"
    folder = G55 / "joint" if epoch == 1 else root / f"epoch{epoch:04d}/joint"
    return folder / "codec.pt", folder / "forecaster.pt"


def check_times(src, issue, binding):
    # Native indices are one-based; check every interval consumed by the recurrent forecast.
    window = slice(issue - 4, issue + 100)
    for name, key in (("time_physical_s", "dt_phys_s"), ("time_nondim_ctu", "dt_ctu")):
        times = src[name][window].astype(np.float64)
        if len(times) != 104:
            raise ValueError(f"Missing native times in {src.filename}")
        np.testing.assert_allclose(np.diff(times), binding["conditions"][key], rtol=2e-4, atol=1e-6)
    np.testing.assert_array_equal(src["step_indices"][window], np.arange(issue - 4, issue + 100) + int(src["step_indices"][0]))


def monitor_inputs(src, case, issue, reference, binding):
    """Compute deterministic ledger with current 16 member design, independent of learned outputs."""
    history, geom, issue_time = official.history_at(src, case, issue)
    assert reference["history_sha256"] == [official.native.digest(x) for x in history]
    np.testing.assert_allclose(issue_time, reference["issue_time_s"])
    assert reference["dt_s"] == binding["conditions"]["dt_phys_s"]
    assert reference["dt_ctu"] == binding["conditions"]["dt_ctu"]
    mask = torch.as_tensor(geom[0], device="cuda") > .5
    spectrum = paired.Spectrum(mask, binding["spacing_m"])
    context = dict(conditions=binding["conditions"], geom_np=geom, mask_np=geom[0],
                   wall=v2.prepare_cylinder_wall(*geom, binding["spacing_m"], binding["conditions"]["diameter_m"]))
    hold = history[-1]
    hold_energy = official.energy(torch.as_tensor(hold, device="cuda"), mask, spectrum)
    ledger = dict(history_sha256=reference["history_sha256"], seeds=list(v2.MEMBER_SEEDS),
                  target_sha256={}, k_edges_rad_m=spectrum.edges.tolist(), energy={}, metrics={})
    for lead in MONITOR_LEADS:
        h = str(lead)
        y = official.native.frame(src, issue + lead, geom)
        y_hash = official.native.digest(y)
        assert y_hash == reference["target_sha256"][h]
        ledger["target_sha256"][h] = y_hash
        truth = official.energy(torch.as_tensor(y, device="cuda"), mask, spectrum)
        for key, value in reference["energy"][h]["truth"].items():
            np.testing.assert_allclose(truth[key], value, rtol=1e-8, atol=1e-14)
        damped = hold + 2 * (1 - .5**lead) * (hold - history[-2])
        metrics = {"hold": v2._score_si_prediction(hold, y, context),
                   "damped": v2._score_si_prediction(damped, y, context)}
        # The G52 monitor declares the same target snapshots and the original hold scoring definitions.
        for key, value in reference["metrics"][h]["hold"].items():
            np.testing.assert_allclose(metrics["hold"][key], value, rtol=2e-6, atol=1e-10)
        ledger["energy"][h] = dict(truth=truth, hold=hold_energy)
        ledger["metrics"][h] = metrics
    return ledger, geom, mask, spectrum


def spatial_monitor(src, issue, codec, contract, geom, mask, spectrum, binding):
    norm = reconstruction.Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    geometry = torch.as_tensor(geom[None], device="cuda")
    shell = reconstruction.first_fluid_shell_mask(geom[0])
    wall = v2.prepare_cylinder_wall(*geom, binding["spacing_m"], binding["conditions"]["diameter_m"])
    entries = []
    for offset in SPATIAL_LEADS:
        frame = official.native.frame(src, issue + offset, geom)
        x, b = norm.normalize_frame(frame, geom[0])
        z = codec.encode(torch.as_tensor(x[None], device="cuda"), geometry).float()
        y = codec.decode(z, geometry, b=torch.as_tensor(b.as_array()[None], device="cuda"),
                         spacing_zyx=binding["spacing_star"])["phys_fields"][0]
        entries.append(dict(step=issue + offset, truth_sha256=official.native.digest(frame),
                            scores=reconstruction.scores(y.cpu().numpy(), frame, geom[0], shell, wall),
                            truth=official.energy(torch.as_tensor(frame, device="cuda"), mask, spectrum),
                            energy=official.energy(y, mask, spectrum)))
    truth = official.average([x["truth"] for x in entries])
    predicted = official.average([x["energy"] for x in entries])
    scores = reconstruction.pooled_errors([x["scores"] for x in entries])
    return dict(steps=[x["step"] for x in entries], per_frame=entries, truth_energy=truth,
                k_edges_rad_m=spectrum.edges.tolist(), metrics=dict(rmse_si=scores, energy=predicted,
                energy_ratios_to_cfd=reconstruction.ratios(predicted, truth), frames=len(entries)))


def pool_monitor(row):
    # The pre-registered G52 monitor has one independent origin per case.
    pooled = {}
    for lead, source in row["leads"].items():
        cell = {key: v2.pool_origin_scores([source[key]]) for key in ("scores", "unanchored_scores", "hold", "damped")}
        cell.update(energy=source["energy"], energy_ratios_to_cfd=paired.energy_ratios(source["energy"]),
                    probability=source["probability"])
        pooled[lead] = cell
    return dict(origins=[row["issue"]], dt_s=row["dt_s"], dt_ctu=row["dt_ctu"],
                k_edges_rad_m=row["k_edges_rad_m"], pooled=pooled)


@torch.inference_mode()
def score(args, out):
    codec_path, model_path = checkpoint_paths(args.root, args.epoch)
    codec_path, model_path = args.codec or codec_path, args.model or model_path
    codec_sha, model_sha = v2.sha256_file(codec_path), v2.sha256_file(model_path)
    source = v2.read_json(paired.RUN / "source/report.json")
    templates = v2.read_json(paired.RUN / "eval/parent/summary.json")
    seeds = list(v2.MEMBER_SEEDS)
    assert seeds == templates["identity"]["seeds"] == list(range(9100, 9116))
    monitor = args.panel == "monitor"
    origins = official.MONITOR if monitor else official.FINAL
    registered = v2.read_json(official.RUN / "convergence_protocol.json")
    assert official.MONITOR == {k: [i] for k, i in registered["monitor_origins"].items()}
    assert official.FINAL == registered["confirmation_origins"]
    assert all(official.MONITOR[c][0] + 100 < min(official.FINAL[c]) - 3 for c in origins)
    leads = {c: MONITOR_LEADS if monitor else templates["identity"]["leads"][c] for c in origins}
    identity = dict(epoch=args.epoch, panel=args.panel, codec=str(codec_path), model=str(model_path),
                    codec_sha256=codec_sha, model_sha256=model_sha, seeds=seeds, origins=origins, leads=leads,
                    spatial_offsets=SPATIAL_LEADS if monitor else None, gamma=paired.GAMMA,
                    history_clock_cap=2, ode_steps=4, blind_used=False, script_sha256=v2.sha256_file(__file__))
    dest = out / "summary.json"
    if dest.exists():
        if v2.read_json(dest)["identity"] != identity:
            raise ValueError(f"Checkpoint or scorer identity changed at {dest}")
        return
    manifest = v2.read_json(v2.DEFAULT_CACHE / "manifest.json")
    assert not manifest["blind_used"] and v2.sha256_file(v2.DEFAULT_CLIP) == manifest["clip_weights_sha256"]
    os.environ["FLOW3D_CLIP_WEIGHTS"] = str(v2.DEFAULT_CLIP)
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    v2.apply_precision_flags(manifest)
    device = torch.device("cuda")
    codec, contract = v2._load_stage1_codec(codec_path, device)
    model, meta = v2.load_flow_matching(model_path, device)
    model.eval()
    assert meta["codec_sha256"] == codec_sha and (model.history_length, model.history_clock_cap, model.ode_steps) == (4, 2, 4)
    definitions = {**templates["definitions"], "monitor": "One fixed issue per case, H10/45/100, 16 fixed seeds. Each monitor energy is evaluated on one native target; same-frame uses issue, issue+45, issue+100. Confirmation remains separate from selection."}
    report = dict(identity=identity, cases={}, spatial={}, definitions=definitions)
    if not monitor and args.epoch in (0, 1):
        run, arm = (paired.RUN, "parent") if args.epoch == 0 else (G55, "joint")
        verified = v2.read_json(run / "eval" / arm / "summary.json")
        for key in ("codec_sha256", "model_sha256", "seeds", "gamma", "leads", "blind_used"):
            assert verified["identity"][key] == identity[key]
        assert verified["completed"]
        report["cases"] = verified["cases"]
        if args.epoch == 1:
            registered_spatial = v2.read_json(G55 / "spatial/joint/summary.json")
            assert registered_spatial["identity"]["codec_sha256"] == codec_sha and registered_spatial["complete"]
            report["spatial"] = registered_spatial["cases"]
        else:
            registered_spatial = v2.read_json(paired.RUN / "spatial/summary.json")
            assert registered_spatial["arms"]["frozen"] == codec_sha and registered_spatial["complete"]
            for c, r in registered_spatial["cases"].items():
                report["spatial"][c] = dict(steps=r["steps"], truth_energy=r["truth_energy"], k_edges_rad_m=r["k_edges_rad_m"], metrics=r["frozen"])
        report["inherited_rollout"] = str(run / "eval" / arm / "summary.json")
        report["inherited_spatial"] = str(G55 / "spatial/joint/summary.json" if args.epoch else paired.RUN / "spatial/summary.json")
    else:
        for case, issues in origins.items():
            binding = official.development_binding(case)
            rows = []
            with h5py.File(v2.DEFAULT_DATA / f"{case}_wm_full_trajectory.h5", "r") as src:
                for issue in issues:
                    check_times(src, issue, binding)
                    if monitor:
                        archive = official.RUN / "convergence/epoch0001/evaluation" / case / f"issue{issue}.json"
                        ledger, geom, mask, spectrum = monitor_inputs(src, case, issue, v2.read_json(archive), binding)
                        report["spatial"][case] = spatial_monitor(src, issue, codec, contract, geom, mask, spectrum, binding)
                    else:
                        archive = paired.ARCHIVE / case / f"issue{issue}.json"
                        verification = v2.read_json(paired.ARCHIVE / "verification.json")
                        assert v2.sha256_file(archive) == verification["row_sha256"][f"{case}/{issue}"]
                        ledger = v2.read_json(archive)
                    row = paired.evaluate_issue(src, case, issue, codec, contract, model, identity, ledger, leads[case])
                    row["deterministic_reference"] = str(archive)
                    v2.write_json(out / case / f"issue{issue}.json", row)
                    rows.append(row)
                    print(args.panel, args.epoch, case, issue, row["leads"]["100"]["scores"]["pressure_rmse_pa"], flush=True)
            if monitor:
                report["cases"][case] = pool_monitor(rows[0])
            else:
                report["cases"][case] = paired.summarize(rows, leads[case], source, case, "candidate")
                spatial_dir = out / "sameframe"
                (spatial_dir / "joint").mkdir(parents=True, exist_ok=True)
                normalizer = reconstruction.Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
                reconstruction.measure(case, codec, normalizer, "joint", spatial_dir, identity)
                result = v2.read_json(spatial_dir / "joint" / f"{case}.json")
                report["spatial"][case] = dict(steps=list(reconstruction.WINDOWS[case]), truth_energy=result["truth_energy"],
                                              k_edges_rad_m=result["k_edges_rad_m"], metrics=result["result"])
    report["completed"] = True
    v2.write_json(dest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--panel", choices=("monitor", "confirm"), default="monitor")
    parser.add_argument("--codec", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.epoch < 0:
        parser.error("Epoch 0 denotes the source before G55 training")
    out = args.root / args.panel / f"epoch{args.epoch:04d}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        score(args, out)
