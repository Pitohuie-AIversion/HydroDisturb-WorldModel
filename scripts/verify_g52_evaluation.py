"""Verify the selected G52 checkpoint, six native development windows and H100 comparison on CPU."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_g21_stage2 import scores
from flow3d.data.adapters import _grid_spacing
from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from scripts.score_g43_ensemble import digest, field, write_json
from stage1.io.checkpoint import sha256_file


MODEL = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model"))
RUN = MODEL / "g52_stage2_full"
G48 = MODEL / "g48_h2_source_supervision/eval"
DATA = Path(os.environ.get("FLOW3D_DATASET_DIR", _PROJECT_ROOT / "datasets/world_model"))
SCRIPTS = Path(__file__).resolve().parent
CASES = {"re40k": [752, 776, 801], "re500k": [1052, 1076, 1101]}
SEEDS = list(range(9100, 9116))


def read(path):
    return json.loads(Path(path).read_bytes())


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-6, atol=1e-12)


def native_energy(si, mask):
    velocity = si[:3].astype(np.float64)
    u = velocity[:, mask]
    means = u.mean(1)
    axes = [np.hanning(n) for n in mask.shape]
    window = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    spec = np.fft.rfftn((velocity - means[:, None, None, None]) * (mask * window), axes=(1,2,3), norm="forward")
    power = .5 * np.square(np.abs(spec)).sum(0) / np.square(window).mean()
    power[...,1:] *= 2
    if mask.shape[-1] % 2 == 0:
        power[...,-1] /= 2
    z,y,x = mask.shape
    freq2 = (np.fft.fftfreq(z)[:,None,None]**2 + np.fft.fftfreq(y)[None,:,None]**2 +
             np.fft.rfftfreq(x)[None,None,:]**2)
    bands = [power[freq2 < .125**2].sum(), power[(freq2 >= .125**2) & (freq2 < .25**2)].sum(),
             power[freq2 >= .25**2].sum()]
    return dict(kinetic_m2_s2=.5*np.square(u).sum(0).mean(), fluctuation_m2_s2=.5*u.var(1).sum(),
                band_energy_m2_s2=bands)


def baselines():
    assert read(G48/"protocol.json")["development"]["origins"] == CASES
    result = {}
    for case, issues in CASES.items():
        with h5py.File(DATA/f"{case}_wm_full_trajectory.h5","r") as src:
            for issue in issues:
                old = read(G48/f"B_source/{case}/issue{issue}/row.json")
                hold, geom = field(src, issue)
                target, target_geom = field(src, issue+100)
                assert np.array_equal(geom,target_geom) and digest(target) == old["target_sha256"]["100"]
                mask = geom[0] > .5
                diameter = src.attrs["cylinder_diameter_m"]
                wall = prepare_cylinder_wall(*geom, _grid_spacing(src,src["flow_fields"].shape,diameter), diameter)
                metrics = scores(hold,target,geom[0],first_fluid_shell_mask(geom[0]),wall)
                for metric,value in metrics.items():
                    close(value, old["metrics"]["100"]["hold"][metric])
                energies = {k:native_energy(f,mask) for k,f in (("hold",hold),("truth",target))}
                for k,row in energies.items():
                    close(row["kinetic_m2_s2"],old["energy_of_field_m2_s2"]["100"][k])
                error = (hold.astype(np.float64)-target)[:,mask]
                result[f"{case}/{issue}"] = dict(hold=metrics, energy=energies,
                    pressure_crps_pa=np.abs(error[3]).mean(), velocity_energy_m_s=np.linalg.norm(error[:3],axis=0).mean(),
                    target_sha256=digest(target), hold_sha256=digest(hold))
    return result


def check_origin(row, old, base, identity, case, issue):
    assert row["identity"] == identity and row["seeds"] == SEEDS
    evidence = row["rollout_evidence"]
    assert evidence["native_steps_by_member"] == [100]*len(SEEDS)
    assert len(evidence["h100_z_sha256"]) == len(SEEDS)
    assert all(len(bytes.fromhex(x)) == 32 for x in evidence["h100_z_sha256"])
    backgrounds = np.asarray(evidence["h100_b_by_member"])
    assert backgrounds.shape == (len(SEEDS),6) and np.isfinite(backgrounds).all() and (backgrounds[:,4:] > 0).all()
    assert row["history_steps"] == list(range(issue-3,issue+1)) and row["history_sha256"][-1] == base["hold_sha256"]
    assert row["target_sha256"] == old["target_sha256"]
    assert set(row["metrics"]) == {"1","2","10","45","100","30" if case == "re40k" else "8"}
    packet = G48/f"B_source/{case}/issue{issue}/endpoints.npz"
    assert row["g48_packet_sha256"] == old["endpoints_sha256"] == sha256_file(packet)
    assert identity["g48_model_sha256"] == old["identity"]["model_sha256"]
    for h in row["metrics"]:
        for name, source in (("g48","forecast"),("hold","hold")):
            for metric,value in row["metrics"][h][name].items():
                close(value,old["metrics"][h][source][metric])
        for name in ("g48","forecast"):
            en = row["energy"][h]
            mean, members = en[name+"_mean_field"],en[name+"_mean_members"]
            for metric in ("kinetic_m2_s2","fluctuation_m2_s2"):
                assert 0 <= mean[metric] <= members[metric] * (1+1e-10)
            assert len(mean["shell_energy_m2_s2"]) == 48
            close(sum(mean["shell_energy_m2_s2"]),sum(mean["band_energy_m2_s2"]))
    for name, independent in base["energy"].items():
        for metric,value in independent.items():
            close(row["energy"]["100"][name][metric],value)
    for metric in ("pressure_crps_pa","velocity_energy_m_s"):
        close(row["probability"]["100"]["hold"][metric],base[metric])


def case_table(case, cohort):
    energy = cohort["energy"]["100"]
    truth = energy["truth"]
    rows = []
    for name in ("hold","g48","forecast"):
        en = energy["hold" if name=="hold" else name+"_mean_field"]
        members = energy["hold" if name=="hold" else name+"_mean_members"]
        spectral_l1 = np.abs(np.subtract(en["shell_energy_m2_s2"],truth["shell_energy_m2_s2"])).sum()
        rows.append(dict(case=case,method=name, **cohort["metrics"]["100"][name],
            **cohort["probability"]["100"][name], kinetic_m2_s2=en["kinetic_m2_s2"],
            cfd_kinetic_m2_s2=truth["kinetic_m2_s2"],mean_member_kinetic_m2_s2=members["kinetic_m2_s2"],
            fluctuation_m2_s2=en["fluctuation_m2_s2"],cfd_fluctuation_m2_s2=truth["fluctuation_m2_s2"],
            mean_member_fluctuation_m2_s2=members["fluctuation_m2_s2"],
            relative_48_shell_spectral_l1=spectral_l1/sum(truth["shell_energy_m2_s2"]),
            high_k_energy_to_cfd=en["band_energy_m2_s2"][2]/truth["band_energy_m2_s2"][2]))
    return rows


def verify(base):
    out = RUN/"eval"
    selection = read(RUN/"convergence/state.json")
    assert selection["stopped"]
    selected = min(selection["history"],key=lambda r:r["score"])
    assert selection["best"] == selected
    summary = read(out/"summary.json")
    identity = summary["identity"]
    protocol = read(RUN/"convergence_protocol.json")
    assert summary["complete"] and identity["mode"] == "final" and summary["blind_used"] is False
    checkpoint = Path(selected["checkpoint"])
    assert Path(identity["model"]).resolve() == checkpoint.resolve()
    assert identity["model_sha256"] == sha256_file(checkpoint) == selected["sha256"]
    assert identity["codec_sha256"] == protocol["frozen_codec_sha256"] == sha256_file(identity["codec"])
    assert identity["seeds"] == SEEDS and identity["blind_used"] is False
    assert identity["script_sha256"] == sha256_file(SCRIPTS/"evaluate_g52_stage2.py")
    assert identity["rollout_sha256"] == read(G48/"protocol.json")["g43_evaluator_sha256"]
    assert identity["registered_selection_sha256"] == sha256_file(RUN/"convergence_protocol.json")
    assert identity["cache_manifest_sha256"] == sha256_file(RUN/"cache/manifest.json")
    assert set(summary["cases"]) == set(CASES)
    table, row_hashes = [], {}
    for case, issues in CASES.items():
        cohort = summary["cases"][case]
        assert cohort["origins"] == issues and len(cohort["k_edges_rad_m"]) == 49
        entries = []
        for issue in issues:
            path = out/case/f"issue{issue}.json"
            key = f"{case}/{issue}"
            row_hashes[key] = sha256_file(path)
            row = read(path)
            check_origin(row,read(G48/f"B_source/{case}/issue{issue}/row.json"),base[key],identity,case,issue)
            entries.append(row)
        for kind in ("metrics","energy","probability"):
            for h, panel in cohort[kind].items():
                for arm, values in panel.items():
                    for metric, value in values.items():
                        cells = np.array([r[kind][h][arm][metric] for r in entries])
                        expected = np.sqrt(np.square(cells).mean(0)) if kind=="metrics" else cells.mean(0)
                        close(value,expected)
        table.extend(case_table(case,cohort))
    path = out/"h100_comparison.csv"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(path)
    receipt = dict(complete=True,selected_epoch=selected["epoch"],updates=identity["updates"],
                   model_sha256=identity["model_sha256"],summary_sha256=sha256_file(out/"summary.json"),
                   source_sha256=sha256_file(__file__),g48_summary_sha256=sha256_file(G48/"B_source/summary.json"),
                   row_sha256=row_hashes,h100_table=str(path),h100_table_sha256=sha256_file(path),
                   origins_per_case=3,members_per_origin=16,cases=list(CASES),blind_used=False)
    write_json(out/"verification.json",receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines-only",action="store_true",help="Verify native H100 CFD and G48 references before G52 training completes.")
    args = parser.parse_args()
    baseline = baselines()
    if args.baselines_only:
        write_json(RUN/"audit/h100_cpu_references.json",baseline)
        print(f"Verified {len(baseline)} native development origins")
    else:
        print(json.dumps(verify(baseline),indent=2))
