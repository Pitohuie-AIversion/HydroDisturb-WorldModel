"""Physical energy, 3-D radial spectra and vorticity of the registered G49 same-frame panel."""
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.check_g43_rollout_design import resolve_repo_path
from scripts.evaluate_g43_rollout import DEFAULT, read, save
from flow3d.data.adapters import _grid_spacing
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl_h
from scripts.score_g43_ensemble import field, load_codec
from stage1.io.checkpoint import CheckpointManager, sha256_file


PROJECT = _PROJECT_ROOT
RUN = resolve_repo_path(yaml.safe_load((PROJECT/"configs/flow3d/g49_stage1_velocity.yaml").read_bytes())["root"])
SPATIAL = RUN.parent/"g41_spatial_reconstruction_dev"
DEST = RUN/"energy"
BANDS = ("lambda_gt_8_cells", "lambda_4_to_8_cells", "lambda_le_4_cells")
ARMS = ("g41","control","control_repeat","harmonic")


class Spectrum:
    def __init__(self, mask, spacing):
        shape = mask.shape
        self.mask = mask
        grid_freq = [torch.fft.fftfreq(n, device=mask.device, dtype=torch.float64) for n in shape[:2]]
        grid_freq.append(torch.fft.rfftfreq(shape[2], device=mask.device, dtype=torch.float64))
        fz, fy, fx = torch.meshgrid(*grid_freq, indexing="ij")
        k = 2*np.pi*((fz/spacing[0]).square() + (fy/spacing[1]).square() + (fx/spacing[2]).square()).sqrt()
        self.edges = torch.linspace(0,k.max().item(),49,device=mask.device,dtype=torch.float64)
        # Use only interior split points so DC and the diagonal Nyquist mode are explicitly included.
        shells = torch.bucketize(k.flatten(), self.edges[1:-1])
        self.sort_ix = shells.argsort()
        self.lengths = torch.bincount(shells,minlength=48)
        self.ends = self.lengths.cumsum(0)
        kr_grid_sq = fz.square()+fy.square()+fx.square()
        self.bands = torch.stack((kr_grid_sq < .125**2,
            (kr_grid_sq >= .125**2) & (kr_grid_sq < .25**2), kr_grid_sq >= .25**2))
        axes = [torch.hann_window(n, periodic=False, device=mask.device,dtype=torch.float64) for n in shape]
        window = axes[0][:,None,None]*axes[1][None,:,None]*axes[2][None,None,:]
        self.taper = window*mask
        self.power = window.square().mean()
        self.weight = torch.full((fx.shape[-1],),2.,device=mask.device,dtype=torch.float64)
        self.weight[0] = 1
        if shape[-1] % 2 == 0:
            self.weight[-1] = 1

    def fft(self, centered):
        tapered = centered*self.taper
        parseval = (.5*tapered.square().mean((-3,-2,-1))/self.power).sum()
        return torch.fft.rfftn(tapered, dim=(-3,-2,-1),norm="forward"), parseval

    def scores(self, coeff, ref_power):
        power = coeff.abs().square().sum(0)*self.weight*(.5/self.power)
        ordered = power.flatten().index_select(0,self.sort_ix).cumsum(0)
        prefix = torch.nn.functional.pad(ordered, (1,0))
        shell = prefix[self.ends]-prefix[self.ends-self.lengths]
        band = (self.bands*power).sum((-3,-2,-1))
        torch.testing.assert_close(shell.sum(), ref_power, rtol=1e-9,atol=1e-15)
        torch.testing.assert_close(band.sum(), ref_power, rtol=1e-9,atol=1e-15)
        return shell, band


def load_models():
    registered = yaml.safe_load(DEFAULT.read_bytes())
    source = registered["sources"]["codec"]
    source_path = resolve_repo_path(source["path"])
    parent_contract = CheckpointManager(source_path.parent).verify_checkpoint(
        source_path, expected_sha256=source["sha256"]
    )["contract"]
    codecs = {"g41":load_codec(registered)}
    provenance = {"g41":{"weights":source, "pressure_head":registered["sources"]["pressure_head"]}}
    for arm in ARMS[1:]:
        receipt = read(RUN/"train"/arm/"receipt.json")
        ckpt_path = resolve_repo_path(receipt["checkpoint"])
        payload = CheckpointManager(ckpt_path.parent).verify_checkpoint(
            ckpt_path, expected_sha256=receipt["checkpoint_sha256"]
        )
        for key in ("normalization", "normalizer_version", "latent_layout", "latent_shape",
                    "model_config_sha256", "dataset_manifest_sha256", "split_sha256"):
            assert payload["contract"][key] == parent_contract[key]
        codecs[arm] = _model_from_payload(payload,"cuda")
        provenance[arm] = {"checkpoint":receipt["checkpoint"],"sha256":receipt["checkpoint_sha256"]}
    assert all(not model.training and all(not p.requires_grad for p in model.parameters()) for model in codecs.values())
    return codecs, Flow3DNormalizer(**parent_contract["normalization"],version=parent_contract["normalizer_version"]), provenance


def summarize(rows, mean_flow, time_m2, mask):
    averaged = {key:np.mean([r[key] for r in rows],axis=0) for key in rows[0]}
    ans = {}
    for k,v in averaged.items():
        if k.endswith("band_energy_m2_s2"):
            ans[k] = dict(zip(BANDS,v.tolist(),strict=True))
        elif v.ndim:
            ans[k] = v.tolist()
        else:
            ans[k] = v.item()
    for name in ("kinetic", "fluctuation"):
        ans[name+"_m2_s2"] = float(sum(ans[name+"_by_component_m2_s2"]))
    ans["time_mean_field_kinetic_by_component_m2_s2"] = (.5*mean_flow[:,mask].square().mean(1)).tolist()
    ans["time_fluctuation_by_component_m2_s2"] = (.5*time_m2[:,mask].mean(1)/len(rows)).tolist()
    ans["time_fluctuation_m2_s2"] = sum(ans["time_fluctuation_by_component_m2_s2"])
    np.testing.assert_allclose(np.asarray(ans["time_mean_field_kinetic_by_component_m2_s2"]) +
        ans["time_fluctuation_by_component_m2_s2"],ans["kinetic_by_component_m2_s2"],rtol=1e-10,atol=1e-15)
    if "velocity_mean_squared_error" in ans:
        ans["velocity_rmse_m_s"] = np.sqrt(ans["velocity_mean_squared_error"])
        ans["vorticity_rmse_s_inv"] = np.sqrt(ans["vorticity_mean_squared_error"])
    return ans


@torch.inference_mode()
def score(case, meta, codecs, normalizer):
    names = ("cfd",*codecs)
    per_frame = {n:[] for n in names}
    previous = {"g41":read(SPATIAL/f"{case}_per_frame.json")}
    previous.update({arm:read(RUN/"development"/arm/f"{case}_per_frame.json") for arm in ARMS[1:]})
    steps = list(range(meta["first"],meta["last"]+1))
    assert len(steps)==149 and all([r["step"] for r in rows]==steps for rows in previous.values())
    with h5py.File(meta["source"],"r") as raw:
        _,geo = field(raw,steps[0])
        diameter = raw.attrs["cylinder_diameter_m"]
        spacing = np.asarray(_grid_spacing(raw,raw["flow_fields"].shape,diameter))
        geom = torch.as_tensor(geo[None],device="cuda")
        mask = geom[0,0]>.5
        stencil = torch_build_full_3d_stencil_mask(mask)>0
        spectrum = Spectrum(mask,spacing)
        time_mean = {n:torch.zeros((3,*mask.shape),device="cuda",dtype=torch.float64) for n in names}
        time_m2 = {n:torch.zeros_like(time_mean[n]) for n in names}
        for num,step in enumerate(steps):
            si, check_geo = field(raw,step)
            assert np.array_equal(check_geo,geo)
            normalized, stats = normalizer.normalize_frame(si,geo[0])
            x = torch.as_tensor(normalized[None],device="cuda")
            b = torch.as_tensor(stats.as_array()[None],device="cuda")
            decoded = {"cfd":torch.as_tensor(si[:3],device="cuda")}
            for n,codec in codecs.items():
                z = codec.encode(x,geom).float()
                decoded[n] = codec.decode(z,geom,b=b,spacing_zyx=(spacing/diameter).tolist())["phys_fields"][0,:3]
            if num == 0:
                save(DEST/f"check_{case}.npz",dict(step=step,spacing_zyx_m=spacing,fluid=geo[0]>.5,
                     **{n:v.float().cpu().numpy() for n,v in decoded.items()}))
            for n,value in decoded.items():
                u = value.double()
                delta = u - time_mean[n]
                time_mean[n] += delta/(num+1)
                time_m2[n] += delta*(u-time_mean[n])
                means = u[:,mask].mean(1)
                centered = u-means[:,None,None,None]
                fluctuation = .5*centered[:,mask].square().mean(1)
                kinetic = .5*u[:,mask].square().mean(1)
                torch.testing.assert_close(kinetic,fluctuation+.5*means.square(),rtol=1e-10,atol=1e-15)
                coeff,power = spectrum.fft(centered)
                shell, band = spectrum.scores(coeff,power)
                vort = torch_curl_h(u[None], spacing, mask=None)[0,:,stencil]
                ens = .5*vort.square().sum(0).mean()
                row = dict(kinetic_by_component_m2_s2=kinetic.tolist(),fluctuation_by_component_m2_s2=fluctuation.tolist(),
                    mean_velocity_m_s=means.tolist(),enstrophy_s_inv2=ens.item(),shell_energy_m2_s2=shell.tolist(),
                    band_energy_m2_s2=band.tolist())
                if n=="cfd":
                    true_coeff, true_u, true_vort, true_centered = coeff, u, vort, centered
                else:
                    error = u-true_u
                    mse = error[:,mask].square().mean(1)
                    check = previous[n][num]
                    np.testing.assert_allclose(mse.tolist(),check.get("mse",check.get("component_mse"))[:3],rtol=1e-5,atol=1e-9)
                    err_power = (.5*((centered-true_centered)*spectrum.taper).square().mean((-3,-2,-1))/spectrum.power).sum()
                    err_shell,err_band = spectrum.scores(coeff-true_coeff,err_power)
                    row.update(velocity_mean_squared_error=mse.sum().item(),
                        vorticity_mean_squared_error=(vort-true_vort).square().sum(0).mean().item(),
                        residual_shell_energy_m2_s2=err_shell.tolist(),residual_band_energy_m2_s2=err_band.tolist())
                per_frame[n].append(row)
            if (num+1)%25==0:
                print(case,num+1,"frames",flush=True)
    fields = {f"{n}__{k}":np.asarray([r[k] for r in rows]) for n,rows in per_frame.items() for k in rows[0]}
    save(DEST/f"per_frame_{case}.npz", dict(steps=steps,**fields))
    edges = spectrum.edges.cpu().numpy()
    result = dict(steps=[steps[0],steps[-1]],frames=len(steps),shape_zyx=list(mask.shape),spacing_zyx_m=spacing.tolist(),
        diameter_m=float(diameter),fluid_cells=mask.sum().item(),full_stencil_cells=stencil.sum().item(),
        k_edges_rad_m=edges.tolist(), k_centers_rad_m=((edges[:-1]+edges[1:])*.5).tolist(),
        arms={n:summarize(rows,time_mean[n],time_m2[n],mask) for n,rows in per_frame.items()})
    save(DEST/f"case_{case}.json",result)
    print(case,"summary ready",flush=True)
    return result


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    flags = read(RUN.parent/"g30_latent_growth/context/protocol.json")["codec_precision"]
    assert torch.__version__ == flags["torch"]
    torch.backends.cuda.matmul.allow_tf32=flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32=flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark=flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic=flags["cudnn_deterministic"]
    torch.set_num_threads(2)
    models, norm, provenance = load_models()
    panel = read(SPATIAL/"spatial_accuracy.json")["cases"]
    definitions = {
        "field":"Same-frame SI flow on fluid cells only. Equal weighting of cells and distinct frames; actual background b.",
        "kinetic":"One half mean squared velocity, in m^2/s^2 per unit mass; output includes u,v,w contributions.",
        "fluctuation":"Remove each field's own three spatial means at each time, then take one half mean squared velocity.",
        "time_fluctuation":"Per-cell variance about its own 149-frame time mean via Welford, population divisor N; average over fluid cells, multiply by one half.",
        "enstrophy":"One half mean squared centered curl in SI, restricted to cells with all six fluid neighbours, excludes outer boundary.",
        "spectra":"Per-component fluid-domain spatial centering, zero in solid, 3-D separable nonperiodic Hann; shell sums of 0.5 * Hermitian weighted squared normalized FFT / full-box mean Hann^2. Includes DC and diagonal Nyquist. Windowed energies need not equal unwindowed fluid averages.",
        "bands":"Dimensionless radial cycles per grid cell q. Long q<1/8; middle 1/8<=q<1/4; short q>=1/4. 48 equal-width physical radial k shells in rad/m. Last endpoints included.",
        "residual_spectrum":"Complex prediction minus CFD Fourier coefficients, then squared magnitude; phase-sensitive.",
        "scope":"Two single-trajectory time windows, not independent restarts; no Stage 2, no blind trajectory."
    }
    results = dict(definitions=definitions, precision=flags, provenance=provenance, script_sha256=sha256_file(__file__),cases={})
    for case in ("re40k","re500k"):
        results["cases"][case]=score(case,panel[case],models,norm)
    save(DEST/"results.json",results)


if __name__=="__main__":
    run()
