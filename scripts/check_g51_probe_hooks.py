"""Measure isolated CFD probe-loss gradients on a registered G51 training frame."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import h5py
import torch

from flow3d.data.adapters import _grid_spacing
from flow3d.data.latent_cache import _model_from_payload
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.training.probe import physics_probe_losses, physics_probe_targets
from run_architecture_probe_pipeline import frame_sample
from stage1.io.checkpoint import CheckpointManager, sha256_file
from verify_candidate_resume import model_state_sha256


MODEL_ROOT = Path("/root/autodl-tmp/model")
SELECTED = MODEL_ROOT / "g51_stage1_convergence"
SOURCE = Path("/root/autodl-tmp/datasets/world_model/re200k_wm_full_trajectory.h5")
DEFAULT_OUTPUT = MODEL_ROOT / "v132_hook_audit_20261204/probe.json"
STEP = 320


def audit(threads):
    started = monotonic()
    torch.set_num_threads(threads)
    pointer = json.loads((SELECTED / "dcae3d_rms_b_best.json").read_text())
    checkpoint = SELECTED / pointer["checkpoint"]
    payload = CheckpointManager(SELECTED, model_name=pointer["model_name"]).verify_checkpoint(
        checkpoint, expected_sha256=pointer["checkpoint_sha256"]
    )
    model = _model_from_payload(payload, "cpu").requires_grad_(True)
    state_before = model_state_sha256(model.state_dict())
    config = payload["config"]["probe"]
    if not config["enabled"] or config["spectrum_bins"] != 16 or config["loss_weight"] <= 0:
        raise ValueError("Unexpected G51 physics probe configuration")
    split = MODEL_ROOT / "g50_stage1_full3/data/split_ranges.json"
    first, last = json.loads(split.read_text())["intervals_inclusive"]["re200k"]["train"]
    if not first <= STEP <= last:
        raise ValueError("Selected frame is outside the G51 training interval")
    norm = Flow3DNormalizer(**payload["contract"]["normalization"], version=payload["contract"]["normalizer_version"])
    with h5py.File(SOURCE, "r") as native:
        spacing = _grid_spacing(native, native["flow_fields"].shape, native.attrs["cylinder_diameter_m"])
        sample = frame_sample(native, STEP - 1, "re200k", norm, spacing)
    assert sample["step_index"] == STEP
    obs, geo, b = (sample[key][None] for key in ("norm_field", "geometry", "b"))
    frame_hash = hashlib.sha256(obs.contiguous().numpy().tobytes()).hexdigest()
    reference = json.loads((SELECTED / "probe_selected.json").read_text())
    reference_frame = next(r for r in reference["frames"] if r["step"] == STEP and r["case"] == "re200k")
    assert frame_hash == reference_frame["normalized_field_sha256"] and state_before == reference["model_state_sha256"]
    targets = physics_probe_targets(obs, geo[:, :1], sample["spacing_star"], config["spectrum_bins"])
    fields = {}
    forward_shapes = {}
    gradient_norms = {}

    def watch(name):
        def save_norm(gradient):
            if name in gradient_norms:
                raise RuntimeError(f"Duplicate gradient callback at {name}")
            gradient_norms[name] = gradient.detach().norm().item()
        return save_norm

    with ExitStack() as handles:
        def tap(module, name, output_key=None):
            def trace(_module, _inputs, output):
                value = output if output_key is None else output[output_key]
                forward_shapes[name] = list(value.shape)
                fields[name] = value
                handles.callback(value.register_hook(watch(name)).remove)
            handles.callback(module.register_forward_hook(trace).remove)

        tap(model.latent_norm, "latent")
        tap(model.decoder, "decoder_features")
        tap(model.head, "normalized_readout", "norm_fields")
        tap(model.readout, "physical_readout")
        leaves = {
            "encoder_stem": model.encoder.stem_conv.weight,
            "enstrophy_weight": model.probe.enstrophy_head.weight,
            "spectrum_weight": model.probe.spectrum_head.weight,
        }
        for name, weight in leaves.items():
            handles.callback(weight.register_hook(watch(name)).remove)
        result = model(obs, geo, b=b, spacing_zyx=sample["spacing_star"], run_probe=True)
        assert result["z_clean"] is fields["latent"]
        spatial_branches = ("decoder_features", "normalized_readout", "physical_readout")
        torch.autograd.grad(result["phys_fields"].square().mean(), [fields[n] for n in spatial_branches],
                            retain_graph=True)
        positive_control = dict(gradient_norms)
        assert set(positive_control) == set(spatial_branches)
        assert all(math.isfinite(value) and value > 0 for value in positive_control.values())

        pred = result["probe"]
        weight = config["loss_weight"]
        loss_e, loss_s = physics_probe_losses(pred, obs, geo[:, :1], sample["spacing_star"], cached_targets=targets)
        per_bin = (pred["log_spectrum_tilde"] - targets["log_spectrum_tilde"]).square()[0]
        pieces = [weight * loss_e, *(weight * per_bin / config["spectrum_bins"]).unbind()]
        torch.testing.assert_close(sum(pieces), weight * (loss_e + loss_s))
        rows = []
        for i, term in enumerate(pieces):
            gradient_norms.clear()
            grads = torch.autograd.grad(term, (*leaves.values(), *fields.values()), allow_unused=True,
                                        retain_graph=i + 1 < len(pieces))
            active_head = "spectrum_weight" if i else "enstrophy_weight"
            assert set(gradient_norms) == {"latent", "encoder_stem", active_head}
            assert all(math.isfinite(value) and value > 0 for value in gradient_norms.values())
            if i:
                spectrum_grad = grads[2]
                active_rows = spectrum_grad.ne(0).any(dim=1).nonzero().flatten().tolist()
                assert active_rows == [i-1]
            name = f"spectrum_{i-1}" if i else "enstrophy"
            measured = dict(latent=gradient_norms["latent"], encoder_stem=gradient_norms["encoder_stem"],
                            probe_head=gradient_norms[active_head])
            recorded = reference_frame["terms"][i]
            assert recorded["term"] == name
            for key, value in measured.items():
                torch.testing.assert_close(value, recorded["gradient_l2"][key], rtol=0.001, atol=1e-9)
            rows.append(dict(term=name, weighted_loss=term.item(), gradient_l2=measured,
                             hooks_fired=sorted(gradient_norms)))

    if model_state_sha256(model.state_dict()) != state_before:
        raise RuntimeError("Audited weights changed")
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=pointer["checkpoint_sha256"],
                model_state_sha256=state_before, training_source=str(SOURCE), native_step=STEP,
                split_file=str(split), training_interval=[first, last], normalized_frame_sha256=frame_hash,
                device="cpu", dtype="float32", threads=threads, optimizer_updates=0, unchanged_state=True,
                weight=weight, hook_activation_shapes=forward_shapes, positive_control_l2=positive_control,
                positive_control_loss="mean(square(SI reconstruction))", seconds=monotonic()-started,
                objective="per-term weighted native probe training loss", matched_reference=str(SELECTED / "probe_selected.json"),
                decoder_field_head_readout_probe_gradient_events=0, passed_terms=len(rows), terms=rows,
                script_sha256=sha256_file(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    data = audit(args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as temp:
        json.dump(data, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(args.output)
    print(f"{data['passed_terms']} isolated losses passed in {data['seconds']:.1f}s: {args.output}")
