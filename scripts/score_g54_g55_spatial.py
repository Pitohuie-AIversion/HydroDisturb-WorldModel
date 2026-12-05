"""Verify the codec update scope and score the two registered 149-frame CFD windows."""
import argparse
from pathlib import Path

import torch

import score_g53_codec_retention as g53


RUNS = {
    "full": g53.MODELS / "g54_full_encoder",
    "frozen": g53.MODELS / "g55_end_to_end",
    "joint": g53.MODELS / "g55_end_to_end",
}


def check_weights(base, payload, arm):
    if base["contract"] != payload["contract"]:
        raise ValueError("Codec contract no longer matches the G51 data and architecture")
    source, weights = base["model_state_dict"], payload["model_state_dict"]
    if source.keys() != weights.keys():
        raise ValueError("Codec state layout changed")
    changed = [k for k in source if not torch.equal(source[k], weights[k])]
    modules = {name.split(".")[0] for name in changed}
    if arm == "frozen" and modules:
        raise ValueError(f"Frozen codec changed: {modules}")
    if arm in {"full", "joint"}:
        if not any(k.startswith("encoder.stem_conv.") for k in changed):
            raise ValueError("The first convolution was not updated")
        if not any(k.startswith("encoder.to_latent.") for k in changed):
            raise ValueError("The terminal encoder projection was not updated")
        if "spatial_transformer" not in modules:
            raise ValueError("No spatial transformer weights changed")
        if arm == "full" and modules - {"encoder", "spatial_transformer", "latent_norm"}:
            raise ValueError(f"Updated modules outside the encoder: {modules}")
        if arm == "joint" and not {"decoder", "head"}.issubset(modules):
            raise ValueError("Joint training did not change both synthesis and output head")
    return changed


def run(arm, codec_path):
    root = RUNS[arm]
    out = root / "spatial"
    (out / arm).mkdir(parents=True, exist_ok=True)
    source = g53.read(g53.CACHE)
    assert not source["blind_used"] and source["codec_sha256"] == g53.FROZEN_SHA
    assert g53.sha256_file(source["codec_path"]) == g53.FROZEN_SHA
    g53.apply_precision_flags(source)
    torch.set_num_threads(2)
    old = torch.load(source["codec_path"], mmap=True, weights_only=False, map_location="cpu")
    current = torch.load(codec_path, mmap=True, weights_only=False, map_location="cpu")
    changed = check_weights(old, current, arm)
    prior = g53.read(g53.TRAIN / "spatial/summary.json")
    assert prior["complete"] and prior["arms"]["frozen"] == g53.FROZEN_SHA
    assert not prior["blind_used"] and source["codec_precision"] == prior["precision"]
    identity = dict(codec_sha256=g53.sha256_file(codec_path), source_codec_sha256=g53.FROZEN_SHA,
                    evaluator_sha256=g53.sha256_file(__file__), measurement_sha256=g53.sha256_file(g53.__file__))
    contract = old["contract"]
    norm = g53.Flow3DNormalizer(**contract["normalization"], version=contract["normalizer_version"])
    cases = {}
    if arm != "frozen":
        codec = g53._model_from_payload(current, "cuda")
    for case, steps in g53.WINDOWS.items():
        ref = prior["cases"][case]
        if arm == "frozen":
            result = ref["frozen"]
        else:
            path = out / arm / f"{case}.json"
            if not path.is_file() or g53.read(path)["identity"] != identity:
                g53.measure(case, codec, norm, arm, out, identity)
            item = g53.read(path)
            assert item["truth_energy"] == ref["truth_energy"] and item["k_edges_rad_m"] == ref["k_edges_rad_m"]
            result = item["result"]
            assert result["rescored_steps"] == list(range(steps[0], steps[1] + 1))
        cases[case] = dict(steps=list(steps), truth_energy=ref["truth_energy"], k_edges_rad_m=ref["k_edges_rad_m"],
                           metrics=result)
    g53.save(out / arm / "summary.json", dict(complete=True, arm=arm, identity=identity, changed_state=changed,
        cases=cases, precision=source["codec_precision"], blind_used=False,
        frozen_baseline_source=str(g53.TRAIN / "spatial/summary.json"),
        energy_definitions=prior["energy_definitions"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=RUNS)
    parser.add_argument("--codec", type=Path, help="Paired final native codec checkpoint")
    args = parser.parse_args()
    run(args.arm, args.codec or RUNS[args.arm] / args.arm / "codec.pt")
