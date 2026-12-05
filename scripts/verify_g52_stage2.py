"""Independently verify complete G52 epochs using saved updates and the two native trajectory timelines."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.data.latent_cache import _model_from_payload
from flow3d.training.flow_matching import load_flow_matching
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json
from scripts.verify_candidate_resume import model_state_sha256


DEFAULT = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", _PROJECT_ROOT / "artifacts/model")) / "g52_stage2_full"


def read(path):
    return json.loads(path.read_text())


def verify(root, through=None):
    protocol = read(root / "convergence_protocol.json")
    cache = read(root / "cache/manifest.json")
    segments = read(root / "cache/segments.json")
    assert cache["trained_checkpoint_sha256"] == protocol["stage1_trained_checkpoint_sha256"]
    assert sha256_file(cache["codec_path"]) == cache["codec_sha256"] == protocol["frozen_codec_sha256"]
    cache_digest = sha256_file(root / "cache/manifest.json")
    codec_path = Path(cache["codec_path"])
    codec_payload = CheckpointManager(codec_path.parent).verify_checkpoint(
        codec_path, expected_sha256=cache["codec_sha256"]
    )
    frozen = _model_from_payload(codec_payload, "cpu")
    frozen_hash = model_state_sha256(frozen.state_dict())
    assert not any(p.requires_grad for p in frozen.parameters())
    del frozen
    eligible = set()
    for slot, segment in enumerate(segments):
        steps = segment["step_indices"]
        assert segment["split"] == "train" and segment["case_id"] in protocol["training_cases"]
        # Enumerate only native complete six-frame windows directly from the timeline.
        starts = [(slot, j) for j in range(len(steps) - 5) if steps[j:j + 6] == list(range(steps[j], steps[j] + 6))]
        assert len(starts) == protocol["training_cases"][segment["case_id"]]
        eligible.update(starts)
    checked = []
    state_file = root / "convergence/state.json"
    observed = {r["epoch"]: r for r in read(state_file)["history"]} if state_file.is_file() else {}
    for folder in sorted((root / "train/checkpoints").glob("update*")):
        receipt = read(folder / "training_summary.json")
        meta = receipt["metadata"]
        epoch = meta["epoch"]
        if not meta["epoch_complete"] or (through is not None and epoch > through):
            continue
        assert epoch == len(checked), f"missing a complete checkpoint before epoch {epoch}"
        assert meta["trained_checkpoint_sha256"] == cache["trained_checkpoint_sha256"]
        assert meta["codec_sha256"] == cache["codec_sha256"] and meta["cache_manifest_sha256"] == cache_digest
        assert receipt["frozen_codec_state_sha256"] == frozen_hash
        for name, digest in receipt["file_sha256"].items():
            assert sha256_file(folder / name) == digest, folder / name
        weights = folder / "forecaster.pt"
        model, metadata = load_flow_matching(weights)
        assert meta == metadata and not model.history_secant and model.candidate_conditions and model.structured_actions
        assert model.history_length == 4 and model.ode_steps == 4 and model.source_sigma == .05
        assert receipt["parameter_sha256"] == model_state_sha256(dict(model.named_parameters()))
        prior_hash = checked[-1]["parameter_sha256"] if checked else meta["initial_parameter_sha256"]
        assert receipt["parameter_sha256"] != prior_hash
        optimizer = torch.load(folder / "optimizer.pt", weights_only=True, map_location="cpu")
        rates = {group["lr"] for group in optimizer["param_groups"]}
        step = meta["optimizer_updates"]
        assert rates == {meta["learning_rate"]} and len(optimizer["state"]) == 67
        assert {int(v["step"]) for v in optimizer["state"].values()} == {step}
        assert (0 < meta["learning_rate"] <= protocol["learning_rates"][0])
        rows = [json.loads(line) for line in (folder / "batches.jsonl").read_text().splitlines()]
        prior_step = checked[-1]["optimizer_updates"] if checked else 0
        assert [r["update"] for r in rows] == list(range(prior_step + 1, step + 1))
        flat = [tuple(w) for r in rows for w in r["windows"]]
        for row in rows:
            assert all(math.isfinite(x) for x in (*row["cfm"], *row["background"], row["gradient_norm"]))
            assert len(row["cfm"]) == len(row["background"]) == 2
            loss = .5 * (sum(row["cfm"]) + sum(row["background"]))
            if epoch:
                assert math.isclose(row["physical"], .5 * (row["velocity_mse"] + row["pressure_mse"]), rel_tol=1e-6)
                loss += row["physical"] + .5 * row["source_cfm"]
            assert math.isclose(loss, row["total"], rel_tol=1e-6)
            assert row["supervised_seed"] == 43 + 2 * (row["update"] - 1)
            assert row["rollout_seed"] == row["supervised_seed"] + 1
        assert len(flat) == len(set(flat)) == receipt["windows"]
        assert sha256_json(flat) == receipt["actual_prefix_sha256"]
        if epoch:
            assert set(flat) == eligible and len(rows) == math.ceil(len(eligible) / meta["batch_size"])
            assert receipt["per_case"] == protocol["training_cases"]
        else:
            assert len(flat) == 540 and len(rows) == 270 and set(flat) <= eligible
        if epoch in observed:
            assert observed[epoch]["lr"] == meta["learning_rate"]
            assert observed[epoch]["sha256"] == receipt["file_sha256"]["forecaster.pt"]
        checked.append(dict(epoch=epoch, optimizer_updates=step, windows=len(flat), counts=receipt["per_case"],
                            lr=meta["learning_rate"], parameter_sha256=receipt["parameter_sha256"]))
    if not checked or through is not None and checked[-1]["epoch"] != through:
        raise ValueError(f"requested full epoch is not yet present (found {len(checked) - 1})")
    return dict(frozen_codec_state_sha256=frozen_hash, epochs=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--through", type=int, help="inclusive last required complete epoch (zero is warmup)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.root, args.through), indent=2))
