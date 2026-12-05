"""Encode the sealed G21 training solutions using the frozen G20 pure-Curl encoder."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
import fcntl
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from flow3d.data.adapters import _source_key
from flow3d.data.latent_cache import load_latent_cache
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.stage1_sources import PROJECT_SOURCES
from scripts.run_architecture_probe_pipeline import codec_precision, frame_sample
from stage1.io.checkpoint import sha256_bytes, sha256_file


# This experiment is bound to G20's final pure-Curl encoder and the two G2 training solutions.
CACHE_DIGEST = "884b1f396bdb8e013a3ab857b48332f287b01f45a79d58b3e0dbb5faa22764e1"
INDEX_DIGEST = "80e3429be517ad4df0aa867b98163100aaf38726600ae441c956ac75f0a200a3"
CODEC_DIGEST = "5500dc4fb8954b51f28bac9a98c9535da33e820a6e2fffbfbbca5c17390149d1"
STAGE1_DIGEST = "d634a9598715b7b894d0b295ba7a19c5262d3a41a9b2ab2c305d4eab543c82ad"
CASES = {"re300k": (1251, 0.02), "re3m": (2001, 0.005)}
PROPERTIES = ("u0_m_s", "density_kg_m3", "kinematic_viscosity_m2_s", "reynolds_number",
              "cylinder_diameter_m", "tensor_channels", "channel_units")
FORMAT = "flow3d.g21.training_sequences.v1"
SOURCE_HASHES = "upstream_sha256.json"


def read(path):
    return json.loads(Path(path).read_bytes())


def require(value, reason):
    if not value:
        raise ValueError(reason)


def source_digests(evidence):
    digests = json.loads(evidence)
    require(isinstance(digests, dict) and set(digests) == {case + "_wm_full_trajectory.h5" for case in CASES}
            and all(isinstance(v, str) and re.fullmatch(r"[a-fA-F0-9]{64}", v) for v in digests.values()),
            "expected a filename-to-SHA256 map from the two sealed upstream files")
    return {name: digest.lower() for name, digest in digests.items()}


def validate_clocks(steps, seconds, ctu, *, start, stop, dt, u0, diameter):
    require(steps.dtype.kind in "iu" and np.array_equal(steps, np.arange(start, stop + 1)),
            "native solver steps have gaps, duplicates or unexpected endpoints")
    require(seconds.shape == ctu.shape == steps.shape, "native clock shapes differ")
    np.testing.assert_allclose(seconds, (steps.astype(np.float64) - 1) * dt, rtol=0, atol=2e-6)
    np.testing.assert_allclose(ctu, seconds.astype(np.float64) * u0 / diameter, rtol=1e-6, atol=2e-6)


def validate_volume(source, reference, case, ancestor, tail):
    count, dt = CASES[case]
    field = source["flow_fields"]
    require(field.shape == (count, *reference["flow_fields"].shape[1:])
            and field.dtype == reference["flow_fields"].dtype == np.float32,
            "full source has the wrong frame count, grid, channels or precision")
    require(_source_key(str(source.attrs["source_model"])) == ancestor
            == _source_key(str(reference.attrs["source_model"])), "solver ancestry mismatch")
    for key in PROPERTIES:
        np.testing.assert_array_equal(source.attrs[key], reference.attrs[key], err_msg=key)
    require(source.attrs.get("p_inf_pa", 0.) == reference.attrs.get("p_inf_pa", 0.),
            "pressure reference differs")
    verified = source.attrs.get("ground_truth_verified", True)
    require(isinstance(verified, (bool, np.bool_)) and verified and not source.attrs.get("ground_truth_warning"),
            "upstream source flags incompatible with training")
    require(source["coordinates"].keys() == reference["coordinates"].keys(), "coordinate axes differ")
    for key in reference["coordinates"]:
        np.testing.assert_array_equal(source["coordinates"][key][:], reference["coordinates"][key][:])
    steps, seconds, ctu = (source[k][:] for k in ("step_indices", "time_physical_s", "time_nondim_ctu"))
    validate_clocks(steps, seconds, ctu, start=1, stop=count, dt=dt,
                    u0=source.attrs["u0_m_s"], diameter=source.attrs["cylinder_diameter_m"])
    for key, orig in (("step_indices", steps), ("time_physical_s", seconds), ("time_nondim_ctu", ctu)):
        n = len(tail[key])
        np.testing.assert_array_equal(orig[-n:], reference[key][:])
        np.testing.assert_array_equal(orig[-n:], tail[key])
    return steps, seconds, ctu


def array_file(directory, filename, digest):
    require(Path(filename).name == filename and sha256_file(directory / filename) == digest,
            f"invalid training shard {filename}")
    return np.load(directory / filename, allow_pickle=False, mmap_mode="r")


def load_g21_sequences(data_dir, *, archive_root=None, legacy_source_evidence=None):
    directory = Path(data_dir)
    doc = read(directory / "manifest.json")
    require(doc["format"] == FORMAT and doc["cache_manifest_sha256"] == CACHE_DIGEST
            and doc["codec_sha256"] == CODEC_DIGEST and doc["stage1_original_checkpoint_sha256"] == STAGE1_DIGEST
            and doc["source_split_sha256"] == read(PROJECT_SOURCES)["registration_sha256"],
            "G21 cache identity mismatch")
    require([r["case"] for r in doc["segments"]] == list(CASES), "unexpected training population")
    # Older caches recorded the upstream evidence hash but did not package the evidence.
    if (directory / SOURCE_HASHES).is_file():
        evidence = (directory / SOURCE_HASHES).read_bytes()
    elif legacy_source_evidence is not None:
        evidence = legacy_source_evidence
    else:
        evidence = (directory.parent / "sources" / SOURCE_HASHES).read_bytes()
    require(sha256_bytes(evidence) == doc["source_evidence_sha256"]
            and source_digests(evidence) == {r["file_name"]: r["source_sha256"] for r in doc["segments"]},
            "cached source digests differ from the upstream evidence")
    archive = Path(archive_root) if archive_root is not None else directory.resolve().parent.parent
    frozen_index = archive / "g20_matched_head_pair/rms_b/cache/index.json"
    require(sha256_file(frozen_index) == doc["frozen_index_sha256"] == INDEX_DIGEST,
            "unrecognized G20 cache index")
    index = read(frozen_index)
    require(index["checkpoint_sha256"] == CODEC_DIGEST and index["downstream_split_sha256"] == doc["source_split_sha256"],
            "G20 encoder or downstream population differs")
    tails = {r["trajectory_id"]: r for r in index["segments"] if r["split"] == "train"}
    require(set(tails) == {c + "_wm_50steps" for c in CASES}, "unexpected G20 training references")
    require(doc["tail_frames"] is None or 50 < doc["tail_frames"] <= min(v[0] for v in CASES.values()),
            "invalid encoded coverage")
    sequences = []
    for row in doc["segments"]:
        case = row["case"]
        full_count, dt = CASES[case]
        length = row["last_step"] - row["first_step"] + 1
        starts_at = max(1, full_count - doc["tail_frames"] + 1) if doc["tail_frames"] else 1
        cond = row["conditions"]
        tail = tails[case + "_wm_50steps"]
        require(all(row[key] == tail[key] for key in ("conditions", "ancestor_id", "spacing_m", "spacing_star", "split", "trajectory_id"))
                and row["registered_tail_sha256"] == index["split_identity"]["files"][tail["file_name"]],
                "conditions, ancestry, grid or reference differ from the frozen G20 index")
        require(row["split"] == "train" and row["trajectory_id"] == case + "_wm_50steps"
                and row["file_name"] == case + "_wm_full_trajectory.h5"
                and row["last_step"] == full_count and row["first_step"] == starts_at
                and length > 50 and cond["action_schedule"] == [], "wrong segment membership or bounds")
        require(np.isclose(cond["dt_phys_s"], dt, rtol=1e-5, atol=1e-8)
                and np.isclose(cond["dt_ctu"], dt * cond["u0_m_s"] / cond["diameter_m"], rtol=1e-5, atol=1e-8),
                "condition cadence does not match native CFD time")
        steps, seconds, ctu = (np.asarray(row[k]) for k in ("step_indices", "time_physical_s", "time_nondim_ctu"))
        validate_clocks(steps, seconds, ctu, start=starts_at, stop=full_count, dt=dt,
                        u0=cond["u0_m_s"], diameter=cond["diameter_m"])
        for data, key in ((steps, "time_idx"), (seconds, "time_phys_s"), (ctu, "time_ctu")):
            np.testing.assert_array_equal(data[-len(tail["frames"]):], [r[key] for r in tail["frames"]])
        z = array_file(directory, row["z_file"], row["z_sha256"])
        b = array_file(directory, row["b_file"], row["b_sha256"])
        require(z.shape == (length, 256, 8, 12, 24) and b.shape == (length, 6)
                and z.dtype == b.dtype == np.float32, "unexpected latent/background shape or precision")
        require(np.isfinite(b).all() and np.all(b[:, 4:] > 0) and
                all(np.isfinite(z[i:i+16]).all() for i in range(0, length, 16)), "invalid z or b")
        frames = [{"frame_index": int(step)-1, "split": "train", "trajectory_id": row["trajectory_id"],
                   "ancestor_id": row["ancestor_id"], "time_idx": int(step),
                   "time_phys_s": float(time), "time_ctu": float(clock)}
                  for step, time, clock in zip(steps, seconds, ctu, strict=True)]
        sequences.append({**row, "frames": frames, "z_clean": z, "b": b})
    require(len({s["ancestor_id"] for s in sequences}) == 2, "two independent training ancestors required")
    return sequences


@torch.inference_mode()
def encode_source(directory, source_path, reference_path, base, model, normalizer, device, case, start,
                  full_digest, tail_digest):
    require(sha256_file(source_path) == full_digest, f"sealed upstream SHA-256 mismatch for {case}")
    require(sha256_file(reference_path) == tail_digest, f"registered G20 raw tail changed for {case}")
    with h5py.File(source_path, "r") as source, h5py.File(reference_path, "r") as reference:
        steps, seconds, ctu = validate_volume(source, reference, case, base["ancestor_id"], base)
        tail_n = len(base["step_indices"])
        n = len(steps) - start
        geom = torch.as_tensor(base["geometry"][None], device=device)
        zname, bname = case + "-z.npy", case + "-b.npy"
        zarr = np.lib.format.open_memmap(directory / zname, mode="w+", dtype="f4",
                                         shape=(n, *base["z_clean"].shape[1:]))
        barr = np.lib.format.open_memmap(directory / bname, mode="w+", dtype="f4", shape=(n, 6))
        max_z_err = 0.
        for i in range(start, len(steps)):
            sample = frame_sample(source, i, base["trajectory_id"], normalizer, base["spacing_m"])
            np.testing.assert_array_equal(sample["geometry"].numpy(), base["geometry"])
            z = model.encode(sample["norm_field"][None].to(device), geom)[0].float().cpu().numpy()
            b = sample["b"].numpy()
            require(np.isfinite(z).all() and np.isfinite(b).all() and (b[4:] > 0).all(),
                    f"invalid encoding at {case}/{i+1}")
            pos = i - (len(steps) - tail_n)
            if pos >= 0:
                np.testing.assert_array_equal(source["flow_fields"][i], reference["flow_fields"][pos])
                np.testing.assert_allclose(z, base["z_clean"][pos], rtol=1.3e-6, atol=1e-5)
                np.testing.assert_array_equal(b, base["b"][pos])
                max_z_err = max(max_z_err, float(abs(z - base["z_clean"][pos]).max()))
            zarr[i-start], barr[i-start] = z, b
        zarr.flush()
        barr.flush()
    return dict(case=case, split="train", trajectory_id=base["trajectory_id"], ancestor_id=base["ancestor_id"],
                file_name=source_path.name, source_sha256=full_digest, registered_tail_sha256=tail_digest,
                conditions=base["conditions"], first_step=int(steps[start]), last_step=int(steps[-1]),
                step_indices=steps[start:].tolist(), time_physical_s=seconds[start:].tolist(),
                time_nondim_ctu=ctu[start:].tolist(), spacing_m=base["spacing_m"], spacing_star=base["spacing_star"],
                z_file=zname, z_sha256=sha256_file(directory / zname), b_file=bname,
                b_sha256=sha256_file(directory / bname), matched_tail_frames=tail_n, overlap_max_abs_z=max_z_err)


def prepare(archive, sources, hashes, output, tail_frames):
    require(tail_frames is None or 50 < tail_frames <= min(v[0] for v in CASES.values()),
            "selected time coverage must extend the registered 50-frame tails of both ancestors")
    arm = archive / "g20_matched_head_pair/rms_b"
    cache_path = arm / "cache/cache_manifest.json"
    require(sha256_file(cache_path) == CACHE_DIGEST, "unrecognized G20 frozen cache")
    plan_path = archive / read(PROJECT_SOURCES)["registration"]
    plan = read(plan_path)
    require(sha256_file(plan_path) == read(PROJECT_SOURCES)["registration_sha256"]
            and plan["splits"]["train"] == [c + "_wm_50steps.h5" for c in CASES], "G2 split changed")
    evidence = Path(hashes).read_bytes()
    digests = source_digests(evidence)
    if output.exists():
        doc = read(output / "manifest.json")
        require(doc["tail_frames"] == tail_frames and
                {r["file_name"]: r["source_sha256"] for r in doc["segments"]} == digests,
                "existing cache was prepared from different volumes or frame ranges")
        load_g21_sequences(output, archive_root=archive, legacy_source_evidence=evidence)
        if not (output / SOURCE_HASHES).is_file():
            with TemporaryDirectory(prefix=".g21-evidence-", dir=output.parent) as name:
                copy = Path(name) / SOURCE_HASHES
                copy.write_bytes(evidence)
                copy.replace(output / SOURCE_HASHES)
        return
    source_paths = {case: sources / (case + "_wm_full_trajectory.h5") for case in CASES}
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"sealed training volume is not present: {path}")
    cache = load_latent_cache(cache_path)
    require(cache.checkpoint_sha256 == CODEC_DIGEST and cache.contract["original_checkpoint_sha256"] == STAGE1_DIGEST
            and cache.downstream_split_sha256 == sha256_file(plan_path), "G20 binding changed")
    reference_dir = Path(plan["dataset_dir"])
    device = torch.device("cuda:0")
    flags = read(arm / "dynamics/training_summary.json")["codec_precision"]
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    require(codec_precision() == flags, "G20 codec precision/runtime differs")
    model = cache.load_model(device).eval().requires_grad_(False)
    normalizer = Flow3DNormalizer(**cache.contract["normalization"], version=cache.contract["normalizer_version"])
    with TemporaryDirectory(prefix=".g21-encode-", dir=output.parent) as name:
        staging = Path(name) / "data"
        staging.mkdir()
        (staging / SOURCE_HASHES).write_bytes(evidence)
        segments = []
        for case, seq in zip(CASES, cache.sequences("train"), strict=True):
            require(seq["file_name"] == case + "_wm_50steps.h5" and seq["split"] == "train", "incorrect reference")
            path = source_paths[case]
            count = CASES[case][0]
            start = count - tail_frames if tail_frames else 0
            segments.append(encode_source(staging, path, reference_dir / seq["file_name"], seq, model, normalizer,
                                          device, case, start, digests[path.name], cache.split_identity["files"][seq["file_name"]]))
        manifest = dict(format=FORMAT, tail_frames=tail_frames, cache_manifest_sha256=CACHE_DIGEST,
                        codec_sha256=CODEC_DIGEST, frozen_index_sha256=INDEX_DIGEST, source_split_sha256=sha256_file(plan_path),
                        stage1_original_checkpoint_sha256=STAGE1_DIGEST, codec_precision=flags,
                        source_evidence_sha256=sha256_bytes(evidence), segments=segments)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        load_g21_sequences(staging, archive_root=archive)
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-hashes", type=Path, required=True, help="JSON of independently computed upstream SHA-256 by filename")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail-frames", type=int, help="encode this many contiguous final frames per trajectory; default is full coverage")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    with (args.output.parent / ".g21-data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.archive_root, args.source_dir, args.source_hashes, args.output, args.tail_frames)
