"""Prepare contiguous full-trajectory training inputs for the matched G51/G52 pair."""
import argparse
import fcntl
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.data.normalization import Flow3DNormalizer
from flow3d.data.schema import convert_h5_6channel_to_field_and_geometry, denormalize_star_to_si
from stage1.io.checkpoint import CheckpointManager, sha256_file, sha256_json

PROJECT = _PROJECT_ROOT
MODEL = Path(os.environ.get("FLOW3D_ARCHIVE_ROOT", PROJECT / "artifacts/model"))
CACHE = MODEL / "g52_stage2_full/cache"
NORMAL = MODEL / "g41_full_trajectory/stage2/normalized"
NATIVE = Path(os.environ.get("FLOW3D_DATASET_DIR", PROJECT / "datasets/world_model"))
SELECTED = "8251fd86ec395bca421cafb768f5a6bff1747d73aee82e8ad3d6094a84863a81"
CASES = ("re300k", "re3m")
SIZES = (1251, 2001)
BLOCK = 16


def read(path):
    return json.loads(path.read_bytes())


def record(path, data):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source(slot, native_dir=None):
    return (native_dir or NATIVE) / (CASES[slot] + "_wm_full_trajectory.h5")


def directory(slot, cache_dir=None):
    return (cache_dir or CACHE) / CASES[slot]


def block_bounds(block):
    end = block["end"] if "end" in block else block["stop"]
    return block["start"], end


def frame(raw, attrs):
    star, geometry = convert_h5_6channel_to_field_and_geometry(raw, sdf_clip=8.)
    si = denormalize_star_to_si(star, float(attrs["u0_m_s"]), float(attrs["density_kg_m3"]),
                                float(attrs.get("p_inf_pa", 0.)))
    x, b = Flow3DNormalizer().normalize_frame(si, geometry[0])
    return x, b.as_array(), geometry


def normalize_block(bounds, cache_dir=None, native_dir=None):
    start, end = bounds
    d = directory(0, cache_dir=cache_dir)
    tag = d / f"block_{start}_{end}.json"
    if tag.exists():
        return
    fields = np.load(d / "fields.npy", mmap_mode="r+")
    stats = np.load(d / "background.npy", mmap_mode="r+")
    geometry = np.load(d / "geometry.npy", mmap_mode="r")
    with h5py.File(source(0, native_dir=native_dir), "r") as f:
        for i in range(start, end):
            x, b, g = frame(f["flow_fields"][i], f.attrs)
            np.testing.assert_array_equal(g, geometry)
            assert np.isfinite(x).all() and np.isfinite(b).all() and np.all(b[4:] > 0)
            fields[i], stats[i] = x, b
    del fields, stats
    record(tag, dict(start=start, end=end))


def _normalize_block_task(task):
    bounds, cache_dir, native_dir = task
    return normalize_block(bounds, cache_dir=cache_dir, native_dir=native_dir)


def normalize():
    old = read(NORMAL / "segments.json")
    registered = read(MODEL / "g21_training_period_diagnostic/sources/manifest.json")["segments"]
    segments = []
    for slot, prior in enumerate((0, 2)):
        path = source(slot)
        d = directory(slot)
        d.mkdir(exist_ok=True)
        with h5py.File(path, "r") as f:
            n = SIZES[slot]
            dims = (64, 96, 192)
            assert f["flow_fields"].shape == (n, 6, *dims)
            ids, t, tau = [f[k][:] for k in ("step_indices", "time_physical_s", "time_nondim_ctu")]
            assert np.array_equal(ids, np.arange(1, n + 1)) and (np.diff(t) > 0).all() and (np.diff(tau) > 0).all()
            np.testing.assert_allclose(np.diff(t), (0.02, 0.005)[slot], atol=2e-6, rtol=0.)
            np.testing.assert_allclose(tau, t.astype(np.float64) * f.attrs["u0_m_s"] / f.attrs["cylinder_diameter_m"], atol=4e-5, rtol=0.)
            parent = f.attrs["source_model"].lower().replace(chr(92), "/")
            orig = old[prior]
            assert parent == registered[prior]["ancestor_id"] == orig["ancestor_id"]
            c = orig["conditions"]
            for key, h5key in (("u0_m_s", "u0_m_s"), ("viscosity_m2_s", "kinematic_viscosity_m2_s"),
                               ("diameter_m", "cylinder_diameter_m"), ("density_kg_m3", "density_kg_m3"),
                               ("reynolds_number", "reynolds_number")):
                np.testing.assert_allclose(c[key], f.attrs[h5key], rtol=1e-8)
            spacing = [float(np.diff(f["coordinates"][k][:].astype(np.float64)).mean()) for k in ("z_span_m", "y_cross_m", "x_stream_m")]
            np.testing.assert_allclose(spacing, registered[prior]["spacing_m"], atol=2e-9, rtol=0.)
            segments.append(dict(slot=slot, case_id=CASES[slot], trajectory_id=path.stem, ancestor_id=parent,
                                 split="train", period="full", source_path=str(path),
                                 full_file_sha256=orig["full_file_sha256"], conditions=c,
                                 spacing_m=registered[prior]["spacing_m"], spacing_star=registered[prior]["spacing_star"],
                                 step_indices=ids.tolist(), time_physical_s=t.tolist(), time_nondim_ctu=tau.tolist()))
            if slot == 0:
                _, geom = convert_h5_6channel_to_field_and_geometry(f["flow_fields"][0], sdf_clip=8.)
                np.save(d / "geometry.npy", geom)
                for name, shape in (("fields", (n, 4, *dims)), ("background", (n, 6))):
                    target = d / (name + ".npy")
                    if not target.exists():
                        arr = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=shape)
                        del arr
                    arr = np.load(target, mmap_mode="r")
                    assert arr.shape == shape and arr.dtype == np.float32
            else:
                legacy = NORMAL / "slot2"
                assert read(NORMAL / "complete.json")["all_frames"][-1] == n
                for i in range(0, n, BLOCK):
                    block = read(legacy / f"block_{i}_{min(i + BLOCK, n)}.json")
                    assert block_bounds(block) == (i, min(i + BLOCK, n))
                for key in ("fields", "background", "geometry"):
                    dst = d / (key + ".npy")
                    src = legacy / dst.name
                    if not dst.exists():
                        dst.symlink_to(src)
                    assert dst.resolve() == src.resolve()
                x = np.load(d / "fields.npy", mmap_mode="r")
                b = np.load(d / "background.npy")
                geometry = np.load(d / "geometry.npy")
                for i in (0, n//2, n-1):
                    xr, br, gr = frame(f["flow_fields"][i], f.attrs)
                    for a, v in ((xr, x[i]), (br, b[i]), (gr, geometry)):
                        np.testing.assert_array_equal(a, v)
    record(CACHE / "segments.json", segments)
    chunks = [(i, min(i + BLOCK, SIZES[0])) for i in range(0, SIZES[0], BLOCK)]
    mp_context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_context) as workers:
        tasks = [(chunk, CACHE, NATIVE) for chunk in chunks]
        for j, _ in enumerate(workers.map(_normalize_block_task, tasks), 1):
            if j % 8 == 0 or j == len(chunks):
                print("normalized Re300k blocks", j, len(chunks), flush=True)
    record(CACHE / "normalized.json", dict(frames=list(SIZES), full_native=True,
                                           re3m_normalization_reference=str(NORMAL), re3m_exact_native_spots=[0,1000,2000]))


def export():
    from flow3d.training.artifact import prepare_frozen_checkpoint
    target = CACHE / "codec"
    target.mkdir(exist_ok=True)
    data = MODEL / "g50_stage1_full3/data"
    identity = data / "stage1_identity.json"
    finished = target / "frozen.json"
    if finished.exists():
        r = read(finished)
        assert r["trained_checkpoint_sha256"] == SELECTED and sha256_file(r["path"]) == r["sha256"]
        return
    _, path, contract, origin, digest = prepare_frozen_checkpoint(
        MODEL / "g51_stage1_convergence", target, read(identity), dataset_dir=data)
    assert digest == SELECTED
    record(finished, dict(path=str(path), sha256=sha256_file(path), trained_checkpoint_sha256=digest,
                          weight_source=origin, stage1_identity_sha256=sha256_file(identity),
                          split_sha256=contract["split_sha256"], blind_used=False))


def publish_v2_manifest(cache_dir, codec_path, contract, segments_path, file_entries):
    cache_dir = Path(cache_dir).resolve()
    codec_path = Path(codec_path).resolve()
    segments_path = Path(segments_path).resolve()
    codec_digest = sha256_file(codec_path)
    staged_codec = cache_dir / codec_path.name
    if staged_codec.resolve() != codec_path:
        if staged_codec.exists():
            if sha256_file(staged_codec) != codec_digest:
                staged_codec.unlink()
                shutil.copy2(codec_path, staged_codec)
        else:
            try:
                os.link(codec_path, staged_codec)
            except OSError:
                shutil.copy2(codec_path, staged_codec)
    shards = [Path(row["z"]).resolve().relative_to(cache_dir).as_posix() for row in file_entries]
    index = {
        "format": "flow3d.stage2.latents.v1",
        "checkpoint_sha256": codec_digest,
        "contract_sha256": sha256_json(contract),
        "segments_path": segments_path.relative_to(cache_dir).as_posix(),
        "segments_sha256": sha256_file(segments_path),
        "shards": shards,
        "files": file_entries,
        "blind_used": False,
    }
    index_path = cache_dir / "index.json"
    record(index_path, index)
    manager = CheckpointManager(cache_dir, contract=contract)
    manifest_path = cache_dir / "cache_manifest.json"
    return manager.create_frozen_manifest(
        staged_codec, contract=contract, output_path=manifest_path, cache_index=index_path.name
    )


def encode():
    import torch
    from flow3d.data.latent_cache import _model_from_payload
    export()
    segs = read(CACHE / "segments.json")
    design = read(MODEL / "g30_stage2_training_seeds/study_design.json")
    fc = read(CACHE / "codec/frozen.json")
    flags = design["codec_precision"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = flags["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = flags["cudnn_tf32"]
    torch.backends.cudnn.benchmark = flags["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = flags["cudnn_deterministic"]
    codec_path = Path(fc["path"])
    payload = CheckpointManager(codec_path.parent).verify_checkpoint(codec_path, expected_sha256=fc["sha256"])
    contract = payload["contract"]
    model = _model_from_payload(payload, "cuda")
    del payload
    assert not any(p.requires_grad for p in model.parameters())
    with torch.inference_mode():
        for slot in (1, 0):
            d = directory(slot)
            ready = d / "encoded.json"
            if ready.exists():
                prior = read(ready)
                assert prior["codec"] == fc["sha256"] and sha256_file(prior["z"]) == prior["sha256"]
                continue
            n = SIZES[slot]
            latent = d / "z.npy"
            partial = d / "z.partial.npy"
            z = np.lib.format.open_memmap(partial, "w+", np.float32, (n, 256, 8, 12, 24))
            x = np.load(d / "fields.npy", mmap_mode="r")
            g = torch.from_numpy(np.load(d / "geometry.npy")[None]).cuda()
            for i in range(n):
                if slot == 0 and i % BLOCK == 0:
                    tag = d / f"block_{i}_{min(i + BLOCK, n)}.json"
                    while not tag.exists():
                        time.sleep(1)
                v = model.encode(torch.from_numpy(x[i:i + 1].copy()).cuda(), g)[0].float()
                assert torch.isfinite(v).all().item(), (slot, i)
                z[i] = v.cpu().numpy()
                if (i + 1) % 200 == 0 or i + 1 == n:
                    print("encoded", CASES[slot], i + 1, n, flush=True)
            del z
            partial.replace(latent)
            b, geom, fields = [d / name for name in ("background.npy", "geometry.npy", "fields.npy")]
            record(ready, dict(slot=slot, case_id=CASES[slot], frames=n, z=str(latent), b=str(b),
                               sha256=sha256_file(latent), b_sha256=sha256_file(b), codec=fc["sha256"],
                               fields=str(fields), geometry=str(geom), geometry_sha256=sha256_file(geom),
                               source_path=str(source(slot)), source_sha256=segs[slot]["full_file_sha256"]))
    print("encoding complete", flush=True)
    while not (CACHE / "normalized.json").exists():
        time.sleep(1)
    checksum = CACHE / "source.sha256"
    if checksum.exists():
        verified = {line.split()[1]: line.split()[0] for line in checksum.read_text().splitlines()}
    else:
        verified = {str(source(i)): sha256_file(source(i)) for i in range(2)}
    assert all(verified[str(source(i))] == segs[i]["full_file_sha256"] for i in range(2))
    file_entries = [read(directory(i) / "encoded.json") for i in range(2)]
    record(CACHE / "manifest.json", dict(codec_path=fc["path"], codec_sha256=fc["sha256"],
           trained_checkpoint_sha256=fc["trained_checkpoint_sha256"], codec_precision=flags, encoder_batch=1,
           clip_weights_sha256=design["clip_weights_sha256"], stage2_ancestors=2, frame_count=sum(SIZES),
           segments_path=str(CACHE / "segments.json"), segments_sha256=sha256_file(CACHE / "segments.json"),
           files=file_entries, sources_sha256=verified, blind_used=False))
    publish_v2_manifest(CACHE, codec_path, contract, CACHE / "segments.json", file_entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["export", "normalize", "encode"])
    action = parser.parse_args().action
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ("." + action + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"export": export, "normalize": normalize, "encode": encode}[action]()
