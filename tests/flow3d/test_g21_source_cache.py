"""Admission checks and exact overlap when extending the frozen training cache."""
import importlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch


@pytest.fixture
def prepare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("prepare_g21_sequences")
    monkeypatch.setattr(module, "CASES", {"test": (6, .02)})
    return module


def make_volume(path, steps):
    shape = (2, 3, 4)
    with h5py.File(path, "w") as h:
        for k, value in {
            "u0_m_s": 1., "density_kg_m3": 1., "kinematic_viscosity_m2_s": .001,
            "cylinder_diameter_m": 1., "reynolds_number": 1000., "source_model": "solver-a.mph",
            "channel_units": "nondimensional", "tensor_channels": "u,v,w,p,sdf,mask",
        }.items():
            h.attrs[k] = value
        h["coordinates/x"] = np.arange(shape[-1], dtype="f4")
        h["step_indices"] = steps
        h["time_physical_s"] = (steps-1)*.02
        h["time_nondim_ctu"] = (steps-1)*.02
        frames = np.ones((len(steps), 6, *shape), dtype="f4")
        frames[:,5] = 0.
        for i, step in enumerate(steps):
            frames[i,:4] = np.arange(4*np.prod(shape)).reshape(4,*shape) + step
        h["flow_fields"] = frames


def test_encode_full_cfd_and_check_each_overlap(prepare, tmp_path):
    full, tailfile = tmp_path/"full.h5", tmp_path/"tail.h5"
    make_volume(full, np.arange(1,7))
    make_volume(tailfile, np.arange(4,7))
    norm = prepare.Flow3DNormalizer()

    class Encoder:
        def encode(self, field, geometry):
            return field[:, :, :1, :1, :1]

    with h5py.File(tailfile) as f:
        samples = [prepare.frame_sample(f, i, "test", norm, (1.,1.,1.)) for i in range(3)]
    base = {"trajectory_id":"test", "ancestor_id":"solver-a.mph", "spacing_m":(1.,1.,1.),
            "spacing_star":(1.,1.,1.), "conditions":{}, "geometry":samples[0]["geometry"].numpy(),
            "step_indices":[s["step_index"] for s in samples], "time_physical_s":[s["time_physical_s"] for s in samples],
            "time_nondim_ctu":[s["time_nondim_ctu"] for s in samples],
            "z_clean":np.stack([s["norm_field"].numpy()[:, :1, :1, :1] for s in samples]),
            "b":np.stack([s["b"].numpy() for s in samples])}
    def encode():
        return prepare.encode_source(tmp_path, full, tailfile, base, Encoder(), norm, torch.device("cpu"),
                                     "test", 0, prepare.sha256_file(full), prepare.sha256_file(tailfile))

    row = encode()
    assert row["step_indices"] == list(range(1,7)) and row["matched_tail_frames"] == 3
    assert row["overlap_max_abs_z"] == 0.
    assert prepare.array_file(tmp_path, row["b_file"], row["b_sha256"]).shape == (6,6)
    with h5py.File(full, "r+") as f:
        f["flow_fields"][4,0,0,0,0] += 1
    with pytest.raises(AssertionError):
        encode()


@pytest.mark.parametrize("steps,seconds", [([1,2,4],[0.,.02,.04]),([1,2,3],[0.,.02,.05])])
def test_reject_disjoint_or_mistimed_native_steps(prepare, steps, seconds):
    with pytest.raises((ValueError,AssertionError)):
        prepare.validate_clocks(np.asarray(steps), np.asarray(seconds), np.asarray(seconds),
                                start=1, stop=3, dt=.02, u0=1., diameter=1.)


@pytest.mark.parametrize("flag", [False, "False", 1])
def test_rejects_false_and_non_boolean_ground_truth_flags(prepare, tmp_path, flag):
    full, tail = tmp_path / "full.h5", tmp_path / "tail.h5"
    make_volume(full, np.arange(1, 7))
    make_volume(tail, np.arange(4, 7))
    with h5py.File(full, "r+") as source, h5py.File(tail) as reference:
        source.attrs["ground_truth_verified"] = flag
        with pytest.raises(ValueError, match="upstream source flags"):
            prepare.validate_volume(source, reference, "test", "solver-a.mph", {})


@pytest.mark.parametrize(("change", "error"), [
    ("conditions", "frozen G20 index"),
    ("legacy_conditions", "frozen G20 index"),
    ("source_digest", "upstream evidence"),
    ("evidence_bytes", "upstream evidence"),
    ("malformed_digest", "filename-to-SHA256"),
])
def test_loader_checks_source_evidence_and_frozen_conditions(prepare, tmp_path, monkeypatch, change, error):
    archive = tmp_path / "archive"
    frozen = archive / "g20_matched_head_pair/rms_b/cache/index.json"
    frozen.parent.mkdir(parents=True)
    split_hash = "a" * 64
    sources = tmp_path / "registered.json"
    sources.write_text(json.dumps({"registration_sha256": split_hash}))
    monkeypatch.setattr(prepare, "PROJECT_SOURCES", sources)
    case = "test_wm_50steps"
    tail = {"trajectory_id": case, "ancestor_id": "case.mph", "split": "train", "file_name": case+".h5",
            "conditions": {"text_prompt": "registered"}, "spacing_m": [1., 1., 1.], "spacing_star": [1., 1., 1.]}
    index = {"checkpoint_sha256": prepare.CODEC_DIGEST, "downstream_split_sha256": split_hash,
             "segments": [tail], "split_identity": {"files": {tail["file_name"]: "b"*64}}}
    frozen.write_text(json.dumps(index))
    monkeypatch.setattr(prepare, "INDEX_DIGEST", prepare.sha256_file(frozen))
    folder = tmp_path / "data"
    folder.mkdir()
    source_name = "test_wm_full_trajectory.h5"
    evidence = json.dumps({source_name: ("x" if change == "malformed_digest" else "c") * 64}).encode()
    folder_for_evidence = folder
    if change == "legacy_conditions":
        folder_for_evidence = folder.parent / "sources"
        folder_for_evidence.mkdir()
    (folder_for_evidence / prepare.SOURCE_HASHES).write_bytes(evidence + (b"\n" if change == "evidence_bytes" else b""))
    record = {**tail, "case": "test", "first_step": 1, "last_step": 6, "file_name": source_name,
              "source_sha256": ("d" if change == "source_digest" else "c") * 64, "registered_tail_sha256": "b"*64}
    if change in {"conditions", "legacy_conditions"}:
        record["conditions"] = {"text_prompt": "changed"}
    manifest = dict(format=prepare.FORMAT, cache_manifest_sha256=prepare.CACHE_DIGEST,
                    source_split_sha256=split_hash, frozen_index_sha256=prepare.INDEX_DIGEST,
                    codec_sha256=prepare.CODEC_DIGEST, stage1_original_checkpoint_sha256=prepare.STAGE1_DIGEST,
                    source_evidence_sha256=prepare.sha256_bytes(evidence), tail_frames=None, segments=[record])
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        prepare.load_g21_sequences(folder, archive_root=archive)
