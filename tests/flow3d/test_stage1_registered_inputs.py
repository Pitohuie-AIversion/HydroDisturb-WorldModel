import hashlib
import json
from pathlib import Path
import runpy
import sys

import pytest

from flow3d.contracts import PhysicsContractError
from flow3d.data import dataset, stage1_sources


CLI = Path(__file__).resolve().parents[2] / "scripts/train_stage1_flow3d.py"


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    directory.mkdir()
    rows = []
    stage1 = {}
    for name in ("train-a", "train-b", "development", "blind"):
        solver = f"c:/solver/{name}/source.mph"
        filename = f"{name}.h5"
        rows.append({"file_name": filename, "case_id": name, "source_model": solver,
                     "ground_truth_verified": True, "reynolds_number": 1.})
        if name.startswith("train"):
            payload = name.encode()
            (directory / filename).write_bytes(payload)
            stage1[filename] = {"ancestor_id": solver, "sha256": hashlib.sha256(payload).hexdigest()}
    registration = {"source_dataset": "e:/upstream/archive", "stage1": stage1,
                    "downstream_ancestor_ids": [rows[-2]["source_model"]],
                    "reserved_ancestor_ids": [rows[-1]["source_model"]]}
    index = tmp_path / "registration.json"
    write_json(index, registration)
    monkeypatch.setattr(stage1_sources, "PROJECT_SOURCES", index)
    # Even with a relocated origin string, registered solver/ancestor IDs identify a mirror.
    write_json(directory / "manifest.json", {"dataset_dir": str(directory), "trajectories": rows})
    write_json(directory / "multi_re_tier1_certification_summary.json",
               {"cases": [{"case_dir": row["source_model"].rsplit("/", 1)[0], "target_Re": 1, "status": "PASS"}
                          for row in rows]})
    write_json(directory / "extraction_and_rampool_assessment.json",
               {"ram_pool_audit": {"integrity_checks": {}}})
    return directory, rows, list(stage1)


def test_default_and_explicit_subset(inventory):
    directory, _, training = inventory
    assert stage1_sources.resolve_stage1_files(directory) == training
    assert stage1_sources.resolve_stage1_files(directory, training[1:]) == training[1:]


@pytest.mark.parametrize("when", ["during_hash", "after_resolution"])
def test_registered_replacement_rejected_before_loading(inventory, monkeypatch, when):
    pytest.importorskip("torch")
    directory, _, training = inventory
    source = directory / training[0]
    replacement = directory / "pending.h5"
    replacement.write_bytes(b"updated")
    digest = stage1_sources.sha256_file
    resolve = dataset.resolve_stage1_files
    hashed = []

    def checked_hash(path):
        hashed.append(path.name)
        value = digest(path)
        if when == "during_hash" and path == source:
            replacement.replace(source)
        return value

    def checked_resolve(*args, **kwargs):
        names = resolve(*args, **kwargs)
        if when == "after_resolution":
            replacement.replace(source)
        return names

    monkeypatch.setattr(stage1_sources, "sha256_file", checked_hash)
    monkeypatch.setattr(dataset, "resolve_stage1_files", checked_resolve)
    monkeypatch.setattr(dataset, "load_world_model_h5_trajectory", lambda *a, **kw: pytest.fail("read new payload"))
    cache = {}
    with pytest.raises(PhysicsContractError, match="changed"):
        dataset.Flow3DH5Dataset.create_splits(directory, trajectory_cache=cache)
    assert not cache
    assert hashed == (training[:1] if when == "during_hash" else training)


@pytest.mark.parametrize("role", ["development", "blind"])
def test_renamed_protected_trajectory_rejected_before_read(inventory, monkeypatch, role):
    directory, rows, _ = inventory
    protected = next(r for r in rows if r["case_id"] == role)
    row = {**protected, "file_name": "alias.h5", "ancestor_id": protected["source_model"].upper(),
           "source_model": "c:/new-solver/branch.mph"}
    write_json(directory / "manifest.json", {"trajectories": [row]})
    monkeypatch.setattr(stage1_sources, "sha256_file", lambda *a: pytest.fail("read trajectory payload"))
    with pytest.raises(PhysicsContractError, match="registered files"):
        stage1_sources.resolve_stage1_files(directory, ["alias.h5"])


def test_reject_relabelled_and_changed_sources(inventory, monkeypatch):
    directory, rows, training = inventory
    (directory / training[0]).write_bytes(b"changed")
    with pytest.raises(PhysicsContractError, match="bytes differ"):
        stage1_sources.resolve_stage1_files(directory)
    # A nominal training filename now identifies the protected solver.
    rows[1]["source_model"] = rows[-1]["source_model"]
    write_json(directory / "manifest.json", {"trajectories": rows})
    monkeypatch.setattr(stage1_sources, "sha256_file", lambda *a: pytest.fail("read trajectory payload"))
    with pytest.raises(PhysicsContractError, match="solver or ancestor"):
        stage1_sources.resolve_stage1_files(directory)


def test_protected_link_rejected_before_read(inventory, monkeypatch):
    directory, rows, training = inventory
    protected = directory / rows[-1]["file_name"]
    protected.touch()
    (directory / training[0]).unlink()
    (directory / training[0]).symlink_to(protected)
    monkeypatch.setattr(stage1_sources, "sha256_file", lambda *a: pytest.fail("read trajectory payload"))
    with pytest.raises(PhysicsContractError, match="links to a protected"):
        stage1_sources.resolve_stage1_files(directory)


def test_independent_data_preserve_discovery_and_explicit_selection(inventory):
    directory, _, training = inventory
    write_json(directory / "manifest.json", {"trajectories": [{"file_name": training[0], "source_model": "local/other.mph"}]})
    assert stage1_sources.resolve_stage1_files(directory) is None
    assert stage1_sources.resolve_stage1_files(directory, training[:1]) == training[:1]


class StopBeforeLoading(Exception):
    pass


@pytest.mark.parametrize("entry", ["cli", "loaders", "create_splits", "constructor", "direct_train"])
def test_training_entry_selects_registered_files_before_loading(inventory, monkeypatch, tmp_path, entry):
    pytest.importorskip("torch")
    directory, _, training = inventory
    hashed = []
    digest = stage1_sources.sha256_file

    def track_hash(path):
        hashed.append(path.name)
        return digest(path)

    def first_load(path, **kwargs):
        assert path.name == training[0]
        assert hashed == training
        raise StopBeforeLoading

    monkeypatch.setattr(stage1_sources, "sha256_file", track_hash)
    monkeypatch.setattr(dataset, "load_world_model_h5_trajectory", first_load)
    monkeypatch.setattr(dataset, "inspect_world_model_dataset_manifest", lambda *_: pytest.fail("full dataset scan"))
    with pytest.raises(StopBeforeLoading):
        if entry == "cli":
            cli = runpy.run_path(str(CLI))
            monkeypatch.setattr(sys, "argv", [str(CLI), "--dataset-dir", str(directory),
                                              "--save-dir", str(tmp_path / "save"), "--num-gpus", "0"])
            monkeypatch.setitem(cli["main"].__globals__, "configure_elastic_hardware", lambda _: None)
            cli["main"]()
        elif entry == "loaders":
            dataset.create_stage1_dataloaders(directory)
        elif entry == "create_splits":
            dataset.Flow3DH5Dataset.create_splits(directory)
        elif entry == "constructor":
            dataset.Flow3DH5Dataset(directory)
        else:
            dataset.Flow3DH5Dataset(directory, split="train")


def test_role_checked_for_stage1_but_explicit_whole_trajectory_available_to_downstream(inventory, monkeypatch):
    pytest.importorskip("torch")
    directory, _, _ = inventory

    def first_load(path, **kwargs):
        assert path.name == "development.h5"
        raise StopBeforeLoading

    monkeypatch.setattr(dataset, "load_world_model_h5_trajectory", first_load)
    monkeypatch.setattr(stage1_sources, "sha256_file", lambda *_: pytest.fail("unexpected payload access"))
    with pytest.raises(PhysicsContractError, match="registered files"):
        dataset.Flow3DH5Dataset(directory, eligible_files=["development.h5"], split="train")
    with pytest.raises(PhysicsContractError, match="registered files"):
        dataset.Flow3DH5Dataset.create_splits(directory, eligible_files=["blind.h5"])
    with pytest.raises(StopBeforeLoading):
        dataset.Flow3DH5Dataset(directory, eligible_files=["development.h5"], split="all")
