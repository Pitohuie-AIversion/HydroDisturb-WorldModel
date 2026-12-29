"""Select the registered Stage 1 population before discovering or loading CFD fields."""

import json
import os
from pathlib import Path, PureWindowsPath
from typing import Sequence

from flow3d.contracts import PhysicsContractError
from flow3d.data.adapters import _admit_manifest_row, _audit_files, _source_key
from stage1.io.manifest import sha256_file


def default_project_dataset() -> Path:
    """Return the default dataset directory from FLOW3D_DATASET_DIR or a portable relative path."""
    env = os.environ.get("FLOW3D_DATASET_DIR") or os.environ.get("HYDRODISTURB_DATASET_DIR")
    if env:
        return Path(env)
    return Path("datasets/world_model")


PROJECT_DATASET = default_project_dataset()
PROJECT_SOURCES = Path(__file__).with_name("stage1_sources.json")


def resolve_stage1_files(
    dataset_dir: str | Path, requested: Sequence[str] | None = None, *,
    verified_hashes: dict[str, str] | None = None,
) -> list[str] | None:
    """Project copies use the same registered ancestors and bytes. Independent datasets use their own inventory."""
    directory = Path(dataset_dir).resolve()
    registration = json.loads(PROJECT_SOURCES.read_text(encoding="utf-8"))
    manifest, tier, audit = _audit_files(directory)
    rows = manifest["trajectories"]
    allowed = registration["stage1"]
    protected = set(registration["downstream_ancestor_ids"]) | set(registration["reserved_ancestor_ids"])
    known = {s["ancestor_id"] for s in allowed.values()} | protected

    def identities(row):
        return {_source_key(row[key]) for key in ("source_model", "ancestor_id") if isinstance(row.get(key), str)}

    belongs_to_project = (
        directory == PROJECT_DATASET.resolve()
        or _source_key(manifest.get("dataset_dir") or "") == registration["source_dataset"]
        or any(identities(row) & known for row in rows)
    )
    if not belongs_to_project:
        return None if requested is None else list(requested)

    selected = list(allowed) if requested is None else list(requested)
    if not selected or len(set(selected)) != len(selected) or set(selected) - allowed.keys():
        raise PhysicsContractError(f"project Stage 1 requires a selection from its registered files: {sorted(allowed)}")
    # Check every role before accessing even the first trajectory payload.
    for name in selected:
        matches = [r for r in rows if r.get("file_name") == name]
        if len(matches) != 1:
            raise PhysicsContractError(f"missing or ambiguous registered Stage 1 source: {name}")
        row = matches[0]
        ancestor, _ = _admit_manifest_row(row, manifest, tier, audit)
        expected = allowed[name]["ancestor_id"]
        if _source_key(ancestor) != expected or _source_key(row["source_model"]) != expected:
            raise PhysicsContractError(f"{name}: solver or ancestor differs from Stage 1 registration")
    protected_files = []
    for row in rows:
        if identities(row) & protected:
            name = row["file_name"]
            if not name or PureWindowsPath(name).name != name:
                raise PhysicsContractError("invalid protected trajectory filename")
            source = directory / name
            if source.is_file():
                protected_files.append(source)
    for name in selected:
        source = directory / name
        if any(source.samefile(heldout) for heldout in protected_files):
            raise PhysicsContractError(f"{name}: Stage 1 source links to a protected trajectory")
        if sha256_file(source) != allowed[name]["sha256"]:
            raise PhysicsContractError(f"{name}: trajectory bytes differ from Stage 1 registration")
    if verified_hashes is not None:
        verified_hashes.update({name: allowed[name]["sha256"] for name in selected})
    return selected
