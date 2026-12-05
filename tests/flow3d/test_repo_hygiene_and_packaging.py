"""Tests for repository hygiene, packaging, portable paths, and doc links."""

from __future__ import annotations

import hashlib
import importlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_LOCAL_PATH_RE = re.compile(r"(/root/|/autodl-tmp/|[A-Z]:[/\\])")
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _git_ls_files(*paths: str) -> list[str]:
    cmd = ["git", "-C", str(REPO_ROOT), "-c", "core.quotepath=false", "ls-files", *paths]
    out = subprocess.check_output(cmd, text=True)
    return [line for line in out.splitlines() if line.strip()]


def test_share_json_untracked_and_ignored() -> None:
    tracked = set(_git_ls_files())
    assert "share.json" not in tracked

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "share.json" in gitignore
    assert "*.tmp" in gitignore

    for sample in ("share.json", "diagnostic.tmp", "cache.tmp.json"):
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", sample],
            check=False,
        )
        assert proc.returncode == 0, f"{sample} should be matched by .gitignore"


def test_markdown_links_and_local_paths_in_tracked_docs_and_readme() -> None:
    tracked = set(_git_ls_files())
    tracked_md = ["README.md"] + [p for p in _git_ls_files("docs/") if p.endswith(".md")]

    for rel in tracked_md:
        path = REPO_ROOT / rel
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(/root/|/autodl-tmp/)", text), f"Hardcoded local path remains in {rel}"

        for line_no, line in enumerate(text.splitlines(), 1):
            for match in MARKDOWN_LINK_RE.finditer(line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target_clean = target.split("#", 1)[0].split("?", 1)[0]
                if not target_clean:
                    continue
                assert not target_clean.startswith("/"), f"Absolute markdown link in {rel}:{line_no}: {target}"
                resolved = (path.parent / target_clean).resolve()
                assert resolved.exists(), f"Broken relative link in {rel}:{line_no}: {target}"
                rel_to_root = resolved.relative_to(REPO_ROOT.resolve()).as_posix()
                assert rel_to_root in tracked, f"Link points to untracked file in {rel}:{line_no}: {target}"


def test_readme_documents_g49_to_g52_without_share_json() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "share.json" not in readme
    for tag in ("G49", "G50", "G51", "G52"):
        assert tag in readme


def test_pyproject_packaging_and_clean_imports_without_cwd_hacks(tmp_path: Path) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert "stage1_sources.json" in pyproject["tool"]["setuptools"]["package-data"]["flow3d.data"]

    scripts = pyproject["project"]["scripts"]
    assert "flow3d-inspect" in scripts
    assert "flow3d-forecast" in scripts
    assert "flow3d-predict" in scripts

    for entry_name, target in scripts.items():
        mod_name, attr = target.split(":", 1)
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, attr)), f"Entrypoint {entry_name} -> {target} is not callable"

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import flow3d, stage1, flow3d.data.stage1_sources as s, "
        "flow3d.cli.inspect_data, flow3d.cli.forecast, flow3d.cli.predict_from_history; "
        "assert s.PROJECT_SOURCES.is_file(); "
        "print(flow3d.__file__)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert Path(proc.stdout.strip()).resolve() == (REPO_ROOT / "src" / "flow3d" / "__init__.py").resolve()


def test_stage1_sources_and_configs_have_no_hardcoded_local_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    from flow3d.data import stage1_sources

    src_text = (REPO_ROOT / "src/flow3d/data/stage1_sources.py").read_text(encoding="utf-8")
    assert not FORBIDDEN_LOCAL_PATH_RE.search(src_text)

    monkeypatch.delenv("FLOW3D_DATASET_DIR", raising=False)
    monkeypatch.delenv("HYDRODISTURB_DATASET_DIR", raising=False)
    default_ds = stage1_sources.default_project_dataset()
    assert not default_ds.is_absolute()

    monkeypatch.setenv("FLOW3D_DATASET_DIR", "/custom/world_model")
    assert stage1_sources.default_project_dataset() == Path("/custom/world_model")

    for cfg_path in sorted((REPO_ROOT / "configs/flow3d").glob("*.yaml")):
        cfg_text = cfg_path.read_text(encoding="utf-8")
        assert not FORBIDDEN_LOCAL_PATH_RE.search(cfg_text), f"Hardcoded local path in {cfg_path}"
        parsed = yaml.safe_load(cfg_text)
        if isinstance(parsed, dict) and "reference_sha256" in parsed:
            ref_path = REPO_ROOT / parsed["reference"]
            actual_sha = hashlib.sha256(ref_path.read_bytes()).hexdigest()
            assert actual_sha == parsed["reference_sha256"], f"reference_sha256 mismatch in {cfg_path.name}"
