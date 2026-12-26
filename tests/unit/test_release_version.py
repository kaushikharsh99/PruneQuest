"""Tests for scripts/check_release_version.py release version guard."""

import importlib.util
import json
from pathlib import Path

import pytest


def _load_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "check_release_version.py"
    spec = importlib.util.spec_from_file_location("check_release_version", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_repo(tmp_path: Path, pyproject_v: str, init_v: str, frontend_v: str) -> Path:
    (tmp_path / "src" / "prunequest").mkdir(parents=True)
    (tmp_path / "frontend").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "prunequest"\nversion = "{pyproject_v}"\n\n[tool.ruff]\nline-length = 120\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "prunequest" / "__init__.py").write_text(
        f'__version__ = "{init_v}"\n',
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "package.json").write_text(
        json.dumps({"name": "prunequest-studio-frontend", "version": frontend_v}),
        encoding="utf-8",
    )
    return tmp_path


def test_repo_versions_match():
    mod = _load_module()
    repo_root = Path(__file__).resolve().parents[2]
    version = mod.validate_release_version(repo_root)
    assert version
    assert mod.validate_release_version(repo_root, tag=f"v{version}") == version
    assert mod.validate_release_version(repo_root, tag=f"refs/tags/v{version}") == version


def test_mismatch_across_files_fails(tmp_path):
    mod = _load_module()
    _write_repo(tmp_path, "0.3.0", "0.3.0", "0.2.9")
    with pytest.raises(ValueError, match="Version mismatch"):
        mod.validate_release_version(tmp_path)


def test_tag_mismatch_fails(tmp_path):
    mod = _load_module()
    _write_repo(tmp_path, "0.3.0", "0.3.0", "0.3.0")
    with pytest.raises(ValueError, match="does not match"):
        mod.validate_release_version(tmp_path, tag="v0.3.1")


def test_cli_exit_codes(tmp_path):
    mod = _load_module()
    _write_repo(tmp_path, "0.3.0", "0.3.0", "0.3.0")
    assert mod.main(["--repo-root", str(tmp_path), "--tag", "v0.3.0"]) == 0
    assert mod.main(["--repo-root", str(tmp_path), "--tag", "v0.4.0"]) == 1
