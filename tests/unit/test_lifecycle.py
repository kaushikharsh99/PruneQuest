"""Unit tests for PruneQuest update/uninstall lifecycle helpers."""

from __future__ import annotations

from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from prunequest.cli import app
from prunequest.lifecycle import (
    InstallInfo,
    build_uninstall_plan,
    build_update_plan,
    detect_install_info,
    execute_lifecycle_plan,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def test_detect_managed_env_and_shims(tmp_path: Path):
    home = tmp_path / "home"
    pq_home = home / ".prunequest"
    env_py = pq_home / "env" / "bin" / "python"
    env_py.parent.mkdir(parents=True)
    env_py.write_text("", encoding="utf-8")

    local_bin = home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    shim = local_bin / "prunequest"
    shim.symlink_to(pq_home / "env" / "bin" / "prunequest")
    unrelated = local_bin / "flap"
    unrelated.write_text("#!/bin/sh\necho unrelated\n", encoding="utf-8")

    info = detect_install_info(executable=env_py, home=home, env={})
    assert info.mode == "managed_env"
    assert info.env_dir == (pq_home / "env").resolve()
    assert shim in info.shims
    assert unrelated not in info.shims


def test_detect_uv_tool_and_editable_modes(tmp_path: Path):
    home = tmp_path / "home"
    uv_py = home / ".local" / "share" / "uv" / "tools" / "prunequest" / "bin" / "python"
    uv_py.parent.mkdir(parents=True)
    uv_py.write_text("", encoding="utf-8")

    uv_info = detect_install_info(executable=uv_py, home=home, env={})
    assert uv_info.mode == "uv_tool"

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='prunequest'\n", encoding="utf-8")
    pkg_init = repo / "src" / "prunequest" / "__init__.py"
    pkg_init.parent.mkdir(parents=True)
    pkg_init.write_text("", encoding="utf-8")
    sys_py = tmp_path / "sys" / "bin" / "python"
    sys_py.parent.mkdir(parents=True)
    sys_py.write_text("", encoding="utf-8")

    editable_info = detect_install_info(executable=sys_py, package_file=pkg_init, home=home, env={})
    assert editable_info.mode == "editable"
    assert editable_info.repo_root == repo.resolve()


def test_build_update_plan_defaults_to_git_and_supports_pypi(tmp_path: Path):
    home = tmp_path / "home"
    env_py = home / ".prunequest" / "env" / "bin" / "python"
    env_py.parent.mkdir(parents=True)
    env_py.write_text("", encoding="utf-8")
    info = detect_install_info(executable=env_py, home=home, env={})

    git_plan = build_update_plan(info, source="auto", version="v0.3.0", extras=["studio"], uv_bin="/usr/bin/uv")
    assert git_plan.commands == [
        [
            "/usr/bin/uv",
            "pip",
            "install",
            "--python",
            str(env_py.resolve()),
            "--upgrade",
            "prunequest[studio] @ git+https://github.com/kaushikharsh99/PruneQuest.git@v0.3.0",
        ]
    ]

    pypi_plan = build_update_plan(info, source="pypi", version="v0.3.0", extras=["studio,eval"], uv_bin="")
    assert pypi_plan.commands == [
        [str(env_py.resolve()), "-m", "pip", "install", "--upgrade", "prunequest[studio,eval]==0.3.0"]
    ]

    with pytest.raises(ValueError, match="Invalid extra"):
        build_update_plan(info, extras=["bad extra!"], uv_bin="")


def test_build_uninstall_plan_preserves_runs_unless_purge(tmp_path: Path):
    home = tmp_path / "home"
    pq_home = home / ".prunequest"
    env_dir = pq_home / "env"
    env_py = env_dir / "bin" / "python"
    runs_dir = pq_home / "runs"
    env_py.parent.mkdir(parents=True)
    env_py.write_text("", encoding="utf-8")
    runs_dir.mkdir(parents=True)
    (runs_dir / "keep.json").write_text("{}", encoding="utf-8")

    info = detect_install_info(executable=env_py, home=home, env={})

    safe_plan = build_uninstall_plan(info, purge=False)
    assert pq_home.resolve() not in safe_plan.remove_paths
    assert env_dir.resolve() in safe_plan.remove_paths

    res = execute_lifecycle_plan(safe_plan, info, dry_run=False)
    assert not env_dir.exists()
    assert (runs_dir / "keep.json").exists()
    assert res["dry_run"] is False

    purge_plan = build_uninstall_plan(info, purge=True)
    assert pq_home.resolve() in purge_plan.remove_paths
    execute_lifecycle_plan(purge_plan, info, dry_run=False)
    assert not pq_home.exists()


def test_execute_update_blocks_dirty_editable_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='prunequest'\n", encoding="utf-8")
    pkg_init = repo / "src" / "prunequest" / "__init__.py"
    pkg_init.parent.mkdir(parents=True)
    pkg_init.write_text("", encoding="utf-8")
    py = tmp_path / "python"
    py.write_text("", encoding="utf-8")

    info = detect_install_info(executable=py, package_file=pkg_init, home=tmp_path, env={})
    plan = build_update_plan(info, uv_bin="")

    monkeypatch.setattr(
        "prunequest.lifecycle.subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=" M README.md\n"),
    )
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        execute_lifecycle_plan(plan, info, dry_run=False)


def test_cli_update_and_uninstall_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner = CliRunner()
    fake_info = InstallInfo(
        mode="managed_env",
        python_executable=tmp_path / ".prunequest" / "env" / "bin" / "python",
        prunequest_home=tmp_path / ".prunequest",
        env_dir=tmp_path / ".prunequest" / "env",
        shims=[tmp_path / ".local" / "bin" / "prunequest"],
    )
    monkeypatch.setattr("prunequest.lifecycle.detect_install_info", lambda: fake_info)

    upd = runner.invoke(
        app,
        ["update", "--source", "git", "--version", "v0.3.0", "--extra", "studio", "--dry-run"],
        env={"COLUMNS": "220", "NO_COLOR": "1"},
    )
    assert upd.exit_code == 0, upd.output
    clean_upd = _ANSI_RE.sub("", upd.stdout)
    assert "Dry run" in clean_upd
    assert "managed_env" in clean_upd
    assert "git+https://github.com/kaushikharsh99/PruneQuest.git@v0.3.0" in clean_upd

    bad = runner.invoke(app, ["update", "--source", "unknown"], env={"COLUMNS": "220", "NO_COLOR": "1"})
    assert bad.exit_code == 2

    uni = runner.invoke(
        app,
        ["uninstall", "--dry-run"],
        env={"COLUMNS": "220", "NO_COLOR": "1"},
    )
    assert uni.exit_code == 0, uni.output
    clean_uni = _ANSI_RE.sub("", uni.stdout)
    assert "Detected install mode: managed_env" in clean_uni
    assert "Dry run complete." in clean_uni
