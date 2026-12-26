"""
Installation detection, upgrade, and uninstall lifecycle helpers for PruneQuest.

Designed to stay dependency-free (stdlib only) so `prunequest update` and
`prunequest uninstall` work cleanly in every install mode:
- Managed isolated venv created by `scripts/install.{sh,ps1}` (`~/.prunequest/env`)
- `uv tool` environment
- Editable local git checkout
- Standard pip / virtualenv install
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Literal, Mapping, Optional, Sequence

InstallMode = Literal["managed_env", "uv_tool", "editable", "pip"]
InstallSource = Literal["auto", "git", "pypi"]

DEFAULT_REPO_URL = "https://github.com/kaushikharsh99/PruneQuest.git"
DEFAULT_MANAGED_BIN_NAMES = ("prunequest", "flap")
_VERSION_RE = re.compile(r"^v?[0-9A-Za-z._-]+$")
_EXTRA_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class InstallInfo:
    mode: InstallMode
    python_executable: Path
    prunequest_home: Path
    env_dir: Optional[Path] = None
    repo_root: Optional[Path] = None
    shims: List[Path] = field(default_factory=list)


@dataclass(frozen=True)
class LifecyclePlan:
    action: Literal["update", "uninstall"]
    mode: InstallMode
    commands: List[List[str]] = field(default_factory=list)
    remove_paths: List[Path] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _resolve_prunequest_home(home: Optional[Path], env: Mapping[str, str]) -> Path:
    raw = env.get("PRUNEQUEST_HOME")
    if raw:
        return Path(raw).expanduser().resolve()
    base_home = (home or Path.home()).expanduser().resolve()
    return base_home / ".prunequest"


def _uv_tool_roots(home: Optional[Path], env: Mapping[str, str]) -> List[Path]:
    roots: List[Path] = []
    base_home = (home or Path.home()).expanduser().resolve()
    if env.get("UV_TOOL_DIR"):
        roots.append(Path(env["UV_TOOL_DIR"]).expanduser().resolve())
    if env.get("XDG_DATA_HOME"):
        roots.append(Path(env["XDG_DATA_HOME"]).expanduser().resolve() / "uv" / "tools")
    roots.append(base_home / ".local" / "share" / "uv" / "tools")
    if env.get("APPDATA"):
        roots.append(Path(env["APPDATA"]).expanduser().resolve() / "uv" / "tools")
    return roots


def _find_editable_repo_root(package_file: Path) -> Optional[Path]:
    resolved = package_file.resolve()
    # Expected layout: <repo>/src/prunequest/__init__.py
    parents = resolved.parents
    if len(parents) >= 3:
        candidate = parents[2]
        if (candidate / "pyproject.toml").is_file() and (candidate / ".git").exists():
            return candidate
    return None


def _discover_managed_shims(prunequest_home: Path, home: Optional[Path]) -> List[Path]:
    base_home = (home or Path.home()).expanduser().resolve()
    candidates: List[Path] = []
    posix_bin = base_home / ".local" / "bin"
    win_bin = prunequest_home / "bin"

    for name in DEFAULT_MANAGED_BIN_NAMES:
        shim = posix_bin / name
        if shim.is_symlink() or shim.is_file():
            try:
                if shim.is_symlink() and _is_within(shim.resolve(), prunequest_home):
                    candidates.append(shim)
                elif shim.is_file():
                    text = shim.read_text(encoding="utf-8", errors="ignore")
                    if str(prunequest_home) in text:
                        candidates.append(shim)
            except OSError:
                continue

        for ext in (".cmd", ".bat", ".exe", ""):
            w_shim = win_bin / f"{name}{ext}"
            if w_shim.exists() or w_shim.is_symlink():
                candidates.append(w_shim)
    return candidates


def detect_install_info(
    executable: Optional[Path | str] = None,
    package_file: Optional[Path | str] = None,
    home: Optional[Path | str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> InstallInfo:
    """Detects how PruneQuest is currently installed."""
    active_env = os.environ if env is None else env
    base_home = Path(home) if home is not None else Path.home()
    pq_home = _resolve_prunequest_home(base_home, active_env)
    exe_path = Path(executable or sys.executable).expanduser().resolve()
    pkg_path = Path(package_file or Path(__file__).with_name("__init__.py")).expanduser().resolve()

    managed_env_dir = pq_home / "env"
    if _is_within(exe_path, managed_env_dir):
        return InstallInfo(
            mode="managed_env",
            python_executable=exe_path,
            prunequest_home=pq_home,
            env_dir=managed_env_dir,
            shims=_discover_managed_shims(pq_home, base_home),
        )

    for tool_root in _uv_tool_roots(base_home, active_env):
        if _is_within(exe_path, tool_root):
            return InstallInfo(
                mode="uv_tool",
                python_executable=exe_path,
                prunequest_home=pq_home,
                env_dir=tool_root / "prunequest",
            )

    repo_root = _find_editable_repo_root(pkg_path)
    if repo_root is not None:
        return InstallInfo(
            mode="editable",
            python_executable=exe_path,
            prunequest_home=pq_home,
            repo_root=repo_root,
        )

    return InstallInfo(
        mode="pip",
        python_executable=exe_path,
        prunequest_home=pq_home,
    )


def _format_extras(extras: Optional[Sequence[str]]) -> str:
    if not extras:
        return ""
    cleaned: List[str] = []
    for raw in extras:
        for item in raw.split(","):
            name = item.strip().lower()
            if not name:
                continue
            if not _EXTRA_RE.fullmatch(name):
                raise ValueError(f"Invalid extra name '{item}'. Use alphanumeric names like 'studio' or 'eval'.")
            if name not in cleaned:
                cleaned.append(name)
    return f"[{','.join(cleaned)}]" if cleaned else ""


def _resolve_target_spec(
    source: InstallSource,
    version: Optional[str],
    extras: Optional[Sequence[str]],
    repo_url: str,
) -> tuple[str, InstallSource]:
    extras_part = _format_extras(extras)
    clean_version: Optional[str] = None
    if version is not None and version.strip():
        clean_version = version.strip()
        if not _VERSION_RE.fullmatch(clean_version):
            raise ValueError(f"Invalid version/ref '{version}'.")

    # While PyPI is not published yet, 'auto' defaults to GitHub source installs.
    effective_source: InstallSource = "git" if source == "auto" else source
    if effective_source == "pypi":
        if clean_version:
            pin = clean_version.lstrip("v")
            return f"prunequest{extras_part}=={pin}", "pypi"
        return f"prunequest{extras_part}", "pypi"

    ref = f"@{clean_version}" if clean_version else ""
    pkg_name = f"prunequest{extras_part}" if extras_part else "prunequest"
    return f"{pkg_name} @ git+{repo_url}{ref}", "git"


def _git_is_dirty(repo_root: Path) -> bool:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return False
    return bool(res.stdout.strip())


def build_update_plan(
    info: InstallInfo,
    source: InstallSource = "auto",
    version: Optional[str] = None,
    extras: Optional[Sequence[str]] = None,
    repo_url: str = DEFAULT_REPO_URL,
    uv_bin: Optional[str] = None,
) -> LifecyclePlan:
    """Builds the ordered commands required to update PruneQuest for `info.mode`."""
    target_spec, effective_source = _resolve_target_spec(source, version, extras, repo_url)
    uv = uv_bin if uv_bin is not None else shutil.which("uv")
    commands: List[List[str]] = []
    notes: List[str] = []

    if info.mode == "managed_env":
        if uv:
            commands.append([uv, "pip", "install", "--python", str(info.python_executable), "--upgrade", target_spec])
        else:
            commands.append([str(info.python_executable), "-m", "pip", "install", "--upgrade", target_spec])
        notes.append(f"Updating managed environment at {info.env_dir or info.prunequest_home / 'env'}.")

    elif info.mode == "uv_tool":
        if not uv:
            raise RuntimeError("PruneQuest is installed as a uv tool, but 'uv' was not found on PATH.")
        if effective_source == "pypi" and not version and not extras:
            commands.append([uv, "tool", "upgrade", "prunequest"])
        else:
            commands.append([uv, "tool", "install", "--force", target_spec])
        notes.append("Updating uv tool installation.")

    elif info.mode == "editable":
        assert info.repo_root is not None
        if version:
            raise ValueError("--version is not supported for editable git checkouts; check out the desired tag manually.")
        commands.append(["git", "-C", str(info.repo_root), "pull", "--ff-only"])
        extras_part = _format_extras(extras)
        if uv:
            commands.append([uv, "pip", "install", "--python", str(info.python_executable), "-e", f"{info.repo_root}{extras_part}"])
        else:
            commands.append([str(info.python_executable), "-m", "pip", "install", "-e", f"{info.repo_root}{extras_part}"])
        notes.append(f"Editable checkout detected at {info.repo_root}.")

    else:
        commands.append([str(info.python_executable), "-m", "pip", "install", "--upgrade", target_spec])
        notes.append("Updating standard Python package installation.")

    return LifecyclePlan(action="update", mode=info.mode, commands=commands, notes=notes)


def build_uninstall_plan(
    info: InstallInfo,
    purge: bool = False,
    uv_bin: Optional[str] = None,
) -> LifecyclePlan:
    """Builds uninstall steps, preserving run artifacts unless `purge=True`."""
    uv = uv_bin if uv_bin is not None else shutil.which("uv")
    commands: List[List[str]] = []
    remove_paths: List[Path] = []
    notes: List[str] = []

    if info.mode == "managed_env":
        if info.env_dir is not None:
            remove_paths.append(info.env_dir)
        remove_paths.extend(info.shims)
        win_bin = info.prunequest_home / "bin"
        if win_bin.exists():
            remove_paths.append(win_bin)
        if purge:
            remove_paths.append(info.prunequest_home)
            notes.append(f"Purging all managed files under {info.prunequest_home}.")
        else:
            notes.append("Keeping run artifacts and local data untouched (pass --purge to remove managed data).")

    elif info.mode == "uv_tool":
        if not uv:
            raise RuntimeError("PruneQuest is installed as a uv tool, but 'uv' was not found on PATH.")
        commands.append([uv, "tool", "uninstall", "prunequest"])
        if purge and info.prunequest_home.exists():
            remove_paths.append(info.prunequest_home)
        else:
            notes.append("Keeping run artifacts and ~/.prunequest untouched (pass --purge to remove managed data).")

    else:
        commands.append([str(info.python_executable), "-m", "pip", "uninstall", "-y", "prunequest"])
        if purge and info.prunequest_home.exists():
            remove_paths.append(info.prunequest_home)
        notes.append("Keeping workspace run artifacts untouched.")
        if info.mode == "editable" and info.repo_root is not None:
            notes.append(f"Source repository at {info.repo_root} is preserved.")

    return LifecyclePlan(
        action="uninstall",
        mode=info.mode,
        commands=commands,
        remove_paths=remove_paths,
        notes=notes,
    )


def execute_lifecycle_plan(
    plan: LifecyclePlan,
    info: InstallInfo,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Executes (or previews) a LifecyclePlan safely."""
    if plan.action == "update" and plan.mode == "editable" and info.repo_root is not None and not dry_run:
        if _git_is_dirty(info.repo_root):
            raise RuntimeError(
                f"Editable repository at {info.repo_root} has uncommitted changes. "
                "Commit or stash them before running 'prunequest update'."
            )

    executed_commands: List[List[str]] = []
    removed_paths: List[str] = []

    if dry_run:
        return {
            "dry_run": True,
            "action": plan.action,
            "mode": plan.mode,
            "commands": plan.commands,
            "remove_paths": [str(p) for p in plan.remove_paths],
            "notes": plan.notes,
        }

    for cmd in plan.commands:
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")
        executed_commands.append(cmd)

    # Deduplicate while preserving child-before-parent order.
    seen: set[Path] = set()
    for path in plan.remove_paths:
        resolved = path.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.exists() and not resolved.is_symlink():
            continue
        if resolved.is_symlink() or resolved.is_file():
            resolved.unlink()
        else:
            shutil.rmtree(resolved)
        removed_paths.append(str(resolved))

    return {
        "dry_run": False,
        "action": plan.action,
        "mode": plan.mode,
        "commands": executed_commands,
        "remove_paths": removed_paths,
        "notes": plan.notes,
    }
