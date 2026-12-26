"""Validate that package versions stay synchronized and match a release tag."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


_PYPROJECT_VERSION_RE = re.compile(r'^\s*version\s*=\s*"([^"]+)"\s*$', re.MULTILINE)
_INIT_VERSION_RE = re.compile(r'^\s*__version__\s*=\s*"([^"]+)"\s*$', re.MULTILINE)


def read_versions(repo_root: Path) -> dict[str, str]:
    """Read versions from pyproject.toml, package __init__.py, and frontend package.json."""
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    project_section = pyproject_text.split("[project]", 1)[1].split("\n[", 1)[0]
    pyproject_match = _PYPROJECT_VERSION_RE.search(project_section)
    if not pyproject_match:
        raise ValueError("Could not find [project].version in pyproject.toml")

    init_text = (repo_root / "src" / "prunequest" / "__init__.py").read_text(encoding="utf-8")
    init_match = _INIT_VERSION_RE.search(init_text)
    if not init_match:
        raise ValueError("Could not find __version__ in src/prunequest/__init__.py")

    package_json = json.loads((repo_root / "frontend" / "package.json").read_text(encoding="utf-8"))
    frontend_version = package_json.get("version")
    if not isinstance(frontend_version, str) or not frontend_version.strip():
        raise ValueError("Could not find version in frontend/package.json")

    return {
        "pyproject.toml": pyproject_match.group(1),
        "src/prunequest/__init__.py": init_match.group(1),
        "frontend/package.json": frontend_version.strip(),
    }


def validate_release_version(repo_root: Path, tag: str | None = None) -> str:
    """Ensure all version sources match and, when provided, match the git tag."""
    versions = read_versions(repo_root)
    unique = set(versions.values())
    if len(unique) != 1:
        details = ", ".join(f"{path}={ver}" for path, ver in versions.items())
        raise ValueError(f"Version mismatch across repository files: {details}")

    version = next(iter(unique))
    if tag is not None:
        normalized_tag = tag.removeprefix("refs/tags/")
        expected_tag = f"v{version}"
        if normalized_tag != expected_tag:
            raise ValueError(
                f"Release tag '{normalized_tag}' does not match package version '{version}' "
                f"(expected '{expected_tag}')."
            )
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--tag", default=None, help="Git tag or ref (e.g. v0.3.0 or refs/tags/v0.3.0)")
    args = parser.parse_args(argv)

    try:
        version = validate_release_version(args.repo_root, tag=args.tag)
    except (OSError, ValueError, json.JSONDecodeError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Verified consistent PruneQuest version: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
