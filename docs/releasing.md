# Releasing PruneQuest (GitHub Releases & PyPI)

PruneQuest publishes distributions automatically from `.github/workflows/packages.yml` whenever a `v*` tag is pushed.

## One-time PyPI Trusted Publishing setup

No long-lived PyPI API token is required (and none should be stored in GitHub secrets).

1. Create a pending Trusted Publisher on [PyPI](https://pypi.org/manage/account/publishing/) with:
   - **PyPI Project Name**: `prunequest`
   - **Owner**: `kaushikharsh99`
   - **Repository name**: `PruneQuest`
   - **Workflow name**: `packages.yml`
   - **Environment name**: `pypi`
2. In GitHub repository settings (**Settings → Environments**), create an environment named `pypi` (optionally add required reviewers).

## Cutting a release

1. Bump the version in all three locations to the exact same value:
   - `pyproject.toml` (`[project].version`)
   - `src/prunequest/__init__.py` (`__version__`)
   - `frontend/package.json` (`version`)
2. Update `CHANGELOG.md`, run checks, and merge to `main`:

```bash
python3 scripts/check_release_version.py
ruff check .
pytest tests/unit/test_release_version.py
```

3. Tag and push `main`:

```bash
git checkout main && git pull origin main
git tag -a v0.3.0 -m "Release v0.3.0"
git push origin v0.3.0
```

## What CI runs on `v*` tags

1. `studio-frontend` builds `frontend/` with Node `22.22.2`.
2. `packaging-tests` validates the version consistency and tag match, builds the sdist and wheel across Python 3.10–3.12, installs the wheel in a clean venv, and runs `scripts/verify_studio_wheel.py` plus `tests/integration/test_packaging.py`.
3. `github-release` creates the GitHub Release with generated release notes and attaches `dist/*.whl` and `dist/*.tar.gz`.
4. `publish-pypi` uploads the verified distributions to PyPI via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish`).

The two publish jobs run independently after `packaging-tests` succeeds, so a GitHub Release still completes even if PyPI Trusted Publishing is not yet registered.
