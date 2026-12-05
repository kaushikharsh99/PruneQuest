# Contributing to PruneQuest

Thanks for contributing. Please open an issue for substantial changes so the intended behavior can be discussed before implementation. Small fixes and documentation corrections can go directly to a pull request.

## Development setup

```bash
git clone https://github.com/kaushikharsh99/PruneQuest.git
cd PruneQuest
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Optional extras: `eval` installs LM Evaluation Harness; `studio` installs web server dependencies. Install both with `python -m pip install -e '.[dev,eval,studio]'` if needed.

## Checks

Run focused checks for your change, then the relevant broader suite:

```bash
ruff check .
pytest tests/unit
```

The repository's pytest configuration adds `src` to the import path. Integration tests may require network access, model downloads, authentication, and significant memory. Inspect markers and fixtures before running them.

## Studio frontend

Use Node.js 22.22.2, the version pinned in CI. From the repository root, install the dependencies from `frontend/package-lock.json` and build Studio.

```bash
npm ci --prefix frontend
npm run build --prefix frontend
```

The build type-checks the frontend and writes the compiled application to `src/prunequest/studio/static/`. If you change frontend dependencies, update and commit `frontend/package-lock.json` with `frontend/package.json`.

For live development, install `.[dev,studio]` in your Python environment and start the API with `prunequest studio --port 8765 --no-browser`. In a second terminal, run `npm run dev --prefix frontend` and open the Vite URL. Vite proxies API requests to the Studio server on port 8765.

## Preparing a release

CI builds Studio from the lockfile before building the Python source distribution and wheel. It installs the wheel in a separate environment and verifies that Studio serves the newly built HTML and its referenced assets. For a version tag such as `v0.3.0`, use the `prunequest-distributions` artifact from the successful workflow run for publication. [Studio packaging workflow](.github/workflows/packages.yml)

To reproduce the package build and installed-wheel check locally, run the following from the repository root in a clean checkout.

```bash
(
  set -e
  repo="$(pwd)"
  package_check="$(mktemp -d)"
  npm ci --prefix frontend
  npm run build --prefix frontend
  python -m pip install build
  python -m build --outdir "$package_check/dist"
  python -m venv "$package_check/venv"
  wheel="$(find "$package_check/dist" -name '*.whl' -print -quit)"
  test_python="$package_check/venv/bin/python"
  "$test_python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
  "$test_python" -m pip install "${wheel}[studio]" httpx
  cd "$package_check"
  "$test_python" -I "$repo/scripts/verify_studio_wheel.py" \
    --expected-static "$repo/src/prunequest/studio/static"
)
```

## Engineering principles

- Keep model, pruning, evaluation, persistence, and UI responsibilities in their existing package areas.
- Do not describe masked weights as physical structural pruning or parameter/storage reduction.
- Treat architecture inspection, evaluation, pruning, export, and reload as separate capability claims.
- Prefer deterministic, CPU-only synthetic tests for new core behavior. Avoid making unit tests depend on remote models or datasets.
- Preserve benchmark split integrity and stable baselines in optimization workflows.
- Be mindful of model memory and checkpoint size. Avoid unnecessary simultaneous model copies.
- Update examples and docs when changing user-facing commands, config formats, defaults, or supported behavior.

## Pull requests

Keep changes focused, describe user-visible behavior and compatibility implications, and include the checks you ran. Do not commit credentials, downloaded weights, run outputs, or generated model checkpoints. Follow the [Code of Conduct](CODE_OF_CONDUCT.md).
