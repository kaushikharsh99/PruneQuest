#!/usr/bin/env bash
# PruneQuest One-Command Installer for macOS, Linux, and WSL.
# Detects GPU hardware (CUDA, ROCm, Apple Silicon MPS, or CPU) and installs
# PruneQuest into an isolated environment with ~/.local/bin shims.

set -euo pipefail

REPO_URL="https://github.com/kaushikharsh99/PruneQuest.git"
PREFIX="${HOME}/.prunequest/env"
BIN_DIR="${HOME}/.local/bin"
EXTRAS="studio"
FORCE_CPU=0
VERSION=""
UNINSTALL=0
DRY_RUN=0
SOURCE="git"

usage() {
    cat <<'EOF'
PruneQuest Installer (macOS / Linux / WSL)

Usage: install.sh [options]

Options:
  --with-eval          Install optional lm-eval harness extra
  --with-recovery      Install optional PEFT LoRA recovery extra
  --with-quantization  Install optional bitsandbytes/optimum export extra
  --all-extras         Install studio, eval, recovery, and quantization extras
  --cpu                Force CPU-only PyTorch wheel index
  --version TAG        Install a specific git tag (e.g. v0.3.0) or PyPI version
  --source MODE        Package source: git (default) or pypi
  --prefix DIR         Virtual environment path (default: ~/.prunequest/env)
  --dry-run            Print detected hardware and planned commands without installing
  --uninstall          Remove the managed virtual environment and launcher symlinks
  -h, --help           Show this help message
EOF
}

add_extra() {
    local extra="$1"
    case ",${EXTRAS}," in
        *",${extra},"*) ;;
        *) EXTRAS="${EXTRAS},${extra}" ;;
    esac
}

while [ $# -gt 0 ]; do
    case "$1" in
        --with-eval) add_extra "eval" ;;
        --with-recovery) add_extra "recovery" ;;
        --with-quantization) add_extra "quantization" ;;
        --all-extras)
            add_extra "eval"
            add_extra "recovery"
            add_extra "quantization"
            ;;
        --cpu) FORCE_CPU=1 ;;
        --version)
            shift
            VERSION="${1:?Missing value for --version}"
            ;;
        --source)
            shift
            SOURCE="${1:?Missing value for --source}"
            if [ "$SOURCE" != "git" ] && [ "$SOURCE" != "pypi" ]; then
                echo "ERROR: --source must be 'git' or 'pypi'." >&2
                exit 1
            fi
            ;;
        --prefix)
            shift
            PREFIX="${1:?Missing value for --prefix}"
            ;;
        --dry-run) DRY_RUN=1 ;;
        --uninstall) UNINSTALL=1 ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
    shift
done

run_cmd() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run]'
        for arg in "$@"; do
            printf ' %q' "$arg"
        done
        printf '\n'
    else
        "$@"
    fi
}

if [ "$UNINSTALL" -eq 1 ]; then
    echo "Removing PruneQuest environment at ${PREFIX}..."
    run_cmd rm -rf "$PREFIX"
    run_cmd rm -f "${BIN_DIR}/prunequest" "${BIN_DIR}/flap"
    echo "Done. Saved runs in ./runs were left untouched."
    exit 0
fi

detect_torch_index() {
    if [ "$FORCE_CPU" -eq 1 ]; then
        echo "https://download.pytorch.org/whl/cpu"
        return
    fi

    local os_name
    os_name="$(uname -s)"
    if [ "$os_name" = "Darwin" ]; then
        # Standard PyPI macOS wheels include Apple Silicon MPS support.
        echo ""
        return
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local cuda_line major minor
        cuda_line="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA (UMD )?Version:[[:space:]]*[0-9]+\.[0-9]+' | head -n1 || true)"
        if [ -n "$cuda_line" ]; then
            major="$(echo "$cuda_line" | sed -E 's/.*:[[:space:]]*([0-9]+)\.([0-9]+).*/\1/')"
            minor="$(echo "$cuda_line" | sed -E 's/.*:[[:space:]]*([0-9]+)\.([0-9]+).*/\2/')"
            if [ "$major" -ge 13 ]; then
                # PyTorch default PyPI wheel supports modern CUDA 12/13 runtimes.
                echo ""
                return
            elif [ "$major" -eq 12 ] && [ "$minor" -ge 4 ]; then
                echo "https://download.pytorch.org/whl/cu124"
                return
            elif [ "$major" -eq 12 ] && [ "$minor" -ge 1 ]; then
                echo "https://download.pytorch.org/whl/cu121"
                return
            elif { [ "$major" -eq 11 ] && [ "$minor" -ge 8 ]; } || [ "$major" -eq 12 ]; then
                echo "https://download.pytorch.org/whl/cu118"
                return
            fi
        fi
        # NVIDIA GPU detected without parsable CUDA line — use default PyPI wheel.
        echo ""
        return
    fi

    if command -v rocminfo >/dev/null 2>&1; then
        echo "https://download.pytorch.org/whl/rocm6.2"
        return
    fi

    echo "https://download.pytorch.org/whl/cpu"
}

find_python() {
    local cmd major minor
    for cmd in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$cmd" >/dev/null 2>&1; then
            major="$("$cmd" -c 'import sys; print(sys.version_info.major)' 2>/dev/null || echo 0)"
            minor="$("$cmd" -c 'import sys; print(sys.version_info.minor)' 2>/dev/null || echo 0)"
            if [ "$major" -eq 3 ] && [ "$minor" -ge 10 ]; then
                echo "$cmd"
                return 0
            fi
        fi
    done
    return 1
}

build_package_spec() {
    if [ -f "pyproject.toml" ] && [ -f "src/prunequest/__init__.py" ]; then
        echo ".[${EXTRAS}]"
    elif [ "$SOURCE" = "pypi" ]; then
        if [ -n "$VERSION" ]; then
            echo "prunequest[${EXTRAS}]==${VERSION#v}"
        else
            echo "prunequest[${EXTRAS}]"
        fi
    else
        if [ -n "$VERSION" ]; then
            echo "prunequest[${EXTRAS}] @ git+${REPO_URL}@${VERSION}"
        else
            echo "prunequest[${EXTRAS}] @ git+${REPO_URL}"
        fi
    fi
}

TORCH_INDEX="$(detect_torch_index)"
PACKAGE_SPEC="$(build_package_spec)"

echo "=========================================================="
echo "PruneQuest Installer"
echo "=========================================================="
echo "OS:          $(uname -s) ($(uname -m))"
echo "Environment: ${PREFIX}"
echo "Extras:      ${EXTRAS}"
echo "Package:     ${PACKAGE_SPEC}"
if [ -n "$TORCH_INDEX" ]; then
    echo "PyTorch idx: ${TORCH_INDEX}"
else
    echo "PyTorch idx: default PyPI wheel"
fi
echo "=========================================================="

run_cmd mkdir -p "$(dirname "$PREFIX")"

if command -v uv >/dev/null 2>&1; then
    echo "Using uv for fast isolated installation..."
    run_cmd uv venv --python 3.11 "$PREFIX"
    if [ -n "$TORCH_INDEX" ]; then
        run_cmd uv pip install --python "${PREFIX}/bin/python" --index-url "$TORCH_INDEX" torch
    fi
    run_cmd uv pip install --python "${PREFIX}/bin/python" "$PACKAGE_SPEC"
else
    PYTHON_CMD="$(find_python || true)"
    if [ -z "$PYTHON_CMD" ]; then
        echo "ERROR: Python 3.10+ (or uv) is required to install PruneQuest." >&2
        exit 1
    fi
    echo "Using ${PYTHON_CMD} venv..."
    run_cmd "$PYTHON_CMD" -m venv "$PREFIX"
    run_cmd "${PREFIX}/bin/python" -m pip install --upgrade pip setuptools wheel
    if [ -n "$TORCH_INDEX" ]; then
        run_cmd "${PREFIX}/bin/python" -m pip install --index-url "$TORCH_INDEX" torch
    fi
    run_cmd "${PREFIX}/bin/python" -m pip install "$PACKAGE_SPEC"
fi

run_cmd mkdir -p "$BIN_DIR"
run_cmd ln -sf "${PREFIX}/bin/prunequest" "${BIN_DIR}/prunequest"
run_cmd ln -sf "${PREFIX}/bin/flap" "${BIN_DIR}/flap"

if [ "$DRY_RUN" -eq 0 ]; then
    echo ""
    "${BIN_DIR}/prunequest" doctor || true
fi

echo ""
echo "PruneQuest installed successfully!"
case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        echo ""
        echo "NOTE: Add ${BIN_DIR} to your PATH to run 'prunequest' directly:"
        echo "    export PATH=\"${BIN_DIR}:\$PATH\""
        ;;
esac
echo ""
echo "Launch PruneQuest Studio:"
echo "    prunequest studio"
