#!/usr/bin/env bash
set -euo pipefail

# Idempotent, portable environment setup for local machines and Linux containers
# (including Antigravity Remote Agents). Avoids hardcoded absolute paths.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"

EXTRAS="dev"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FORCE_RECREATE=0

usage() {
  cat <<'EOF'
Usage: ./scripts/setup_env.sh [OPTIONS]

Options:
  --extras <list>   Comma-separated pyproject extras to install (default: dev; use "none" for core only)
  --python <bin>    Python interpreter to use when creating .venv (default: python3)
  --force           Recreate .venv from scratch
  -h, --help        Show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --extras)
      if [[ $# -lt 2 ]]; then
        echo "Error: --extras requires a value" >&2
        exit 2
      fi
      EXTRAS="$2"
      shift 2
      ;;
    --python)
      if [[ $# -lt 2 ]]; then
        echo "Error: --python requires a value" >&2
        exit 2
      fi
      PYTHON_BIN="$2"
      shift 2
      ;;
    --force)
      FORCE_RECREATE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export PYTHONDONTWRITEBYTECODE=1

if [[ "${FORCE_RECREATE}" -eq 1 && -d "${VENV_DIR}" ]]; then
  rm -rf "${VENV_DIR}"
fi

if [[ "${EXTRAS}" == "none" || -z "${EXTRAS}" ]]; then
  INSTALL_SPEC="${REPO_ROOT}"
else
  INSTALL_SPEC="${REPO_ROOT}[${EXTRAS}]"
fi

if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -e "${INSTALL_SPEC}"
else
  if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Error: interpreter '${PYTHON_BIN}' not found on PATH." >&2
    exit 1
  fi
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel >/dev/null
  "${VENV_DIR}/bin/python" -m pip install -e "${INSTALL_SPEC}"
fi

"${VENV_DIR}/bin/bioai-interp" doctor
