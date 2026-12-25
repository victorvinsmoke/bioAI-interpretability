#!/usr/bin/env bash
set -euo pipefail

# Idempotent, portable environment setup for local machines and standard Linux
# containers (Python 3.11+, including Antigravity Remote Agents).
# Avoids hardcoded absolute paths and works with or without `uv`.

if [[ -d "${HOME:-}/.local/bin" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi
if [[ -d "${HOME:-}/.cargo/bin" ]]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"

EXTRAS="dev"
PYTHON_BIN="${PYTHON_BIN:-}"
FORCE_RECREATE=0
INSTALL_CPU_DL=0

usage() {
  cat <<'EOF'
Usage: bash ./scripts/setup_env.sh [OPTIONS]

Options:
  --extras <list>   Comma-separated pyproject extras to install (default: dev; use "none" for core only)
  --cpu-dl          Install lightweight CPU-only PyTorch + HuggingFace stack (no CUDA wheels)
  --python <bin>    Python >=3.11 interpreter to use when creating .venv (auto-detected if omitted)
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
    --cpu-dl)
      INSTALL_CPU_DL=1
      shift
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

python_meets_min_version() {
  local bin="$1"
  command -v "${bin}" >/dev/null 2>&1 || return 1
  "${bin}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

resolve_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    if python_meets_min_version "${PYTHON_BIN}"; then
      printf '%s\n' "${PYTHON_BIN}"
      return 0
    fi
    echo "Error: requested interpreter '${PYTHON_BIN}' not found or older than Python 3.11." >&2
    return 1
  fi

  local candidate
  local candidates=(python3 python3.12 python3.11 python3.13 python3.14)
  if [[ "${INSTALL_CPU_DL}" -eq 1 ]]; then
    # Prefer Python 3.11-3.13 where prebuilt CPU PyTorch + HuggingFace wheels are universal.
    candidates=(python3.12 python3.11 python3.13 python3 python3.14)
  fi
  for candidate in "${candidates[@]}"; do
    if python_meets_min_version "${candidate}"; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  echo "Error: Python >=3.11 is required but was not found on PATH." >&2
  return 1
}

if [[ "${FORCE_RECREATE}" -eq 1 && -d "${VENV_DIR}" ]]; then
  rm -rf "${VENV_DIR}"
fi

if [[ "${EXTRAS}" == "none" || -z "${EXTRAS}" ]]; then
  INSTALL_SPEC="${REPO_ROOT}"
else
  INSTALL_SPEC="${REPO_ROOT}[${EXTRAS}]"
fi

CPU_TORCH_INDEX="https://download.pytorch.org/whl/cpu"
CPU_DL_HF_PKGS=(
  "transformers>=4.44"
  "safetensors>=0.4"
  "huggingface-hub>=0.25"
  "requests>=2.31"
  "einops>=0.7"
)

if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    if [[ -n "${PYTHON_BIN}" ]]; then
      uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"
    elif RESOLVED_PY="$(resolve_python 2>/dev/null)"; then
      uv venv --python "${RESOLVED_PY}" "${VENV_DIR}"
    elif [[ "${INSTALL_CPU_DL}" -eq 1 ]]; then
      uv venv --python ">=3.11,<3.14" "${VENV_DIR}"
    else
      uv venv --python ">=3.11" "${VENV_DIR}"
    fi
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -e "${INSTALL_SPEC}"
  if [[ "${INSTALL_CPU_DL}" -eq 1 ]]; then
    uv pip install --python "${VENV_DIR}/bin/python" --index-url "${CPU_TORCH_INDEX}" "torch>=2.3"
    uv pip install --python "${VENV_DIR}/bin/python" "${CPU_DL_HF_PKGS[@]}"
  fi
else
  RESOLVED_PY="$(resolve_python)"
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    if ! "${RESOLVED_PY}" -m venv "${VENV_DIR}"; then
      echo "Error: '${RESOLVED_PY} -m venv' failed (on Debian/Ubuntu, install python3-venv or uv)." >&2
      exit 1
    fi
  fi
  if ! "${VENV_DIR}/bin/python" -c 'import pip; v = tuple(int(p) for p in pip.__version__.split(".")[:2]); raise SystemExit(0 if v >= (23, 0) else 1)' >/dev/null 2>&1; then
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel >/dev/null
  fi
  "${VENV_DIR}/bin/python" -m pip install -e "${INSTALL_SPEC}"
  if [[ "${INSTALL_CPU_DL}" -eq 1 ]]; then
    "${VENV_DIR}/bin/python" -m pip install --index-url "${CPU_TORCH_INDEX}" "torch>=2.3"
    "${VENV_DIR}/bin/python" -m pip install "${CPU_DL_HF_PKGS[@]}"
  fi
fi

"${VENV_DIR}/bin/bioai-interp" doctor
