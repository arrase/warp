#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

RED_CONTROL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --red-control)
      if [[ $# -lt 2 ]]; then
        echo "error: --red-control requires a path argument" >&2
        exit 2
      fi
      RED_CONTROL="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

TARGET_ARGS=("$@")

verify_cuda_13_1() {
  local sanitizer="$1"
  local real_path cuda_root
  real_path="$(readlink -f -- "${sanitizer}")"
  cuda_root="$(cd -- "$(dirname -- "${real_path}")/.." && pwd)"

  # Compute Sanitizer prints calendar versioning (e.g. 2025.4.1.0) rather than
  # the CUDA SDK version, so check the owning toolkit's nvcc / version.json too.
  if [[ -x "${cuda_root}/bin/nvcc" ]] && "${cuda_root}/bin/nvcc" --version 2>/dev/null | grep -q 'release 13\.1'; then
    return 0
  fi
  if [[ -f "${cuda_root}/version.json" ]] && grep -q '"13\.1' "${cuda_root}/version.json"; then
    return 0
  fi
  if "${sanitizer}" --version 2>/dev/null | grep -q '13\.1'; then
    return 0
  fi
  return 1
}

if [[ -x "/usr/local/cuda-13.1/bin/compute-sanitizer" ]]; then
  SANITIZER="/usr/local/cuda-13.1/bin/compute-sanitizer"
elif command -v compute-sanitizer >/dev/null 2>&1; then
  SANITIZER="$(command -v compute-sanitizer)"
else
  echo "error: compute-sanitizer (CUDA 13.1) not found" >&2
  exit 1
fi

if ! verify_cuda_13_1 "${SANITIZER}"; then
  echo "error: ${SANITIZER} does not belong to CUDA 13.1" >&2
  exit 1
fi

if [[ -z "${RED_CONTROL}" ]]; then
  if [[ -n "${WARPINFER_BUILD_DIR:-}" && -x "${WARPINFER_BUILD_DIR}/red_control" ]]; then
    RED_CONTROL="${WARPINFER_BUILD_DIR}/red_control"
  elif [[ -x "${REPO_ROOT}/build/red_control" ]]; then
    RED_CONTROL="${REPO_ROOT}/build/red_control"
  elif [[ ${#TARGET_ARGS[@]} -gt 0 ]]; then
    target_dir="$(dirname -- "${TARGET_ARGS[0]}")"
    if [[ -x "${target_dir}/red_control" ]]; then
      RED_CONTROL="${target_dir}/red_control"
    fi
  fi
fi

if [[ -z "${RED_CONTROL}" || ! -x "${RED_CONTROL}" ]]; then
  echo "error: red_control binary not found; pass --red-control <path> or set WARPINFER_BUILD_DIR" >&2
  exit 1
fi

SANITIZER_FLAGS=(
  --tool memcheck
  --padding 65536
  --leak-check no
  --error-exitcode 1
)

run_positive_control() {
  local mode="$1"
  local output status=0
  output="$("${SANITIZER}" "${SANITIZER_FLAGS[@]}" "${RED_CONTROL}" "${mode}" 2>&1)" || status=$?
  if [[ "${status}" -eq 0 ]]; then
    echo "FAIL: ${mode} unexpectedly exited 0 under compute-sanitizer" >&2
    echo "${output}" >&2
    exit 1
  fi
  if ! grep -Fq "Invalid __global__ read of size 1" <<<"${output}"; then
    echo "FAIL: ${mode} did not report 'Invalid __global__ read of size 1'" >&2
    echo "${output}" >&2
    exit 1
  fi
  echo "[run_sanitizer] OK: ${mode} caught Invalid __global__ read of size 1"
}

run_clean_check() {
  local label="$1"
  shift
  local output status=0
  output="$("${SANITIZER}" "${SANITIZER_FLAGS[@]}" "$@" 2>&1)" || status=$?
  if [[ "${status}" -ne 0 ]]; then
    echo "FAIL: ${label} exited with status ${status} under compute-sanitizer" >&2
    echo "${output}" >&2
    exit 1
  fi
  if ! grep -Fq "ERROR SUMMARY: 0 errors" <<<"${output}"; then
    echo "FAIL: ${label} did not report 'ERROR SUMMARY: 0 errors'" >&2
    echo "${output}" >&2
    exit 1
  fi
  if [[ "${label}" == "clean red_control" ]]; then
    echo "[run_sanitizer] OK: clean red_control reported ERROR SUMMARY: 0 errors"
  else
    echo "${output}"
    echo "[run_sanitizer] OK: ${label} reported ERROR SUMMARY: 0 errors"
  fi
}

run_positive_control "--red-control"
run_positive_control "--band-control"
run_clean_check "clean red_control" "${RED_CONTROL}"

if [[ ${#TARGET_ARGS[@]} -gt 0 ]]; then
  run_clean_check "${TARGET_ARGS[0]}" "${TARGET_ARGS[@]}"
fi
