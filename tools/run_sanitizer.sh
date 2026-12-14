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

cuda_version_at_least_13_1() {
  local major="$1"
  local minor="$2"
  ((10#${major} > 13 || (10#${major} == 13 && 10#${minor} >= 1)))
}

verify_cuda_min_version() {
  local sanitizer="$1"
  local real_path cuda_root output
  local nvcc_re='release ([0-9]+)\.([0-9]+)'
  local json_re='"version"[[:space:]]*:[[:space:]]*"([0-9]+)\.([0-9]+)'
  real_path="$(readlink -f -- "${sanitizer}")"
  cuda_root="$(cd -- "$(dirname -- "${real_path}")/.." && pwd)"

  # Compute Sanitizer prints calendar versioning (e.g. 2025.4.1.0) rather than
  # the CUDA SDK version, so check the owning toolkit's nvcc / version.json.
  if [[ -x "${cuda_root}/bin/nvcc" ]]; then
    output="$("${cuda_root}/bin/nvcc" --version 2>/dev/null || true)"
    if [[ "${output}" =~ ${nvcc_re} ]]; then
      if cuda_version_at_least_13_1 "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"; then
        return 0
      fi
      return 1
    fi
  fi
  if [[ -f "${cuda_root}/version.json" ]]; then
    output="$(cat -- "${cuda_root}/version.json" 2>/dev/null || true)"
    if [[ "${output}" =~ ${json_re} ]]; then
      if cuda_version_at_least_13_1 "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"; then
        return 0
      fi
      return 1
    fi
  fi
  return 1
}

SANITIZER=""
if [[ -n "${CUDAToolkit_ROOT:-}" ]]; then
  candidate="${CUDAToolkit_ROOT}/bin/compute-sanitizer"
  if [[ ! -x "${candidate}" ]]; then
    echo "error: compute-sanitizer not found under CUDAToolkit_ROOT (${CUDAToolkit_ROOT})" >&2
    exit 1
  fi
  if ! verify_cuda_min_version "${candidate}"; then
    echo "error: ${candidate} requires CUDA >= 13.1" >&2
    exit 1
  fi
  SANITIZER="${candidate}"
else
  candidates=()
  if path_san="$(command -v compute-sanitizer 2>/dev/null)"; then
    candidates+=("${path_san}")
  fi
  candidates+=("/usr/local/cuda/bin/compute-sanitizer" "/usr/local/cuda-13.1/bin/compute-sanitizer")
  for candidate in "${candidates[@]}"; do
    if [[ -x "${candidate}" ]] && verify_cuda_min_version "${candidate}"; then
      SANITIZER="${candidate}"
      break
    fi
  done
  if [[ -z "${SANITIZER}" ]]; then
    echo "error: compute-sanitizer (CUDA >= 13.1) not found" >&2
    exit 1
  fi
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

BASE_SANITIZER_FLAGS=(
  --tool memcheck
  --leak-check no
  --error-exitcode 1
)

SANITIZER_FLAGS=(
  "${BASE_SANITIZER_FLAGS[@]}"
  --padding 65536
)

run_unpadded_band_baseline() {
  local output status=0
  output="$("${SANITIZER}" "${BASE_SANITIZER_FLAGS[@]}" "${RED_CONTROL}" "--band-control" 2>&1)" || status=$?
  if [[ "${status}" -ne 0 ]]; then
    echo "FAIL: unpadded --band-control exited with status ${status} (expected masking without --padding)" >&2
    echo "${output}" >&2
    exit 1
  fi
  if ! grep -Fq "ERROR SUMMARY: 0 errors" <<<"${output}"; then
    echo "FAIL: unpadded --band-control did not report 'ERROR SUMMARY: 0 errors'" >&2
    echo "${output}" >&2
    exit 1
  fi
  echo "[run_sanitizer] OK: unpadded --band-control masked adjacent 2 MiB over-read (ERROR SUMMARY: 0 errors)"
}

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
run_unpadded_band_baseline
run_positive_control "--band-control"
run_clean_check "clean red_control" "${RED_CONTROL}"

if [[ ${#TARGET_ARGS[@]} -gt 0 ]]; then
  run_clean_check "${TARGET_ARGS[0]}" "${TARGET_ARGS[@]}"
fi
