#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [build-dir]" >&2
  exit 2
fi

BUILD_DIR="${1:-${REPO_ROOT}/build-tsan}"
TSAN_ENV="halt_on_error=1:second_deadlock_stack=1"

RED_CONTROL="${BUILD_DIR}/tsan_red_control"
if [[ ! -x "${RED_CONTROL}" ]]; then
  echo "error: tsan_red_control binary not found at ${RED_CONTROL}" >&2
  exit 1
fi

run_red_control() {
  local output status=0
  output="$(TSAN_OPTIONS="${TSAN_ENV}" "${RED_CONTROL}" 2>&1)" || status=$?
  if [[ "${status}" -eq 0 ]]; then
    echo "FAIL: tsan_red_control unexpectedly exited 0 under ThreadSanitizer" >&2
    echo "${output}" >&2
    exit 1
  fi
  if ! grep -Fq "WARNING: ThreadSanitizer: data race" <<<"${output}"; then
    echo "FAIL: tsan_red_control did not report 'WARNING: ThreadSanitizer: data race'" >&2
    echo "${output}" >&2
    exit 1
  fi
  echo "[run_tsan] OK: tsan_red_control caught WARNING: ThreadSanitizer: data race"
}

run_clean_binary() {
  local label="$1"
  shift
  local output status=0
  output="$(TSAN_OPTIONS="${TSAN_ENV}" "$@" 2>&1)" || status=$?
  if [[ "${status}" -ne 0 ]]; then
    echo "FAIL: ${label} exited with status ${status} under ThreadSanitizer" >&2
    echo "${output}" >&2
    exit 1
  fi
  if grep -Fq "ThreadSanitizer" <<<"${output}"; then
    echo "FAIL: ${label} emitted a ThreadSanitizer warning" >&2
    echo "${output}" >&2
    exit 1
  fi
  echo "[run_tsan] OK: ${label} passed with 0 TSan warnings"
}

run_red_control
run_clean_binary "tsan_red_control --clean" "${RED_CONTROL}" "--clean"

TSAN_TARGETS=(
  test_gdn_core
  test_ple_host
  test_ple_iouring_tsan
  test_prober_host_memory
  test_spsc_and_pools
  test_memory_governor
  test_feasibility
  test_residency_manager
  test_c99_engine_host
  test_c99_abi
  test_warp_format
  test_warp_convert
  test_warp_verify
  test_dflash2_format
  test_vmm_moe_arena
  test_vmm_scratch_arena
  test_green_ctx_host
  test_moe_planner
  test_expert_pool
  test_speculative_core
  test_dflash2_host
  test_prefix_cache
  test_scheduler_core
  test_qwen4_35b_host
)

for bin_name in "${TSAN_TARGETS[@]}"; do
  bin_path="${BUILD_DIR}/${bin_name}"
  if [[ ! -x "${bin_path}" ]]; then
    echo "error: TSan test binary not found at ${bin_path}" >&2
    exit 1
  fi
  run_clean_binary "${bin_name}" "${bin_path}"
done
