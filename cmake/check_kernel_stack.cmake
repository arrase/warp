# Build-time CUDA kernel resource and architecture guardrail.
#
# Usage:
#   cmake -DTARGET_FILE=<path> [-DEXPECTED_ARCH=sm_120|sm_120a] [-DCUOBJDUMP=<path>] \
#         [-DMAX_SMEM_BYTES=101376] [-DMAX_REGS_PER_THREAD=255] -P cmake/check_kernel_stack.cmake
#
# Enforces on every kernel in TARGET_FILE:
#   - EXPECTED_ARCH=sm_120 (default): strictly baseline sm_120 cubins/fatbins (zero sm_120a).
#   - EXPECTED_ARCH=sm_120a: strictly real sm_120a cubins/fatbins only (zero fallback PTX, zero sm_120).
#   - STACK == 0 B and LOCAL == 0 B (zero local-memory spills).
#   - Static SHARED <= MAX_SMEM_BYTES (default 99.00 KiB = 101376 B).
#   - REG <= MAX_REGS_PER_THREAD (default 255).
#   - At least one ELF cubin and at least one kernel parsed (no silent empty pass).

if(NOT DEFINED TARGET_FILE OR TARGET_FILE STREQUAL "")
  message(FATAL_ERROR "check_kernel_stack.cmake requires -DTARGET_FILE=<path>")
endif()
if(NOT EXISTS "${TARGET_FILE}")
  message(FATAL_ERROR "check_kernel_stack: target file does not exist: ${TARGET_FILE}")
endif()

if(NOT DEFINED CUOBJDUMP OR CUOBJDUMP STREQUAL "")
  find_program(
    CUOBJDUMP
    NAMES cuobjdump
    HINTS "$ENV{CUDAToolkit_ROOT}/bin" /usr/local/cuda-13.1/bin /usr/local/cuda/bin
    REQUIRED
  )
endif()

if(NOT DEFINED EXPECTED_ARCH OR EXPECTED_ARCH STREQUAL "")
  set(EXPECTED_ARCH "sm_120")
endif()
if(NOT EXPECTED_ARCH STREQUAL "sm_120" AND NOT EXPECTED_ARCH STREQUAL "sm_120a")
  message(FATAL_ERROR "check_kernel_stack: unsupported EXPECTED_ARCH='${EXPECTED_ARCH}' (expected sm_120 or sm_120a)")
endif()

if(NOT DEFINED MAX_SMEM_BYTES OR MAX_SMEM_BYTES STREQUAL "")
  set(MAX_SMEM_BYTES 101376)
endif()
if(NOT DEFINED MAX_REGS_PER_THREAD OR MAX_REGS_PER_THREAD STREQUAL "")
  set(MAX_REGS_PER_THREAD 255)
endif()

set(_violations "")

# 1. Verify embedded ELF cubins strictly match EXPECTED_ARCH.
execute_process(
  COMMAND "${CUOBJDUMP}" --list-elf "${TARGET_FILE}"
  RESULT_VARIABLE _elf_rc
  OUTPUT_VARIABLE _elf_out
  ERROR_VARIABLE _elf_err
)
if(NOT _elf_rc EQUAL 0)
  message(FATAL_ERROR "check_kernel_stack: cuobjdump --list-elf failed for ${TARGET_FILE} (rc=${_elf_rc}): ${_elf_err}")
endif()

string(REPLACE ";" "__WARP_SEMI__" _elf_escaped "${_elf_out}")
string(REPLACE "\r\n" "\n" _elf_escaped "${_elf_escaped}")
string(REPLACE "\n" ";" _elf_lines "${_elf_escaped}")

set(_elf_count 0)
foreach(_line IN LISTS _elf_lines)
  if(_line MATCHES "^[ \t]*ELF file[ \t]+[0-9]+:[ \t]*(.+)$")
    math(EXPR _elf_count "${_elf_count} + 1")
    string(STRIP "${CMAKE_MATCH_1}" _cubin)
    if(EXPECTED_ARCH STREQUAL "sm_120")
      if(_cubin MATCHES "sm_120a" OR NOT _cubin MATCHES "\\.sm_120\\.cubin$")
        list(APPEND _violations "forbidden cubin architecture '${_cubin}' (expected strictly sm_120, zero sm_120a)")
      endif()
    else()
      if(NOT _cubin MATCHES "\\.sm_120a\\.cubin$")
        list(APPEND _violations "forbidden cubin architecture '${_cubin}' (expected strictly sm_120a)")
      endif()
    endif()
  endif()
endforeach()

if(_elf_count EQUAL 0)
  message(FATAL_ERROR "check_kernel_stack: no CUDA ELF cubins found in ${TARGET_FILE}")
endif()

# 2. Verify resource usage (STACK == 0, LOCAL == 0, SHARED <= MAX_SMEM_BYTES, REG <= MAX_REGS_PER_THREAD) and fatbin arch.
execute_process(
  COMMAND "${CUOBJDUMP}" --dump-resource-usage "${TARGET_FILE}"
  RESULT_VARIABLE _usage_rc
  OUTPUT_VARIABLE _usage_out
  ERROR_VARIABLE _usage_err
)
if(NOT _usage_rc EQUAL 0)
  message(FATAL_ERROR "check_kernel_stack: cuobjdump --dump-resource-usage failed for ${TARGET_FILE} (rc=${_usage_rc}): ${_usage_err}")
endif()

string(REPLACE ";" "__WARP_SEMI__" _usage_escaped "${_usage_out}")
string(REPLACE "\r\n" "\n" _usage_escaped "${_usage_escaped}")
string(REPLACE "\n" ";" _usage_lines "${_usage_escaped}")

set(_kernel_count 0)
set(_max_stack 0)
set(_max_local 0)
set(_max_shared 0)
set(_max_regs 0)
set(_pending_fn "")

foreach(_line IN LISTS _usage_lines)
  if(EXPECTED_ARCH STREQUAL "sm_120a" AND _line MATCHES "^[ \t]*Fatbin ptx code:")
    list(APPEND _violations "forbidden fallback PTX fatbin detected (expected 120a-real sm_120a ELF only, zero PTX)")
  elseif(_line MATCHES "^[ \t]*arch[ \t]*=[ \t]*([^ \t]+)")
    set(_arch "${CMAKE_MATCH_1}")
    if(EXPECTED_ARCH STREQUAL "sm_120")
      if(NOT _arch STREQUAL "sm_120" AND NOT _arch STREQUAL "compute_120")
        list(APPEND _violations "forbidden fatbin architecture 'arch = ${_arch}' (expected strictly sm_120)")
      endif()
    else()
      if(NOT _arch STREQUAL "sm_120a")
        list(APPEND _violations "forbidden fatbin architecture 'arch = ${_arch}' (expected strictly sm_120a)")
      endif()
    endif()
  elseif(_line MATCHES "^[ \t]*Function[ \t]+(.+):[ \t]*$")
    if(NOT _pending_fn STREQUAL "")
      list(APPEND _violations "${_pending_fn}: missing resource usage line")
    endif()
    set(_pending_fn "${CMAKE_MATCH_1}")
  elseif(NOT _pending_fn STREQUAL "")
    set(_fn "${_pending_fn}")
    set(_pending_fn "")
    if(NOT _line MATCHES "REG:[ \t]*([0-9]+)")
      list(APPEND _violations "${_fn}: failed to parse REG in '${_line}'")
      continue()
    endif()
    set(_regs "${CMAKE_MATCH_1}")
    if(NOT _line MATCHES "STACK:[ \t]*([0-9]+)")
      list(APPEND _violations "${_fn}: failed to parse STACK in '${_line}'")
      continue()
    endif()
    set(_stack "${CMAKE_MATCH_1}")
    if(NOT _line MATCHES "SHARED:[ \t]*([0-9]+)")
      list(APPEND _violations "${_fn}: failed to parse SHARED in '${_line}'")
      continue()
    endif()
    set(_shared "${CMAKE_MATCH_1}")
    if(NOT _line MATCHES "LOCAL:[ \t]*([0-9]+)")
      list(APPEND _violations "${_fn}: failed to parse LOCAL in '${_line}'")
      continue()
    endif()
    set(_local "${CMAKE_MATCH_1}")

    math(EXPR _kernel_count "${_kernel_count} + 1")
    if(_regs GREATER _max_regs)
      set(_max_regs "${_regs}")
    endif()
    if(_stack GREATER _max_stack)
      set(_max_stack "${_stack}")
    endif()
    if(_local GREATER _max_local)
      set(_max_local "${_local}")
    endif()
    if(_shared GREATER _max_shared)
      set(_max_shared "${_shared}")
    endif()

    if(_stack GREATER 0)
      list(APPEND _violations "${_fn}: STACK=${_stack} B (limit 0 B)")
    endif()
    if(_local GREATER 0)
      list(APPEND _violations "${_fn}: LOCAL=${_local} B (limit 0 B)")
    endif()
    if(_shared GREATER MAX_SMEM_BYTES)
      list(APPEND _violations "${_fn}: SHARED=${_shared} B (limit ${MAX_SMEM_BYTES} B)")
    endif()
    if(_regs GREATER MAX_REGS_PER_THREAD)
      list(APPEND _violations "${_fn}: REG=${_regs} (limit ${MAX_REGS_PER_THREAD})")
    endif()
  endif()
endforeach()

if(NOT _pending_fn STREQUAL "")
  list(APPEND _violations "${_pending_fn}: missing resource usage line")
endif()

if(_kernel_count EQUAL 0)
  message(FATAL_ERROR "check_kernel_stack: no kernels parsed from cuobjdump --dump-resource-usage for ${TARGET_FILE}")
endif()

if(_violations)
  string(REPLACE ";" "\n  - " _report "${_violations}")
  message(FATAL_ERROR "check_kernel_stack failed for ${TARGET_FILE}:\n  - ${_report}")
endif()

message(STATUS
  "check_kernel_stack: ${TARGET_FILE} OK (${_kernel_count} kernel(s), ${_elf_count} ${EXPECTED_ARCH} cubin(s), "
  "max STACK=${_max_stack} B, max LOCAL=${_max_local} B, max SHARED=${_max_shared}/${MAX_SMEM_BYTES} B, "
  "max REG=${_max_regs}/${MAX_REGS_PER_THREAD})"
)
