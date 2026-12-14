execute_process(
  COMMAND git rev-parse HEAD
  WORKING_DIRECTORY "${SOURCE_DIR}"
  OUTPUT_VARIABLE _sha
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _git_result
  ERROR_QUIET
)
if(NOT _git_result EQUAL 0 OR _sha STREQUAL "")
  set(_sha "unknown")
endif()

get_filename_component(_output_dir "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${_output_dir}")

set(_tmp_file "${OUTPUT_FILE}.tmp")
file(WRITE "${_tmp_file}" "#pragma once\n#define WARPINFER_GIT_SHA \"${_sha}\"\n")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_tmp_file}" "${OUTPUT_FILE}"
  RESULT_VARIABLE _copy_result
)
file(REMOVE "${_tmp_file}")
if(NOT _copy_result EQUAL 0)
  message(FATAL_ERROR "Failed to update ${OUTPUT_FILE}")
endif()
