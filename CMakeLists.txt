cmake_minimum_required(VERSION 3.25)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)
warpinfer_check_forbidden_flags()

set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Target CUDA architecture")
set(CMAKE_CUDA_RUNTIME_LIBRARY Static CACHE STRING "CUDA runtime library" FORCE)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF CACHE BOOL "Disable CUDA separable compilation" FORCE)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(warpinfer VERSION 0.0.1 LANGUAGES C CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WARPINFER_ENABLE_COVERAGE "Enable GCC/Clang coverage instrumentation for C++ targets" OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

warpinfer_apply_compiler_flags()
include(Dependencies)
include(TestMacros)

set(WARPINFER_GIT_SHA_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/git_sha.hpp")
execute_process(
  COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DOUTPUT_FILE=${WARPINFER_GIT_SHA_HEADER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateGitSha.cmake"
  RESULT_VARIABLE _git_sha_init_result
)
if(NOT _git_sha_init_result EQUAL 0)
  message(FATAL_ERROR "Failed to generate ${WARPINFER_GIT_SHA_HEADER}")
endif()
add_custom_target(warp_git_sha ALL
  COMMAND "${CMAKE_COMMAND}"
    "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DOUTPUT_FILE=${WARPINFER_GIT_SHA_HEADER}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateGitSha.cmake"
  BYPRODUCTS "${WARPINFER_GIT_SHA_HEADER}"
  COMMENT "Refreshing WARPINFER_GIT_SHA"
)

add_subdirectory(src)

enable_testing()
add_subdirectory(tests)
