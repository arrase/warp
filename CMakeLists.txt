cmake_minimum_required(VERSION 3.24)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)
warpinfer_check_forbidden_flags()

set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Target CUDA architecture" FORCE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static CACHE STRING "CUDA runtime library" FORCE)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF CACHE BOOL "Disable CUDA separable compilation" FORCE)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(warpinfer VERSION 0.0.1 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(WARPINFER_ENABLE_COVERAGE "Enable GCC/Clang coverage instrumentation for C++ targets" OFF)

warpinfer_apply_compiler_flags()
include(Dependencies)
include(TestMacros)

execute_process(
  COMMAND git rev-parse HEAD
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE WARPINFER_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _git_rev_parse_result
  ERROR_QUIET
)
if(NOT _git_rev_parse_result EQUAL 0 OR WARPINFER_GIT_SHA STREQUAL "")
  set(WARPINFER_GIT_SHA "unknown")
endif()

# Libraries
add_library(warp_platform STATIC
  src/platform/cpu_isa.cpp
)
target_include_directories(warp_platform PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_library(warp_golden STATIC
  src/golden/safetensors.cpp
  src/golden/golden.cpp
)
target_include_directories(warp_golden PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_golden PRIVATE
  nlohmann_json::nlohmann_json
  OpenSSL::Crypto
)

add_library(warp_bench_core STATIC
  src/bench/bench_core.cpp
)
target_include_directories(warp_bench_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_bench_core
  PUBLIC warp_platform
  PRIVATE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
)
target_compile_definitions(warp_bench_core PRIVATE
  WARPINFER_GIT_SHA="${WARPINFER_GIT_SHA}"
  WARPINFER_BUILD_TYPE="$<CONFIG>"
)

add_library(warp_bench STATIC
  src/bench/bench_gpu.cu
)
set_target_properties(warp_bench PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_bench
  PUBLIC warp_bench_core
  PRIVATE CUDA::cudart_static
)

# Executables
add_executable(warp-bench
  src/bench/main.cpp
)
set_target_properties(warp-bench PROPERTIES
  OUTPUT_NAME warp-bench
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp-bench PRIVATE
  warp_bench
  CUDA::cudart_static
)

add_executable(red_control
  tests/gpu/red_control.cu
)
set_target_properties(red_control PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)

# Tests
enable_testing()

warpinfer_add_cpu_test(
  NAME test_cpu_isa
  SOURCES tests/cpu/test_cpu_isa.cpp
  LIBS warp_platform
)

warpinfer_add_cpu_test(
  NAME test_check_cu_includes
  SOURCES tests/cpu/test_check_cu_includes.cpp
  DEFS WARPINFER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warpinfer_add_cpu_test(
  NAME test_golden
  SOURCES tests/cpu/test_golden.cpp
  LIBS warp_golden nlohmann_json::nlohmann_json
  DEFS WARPINFER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warpinfer_add_cpu_test(
  NAME test_bench
  SOURCES tests/cpu/test_bench.cpp
  LIBS warp_bench_core nlohmann_json::nlohmann_json
)

warpinfer_add_gpu_test(
  NAME test_gpu_smoke
  SOURCES tests/gpu/test_gpu_smoke.cu
)

warpinfer_add_gpu_test(
  NAME test_bench_gpu
  SOURCES tests/gpu/test_bench_gpu.cu
  LIBS warp_bench nlohmann_json::nlohmann_json
)
