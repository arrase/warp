cmake_minimum_required(VERSION 3.25)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerFlags)
warpinfer_check_forbidden_flags()

set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Target CUDA architecture")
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

# Libraries
add_library(warp_platform STATIC
  src/platform/cpu_isa.cpp
)
target_include_directories(warp_platform PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_library(warp_format STATIC
  src/format/hash.cpp
  src/format/safetensors.cpp
  src/format/warp_format.cpp
  src/format/warp_index.cpp
  src/format/int4_sym_g32.cpp
  src/format/warp_convert.cpp
  src/format/warp_verify.cpp
)
target_include_directories(warp_format PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_format PRIVATE
  nlohmann_json::nlohmann_json
  OpenSSL::Crypto
  Threads::Threads
)

add_library(warp_loader STATIC
  src/loader/warp_loader.cpp
)
target_include_directories(warp_loader PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_loader
  PUBLIC warp_format
  PRIVATE CUDA::cudart_static Threads::Threads
)

add_library(warp_golden STATIC
  src/golden/golden.cpp
)
target_include_directories(warp_golden
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/format"
)
target_link_libraries(warp_golden
  PUBLIC warp_format
  PRIVATE nlohmann_json::nlohmann_json
)

add_library(warp_bench_core STATIC
  src/bench/bench_core.cpp
)
add_dependencies(warp_bench_core warp_git_sha)
target_include_directories(warp_bench_core
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_link_libraries(warp_bench_core
  PUBLIC warp_platform
  PRIVATE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
)
target_compile_definitions(warp_bench_core PRIVATE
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
  PRIVATE warp_loader CUDA::cudart_static
)

# Executables
add_executable(warp-convert
  src/tools/warp_convert_main.cpp
)
set_target_properties(warp-convert PROPERTIES
  OUTPUT_NAME warp-convert
)
target_link_libraries(warp-convert PRIVATE
  warp_format
)

add_executable(warp-verify
  src/tools/warp_verify_main.cpp
)
set_target_properties(warp-verify PROPERTIES
  OUTPUT_NAME warp-verify
)
target_link_libraries(warp-verify PRIVATE
  warp_format
)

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
  NAME test_warp_format
  SOURCES tests/cpu/test_warp_format.cpp
  LIBS warp_format nlohmann_json::nlohmann_json
)

warpinfer_add_cpu_test(
  NAME test_warp_convert_verify
  SOURCES tests/cpu/test_warp_convert_verify.cpp
  LIBS warp_format warp_golden nlohmann_json::nlohmann_json
  DEFS
    WARPINFER_CONVERT_BIN="$<TARGET_FILE:warp-convert>"
    WARPINFER_VERIFY_BIN="$<TARGET_FILE:warp-verify>"
)
add_dependencies(test_warp_convert_verify warp-convert warp-verify)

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
  NAME test_warp_loader
  SOURCES tests/gpu/test_warp_loader.cu
  LIBS warp_loader
)

warpinfer_add_gpu_test(
  NAME test_bench_gpu
  SOURCES tests/gpu/test_bench_gpu.cu
  LIBS warp_bench warp_format nlohmann_json::nlohmann_json
)
