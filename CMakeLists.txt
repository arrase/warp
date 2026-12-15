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
  src/platform/cpu_model.cpp
  src/platform/nvml.cpp
)
target_include_directories(warp_platform PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_platform PRIVATE
  ${CMAKE_DL_LIBS}
)

add_library(warp_cublaslt STATIC
  src/platform/cublaslt.cpp
)
target_include_directories(warp_cublaslt PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(warp_cublaslt SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_cublaslt
  PUBLIC warp_platform
  PRIVATE ${CMAKE_DL_LIBS}
)

add_library(warp_prober_core STATIC
  src/prober/host_memory.cpp
  src/prober/cpu_topology.cpp
  src/prober/ddr_bench.cpp
  src/prober/prober_core.cpp
)
target_include_directories(warp_prober_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_prober_core
  PUBLIC warp_platform
  PRIVATE nlohmann_json::nlohmann_json Threads::Threads
)

add_library(warp_prober STATIC
  src/prober/driver_api.cu
  src/prober/pinned_host_memory.cu
  src/prober/prober_gpu.cu
)
set_target_properties(warp_prober PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_prober
  PUBLIC warp_prober_core
  PRIVATE CUDA::cudart_static Threads::Threads ${CMAKE_DL_LIBS}
)

add_library(warp_vmm_core STATIC
  src/vmm/vmm_reservoir.cpp
  src/vmm/vmm_arenas.cpp
)
target_include_directories(warp_vmm_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(warp_vmm_core
  PUBLIC warp_prober_core
  PRIVATE Threads::Threads
)

add_library(warp_vmm STATIC
  src/vmm/vmm_cuda.cu
)
set_target_properties(warp_vmm PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_vmm
  PUBLIC warp_vmm_core warp_prober
  PRIVATE CUDA::cudart_static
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
target_include_directories(warp_loader
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/format"
)
target_link_libraries(warp_loader
  PUBLIC warp_format warp_prober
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
  PUBLIC warp_platform warp_prober_core warp_format
  PRIVATE nlohmann_json::nlohmann_json
)
target_compile_definitions(warp_bench_core PRIVATE
  WARPINFER_BUILD_TYPE="$<CONFIG>"
)

add_library(warp_bench STATIC
  src/bench/bench_gpu.cu
  src/bench/bench_gemm_ref.cu
  src/bench/bench_vmm.cu
  src/bench/l2_flush.cu
)
set_target_properties(warp_bench PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_bench
  PUBLIC warp_bench_core
  PRIVATE warp_loader warp_cublaslt warp_vmm CUDA::cudart_static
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

add_executable(warp-probe
  src/tools/warp_probe_main.cpp
)
set_target_properties(warp-probe PROPERTIES
  OUTPUT_NAME warp-probe
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp-probe PRIVATE
  warp_prober
  CUDA::cudart_static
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

add_library(fake_nvml SHARED
  tests/cpu/fake_nvml.c
)
set_target_properties(fake_nvml PROPERTIES
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_compile_options(fake_nvml PRIVATE
  -march=x86-64
  -Wall
  -Wextra
  -Werror
  -Wpedantic
)

add_library(fake_cublaslt SHARED
  tests/cpu/fake_cublaslt.c
)
set_target_properties(fake_cublaslt PROPERTIES
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_include_directories(fake_cublaslt SYSTEM PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(fake_cublaslt PRIVATE
  -march=x86-64
  -Wall
  -Wextra
  -Werror
  -Wpedantic
)

warpinfer_add_cpu_test(
  NAME test_bench
  SOURCES tests/cpu/test_bench.cpp
  LIBS warp_bench_core warp_cublaslt nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
  DEFS
    WARPINFER_FAKE_CUBLASLT_PATH="$<TARGET_FILE:fake_cublaslt>"
    WARPINFER_FAKE_NVML_PATH="$<TARGET_FILE:fake_nvml>"
)
add_dependencies(test_bench fake_cublaslt fake_nvml)

warpinfer_add_cpu_test(
  NAME test_prober_core
  SOURCES tests/cpu/test_prober_core.cpp
  LIBS warp_prober_core nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
  DEFS WARPINFER_FAKE_NVML_PATH="$<TARGET_FILE:fake_nvml>"
)
add_dependencies(test_prober_core fake_nvml)

warpinfer_add_cpu_test(
  NAME test_vmm_core
  SOURCES tests/cpu/test_vmm_core.cpp
  LIBS warp_vmm_core
)

add_executable(test_c99_abi
  tests/cpu/test_c99_abi.c
)
set_target_properties(test_c99_abi PROPERTIES
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  LINKER_LANGUAGE CXX
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(test_c99_abi PRIVATE
  -march=x86-64
  -Wall
  -Wextra
  -Werror
  -Wpedantic
)
target_link_libraries(test_c99_abi PRIVATE
  warp_prober
  CUDA::cudart_static
)
add_test(NAME test_c99_abi COMMAND test_c99_abi)
set_tests_properties(test_c99_abi PROPERTIES LABELS "cpu")

warpinfer_add_gpu_test(
  NAME test_gpu_smoke
  SOURCES tests/gpu/test_gpu_smoke.cu
)

warpinfer_add_gpu_test(
  NAME test_prober_gpu
  SOURCES tests/gpu/test_prober_gpu.cu
  LIBS warp_prober warp_loader
)

warpinfer_add_gpu_test(
  NAME test_pinned_stress_gpu
  SOURCES tests/gpu/test_pinned_stress_gpu.cu
  LIBS warp_prober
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

warpinfer_add_gpu_test(
  NAME test_vmm_gpu
  SOURCES tests/gpu/test_vmm_gpu.cu
  LIBS warp_vmm
)

# Isolated sm_120 silicon test for single unaligned 128 B cp.async.bulk straddling two 2 MiB
# cuMemMap ranges (passes native sm_120 + initcheck/racecheck/synccheck; CUDA 13.1 memcheck
# --check-bulk-copy=yes bounds-checks each cp.async.bulk against a single cuMemMap range).
warpinfer_add_gpu_test(
  NAME test_vmm_tma_straddle
  SOURCES tests/gpu/test_vmm_tma_straddle.cu
  LIBS warp_vmm
)

add_executable(vmm_prot_read_fault
  tests/gpu/vmm_prot_read_fault.cu
)
set_target_properties(vmm_prot_read_fault PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(vmm_prot_read_fault PRIVATE
  warp_vmm
  CUDA::cudart_static
)
add_test(NAME vmm_prot_read_fault COMMAND vmm_prot_read_fault)
set_tests_properties(vmm_prot_read_fault PROPERTIES LABELS "gpu")
