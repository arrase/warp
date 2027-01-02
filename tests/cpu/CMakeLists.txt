add_custom_target(warp_cpu_tests)

add_library(fake_nvml SHARED
  fake_nvml.c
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
  fake_cublaslt.c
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

warp_add_cpu_test(
  NAME test_cpu_isa
  SOURCES test_cpu_isa.cpp
  LIBS warp_platform
)

warp_add_cpu_test(
  NAME test_check_cu_includes
  SOURCES test_check_cu_includes.cpp
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_cpu_test(
  NAME test_warp_format
  SOURCES test_warp_format.cpp
  LIBS warp_format nlohmann_json::nlohmann_json
)

warp_add_cpu_test(
  NAME test_moe_layout
  SOURCES test_moe_layout.cpp
  LIBS warp_format
)

warp_add_cpu_test(
  NAME test_warp_convert
  SOURCES test_warp_convert.cpp
  LIBS warp_format warp_golden nlohmann_json::nlohmann_json
  DEFS
    WARP_CONVERT_BIN="$<TARGET_FILE:warp-convert>"
    WARP_VERIFY_BIN="$<TARGET_FILE:warp-verify>"
)
add_dependencies(test_warp_convert warp-convert warp-verify)

warp_add_cpu_test(
  NAME test_warp_verify
  SOURCES test_warp_verify.cpp
  LIBS warp_format nlohmann_json::nlohmann_json
)

warp_add_cpu_test(
  NAME test_dflash2_format
  SOURCES test_dflash2_format.cpp
  LIBS warp_format nlohmann_json::nlohmann_json
)

warp_add_cpu_test(
  NAME test_golden
  SOURCES test_golden.cpp
  LIBS warp_golden nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_cpu_test(
  NAME test_cublaslt
  SOURCES test_cublaslt.cpp
  LIBS warp_cublaslt ${CMAKE_DL_LIBS}
  DEFS
    WARP_FAKE_CUBLASLT_PATH="$<TARGET_FILE:fake_cublaslt>"
    WARP_FAKE_NVML_PATH="$<TARGET_FILE:fake_nvml>"
)
add_dependencies(test_cublaslt fake_cublaslt fake_nvml)

warp_add_cpu_test(
  NAME test_cublaslt_plan
  SOURCES test_cublaslt_plan.cpp
  LIBS warp_cublaslt_plan ${CMAKE_DL_LIBS}
  DEFS WARP_FAKE_CUBLASLT_PATH="$<TARGET_FILE:fake_cublaslt>"
)
add_dependencies(test_cublaslt_plan fake_cublaslt)

warp_add_cpu_test(
  NAME test_kernels_host
  SOURCES test_kernels_host.cpp
  LIBS warp_kernels_host
)

warp_add_cpu_test(
  NAME test_attn_core
  SOURCES test_attn_core.cpp
  LIBS warp_attn_host
)

warp_add_cpu_test(
  NAME test_gdn_core
  SOURCES test_gdn_core.cpp
  LIBS warp_gdn_host Threads::Threads
)

warp_add_cpu_test(
  NAME test_qsa_host
  SOURCES test_qsa_host.cpp
  LIBS warp_qsa_host
)

warp_add_cpu_test(
  NAME test_hc_host
  SOURCES test_hc_host.cpp
  LIBS warp_4hc_host
)

warp_add_cpu_test(
  NAME test_ple_host
  SOURCES test_ple_host.cpp
  LIBS warp_ple_host
)

warp_add_cpu_test(
  NAME test_ple_iouring_tsan
  SOURCES test_ple_iouring_tsan.cpp
  LIBS warp_ple_host Threads::Threads
)

warp_add_cpu_test(
  NAME test_bench
  SOURCES test_bench.cpp
  LIBS warp_bench_core warp_cublaslt nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
  DEFS
    WARP_FAKE_CUBLASLT_PATH="$<TARGET_FILE:fake_cublaslt>"
    WARP_FAKE_NVML_PATH="$<TARGET_FILE:fake_nvml>"
)
add_dependencies(test_bench fake_cublaslt fake_nvml)

warp_add_cpu_test(
  NAME test_prober_host_memory
  SOURCES test_prober_host_memory.cpp
  LIBS warp_prober_core ${CMAKE_DL_LIBS}
  DEFS WARP_FAKE_NVML_PATH="$<TARGET_FILE:fake_nvml>"
)
add_dependencies(test_prober_host_memory fake_nvml)

warp_add_cpu_test(
  NAME test_prober_topology
  SOURCES test_prober_topology.cpp
  LIBS warp_prober_core
)

warp_add_cpu_test(
  NAME test_prober_tiers_cli
  SOURCES test_prober_tiers_cli.cpp
  LIBS warp_prober_core nlohmann_json::nlohmann_json
)

warp_add_cpu_test(
  NAME test_vmm_reservoir
  SOURCES test_vmm_reservoir.cpp
  LIBS warp_vmm_core
)

warp_add_cpu_test(
  NAME test_vmm_virtual_arena
  SOURCES test_vmm_virtual_arena.cpp
  LIBS warp_vmm_core
)

warp_add_cpu_test(
  NAME test_vmm_kv_arena
  SOURCES test_vmm_kv_arena.cpp
  LIBS warp_vmm_core
)

warp_add_cpu_test(
  NAME test_vmm_scratch_arena
  SOURCES test_vmm_scratch_arena.cpp
  LIBS warp_vmm_core
)

warp_add_cpu_test(
  NAME test_vmm_moe_arena
  SOURCES test_vmm_moe_arena.cpp
  LIBS warp_vmm_core warp_core_host Threads::Threads
)

warp_add_cpu_test(
  NAME test_moe_planner
  SOURCES test_moe_planner.cpp
  LIBS warp_kernels_host
)

warp_add_cpu_test(
  NAME test_moe_cpu_kernels
  SOURCES test_moe_cpu_kernels.cpp
  LIBS warp_kernels_cpu
)

warp_add_cpu_test(
  NAME test_expert_pool
  SOURCES test_expert_pool.cpp
  LIBS warp_kernels_cpu Threads::Threads
)

warp_add_cpu_test(
  NAME test_vmm_core
  SOURCES test_vmm_core.cpp
  LIBS warp_vmm_core
)

warp_add_cpu_test(
  NAME test_phase_sampler
  SOURCES test_phase_sampler.cpp
  LIBS warp_sampling_core
)

warp_add_cpu_test(
  NAME test_speculative_core
  SOURCES test_speculative_core.cpp
  LIBS warp_speculative_core Threads::Threads
)

warp_add_cpu_test(
  NAME test_dflash2_host
  SOURCES test_dflash2_host.cpp
  LIBS warp_speculative_dflash2_host nlohmann_json::nlohmann_json Threads::Threads
)

warp_add_cpu_test(
  NAME test_prefix_cache
  SOURCES test_prefix_cache.cpp
  LIBS warp_scheduler_core
)

warp_add_cpu_test(
  NAME test_scheduler_core
  SOURCES test_scheduler_core.cpp
  LIBS warp_scheduler_core
)

warp_add_cpu_test(
  NAME test_eval_core
  SOURCES test_eval_core.cpp
  LIBS warp_eval_core
)

warp_add_cpu_test(
  NAME test_spsc_and_pools
  SOURCES test_spsc_and_pools.cpp
  LIBS warp_core_host
)

warp_add_cpu_test(
  NAME test_memory_governor
  SOURCES test_memory_governor.cpp
  LIBS warp_core_host
)

warp_add_cpu_test(
  NAME test_feasibility
  SOURCES test_feasibility.cpp
  LIBS warp_core_host nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_cpu_test(
  NAME test_residency_manager
  SOURCES test_residency_manager.cpp
  LIBS warp_vmm_core warp_prober_core Threads::Threads
)

warp_add_cpu_test(
  NAME test_llg_controller
  SOURCES test_llg_controller.cpp
  LIBS warp_llg_controller warp_llguidance_c warp_format
)

warp_add_cpu_test(
  NAME test_c99_engine_host
  SOURCES test_c99_engine_host.cpp
  LIBS warp_core warp_vmm_core warp_llg_controller warp_llguidance_c CUDA::cudart_static
)
target_include_directories(test_c99_engine_host PRIVATE
  "${CMAKE_SOURCE_DIR}/src/core"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
set_target_properties(test_c99_engine_host PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)

add_executable(test_c99_abi
  test_c99_abi.c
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
  warp_core
  CUDA::cudart_static
)
add_dependencies(warp_cpu_tests test_c99_abi)
add_test(NAME test_c99_abi COMMAND test_c99_abi)
set_tests_properties(test_c99_abi PROPERTIES LABELS "cpu")

warp_add_cpu_test(
  NAME test_green_ctx_host
  SOURCES test_green_ctx_host.cpp
  LIBS warp_vmm_core Threads::Threads
)

warp_add_cpu_test(
  NAME test_embgemma2_config
  SOURCES test_embgemma2_config.cpp
  LIBS warp_pipe_b_embgemma2_config nlohmann_json::nlohmann_json
)

warp_add_cpu_test(
  NAME test_qwen4_35b_host
  SOURCES
    test_qwen4_35b_host.cpp
    ${CMAKE_SOURCE_DIR}/src/models/qwen4_35b/qwen4_35b_config.cpp
    ${CMAKE_SOURCE_DIR}/src/models/qwen4_35b/qwen4_35b_mrope.cpp
  LIBS
    warp_format
    warp_gdn_host
    warp_qsa_host
    warp_4hc_host
    warp_ple_host
    warp_scheduler_core
    nlohmann_json::nlohmann_json
    Threads::Threads
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_include_directories(test_qwen4_35b_host PRIVATE
  "${CMAKE_SOURCE_DIR}/src/models"
  "${CMAKE_SOURCE_DIR}/src/models/qwen4_35b"
  "${CMAKE_SOURCE_DIR}/src/internal"
)

add_executable(tsan_red_control
  tsan_red_control.cpp
)
target_link_libraries(tsan_red_control PRIVATE Threads::Threads)

add_custom_target(warp_tsan_tests
  DEPENDS
    tsan_red_control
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
