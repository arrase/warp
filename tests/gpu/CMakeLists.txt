add_executable(red_control
  red_control.cu
)
set_target_properties(red_control PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)

warp_add_gpu_test(
  NAME test_gpu_smoke
  SOURCES test_gpu_smoke.cu
)

warp_add_gpu_test(
  NAME test_prober_gpu
  SOURCES test_prober_gpu.cu
  LIBS warp_prober warp_loader
)
set_tests_properties(test_prober_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_pinned_stress_gpu
  SOURCES test_pinned_stress_gpu.cu
  LIBS warp_prober
)

warp_add_gpu_test(
  NAME test_pinned_and_vram_loader
  SOURCES test_pinned_and_vram_loader.cu
  LIBS warp_loader
)

warp_add_gpu_test(
  NAME test_safetensors_staging
  SOURCES test_safetensors_staging.cu
  LIBS warp_loader warp_vmm
)

warp_add_gpu_test(
  NAME test_bench_gpu
  SOURCES test_bench_gpu.cu
  LIBS warp_bench warp_format nlohmann_json::nlohmann_json
)
set_tests_properties(test_bench_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_vmm_gpu
  SOURCES test_vmm_gpu.cu
  LIBS warp_vmm
)

# Isolated sm_120 silicon test for single unaligned 128 B cp.async.bulk straddling two 2 MiB
# cuMemMap ranges (passes native sm_120 + initcheck/racecheck/synccheck; CUDA 13.1 memcheck
# --check-bulk-copy=yes bounds-checks each cp.async.bulk against a single cuMemMap range).
warp_add_gpu_test(
  NAME test_vmm_tma_straddle
  SOURCES test_vmm_tma_straddle.cu
  LIBS warp_vmm
)

# Phase 05 Wave 0A prerequisite silicon gate: 2D TMA (UINT8, 128 B-aligned rows) straddling
# 2 MiB cuMemMap boundaries inside VMM arenas under compute-sanitizer memcheck --padding 65536.
warp_add_gpu_test(
  NAME test_tma_2d_vmm
  SOURCES test_tma_2d_vmm.cu
  LIBS warp_vmm
)

# Phase 14 Wave-0 empirical silicon probe: 352 B / 1056 B row-pitch INT4 matrices crossing
# 2 MiB cuMemMap boundaries inside VirtualArena (2D TMA SWIZZLE_64B / SWIZZLE_32B vs cp.async 16 B).
warp_add_gpu_test(
  NAME test_moe_tma_2d_vmm
  SOURCES test_moe_tma_2d_vmm.cu
  LIBS warp_vmm
)

# Phase 14 Empirical A/B Gate A probe: HostMlocked (background worker + 16 MiB CudaPinned ring)
# vs full CudaPinned cold-expert pool backing across promotion, prefill streaming, and CPU reads.
warp_add_gpu_test(
  NAME test_moe_host_backing_gate_a
  SOURCES test_moe_host_backing_gate_a.cu
  LIBS warp_prober warp_loader
)
set_tests_properties(test_moe_host_backing_gate_a PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_cublaslt_executor_gpu
  SOURCES test_cublaslt_executor_gpu.cu
  LIBS warp_cublaslt_executor
)

warp_add_gpu_test(
  NAME test_elementwise_gpu
  SOURCES test_elementwise_gpu.cu
  LIBS warp_kernels_dense_int4
)

warp_add_gpu_test(
  NAME test_narrow_bf16_gpu
  CUDA_ARCHITECTURES 120a-real
  SOURCES test_narrow_bf16_gpu.cu
  LIBS warp_kernels_host
)

warp_add_gpu_test(
  NAME test_quantize_gpu
  SOURCES test_quantize_gpu.cu
  LIBS warp_kernels_dense_int4 warp_kernels_sm120a warp_cublaslt_executor
)

warp_add_gpu_test(
  NAME test_nvfp4_kernels_gpu
  SOURCES test_nvfp4_kernels_gpu.cu
  LIBS warp_kernels_sm120a warp_kernels_dense_int4 warp_cublaslt_executor warp_vmm warp_golden warp_format
)

warp_add_gpu_test(
  NAME test_prenorm_kernels_gpu
  SOURCES test_prenorm_kernels_gpu.cu
  LIBS warp_kernels_sm120a warp_kernels_dense_int4
)

warp_add_gpu_test(
  NAME test_int4_w4a8_gpu
  SOURCES test_int4_w4a8_gpu.cu
  LIBS warp_kernels_dense_int4 warp_format warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_int4_w4a16_gpu
  SOURCES test_int4_w4a16_gpu.cu
  LIBS warp_kernels_dense_int4 warp_format warp_golden warp_vmm
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_pdl_graph_integration_gpu
  SOURCES test_pdl_graph_integration_gpu.cu
  LIBS warp_kernels_dense_int4 warp_cublaslt_executor warp_vmm warp_bench warp_format
)

warp_add_gpu_test(
  NAME test_int4_negative_gpu
  SOURCES test_int4_negative_gpu.cu
  LIBS warp_kernels_dense_int4 warp_cublaslt_executor warp_format
)

warp_add_gpu_test(
  NAME test_attn_fa2_gpu
  SOURCES test_attn_fa2_gpu.cu
  LIBS warp_attn warp_vmm warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_attn_split_d_gpu
  SOURCES test_attn_split_d_gpu.cu
  LIBS warp_attn warp_vmm warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_attn_graph_and_vram_gpu
  SOURCES test_attn_graph_and_vram_gpu.cu
  LIBS warp_attn warp_vmm
)

warp_add_gpu_test(
  NAME test_attn_negative_gpu
  SOURCES test_attn_negative_gpu.cu
  LIBS warp_attn warp_vmm
)

warp_add_gpu_test(
  NAME test_attn_nonpaged_gpu
  SOURCES test_attn_nonpaged_gpu.cu
  LIBS warp_attn_nonpaged warp_vmm warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_attn_nonpaged_hd80
  SOURCES test_attn_nonpaged_hd80.cu
  LIBS warp_attn_nonpaged
)

warp_add_gpu_test(
  NAME test_gemma4_vit
  SOURCES test_gemma4_vit.cu
  LIBS warp_gemma4_vit warp_format warp_golden warp_loader
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_gemma4_vit PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_qwen_vit_gpu
  SOURCES test_qwen_vit_gpu.cu
  LIBS warp_qwen_vit warp_format warp_golden warp_loader nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_qwen_vit_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_unified_embedder
  SOURCES test_unified_embedder.cu
  LIBS warp_unified_embedder warp_format warp_golden warp_loader
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_unified_embedder PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_attn_swa_hybrid_span
  SOURCES test_attn_swa_hybrid_span.cu
  LIBS warp_attn warp_vmm
)

warp_add_gpu_test(
  NAME test_gdn_prefill_gpu
  SOURCES test_gdn_prefill_gpu.cu
  LIBS warp_gdn warp_vmm warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_gdn_decode_replay_gpu
  SOURCES test_gdn_decode_replay_gpu.cu
  LIBS warp_gdn warp_vmm warp_prober warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_gdn_negative_gpu
  SOURCES test_gdn_negative_gpu.cu
  LIBS warp_gdn warp_vmm
)

warp_add_gpu_test(
  NAME test_qsa_gpu
  SOURCES test_qsa_gpu.cu
  LIBS warp_qsa warp_vmm
)
set_tests_properties(test_qsa_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_hc_gpu
  SOURCES test_hc_gpu.cu
  LIBS warp_4hc_tap warp_cublaslt_executor warp_prober
)
set_tests_properties(test_hc_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_ple_gpu
  SOURCES test_ple_gpu.cu
  LIBS warp_ple warp_cublaslt_executor warp_kernels_dense_int4 warp_prober
)
set_tests_properties(test_ple_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_sampling_gpu
  SOURCES test_sampling_gpu.cu
  LIBS warp_sampling_gpu warp_kernels_dense_int4
)

warp_add_gpu_test(
  NAME test_gemma4_12b_runner_gpu
  SOURCES test_gemma4_12b_runner_gpu.cu
  LIBS warp_model_gemma4_12b warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_gemma4_12b_multimodal
  SOURCES test_gemma4_12b_multimodal.cu
  LIBS warp_core warp_model_gemma4_12b warp_golden warp_format
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_gemma4_12b_multimodal PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_gemma4_26b_runner_gpu
  SOURCES test_gemma4_26b_runner_gpu.cu
  LIBS warp_model_gemma4_26b warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_gemma4_26b_runner_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_gemma4_26b_vision
  SOURCES test_gemma4_26b_vision.cu
  LIBS warp_core warp_model_gemma4_26b warp_golden warp_format
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_gemma4_26b_vision PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_qwen4_35b_runner_gpu
  SOURCES test_qwen4_35b_runner_gpu.cu
  LIBS warp_model_qwen4_35b warp_golden nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_qwen4_35b_runner_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_attn_nonpaged_embgemma2
  SOURCES test_attn_nonpaged_embgemma2.cu
  LIBS warp_attn_nonpaged
)

warp_add_gpu_test(
  NAME test_usm_conformer
  SOURCES test_usm_conformer.cu
  LIBS warp_usm_conformer warp_format warp_golden warp_loader
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_usm_conformer PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_speculative_mtp_gpu
  SOURCES test_speculative_mtp_gpu.cu
  LIBS warp_model_gemma4_12b warp_speculative_mtp warp_golden nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_speculative_mtp_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_speculative_e2e_gpu
  SOURCES test_speculative_e2e_gpu.cu
  LIBS warp_model_gemma4_12b warp_model_gemma4_26b warp_golden nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_speculative_e2e_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_spec_sparse_topk_gpu
  SOURCES test_spec_sparse_topk_gpu.cu
  LIBS warp_sampling_gpu warp_speculative_core
)

warp_add_gpu_test(
  NAME test_dflash2_head_topk_gpu
  SOURCES test_dflash2_head_topk_gpu.cu
  LIBS warp_speculative_dflash2 warp_cublaslt_executor warp_kernels_dense_int4 warp_format warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_dflash2_kernels_gpu
  SOURCES test_dflash2_kernels_gpu.cu
  LIBS warp_speculative_dflash2 warp_kernels_dense_int4 warp_cublaslt_executor warp_format warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_dflash2_kernels_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_dflash2_e2e_gpu
  SOURCES test_dflash2_e2e_gpu.cu
  LIBS warp_model_qwen4_35b warp_speculative_dflash2 warp_core warp_golden warp_llguidance_headers nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_dflash2_e2e_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_pplx_decider_runner_gpu
  SOURCES test_pplx_decider_runner_gpu.cu
  LIBS warp_model_pplx_decider warp_golden nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_pplx_decider_runner_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_warp_eval_gpu
  SOURCES test_warp_eval_gpu.cu
  LIBS warp_eval_core warp_core warp_model_gemma4_12b warp_model_gemma4_26b warp_golden
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

warp_add_gpu_test(
  NAME test_bench_l2_gpu
  SOURCES test_bench_l2_gpu.cu
  LIBS warp_bench nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_bench_l2_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_memory_governor_gpu
  SOURCES test_memory_governor_gpu.cu
  LIBS warp_core warp_core_host warp_prober warp_vmm
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_memory_governor_gpu PROPERTIES RUN_SERIAL TRUE)

add_executable(test_c99_abi_gpu
  test_c99_abi_gpu.c
)
set_target_properties(test_c99_abi_gpu PROPERTIES
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  LINKER_LANGUAGE CXX
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(test_c99_abi_gpu PRIVATE
  -march=x86-64
  -Wall
  -Wextra
  -Werror
  -Wpedantic
)
target_compile_definitions(test_c99_abi_gpu PRIVATE
  WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_c99_abi_gpu PRIVATE
  warp_core
  CUDA::cudart_static
)
add_test(NAME test_c99_abi_gpu COMMAND test_c99_abi_gpu)
set_tests_properties(test_c99_abi_gpu PROPERTIES
  LABELS "gpu"
  RESOURCE_LOCK "gpu"
  RUN_SERIAL TRUE
)

warp_add_gpu_test(
  NAME test_llguidance_gpu
  SOURCES test_llguidance_gpu.cu
  LIBS warp_core warp_format warp_golden warp_llguidance_headers nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_llguidance_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_convert_gpu
  SOURCES test_convert_gpu.cu
  LIBS warp_convert_gpu warp_format warp_golden
)

warp_add_gpu_test(
  NAME test_moe_router_gpu
  SOURCES test_moe_router_gpu.cu
  LIBS warp_kernels_moe_gpu warp_cublaslt_executor warp_bench
)
set_tests_properties(test_moe_router_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_moe_int4_gpu
  SOURCES test_moe_int4_gpu.cu
  LIBS warp_kernels_moe_gpu warp_kernels_dense_int4 warp_bench warp_vmm
)
set_tests_properties(test_moe_int4_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_moe_nvfp4_gpu
  SOURCES test_moe_nvfp4_gpu.cu
  LIBS warp_kernels_moe_sm120a warp_kernels_moe_gpu warp_bench warp_vmm
)
set_tests_properties(test_moe_nvfp4_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_moe_e2e_vmm_graph_gpu
  SOURCES test_moe_e2e_vmm_graph_gpu.cu
  LIBS warp_kernels_moe_sm120a warp_kernels_moe_gpu warp_cublaslt_executor warp_vmm warp_core_host warp_loader warp_bench
)
set_tests_properties(test_moe_e2e_vmm_graph_gpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_moe_hybrid_gpu_cpu
  SOURCES test_moe_hybrid_gpu_cpu.cu
  LIBS warp_kernels_moe_sm120a warp_kernels_moe_gpu warp_kernels_cpu warp_vmm warp_prober warp_loader
)
set_tests_properties(test_moe_hybrid_gpu_cpu PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_embgemma2_runner
  SOURCES test_embgemma2_runner.cu
  LIBS warp_pipe_b_embgemma2 warp_golden warp_prober nlohmann_json::nlohmann_json
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_embgemma2_runner PROPERTIES RUN_SERIAL TRUE)

warp_add_gpu_test(
  NAME test_pipe_b_coexistence_gpu
  SOURCES test_pipe_b_coexistence_gpu.cu
  LIBS warp_core warp_pipe_b_embgemma2 warp_model_gemma4_12b warp_pipeline_b_runtime warp_pipeline_a_runtime warp_scheduler
  DEFS WARP_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_pipe_b_coexistence_gpu PROPERTIES RUN_SERIAL TRUE)

add_executable(vmm_prot_read_fault
  vmm_prot_read_fault.cu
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
set_tests_properties(vmm_prot_read_fault PROPERTIES LABELS "gpu" RESOURCE_LOCK "gpu")
