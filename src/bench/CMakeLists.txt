add_library(warp_bench_core STATIC
  bench_core.cpp
  llc_flush.cpp
)
add_dependencies(warp_bench_core warp_git_sha)
target_include_directories(warp_bench_core
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_BINARY_DIR}/generated"
)
target_link_libraries(warp_bench_core
  PUBLIC warp_platform warp_prober_core warp_format
  PRIVATE nlohmann_json::nlohmann_json
)
target_compile_definitions(warp_bench_core PRIVATE
  WARP_BUILD_TYPE="$<CONFIG>"
)

add_library(warp_bench STATIC
  bench_gpu.cu
  bench_gemm_ref.cu
  bench_gemm_int4.cu
  bench_gemm_sm120a.cu
  bench_vmm.cu
  bench_attn.cu
  bench_gdn.cu
  bench_moe_gpu.cu
  bench_moe_cpu.cu
  bench_vision.cu
  bench_qwen_vit.cu
  bench_embgemma2.cu
  bench_qwen4_prims.cu
  bench_dflash2.cu
  bench_l2.cu
  l2_flush.cu
)
set_target_properties(warp_bench PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_bench
  PRIVATE
    "${CMAKE_SOURCE_DIR}/src/encoders"
)
target_link_libraries(warp_bench
  PUBLIC warp_bench_core
  PRIVATE
    warp_core
    warp_llguidance_headers
    nlohmann_json::nlohmann_json
    warp_loader
    warp_cublaslt
    warp_cublaslt_executor
    warp_kernels_dense_int4
    warp_kernels_sm120a
    warp_kernels_moe_sm120a
    warp_kernels_moe_gpu
    warp_kernels_cpu
    warp_attn
    warp_attn_nonpaged
    warp_gdn
    warp_qsa
    warp_4hc_tap
    warp_ple
    warp_gemma4_vit
    warp_qwen_vit
    warp_unified_embedder
    warp_usm_conformer
    warp_pipeline_b_runtime
    warp_pipe_b_embgemma2
    warp_model_gemma4_26b
    warp_model_qwen4_35b
    warp_speculative_dflash2
    warp_vmm
    CUDA::cudart_static
)

add_executable(warp-bench
  main.cpp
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
