add_library(warp_model_gemma4_26b STATIC
  gemma4_26b_weights.cu
  gemma4_26b_runner.cu
)
set_target_properties(warp_model_gemma4_26b PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_model_gemma4_26b
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/speculative_mtp"
)
target_compile_options(warp_model_gemma4_26b PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_model_gemma4_26b
  PUBLIC
    warp_scheduler
    warp_format
    warp_pipeline_a_runtime
    warp_speculative_mtp
    warp_gemma4_vit
  PRIVATE
    warp_loader
    warp_vmm
    warp_prober
    warp_cublaslt_executor
    warp_kernels_dense_int4
    warp_kernels_moe_gpu
    warp_kernels_cpu
    warp_attn
    warp_sampling_gpu
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)
