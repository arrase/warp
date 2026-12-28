add_library(warp_model_gemma4_12b STATIC
  gemma4_12b_config.cpp
  gemma4_12b_weights.cu
  gemma4_12b_runner.cu
)
set_target_properties(warp_model_gemma4_12b PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_model_gemma4_12b
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(warp_model_gemma4_12b PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_model_gemma4_12b
  PUBLIC
    warp_scheduler
    warp_format
    warp_pipeline_a_runtime
    warp_speculative_mtp
    warp_unified_embedder
  PRIVATE
    warp_loader
    warp_vmm
    warp_prober
    warp_cublaslt_executor
    warp_kernels_dense_int4
    warp_attn
    warp_sampling_gpu
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)
