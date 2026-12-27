add_library(warp_model_pplx_decider STATIC
  pplx_decider_weights.cu
  pplx_decider_runner.cu
)
set_target_properties(warp_model_pplx_decider PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_model_pplx_decider
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(warp_model_pplx_decider PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_model_pplx_decider
  PUBLIC
    warp_pipeline_a_runtime
    warp_gdn
    warp_gdn_host
    warp_attn_nonpaged
    warp_attn_host
    warp_kernels_sm120a
    warp_kernels_dense_int4
    warp_kernels_host
    warp_cublaslt_executor
    warp_loader
    warp_format
  PRIVATE
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)
