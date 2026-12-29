add_library(warp_pipe_b_embgemma2_config STATIC
  embgemma2_config.cpp
)
target_include_directories(warp_pipe_b_embgemma2_config
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(warp_pipe_b_embgemma2_config
  PUBLIC
    warp_format
  PRIVATE
    nlohmann_json::nlohmann_json
)

add_library(warp_pipe_b_embgemma2 STATIC
  embgemma2_weights.cu
  embgemma2_kernels.cu
  embgemma2_runner.cu
)
set_target_properties(warp_pipe_b_embgemma2 PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_pipe_b_embgemma2 PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_pipe_b_embgemma2
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_pipe_b_embgemma2 SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_pipe_b_embgemma2 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_pipe_b_embgemma2
  PUBLIC
    warp_pipe_b_embgemma2_config
    warp_pipeline_b_runtime
    warp_gemma4_vit
    warp_usm_conformer
    warp_attn_nonpaged
    warp_attn_host
    warp_cublaslt_executor
    warp_vmm
    warp_format
    warp_loader
    warp_platform
  PRIVATE
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)

add_custom_command(TARGET warp_pipe_b_embgemma2 POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_pipe_b_embgemma2>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_pipe_b_embgemma2 resource usage and sm_120 ABI"
  VERBATIM
)
