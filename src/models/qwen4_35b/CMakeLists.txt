add_library(warp_model_qwen4_35b STATIC
  qwen4_35b_config.cpp
  qwen4_35b_mrope.cpp
  qwen4_35b_snapshot_cache.cu
  qwen4_35b_weights.cu
  qwen4_35b_kernels.cu
  qwen4_35b_runner.cu
)
set_target_properties(warp_model_qwen4_35b PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_model_qwen4_35b PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_model_qwen4_35b
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_model_qwen4_35b SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_model_qwen4_35b PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_model_qwen4_35b
  PUBLIC
    warp_scheduler
    warp_format
    warp_pipeline_a_runtime
    warp_speculative_dflash2
    warp_qwen_vit
    warp_qsa
    warp_qsa_host
    warp_4hc_tap
    warp_4hc_host
    warp_ple
    warp_ple_host
    warp_gdn
    warp_gdn_host
  PRIVATE
    warp_loader
    warp_vmm
    warp_prober
    warp_cublaslt_executor
    warp_kernels_moe_sm120a
    warp_kernels_moe_gpu
    warp_kernels_cpu
    warp_kernels_sm120a
    warp_kernels_dense_int4
    warp_kernels_host
    warp_sampling_gpu
    warp_qsa_sm120a
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)

add_custom_command(TARGET warp_model_qwen4_35b POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_model_qwen4_35b>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_model_qwen4_35b resource usage and sm_120 ABI"
  VERBATIM
)
