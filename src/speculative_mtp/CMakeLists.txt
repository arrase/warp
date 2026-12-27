add_library(warp_speculative_mtp STATIC
  gemma4_mtp_weights.cu
  gemma4_mtp_drafter.cu
)
set_target_properties(warp_speculative_mtp PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_speculative_mtp
  PUBLIC
    WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_speculative_mtp
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_speculative_mtp SYSTEM
  PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_speculative_mtp
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_speculative_mtp
  PUBLIC
    warp_speculative_core
    warp_format
    warp_vmm
    warp_attn
    warp_cublaslt_executor
    warp_kernels_dense_int4
  PRIVATE
    warp_loader
    warp_prober
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
)

add_custom_command(TARGET warp_speculative_mtp POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_speculative_mtp>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_speculative_mtp resource usage and sm_120 ABI"
  VERBATIM
)
