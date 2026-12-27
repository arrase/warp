add_library(warp_gemma4_vit STATIC
  gemma4_vit_streamer.cu
  gemma4_vit_kernels.cu
  gemma4_vit_runner.cu
)
set_target_properties(warp_gemma4_vit PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_gemma4_vit PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_gemma4_vit
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_gemma4_vit SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_gemma4_vit PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_gemma4_vit
  PUBLIC
    warp_attn_nonpaged
    warp_vmm
    warp_cublaslt_executor
    warp_kernels_host
  PRIVATE
    warp_kernels_dense_int4
    CUDA::cudart_static
)

add_custom_command(TARGET warp_gemma4_vit POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_gemma4_vit>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_gemma4_vit resource usage and sm_120 ABI"
  VERBATIM
)
