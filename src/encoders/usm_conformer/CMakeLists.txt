add_library(warp_usm_conformer STATIC
  usm_conformer_streamer.cu
  usm_conformer_kernels.cu
  usm_conformer_attn.cu
  usm_conformer_runner.cu
)
set_target_properties(warp_usm_conformer PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_usm_conformer
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_usm_conformer SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_usm_conformer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_usm_conformer
  PUBLIC
    warp_cublaslt_executor
    warp_vmm
    warp_platform
  PRIVATE
    CUDA::cudart_static
)

add_custom_command(TARGET warp_usm_conformer POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_usm_conformer>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_usm_conformer resource usage and sm_120 ABI"
  VERBATIM
)
