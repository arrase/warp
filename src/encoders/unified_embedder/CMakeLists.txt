add_library(warp_unified_embedder STATIC
  unified_embedder_kernels.cu
  unified_embedder_runner.cu
)
set_target_properties(warp_unified_embedder PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_unified_embedder
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/encoders"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_unified_embedder SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_unified_embedder PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_unified_embedder
  PUBLIC
    warp_cublaslt_executor
    warp_platform
  PRIVATE
    CUDA::cudart_static
)

add_custom_command(TARGET warp_unified_embedder POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_unified_embedder>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_unified_embedder resource usage and sm_120 ABI"
  VERBATIM
)
