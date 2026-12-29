add_library(warp_4hc_host STATIC
  hc_host.cpp
)
target_include_directories(warp_4hc_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_4hc_host
  PUBLIC warp_platform warp_vmm_core
)

add_library(warp_4hc_tap STATIC
  hc_kernels.cu
  hc_tap.cu
)
set_target_properties(warp_4hc_tap PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_4hc_tap PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_4hc_tap SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_4hc_tap PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_4hc_tap
  PUBLIC warp_4hc_host warp_cublaslt_executor
  PRIVATE warp_kernels_dense_int4 CUDA::cudart_static
)

add_custom_command(TARGET warp_4hc_tap POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_4hc_tap>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_4hc_tap resource usage and sm_120 ABI"
  VERBATIM
)
