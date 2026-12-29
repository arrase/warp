add_library(warp_ple_host STATIC
  ple_ngram.cpp
  ple_row_cache.cpp
  ple_iouring.cpp
  ple_placement.cpp
)
target_include_directories(warp_ple_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_ple_host
  PUBLIC warp_platform warp_prober_core
  PRIVATE Warp::liburing Threads::Threads
)

add_library(warp_ple STATIC
  ple_dequant.cu
  ple_layer.cu
  ple_sync.cu
)
set_target_properties(warp_ple PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_ple PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_ple SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_ple PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_ple
  PUBLIC warp_ple_host warp_cublaslt_executor
  PRIVATE warp_kernels_dense_int4 warp_prober CUDA::cudart_static
)

add_custom_command(TARGET warp_ple POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_ple>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_ple resource usage and sm_120 ABI"
  VERBATIM
)
