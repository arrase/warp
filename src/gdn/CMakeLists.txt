add_library(warp_gdn_host STATIC
  gdn_layout.cpp
  gdn_state_pool.cpp
)
target_include_directories(warp_gdn_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_gdn_host
  PUBLIC warp_vmm_core warp_prober_core warp_platform
  PRIVATE Threads::Threads
)

add_library(warp_gdn STATIC
  gdn_conv4.cu
  gdn_prefill.cu
  gdn_decode.cu
  gdn_commit.cu
  gdn_snapshot.cu
  gdn_dispatch.cu
)
set_target_properties(warp_gdn PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_gdn PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_gdn SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_gdn PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_gdn
  PUBLIC warp_gdn_host warp_kernels_host
  PRIVATE warp_vmm CUDA::cudart_static
)

add_custom_command(TARGET warp_gdn POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_gdn>"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_gdn resource usage and sm_120 ABI"
  VERBATIM
)
