add_library(warp_attn_host STATIC
  attn_layout.cpp
  attn_split_kv_plan.cpp
)
target_include_directories(warp_attn_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_attn_host
  PUBLIC warp_platform
)

add_library(warp_attn STATIC
  kv_cache_append.cu
  attn_dispatch.cu
  fa2_prefill.cu
  fa2_decode.cu
  split_d_hd512_prefill.cu
  split_d_hd512_decode.cu
)
set_target_properties(warp_attn PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_attn PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_attn SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_attn PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_attn
  PUBLIC warp_attn_host warp_kernels_host
  PRIVATE warp_vmm CUDA::cudart_static
)

add_custom_command(TARGET warp_attn POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_attn>"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_attn resource usage and sm_120 ABI"
  VERBATIM
)

add_library(warp_attn_nonpaged STATIC
  fa2_nonpaged.cu
  split_d_hd512_nonpaged.cu
)
set_target_properties(warp_attn_nonpaged PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_attn_nonpaged PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_attn_nonpaged SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_attn_nonpaged PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_attn_nonpaged
  PUBLIC warp_attn_host warp_kernels_host
  PRIVATE CUDA::cudart_static
)

add_custom_command(TARGET warp_attn_nonpaged POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_attn_nonpaged>"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_attn_nonpaged resource usage and sm_120 ABI"
  VERBATIM
)
