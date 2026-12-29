add_library(warp_qsa_host STATIC
  qsa_host.cpp
)
target_include_directories(warp_qsa_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_qsa_host
  PUBLIC warp_vmm_core warp_platform
)

add_library(warp_qsa_sm120a STATIC
  qsa_sm120a.cu
)
warp_enable_sm120a_real(warp_qsa_sm120a)
target_compile_definitions(warp_qsa_sm120a PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_qsa_sm120a SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_qsa_sm120a
  PUBLIC warp_qsa_host
  PRIVATE warp_prober CUDA::cudart_static
)

add_library(warp_qsa STATIC
  qsa_mrope.cu
  qsa_indexer.cu
  qsa_topk.cu
  qsa_kv_quant.cu
  qsa_attn.cu
)
set_target_properties(warp_qsa PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_qsa PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_qsa SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_qsa PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_qsa
  PUBLIC warp_qsa_host warp_qsa_sm120a
  PRIVATE warp_prober CUDA::cudart_static
)

add_custom_command(TARGET warp_qsa POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_qsa>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_qsa resource usage and sm_120 ABI"
  VERBATIM
)
