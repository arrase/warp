add_library(warp_kernels_host STATIC
  rope_table.cpp
  int4_calibration.cpp
  nvfp4_calibration.cpp
  moe_planner.cpp
)
target_include_directories(warp_kernels_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_kernels_host
  PUBLIC warp_platform
)

add_library(warp_kernels_dense_int4 STATIC
  rmsnorm.cu
  residual_norm_scale.cu
  prenorm_residual.cu
  parallel_ffn_norm.cu
  geglu.cu
  swiglu.cu
  rope.cu
  embed_softcap.cu
  act_q8_g32.cu
  act_mxfp8_g32.cu
  act_fp8.cu
  w4a8_tma_gemm.cu
  w4a8_fused_epilogues.cu
  w4a16_decode_gemm.cu
  fp8_w8a16_window_gemm.cu
  int4_dispatch.cu
)
set_target_properties(warp_kernels_dense_int4 PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_kernels_dense_int4 PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_kernels_dense_int4 SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_kernels_dense_int4 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_kernels_dense_int4
  PUBLIC warp_kernels_host
  PRIVATE warp_prober CUDA::cudart_static
)

add_custom_command(TARGET warp_kernels_dense_int4 POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_kernels_dense_int4>"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_kernels_dense_int4 resource usage and sm_120 ABI"
  VERBATIM
)

add_library(warp_kernels_sm120a STATIC
  act_nvfp4_g16.cu
  nvfp4_gate_up_epilogue.cu
  nvfp4_w4a16_window_gemm.cu
  rmsnorm_act_quant.cu
)
warp_enable_sm120a_real(warp_kernels_sm120a)
target_compile_definitions(warp_kernels_sm120a PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_kernels_sm120a SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_kernels_sm120a
  PUBLIC warp_kernels_host
  PRIVATE warp_prober CUDA::cudart_static
)

add_library(warp_kernels_moe_gpu STATIC
  moe/moe_router.cu
  moe/moe_align.cu
  moe/moe_finalize.cu
  moe/moe_int4_w4a16_tile.cu
  moe/moe_int4_w4a8_grouped.cu
  moe/moe_dispatch.cu
)
set_target_properties(warp_kernels_moe_gpu PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_kernels_moe_gpu PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_kernels_moe_gpu SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_kernels_moe_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_kernels_moe_gpu
  PUBLIC warp_kernels_host warp_format
  PRIVATE warp_prober warp_cublaslt_executor CUDA::cudart_static
)

add_custom_command(TARGET warp_kernels_moe_gpu POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_kernels_moe_gpu>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_kernels_moe_gpu resource usage and sm_120 ABI"
  VERBATIM
)

add_library(warp_kernels_moe_sm120a STATIC
  moe/moe_nvfp4_w4a16_tile.cu
  moe/moe_nvfp4_w4a4_grouped.cu
  moe/moe_nvfp4_dispatch.cu
)
warp_enable_sm120a_real(warp_kernels_moe_sm120a)
target_compile_definitions(warp_kernels_moe_sm120a PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_kernels_moe_sm120a SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_kernels_moe_sm120a
  PUBLIC warp_kernels_moe_gpu warp_kernels_host warp_format
  PRIVATE warp_prober CUDA::cudart_static
)

add_subdirectory(cpu)
