add_library(warp_speculative_dflash2_host STATIC
  dflash2_host.cpp
)
target_include_directories(warp_speculative_dflash2_host
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(warp_speculative_dflash2_host
  PRIVATE
    nlohmann_json::nlohmann_json
    Threads::Threads
)

add_library(warp_speculative_dflash2 STATIC
  dflash2_kernels.cu
  dflash2_attn.cu
  dflash2_selector.cu
  dflash2_head_topk.cu
  dflash2_weights.cu
  dflash2_drafter.cu
)
set_target_properties(warp_speculative_dflash2 PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_speculative_dflash2
  PUBLIC
    WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_speculative_dflash2
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE
    "${CMAKE_SOURCE_DIR}/src/attn"
)
target_include_directories(warp_speculative_dflash2 SYSTEM
  PUBLIC
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_speculative_dflash2
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_speculative_dflash2
  PUBLIC
    warp_speculative_dflash2_host
    warp_speculative_core
    warp_format
    warp_vmm
    warp_4hc_host
    warp_cublaslt_executor
    warp_kernels_host
    warp_kernels_dense_int4
    warp_kernels_sm120a
    warp_loader
  PRIVATE
    warp_prober
    CUDA::cudart_static
)

add_custom_command(TARGET warp_speculative_dflash2 POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_speculative_dflash2>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_speculative_dflash2 resource usage and sm_120 ABI"
  VERBATIM
)
