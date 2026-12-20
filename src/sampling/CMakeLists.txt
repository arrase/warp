add_library(warp_sampling_core STATIC
  code_tracker.cpp
  reasoning_controller.cpp
  phase_sampler_host.cpp
)
target_include_directories(warp_sampling_core PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_sampling_core
  PUBLIC warp_platform
)

add_library(warp_sampling_gpu STATIC
  sampling_kernels.cu
)
set_target_properties(warp_sampling_gpu PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_sampling_gpu PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_sampling_gpu SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_sampling_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_sampling_gpu
  PUBLIC warp_sampling_core
  PRIVATE CUDA::cudart_static
)

add_custom_command(TARGET warp_sampling_gpu POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_sampling_gpu>"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_sampling_gpu resource usage and sm_120 ABI"
  VERBATIM
)
