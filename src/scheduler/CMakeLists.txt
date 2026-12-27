add_library(warp_llg_controller STATIC
  llg_slot_controller.cpp
)
target_include_directories(warp_llg_controller PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_llg_controller
  PUBLIC warp_llguidance_headers warp_sampling_core
  INTERFACE $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:warp_llguidance_c>
)

add_library(warp_scheduler_core STATIC
  prefix_cache.cpp
  scheduler_core.cpp
)
target_include_directories(warp_scheduler_core PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_scheduler_core
  PUBLIC warp_vmm_core warp_attn_host warp_sampling_core
)

add_library(warp_scheduler STATIC
  scheduler_pipe_a.cu
)
set_target_properties(warp_scheduler PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_definitions(warp_scheduler PUBLIC
  WARP_KERNELS_CUDA_API=1
)
target_include_directories(warp_scheduler SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_scheduler
  PUBLIC warp_scheduler_core warp_llg_controller warp_speculative_core warp_format warp_sampling_gpu warp_kernels_dense_int4 warp_vmm
  PRIVATE CUDA::cudart_static
)
