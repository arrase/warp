add_library(warp_vmm_core STATIC
  vmm_reservoir.cpp
  vmm_virtual_arena.cpp
  vmm_kv_arena.cpp
  vmm_moe_arena.cpp
  vmm_scratch_arena.cpp
  vmm_green_ctx.cpp
)
target_include_directories(warp_vmm_core
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(warp_vmm_core
  PUBLIC warp_prober_core
  PRIVATE Threads::Threads
)

add_library(warp_vmm STATIC
  vmm_cuda.cu
  vmm_green_ctx_cuda.cu
)
set_target_properties(warp_vmm PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_vmm
  PUBLIC warp_vmm_core warp_prober
  PRIVATE CUDA::cudart_static
)
