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
