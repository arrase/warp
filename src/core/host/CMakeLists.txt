add_library(warp_core_host STATIC
  eventfd_notifier.cpp
  output_slab_pool.cpp
  staging_lease_pool.cpp
)
target_include_directories(warp_core_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_core_host
  PUBLIC warp_prober_core Threads::Threads
)
