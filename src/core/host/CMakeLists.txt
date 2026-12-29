add_library(warp_core_host STATIC
  eventfd_notifier.cpp
  feasibility.cpp
  memory_governor.cpp
  output_slab_pool.cpp
  staging_lease_pool.cpp
  warp_feasibility_c.cpp
)
target_include_directories(warp_core_host PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_core_host
  PUBLIC
    warp_prober_core
    warp_vmm_core
    warp_attn_host
    warp_gdn_host
    warp_qsa_host
    warp_ple_host
    warp_format
    Threads::Threads
  PRIVATE
    nlohmann_json::nlohmann_json
)
