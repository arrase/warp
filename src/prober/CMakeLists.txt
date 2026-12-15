add_library(warp_prober_core STATIC
  host_memory.cpp
  cpu_topology.cpp
  ddr_bench.cpp
  prober_core.cpp
)
target_include_directories(warp_prober_core PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_prober_core
  PUBLIC warp_platform
  PRIVATE nlohmann_json::nlohmann_json Threads::Threads
)

add_library(warp_prober STATIC
  driver_api.cu
  pinned_host_memory.cu
  prober_gpu.cu
)
set_target_properties(warp_prober PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_prober
  PUBLIC warp_prober_core
  PRIVATE CUDA::cudart_static Threads::Threads ${CMAKE_DL_LIBS}
)
