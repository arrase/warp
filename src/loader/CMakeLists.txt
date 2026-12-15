add_library(warp_loader STATIC
  pinned_warp_loader.cpp
  warp_vram_streamer.cpp
  safetensors_staging.cpp
)
target_include_directories(warp_loader
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/format"
)
target_link_libraries(warp_loader
  PUBLIC warp_format warp_prober
  PRIVATE CUDA::cudart_static Threads::Threads
)
