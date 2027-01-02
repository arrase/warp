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
