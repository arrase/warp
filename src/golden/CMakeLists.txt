add_library(warp_golden STATIC
  golden.cpp
)
target_include_directories(warp_golden
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${CMAKE_SOURCE_DIR}/src/format"
)
target_link_libraries(warp_golden
  PUBLIC warp_format
  PRIVATE nlohmann_json::nlohmann_json
)
