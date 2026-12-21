add_library(warp_eval_core STATIC
  eval_core.cpp
)
target_include_directories(warp_eval_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/include"
)
target_link_libraries(warp_eval_core
  PUBLIC warp_scheduler_core warp_golden warp_format
  PRIVATE nlohmann_json::nlohmann_json
)
