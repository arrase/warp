add_library(warp_speculative_core STATIC
  suffix_drafter.cpp
  draft_policy.cpp
  speculative_verify.cpp
)
target_include_directories(warp_speculative_core PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_speculative_core
  PRIVATE Threads::Threads
)
