add_library(warp_platform STATIC
  cpu_isa.cpp
  cpu_model.cpp
  nvml.cpp
  thread_affinity.cpp
)
target_include_directories(warp_platform PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_platform PRIVATE
  ${CMAKE_DL_LIBS}
  Threads::Threads
)

add_library(warp_cublaslt STATIC
  cublaslt.cpp
)
target_include_directories(warp_cublaslt PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_include_directories(warp_cublaslt SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_cublaslt
  PUBLIC warp_platform
  PRIVATE ${CMAKE_DL_LIBS}
)
