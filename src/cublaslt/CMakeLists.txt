add_library(warp_cublaslt_plan STATIC
  cublaslt_plan.cpp
)
target_include_directories(warp_cublaslt_plan PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src/internal"
)
target_link_libraries(warp_cublaslt_plan
  PUBLIC warp_prober_core warp_cublaslt
  PRIVATE Threads::Threads
)

add_library(warp_cublaslt_executor STATIC
  cublaslt_executor.cu
)
set_target_properties(warp_cublaslt_executor PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp_cublaslt_executor
  PUBLIC warp_cublaslt_plan
  PRIVATE CUDA::cudart_static
)
