add_library(warp_kernels_cpu STATIC
  moe_kernels_scalar.cpp
  moe_kernels_avx2.cpp
  moe_kernels_avx2_vnni.cpp
  cpu_moe_quant.cpp
  cpu_moe_activation.cpp
  expert_pool.cpp
)

set_source_files_properties(moe_kernels_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mno-avxvnni;-mno-avx512f;-fno-lto;-fno-exceptions"
)

set_source_files_properties(moe_kernels_avx2_vnni.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni;-mno-avx512f;-fno-lto;-fno-exceptions"
)

target_include_directories(warp_kernels_cpu
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(warp_kernels_cpu
  PUBLIC
    warp_kernels_host
    warp_format
    warp_platform
    Threads::Threads
)
