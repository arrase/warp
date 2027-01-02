add_library(warp_format STATIC
  hash.cpp
  safetensors.cpp
  warp_header.cpp
  warp_file.cpp
  warp_format_c.cpp
  warp_writer.cpp
  warp_index.cpp
  int4_sym_g32.cpp
  mxfp8_g32.cpp
  nvfp4_planes.cpp
  iq4_nl_row.cpp
  moe_layout.cpp
  warp_vocab.cpp
  warp_convert_gemma4.cpp
  warp_convert_gemma4_moe.cpp
  warp_convert_qwen3_5.cpp
  warp_convert_qwen4.cpp
  warp_convert_dflash2.cpp
  warp_convert_embedding_gemma2.cpp
  warp_convert_stream.cpp
  warp_convert.cpp
  warp_verify.cpp
)
target_include_directories(warp_format
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(warp_format PRIVATE
  nlohmann_json::nlohmann_json
  OpenSSL::Crypto
  Threads::Threads
)

add_library(warp_convert_gpu STATIC
  warp_convert_gpu.cu
  gptq_gpu.cu
)
set_target_properties(warp_convert_gpu PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_convert_gpu
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_convert_gpu SYSTEM PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(warp_convert_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--warn-on-spills>
)
target_link_libraries(warp_convert_gpu
  PUBLIC warp_format
  PRIVATE CUDA::cudart_static
)

add_custom_command(TARGET warp_convert_gpu POST_BUILD
  COMMAND "${CMAKE_COMMAND}"
    "-DTARGET_FILE=$<TARGET_FILE:warp_convert_gpu>"
    "-DEXPECTED_ARCH=sm_120"
    -P "${CMAKE_SOURCE_DIR}/cmake/check_kernel_stack.cmake"
  COMMENT "Auditing warp_convert_gpu resource usage and sm_120 ABI"
  VERBATIM
)
