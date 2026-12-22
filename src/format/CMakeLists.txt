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
  warp_vocab.cpp
  warp_convert_gemma4.cpp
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
