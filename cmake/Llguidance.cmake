find_program(WARP_CARGO_EXECUTABLE cargo REQUIRED)

include(FetchContent)
FetchContent_Declare(
  llguidance
  URL https://github.com/guidance-ai/llguidance/archive/refs/tags/v1.11.0.tar.gz
  URL_HASH SHA256=7df00c9479c8db562b1ae211cdad926a6b60a9a65a77d2511c6c918200d5405b
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(llguidance)

add_library(warp_llguidance_headers INTERFACE)
target_include_directories(warp_llguidance_headers SYSTEM INTERFACE
  "${llguidance_SOURCE_DIR}/c"
)

set(WARP_LLGUIDANCE_TARGET_DIR "${CMAKE_BINARY_DIR}/llguidance_target")
set(WARP_LLGUIDANCE_ARCHIVE "${WARP_LLGUIDANCE_TARGET_DIR}/release/libllguidance.a")
set(_warp_llg_depends "${llguidance_SOURCE_DIR}/Cargo.toml")
if(EXISTS "${llguidance_SOURCE_DIR}/Cargo.lock")
  list(APPEND _warp_llg_depends "${llguidance_SOURCE_DIR}/Cargo.lock")
endif()

add_custom_command(
  OUTPUT "${WARP_LLGUIDANCE_ARCHIVE}"
  COMMAND "${CMAKE_COMMAND}" -E env
    "RUSTFLAGS=-C target-cpu=x86-64"
    "CARGO_TARGET_DIR=${WARP_LLGUIDANCE_TARGET_DIR}"
    "${WARP_CARGO_EXECUTABLE}" build --release --locked -p llguidance_c
    --manifest-path "${llguidance_SOURCE_DIR}/Cargo.toml"
  DEPENDS ${_warp_llg_depends}
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  COMMENT "Building pinned llguidance v1.11.0 static library (x86-64 baseline)"
  VERBATIM
)

add_custom_target(warp_llguidance_c_build
  DEPENDS "${WARP_LLGUIDANCE_ARCHIVE}"
)

add_library(warp_llguidance_c STATIC IMPORTED GLOBAL)
set_target_properties(warp_llguidance_c PROPERTIES
  IMPORTED_LOCATION "${WARP_LLGUIDANCE_ARCHIVE}"
  INTERFACE_LINK_LIBRARIES "warp_llguidance_headers;Threads::Threads;${CMAKE_DL_LIBS};m"
)
add_dependencies(warp_llguidance_c warp_llguidance_c_build)
