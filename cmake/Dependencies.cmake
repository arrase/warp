find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(GTest REQUIRED)
find_package(Threads REQUIRED)

find_path(WARP_LIBURING_INCLUDE_DIR NAMES liburing.h REQUIRED)
find_library(WARP_LIBURING_STATIC_LIBRARY NAMES liburing.a)
find_library(WARP_LIBURING_LIBRARY NAMES uring REQUIRED)
if(WARP_LIBURING_STATIC_LIBRARY)
  add_library(Warp::liburing STATIC IMPORTED GLOBAL)
  set_target_properties(Warp::liburing PROPERTIES
    IMPORTED_LOCATION "${WARP_LIBURING_STATIC_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${WARP_LIBURING_INCLUDE_DIR}"
  )
  set(WARP_LIBURING_IS_STATIC TRUE CACHE INTERNAL "Whether Warp::liburing resolves to static liburing.a")
  set(WARP_LIBURING_ARTIFACT "${WARP_LIBURING_STATIC_LIBRARY}" CACHE INTERNAL "Path to static liburing.a")
else()
  add_library(Warp::liburing SHARED IMPORTED GLOBAL)
  set_target_properties(Warp::liburing PROPERTIES
    IMPORTED_LOCATION "${WARP_LIBURING_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${WARP_LIBURING_INCLUDE_DIR}"
  )
  set(WARP_LIBURING_IS_STATIC FALSE CACHE INTERNAL "Whether Warp::liburing resolves to static liburing.a")
  set(WARP_LIBURING_ARTIFACT "" CACHE INTERNAL "Path to static liburing.a")
endif()

find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  set(JSON_BuildTests OFF CACHE INTERNAL "")
  set(JSON_Install OFF CACHE INTERNAL "")
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

include(Llguidance)
