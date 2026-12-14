function(warpinfer_check_forbidden_flags)
  if(CMAKE_CUDA_SEPARABLE_COMPILATION)
    message(FATAL_ERROR "CMAKE_CUDA_SEPARABLE_COMPILATION must be OFF (-rdc=true is forbidden).")
  endif()

  foreach(_arch_src IN ITEMS "${CMAKE_CUDA_ARCHITECTURES}" "$ENV{CUDAARCHS}")
    if(_arch_src MATCHES "(^|[; \t])[0-9]+a(-real|-virtual)?($|[; \t])")
      message(FATAL_ERROR "Forbidden global architecture-accelerated CUDA target ('${_arch_src}') detected; isolate 120a-real per target.")
    endif()
  endforeach()

  set(_flag_sources "$ENV{CXXFLAGS}" "$ENV{CUDAFLAGS}")
  get_cmake_property(_cmake_vars VARIABLES)
  foreach(_var IN LISTS _cmake_vars)
    if(_var MATCHES "^CMAKE_(CXX|CUDA)_FLAGS(_.+)?$")
      list(APPEND _flag_sources "${${_var}}")
    endif()
  endforeach()

  foreach(_flags IN LISTS _flag_sources)
    if(_flags MATCHES "-march=native")
      message(FATAL_ERROR "Forbidden compiler flag '-march=native' detected in build configuration.")
    endif()
    if(_flags MATCHES "-mtune=native")
      message(FATAL_ERROR "Forbidden compiler flag '-mtune=native' detected in build configuration.")
    endif()
    if(_flags MATCHES "(^|[ \t,=\"'])-m(avx|fma|f16c|sse4\\.2)")
      message(FATAL_ERROR "Forbidden global SIMD ISA flag ('-mavx*' / '-mfma' / '-mf16c' / '-msse4.2') detected in build configuration.")
    endif()
    if(_flags MATCHES "(^|[ \t,=\"'])(sm_120a|compute_120a)($|[ \t,\\]\"'])")
      message(FATAL_ERROR "Forbidden global CUDA architecture flag ('sm_120a' / 'compute_120a') detected; isolate 120a-real per target.")
    endif()
    if(_flags MATCHES "(^|[ \t])(-rdc|--relocatable-device-code)([= \t]+)true($|[ \t])"
       OR _flags MATCHES "(^|[ \t])(-dc|--device-c)($|[ \t])")
      message(FATAL_ERROR "Forbidden CUDA separable compilation flag ('-rdc=true' / '--relocatable-device-code=true' / '-dc' / '--device-c') detected.")
    endif()
  endforeach()
endfunction()

macro(warpinfer_apply_compiler_flags)
  warpinfer_check_forbidden_flags()

  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-march=x86-64>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=x86-64,-Wall,-Wextra>
  )

  if(WARPINFER_ENABLE_COVERAGE)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:--coverage>
      $<$<COMPILE_LANGUAGE:CXX>:-fprofile-update=atomic>
    )
    add_link_options(--coverage)
  endif()
endmacro()
