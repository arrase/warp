add_executable(warp-convert
  warp_convert_main.cpp
)
set_target_properties(warp-convert PROPERTIES
  OUTPUT_NAME warp-convert
)
target_link_libraries(warp-convert PRIVATE
  warp_format
)

add_executable(warp-verify
  warp_verify_main.cpp
)
set_target_properties(warp-verify PROPERTIES
  OUTPUT_NAME warp-verify
)
target_link_libraries(warp-verify PRIVATE
  warp_format
)

add_executable(warp-probe
  warp_probe_main.cpp
)
set_target_properties(warp-probe PROPERTIES
  OUTPUT_NAME warp-probe
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(warp-probe PRIVATE
  warp_prober
  CUDA::cudart_static
)
