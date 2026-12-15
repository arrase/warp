add_executable(red_control
  red_control.cu
)
set_target_properties(red_control PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)

warpinfer_add_gpu_test(
  NAME test_gpu_smoke
  SOURCES test_gpu_smoke.cu
)

warpinfer_add_gpu_test(
  NAME test_prober_gpu
  SOURCES test_prober_gpu.cu
  LIBS warp_prober warp_loader
)
set_tests_properties(test_prober_gpu PROPERTIES RUN_SERIAL TRUE)

warpinfer_add_gpu_test(
  NAME test_pinned_stress_gpu
  SOURCES test_pinned_stress_gpu.cu
  LIBS warp_prober
)

warpinfer_add_gpu_test(
  NAME test_pinned_and_vram_loader
  SOURCES test_pinned_and_vram_loader.cu
  LIBS warp_loader
)

warpinfer_add_gpu_test(
  NAME test_safetensors_staging
  SOURCES test_safetensors_staging.cu
  LIBS warp_loader
)

warpinfer_add_gpu_test(
  NAME test_bench_gpu
  SOURCES test_bench_gpu.cu
  LIBS warp_bench warp_format nlohmann_json::nlohmann_json
)
set_tests_properties(test_bench_gpu PROPERTIES RUN_SERIAL TRUE)

warpinfer_add_gpu_test(
  NAME test_vmm_gpu
  SOURCES test_vmm_gpu.cu
  LIBS warp_vmm
)

# Isolated sm_120 silicon test for single unaligned 128 B cp.async.bulk straddling two 2 MiB
# cuMemMap ranges (passes native sm_120 + initcheck/racecheck/synccheck; CUDA 13.1 memcheck
# --check-bulk-copy=yes bounds-checks each cp.async.bulk against a single cuMemMap range).
warpinfer_add_gpu_test(
  NAME test_vmm_tma_straddle
  SOURCES test_vmm_tma_straddle.cu
  LIBS warp_vmm
)

add_executable(vmm_prot_read_fault
  vmm_prot_read_fault.cu
)
set_target_properties(vmm_prot_read_fault PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_link_libraries(vmm_prot_read_fault PRIVATE
  warp_vmm
  CUDA::cudart_static
)
add_test(NAME vmm_prot_read_fault COMMAND vmm_prot_read_fault)
set_tests_properties(vmm_prot_read_fault PROPERTIES LABELS "gpu" RESOURCE_LOCK "gpu")
