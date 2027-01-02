add_library(warp_pipeline_a_runtime STATIC
  pipeline_a_runtime.cu
)
set_target_properties(warp_pipeline_a_runtime PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_pipeline_a_runtime
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
)
target_include_directories(warp_pipeline_a_runtime SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_pipeline_a_runtime
  PUBLIC
    warp_vmm
    warp_cublaslt_executor
    warp_prober
    warp_loader
  PRIVATE
    CUDA::cudart_static
)

add_library(warp_pipeline_b_runtime STATIC
  pipeline_b_runtime.cu
)
set_target_properties(warp_pipeline_b_runtime PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_pipeline_b_runtime
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/internal"
)
target_include_directories(warp_pipeline_b_runtime SYSTEM PUBLIC
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_pipeline_b_runtime
  PUBLIC
    warp_vmm
    warp_cublaslt_executor
    warp_prober
    warp_loader
  PRIVATE
    CUDA::cudart_static
)

add_library(warp_core STATIC
  residency_manager.cu
  warp_engine.cpp
  warp_c_abi.cpp
)
set_target_properties(warp_core PROPERTIES
  CUDA_ARCHITECTURES 120
  CUDA_RUNTIME_LIBRARY Static
  CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(warp_core
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_SOURCE_DIR}/src/internal"
    "${CMAKE_SOURCE_DIR}/src/models"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(warp_core SYSTEM PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(warp_core
  PUBLIC
    warp_prober
    warp_core_host
  PRIVATE
    warp_model_gemma4_12b
    warp_model_gemma4_26b
    warp_model_pplx_decider
    warp_model_qwen4_35b
    warp_qwen_vit
    warp_pipe_b_embgemma2
    warp_speculative_mtp
    warp_speculative_dflash2
    warp_speculative_core
    warp_pipeline_a_runtime
    warp_pipeline_b_runtime
    warp_format
    warp_llguidance_headers
    nlohmann_json::nlohmann_json
    CUDA::cudart_static
  INTERFACE
    $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:warp_llguidance_c>
)

if(WARP_LIBURING_IS_STATIC)
  set(WARP_LIBURING_MANIFEST_ENTRY "cpu_only_archive=${WARP_LIBURING_ARTIFACT}\n")
else()
  set(WARP_LIBURING_MANIFEST_ENTRY "system_lib=uring\n")
endif()

# Emit static link manifest for Phase 09+ Rust build.rs (deliberately excluding libllguidance.a,
# which is supplied as a Cargo rlib in the unified Rust binary, and clearly marking pure-CPU
# archives in exact topological order for zero-GPU-wakeup inspection/feasibility crates).
file(GENERATE
  OUTPUT "${CMAKE_BINARY_DIR}/warp_core_link_manifest.txt"
  CONTENT
"# Warp C++20/CUDA static link manifest for Rust build.rs (topological order)\n\
# NOTE: libllguidance.a is intentionally excluded; Phase 09 links llguidance via Cargo rlib.\n\
# NOTE: cpu_only_archive= entries are pure-CPU and independently linkable without GPU wake-up.\n\
archive=$<TARGET_FILE:warp_core>\n\
cpu_only_archive=$<TARGET_FILE:warp_core_host>\n\
archive=$<TARGET_FILE:warp_model_gemma4_12b>\n\
archive=$<TARGET_FILE:warp_unified_embedder>\n\
archive=$<TARGET_FILE:warp_model_gemma4_26b>\n\
archive=$<TARGET_FILE:warp_model_qwen4_35b>\n\
archive=$<TARGET_FILE:warp_pipe_b_embgemma2>\n\
cpu_only_archive=$<TARGET_FILE:warp_pipe_b_embgemma2_config>\n\
archive=$<TARGET_FILE:warp_gemma4_vit>\n\
archive=$<TARGET_FILE:warp_qwen_vit>\n\
archive=$<TARGET_FILE:warp_usm_conformer>\n\
archive=$<TARGET_FILE:warp_model_pplx_decider>\n\
archive=$<TARGET_FILE:warp_speculative_mtp>\n\
archive=$<TARGET_FILE:warp_speculative_dflash2>\n\
cpu_only_archive=$<TARGET_FILE:warp_speculative_dflash2_host>\n\
archive=$<TARGET_FILE:warp_pipeline_a_runtime>\n\
archive=$<TARGET_FILE:warp_pipeline_b_runtime>\n\
archive=$<TARGET_FILE:warp_scheduler>\n\
archive=$<TARGET_FILE:warp_scheduler_core>\n\
cpu_only_archive=$<TARGET_FILE:warp_speculative_core>\n\
archive=$<TARGET_FILE:warp_llg_controller>\n\
archive=$<TARGET_FILE:warp_sampling_gpu>\n\
archive=$<TARGET_FILE:warp_sampling_core>\n\
archive=$<TARGET_FILE:warp_loader>\n\
archive=$<TARGET_FILE:warp_kernels_moe_sm120a>\n\
archive=$<TARGET_FILE:warp_kernels_moe_gpu>\n\
cpu_only_archive=$<TARGET_FILE:warp_kernels_cpu>\n\
cpu_only_archive=$<TARGET_FILE:warp_format>\n\
archive=$<TARGET_FILE:warp_qsa>\n\
archive=$<TARGET_FILE:warp_qsa_sm120a>\n\
archive=$<TARGET_FILE:warp_4hc_tap>\n\
archive=$<TARGET_FILE:warp_ple>\n\
archive=$<TARGET_FILE:warp_cublaslt_executor>\n\
archive=$<TARGET_FILE:warp_cublaslt_plan>\n\
archive=$<TARGET_FILE:warp_cublaslt>\n\
archive=$<TARGET_FILE:warp_attn>\n\
archive=$<TARGET_FILE:warp_attn_nonpaged>\n\
cpu_only_archive=$<TARGET_FILE:warp_attn_host>\n\
archive=$<TARGET_FILE:warp_gdn>\n\
cpu_only_archive=$<TARGET_FILE:warp_gdn_host>\n\
cpu_only_archive=$<TARGET_FILE:warp_qsa_host>\n\
cpu_only_archive=$<TARGET_FILE:warp_4hc_host>\n\
cpu_only_archive=$<TARGET_FILE:warp_ple_host>\n\
${WARP_LIBURING_MANIFEST_ENTRY}\
archive=$<TARGET_FILE:warp_kernels_sm120a>\n\
archive=$<TARGET_FILE:warp_kernels_dense_int4>\n\
archive=$<TARGET_FILE:warp_kernels_host>\n\
archive=$<TARGET_FILE:warp_vmm>\n\
cpu_only_archive=$<TARGET_FILE:warp_vmm_core>\n\
archive=$<TARGET_FILE:warp_prober>\n\
cpu_only_archive=$<TARGET_FILE:warp_prober_core>\n\
cpu_only_archive=$<TARGET_FILE:warp_platform>\n\
cuda_static=$<TARGET_FILE:CUDA::cudart_static>\n\
system_lib=crypto\n\
system_lib=pthread\n\
system_lib=dl\n\
system_lib=rt\n\
system_lib=m\n\
system_lib=stdc++\n"
)

add_custom_target(warp_core_archives
  DEPENDS
    warp_core
    warp_core_host
    warp_model_gemma4_12b
    warp_unified_embedder
    warp_model_gemma4_26b
    warp_model_qwen4_35b
    warp_pipe_b_embgemma2
    warp_pipe_b_embgemma2_config
    warp_gemma4_vit
    warp_qwen_vit
    warp_usm_conformer
    warp_model_pplx_decider
    warp_speculative_mtp
    warp_speculative_dflash2
    warp_speculative_dflash2_host
    warp_pipeline_a_runtime
    warp_pipeline_b_runtime
    warp_scheduler
    warp_scheduler_core
    warp_speculative_core
    warp_llg_controller
    warp_sampling_gpu
    warp_sampling_core
    warp_loader
    warp_kernels_moe_sm120a
    warp_kernels_moe_gpu
    warp_kernels_cpu
    warp_format
    warp_qsa
    warp_qsa_sm120a
    warp_4hc_tap
    warp_ple
    warp_cublaslt_executor
    warp_cublaslt_plan
    warp_cublaslt
    warp_attn
    warp_attn_nonpaged
    warp_attn_host
    warp_gdn
    warp_gdn_host
    warp_qsa_host
    warp_4hc_host
    warp_ple_host
    warp_kernels_sm120a
    warp_kernels_dense_int4
    warp_kernels_host
    warp_vmm
    warp_vmm_core
    warp_prober
    warp_prober_core
    warp_platform
)
