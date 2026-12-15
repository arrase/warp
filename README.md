<h1 align="center">WarpInfer</h1>

<p align="center">
  <strong>Linux x86-64 multimodal inference engine targeting NVIDIA Blackwell (<code>sm_120</code>, CUDA 13.1).</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-In%20Development-orange" alt="Status: In Development">
  <img src="https://img.shields.io/badge/CUDA-13.1%20%7C%20sm__120-76B900" alt="CUDA 13.1 | sm_120">
  <img src="https://img.shields.io/badge/Core-C%2B%2B20%20%26%20Rust-black" alt="C++20 &amp; Rust">
  <a href="https://github.com/arrase/warpinfer/actions/workflows/ci.yml"><img src="https://github.com/arrase/warpinfer/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/arrase/warpinfer/actions/workflows/codeql.yml"><img src="https://github.com/arrase/warpinfer/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"></a>
  <a href="https://github.com/arrase/warpinfer/actions/workflows/security.yml"><img src="https://github.com/arrase/warpinfer/actions/workflows/security.yml/badge.svg" alt="Security"></a>
</p>

<p align="center">
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=alert_status" alt="Quality Gate Status"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=coverage" alt="Coverage"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=bugs" alt="Bugs"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=vulnerabilities" alt="Vulnerabilities"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=code_smells" alt="Code Smells"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=sqale_index" alt="Technical Debt"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=duplicated_lines_density" alt="Duplicated Lines (%)"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=security_rating" alt="Security Rating"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=reliability_rating" alt="Reliability Rating"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=sqale_rating" alt="Maintainability Rating"></a>
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer"><img src="https://sonarcloud.io/api/project_badges/measure?project=arrase_warpinfer&amp;metric=ncloc" alt="Lines of Code"></a>
</p>

<p align="center">
  <a href="#roadmap">Roadmap</a> •
  <a href="docs/design/warpinfer_mvp_v1_spec.md">Design Spec</a> •
  <a href="docs/phases/00_roadmap_index.md">Detailed Sprint Index</a> •
  <a href="benchmarks/README.md">Benchmarks</a> •
  <a href="https://sonarcloud.io/summary/overall?id=arrase_warpinfer">SonarQube Cloud ↗</a>
</p>

---

> [!NOTE]
> **Active Development — 4 / 27 sprints completed.**
> WarpInfer is built incrementally across 6 milestones (`v0.0` → `v1.0`) from the [MVP v1.0 Design Specification](docs/design/warpinfer_mvp_v1_spec.md).

## Roadmap

**Legend:** ✅ Completed · 🔄 In Progress · ⬜ Pending

### `v0.0` — Foundation, CI Guardrails & `warp-convert` Core `(2/2)`

| # | Step | Status |
| :---: | :--- | :---: |
| **01** | [Build System, Multi-ISA Detection & CI Guardrails](docs/phases/01_v0.0_build_multi_isa_and_ci_guardrails.md) | ✅ Completed |
| **02** | [`.warp` Container, `O_DIRECT` Loader & `warp-convert` Core](docs/phases/02_v0.0_warp_container_loader_and_convert_core.md) | ✅ Completed |

### `v0.1` — Dense Text Vertical Slice, VMM & C-ABI `(2/7)`

| # | Step | Status |
| :---: | :--- | :---: |
| **03** | [Hardware Prober & Linux Host Memory Manager](docs/phases/03_v0.1_hardware_prober_and_linux_host_memory.md) | ✅ Completed |
| **04** | [Two-Level VMM, Zero-Page & Base Arenas](docs/phases/04_v0.1_two_level_vmm_zero_page_and_base_arenas.md) | ✅ Completed |
| **05** | [cuBLASLt, PDL & `INT4_SYM_G32` Dense Kernels](docs/phases/05_v0.1_cublaslt_pdl_and_int4_sym_g32_kernels.md) | ⬜ Pending |
| **06** | [Paged FA2 Attention & Split-D `HD=512`](docs/phases/06_v0.1_paged_fa2_attention_and_split_d_hd512.md) | ⬜ Pending |
| **07** | [`gemma4:12b-it-qat` Text Runner & `warp-eval`](docs/phases/07_v0.1_gemma4_12b_text_runner_and_warp_eval.md) | ⬜ Pending |
| **08** | [17-Function C-ABI Boundary & `llguidance` Grammars](docs/phases/08_v0.1_c_abi_17_function_boundary_and_llguidance.md) | ⬜ Pending |
| **09** | [Rust Host Server & OpenAI `/v1/chat/completions`](docs/phases/09_v0.1_rust_host_base_and_chat_completions.md) | ⬜ Pending |

### `v0.2` — `sm_120a` Quantized Kernels, GDN & Multi-Model Governor `(0/4)`

| # | Step | Status |
| :---: | :--- | :---: |
| **10** | [`sm_120a` `W8A8` / `NVFP4` Kernels & GPU GPTQ Quantizer](docs/phases/10_v0.2_sm120a_w8a8_nvfp4_kernels_and_gptq_convert.md) | ⬜ Pending |
| **11** | [Gated DeltaNet (`GDN`) & Bidirectional FA2](docs/phases/11_v0.2_gdn_substrate_and_gated_bidirectional_fa2.md) | ⬜ Pending |
| **12** | [`pplx-decider:4b` Runner, RAM Parking & `/v1/classify`](docs/phases/12_v0.2_pplx_decider_4b_runner_ram_parking_and_classify.md) | ⬜ Pending |
| **13** | [Multi-Model `MemoryGovernor` & Hot Reconfiguration](docs/phases/13_v0.2_multimodel_memory_governor_and_hot_reconfiguration.md) | ⬜ Pending |

### `v0.3` — Hybrid MoE, Vision Encoder & MTP Speculative Decoding `(0/4)`

| # | Step | Status |
| :---: | :--- | :---: |
| **14** | [Elastic `VA_MoE`, Grouped MoE GEMM & `.warp` Packing](docs/phases/14_v0.3_va_moe_gpu_grouped_gemm_and_moe_packing.md) | ⬜ Pending |
| **15** | [Multi-ISA CPU MoE Expert Pool (`AVX2` / `AVX2+VNNI`)](docs/phases/15_v0.3_cpu_moe_multi_isa_expert_pool_soa.md) | ⬜ Pending |
| **16** | [`gemma4:26b-a4b` MoE Runner & MTP QAT Speculative Decoding](docs/phases/16_v0.3_gemma4_26b_moe_runner_and_mtp_qat_speculative.md) | ⬜ Pending |
| **17** | [`EncoderRegion`, Rust Image DSP & `Gemma4ViT`](docs/phases/17_v0.3_encoder_region_image_dsp_and_gemma4_vit.md) | ⬜ Pending |

### `v0.4` — Audio Multimodality & Pipeline B Embeddings / Rerank `(0/3)`

| # | Step | Status |
| :---: | :--- | :---: |
| **18** | [Pure-Rust Audio DSP (`symphonia`, FIR & Mel HTK)](docs/phases/18_v0.4_rust_symphonia_audio_dsp_fir_and_mel_htk.md) | ⬜ Pending |
| **19** | [`UnifiedEmbedder` & `gemma4:12b` Image + Audio](docs/phases/19_v0.4_unified_embedder_gemma4_12b_image_and_audio.md) | ⬜ Pending |
| **20** | [Pipeline B (`embeddinggemma-2`), Green Contexts & `/v1/embeddings` / `/v1/rerank`](docs/phases/20_v0.4_pipeline_b_embeddinggemma2_green_ctx_embeddings_rerank.md) | ⬜ Pending |

### `v1.0` — `qwen4:35b-a3b`, Hugging Face Registry, API & Release `(0/7)`

| # | Step | Status |
| :---: | :--- | :---: |
| **21** | [`qwen4` Primitives (`QSA`, `4-HC` Tap & `io_uring` `PLE`)](docs/phases/21_v1.0_qwen4_qsa_4hc_primitives_and_ple_iouring.md) | ⬜ Pending |
| **22** | [`qwen4:35b-a3b` Runner, `QwenViT` & `tiktoken` Encoder](docs/phases/22_v1.0_qwen4_35b_qwenvit_runner_and_tiktoken_chat_encoder.md) | ⬜ Pending |
| **23** | [`DFlash 2` CUDA Graph Speculative Drafter](docs/phases/23_v1.0_dflash2_cuda_graph_qwen4_drafter.md) | ⬜ Pending |
| **24** | [Hugging Face Registry, `warp-publish` & `warpinfer models` CLI](docs/phases/24_v1.0_huggingface_registry_and_model_management.md) | ⬜ Pending |
| **25** | [Stateless OpenAI `/v1/responses` & `/v1/control/*` Plane](docs/phases/25_v1.0_stateless_openai_responses_api_and_control_plane.md) | ⬜ Pending |
| **26** | [Zero-Trust Security, Multi-Tier Soak Test & Release CI Gate](docs/phases/26_v1.0_local_security_tier_coexistence_and_soak_test.md) | ⬜ Pending |
| **27** | [Packaging, Distribution, Documentation & `v1.0` Release](docs/phases/27_v1.0_packaging_distribution_documentation_and_release.md) | ⬜ Pending |
