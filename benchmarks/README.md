# Warp Benchmarks

Versioned `bench_result.v1.json` artifacts for non-regression gating and hardware speed-of-light references, organized per normalized `gpu_slug` (for example `rtx5060ti_16g`).

## Directory Structure

```text
benchmarks/
├── README.md
├── baselines/<gpu_slug>/      # Code-dependent non-regression gates
│   ├── l1_prober.json         # warp-bench --level l1 --suite prober
│   ├── l1_vmm.json            # warp-bench --level l1 --suite vmm
│   ├── l1_io.json             # warp-bench --level l1 --suite io --file <model.warp>
│   ├── l1_gemm_int4.json      # warp-bench --level l1 --suite gemm_int4 --file <gemma4.warp> --reference <l1_gemm_ref_gemma4_12b.json>
│   ├── l1_gemm_sm120a.json    # warp-bench --level l1 --suite gemm_sm120a --file <pplx-decider.warp> --reference <l1_gemm_ref_pplx_decider_4b.json>
│   ├── l1_attn.json           # warp-bench --level l1 --suite attn
│   ├── l1_gdn.json            # warp-bench --level l1 --suite gdn
│   ├── l1_moe_gpu.json        # warp-bench --level l1 --suite moe_gpu
│   ├── l1_moe_cpu.json        # warp-bench --level l1 --suite moe_cpu
│   ├── l2_gemma4_12b.json     # warp-bench --level l2 --model gemma4:12b-it-qat --file <model-mxfp8.warp>
│   ├── l2_pplx_decider_4b.json # warp-bench --level l2 --model pplx-decider:4b --file <pplx-decider.warp>
│   ├── l3_gemma4_12b.json     # uv run --project tools bench-serve --model-path <model-mxfp8.warp>
│   └── l3_pplx_decider_4b.json # uv run --project tools bench-serve --model pplx-decider:4b --model-path <pplx-decider.warp>
└── reference/<gpu_slug>/      # Code-independent hardware/driver references (per-model shape catalogs)
    ├── l1_gemm_ref_gemma4_12b.json      # warp-bench --level l1 --suite gemm_ref --file <gemma4.warp>
    ├── l1_gemm_ref_gemma4_26b.json      # warp-bench --level l1 --suite gemm_ref --file <gemma4-26b.warp>
    └── l1_gemm_ref_pplx_decider_4b.json # warp-bench --level l1 --suite gemm_ref --file <pplx-decider.warp>
```

### `baselines/<gpu_slug>/` (Code-Dependent Gates)

Stores results for suites whose performance depends directly on Warp code (`l1_prober`, `l1_vmm`, `l1_io`, `l1_gemm_int4`, `l1_gemm_sm120a`, `l1_attn`, `l1_gdn`, `l1_moe_gpu`, `l1_moe_cpu`, `l2_gemma4_12b`, `l2_pplx_decider_4b`, `l3_gemma4_12b`, `l3_pplx_decider_4b`, and future L2/L3 kernel and engine suites).

- Always re-run during verification and compared with `uv run --project tools bench-diff --strict`.
- `l1_gemm_int4` runs custom `INT4_SYM_G32` kernels (`W4A16` decode + `W4A8` TMA prefill over real `.warp` weights with `L2Flush`), a 14-kernel Gemma 4 SWA CUDA Graph `PdlScope` chain, Gate D fused prefill epilogues (`geglu_q8_g32_bf16`, `rmsnorm_q8_g32_f32`), and `lm_head` `MXFP8` (`act_mxfp8_g32_bf16` + `CublasLtExecutor` `FP32` logits). When `--reference <l1_gemm_ref_gemma4_12b.json>` is passed (automatic in `bench-suite`), it also emits direct `unit: "x"` speedup ratios against `cuBLASLt` `BF16` and `FP8` (`AGENTS.md` §3).
- `l1_gemm_sm120a` runs the `sm_120` / `sm_120a-real` `NVFP4_PLANES` + `FP8` compute path over real `.warp` weights with mandatory `L2Flush` (`M ≤ 64` or weight bytes `≤ 2 × L2`): `NVFP4_PLANES` dispatch sweep (`W4A16` `M ≤ 16`, `act_nvfp4_g16` + `CublasLtExecutor NVFP4 Device` `M ≥ 17`), `FP8` dispatch sweep (`W8A16` `M ≤ 32`, `act_fp8` + `CublasLtExecutor FP8` `M ≥ 33`), Gate B fused MLP (`nvfp4_gate_up_swiglu_{bf16,nvfp4}` vs unfused `cuBLASLt + swiglu_bf16 + act_nvfp4_g16`), Gate D fused `rmsnorm_act_{fp8,nvfp4_g16}_bf16` (dynamic & static, `weight_offset = 1.0`), `PdlScope` CUDA Graph full MLP stage replay (`POINTER_MODE_DEVICE`), and `readout` `BF16` GEMM. When `--reference <l1_gemm_ref_pplx_decider_4b.json>` is passed (automatic in `bench-suite`), it emits direct `unit: "x"` ratios against `cuBLASLt` `NVFP4`, `FP8`, and `BF16` (`AGENTS.md` §3).
- `l1_attn` runs 33 model-independent BF16 attention cases: 27 paged cases over shuffled `VA_KV` blocks with `L2Flush` (SWA `16Q/8KV HD=256 W=1024` full/chunked prefill + eager `PdlScope` `split-KV` decode, Global Split-D `HD=512` `k_eq_v` `16Q/1KV` and `16Q/2KV` full/chunked prefill + `split-KV` decode with on-the-fly `K = RoPE(V * k_norm)`, and Gate B fused `attn_prep_and_kv_append_bf16`) plus 6 non-paged `16Q/4KV HD=256` cases (`bidirectional_varlen` `512`/`4K`/`32K` Q-chunked inside `224 MiB` `VA_Scratch`, analytical 2-span `isolated_questions` `2K+64×32` and `8K+255×32` with register-epilogue `o * sigmoid(gate)`, and cold-L2 fused `attn_qkv_prep_gated_bf16`).
- `l1_gdn` runs 13 model-independent Gated DeltaNet (`16K/32V, hd=128, conv=4`, `HeadVK` + `CompactKvRaw`) cases over `VA_Scratch` (`224 MiB`) and direct-`2 MiB` `VirtualArena` `GdnStatePool`: fused `conv4 + SiLU` double-BF16 `CK=16` chunked prefill (`512`, `4×1024` varlen, `32K` transient in `224 MiB`, `2K+32×32` `isolated` fork, and `GdnGate::Sigmoid` `4K`), cold-L2 `gdn_step_decode` (`B=1` `Silu`/`Sigmoid` + `B=4`), non-mutating `NT=8` `gdn_verify_window` + `K=8` `gdn_commit_replay` (`B=1, 4`, cold L2), and async `30L` `CheckpointDeferral` D2H/H2D snapshot round-trip (`62.8125 MiB` into `PinnedHostMemory::CudaPinned`).
- `l1_moe_gpu` runs 20 model-independent GPU MoE cases (`L2Flush` on router `M ≤ 64` and all MoE dispatch cases): Gate E `cuBLASLt BF16 + top-K` router (`PreNormScaledSoftmax` `128×2816` `M = 1, 8, 512` and `SoftmaxTopK` `256×2048` `M = 1, 512`), `INT4_SYM_G32` (`128 × 704×2816` top-8 GeGLU) 3-band dispatch (`TileOnly` `W4A16` decode `M = 1, 4, 8`, `HybridSplit` Zipf `M = 128`, `GroupedOnly` `W4A8` 2D-TMA prefill `M = 256` uniform and `M = 512` uniform & Zipf), `NVFP4_PLANES` (`256 × 512×2048` top-8 SwiGLU, `C2` static `DirectNvfp4Epilogue`) 3-band dispatch (`TileOnly` `W4A16` decode `M = 1, 4, 8`, `HybridSplit` Zipf `M = 256`, `GroupedOnly` `W4A4` `OMMA.SF` prefill `M = 512` uniform & Zipf), and Gate A `VA_MoE` single-expert H2D promotion from `PinnedWarpArena` (`CudaPinned`) on `copy_stream`.
- `l1_moe_cpu` runs 32 model-independent CPU MoE cases (`LlcFlush > 2× LLC` across `avx2` + `avx2_vnni` ISA tiers): `INT4_SYM_G32` (`704×2816` GeGLU) and `NVFP4_PLANES` (`512×2048` SwiGLU) over `NT ∈ {1, 2, 4, 8}`, reporting latency (`µs/expert`), effective weight bandwidth (`GB/s`), and `ddr_bw_pct`.
- `l2_gemma4_12b` runs the end-to-end 48-layer Gemma 4 12B QAT text runner exclusively through the flat 17-function C99 C-ABI (`MXFP8 lm_head` + UVA `embed_tokens`, `StaticRingCow` SWA paging, `C = 512`, `FusedPostGraph` GPU sampling, `Sync` decode loop, CUDA Graphs with `PdlScope`, `GraphOverlappedMask` + `MultiRowDecodeGraph` `llguidance`, Dekker `eventfd` + blocking wait, and `MultiClass` output slabs) across `pp512`, `pp4096`, `pp32768`, `pp4096_cached`, `tg128`/`tg512` (`B = 1, 2, 4`), constrained `tg128_b1_llg_json` / `tg128_b1_llg_tools`, and in-place `hot_reconfig` (`l2_hot_reconfig_pause_ms`), enforcing `graph_hits_pct >= 99.0%` SLA.
- `l2_pplx_decider_4b` runs the end-to-end 32-layer `pplx-decider:4b` System 1 classifier (`NVFP4_PLANES` + `FP8`, `2.408 GiB` VRAM weights, `0 B` persistent KV/GDN, full Layer-31 `prune_last` + FP32 `readout [255, 2560]`) exclusively through the flat 17-function C99 C-ABI (`WARP_TASK_CLASSIFY` / `WARP_EVENT_CLASSIFY` / `warp_model_set_residency`) across `classify_short_m32` (`M = 32`), `classify_short_noul` (`M = 82`), `classify_choice_4` (`M = 117`), `classify_opts_255` (`K = 255`, `T = 2048`), `classify_multi_sep` / `classify_multi_iso` (`8` questions over `ctx = 512`), `classify_ctx_4096` (`T = 4096`), `ram_parking` (`VRAM_ACTIVE -> RAM_PARKED -> VRAM_ACTIVE` with `ru_majflt == 0` enforcement when `mlock`ed), and optional `coexist_12b_pplx` when `--coexist-file <gemma4.warp>` is passed. Short resident classify enforces tier- and bandwidth-grounded `P0-System1` `sla_limit` (`<= 3.0 ms` on `32–96 GB`, `<= 9.0 ms` on `16–24 GB` with `gddr7_bw_gbs >= 600 GB/s` such as RTX 5070 Ti/5080, and physically grounded `<= 10.0 ms` [`M = 32`] / `<= 12.0 ms` [`M = 82` real `noul`] on `RTX 5060 Ti 16 GB` where `36 SMs` @ `423 GB/s` impose a `6.11 ms` pure GDDR7 weight-read floor).
- `l3_pplx_decider_4b` benchmarks the unified `warp` binary over HTTP/1.1 keep-alive `POST /v1/classify` (`bench-serve --model pplx-decider:4b`, with repeatable `--extra-model-path` for multi-model coexistence) across `classify_short_noul`, `classify_choice_4`, `classify_opts_255`, `classify_multi_sep`, `classify_multi_iso`, and optional `coexist_12b_pplx` (issuing `/v1/classify` concurrently while `/v1/chat/completions` streams on `gemma4:12b-it-qat`), reporting `latency_ms`, `req/s` / `q/s`, `mbu_pct`, `vram_peak_mib`, and tier-grounded `sla_limit`.
- Regression gating is noise-aware: a case fails only when its regression exceeds both the base threshold (3% for L1, 5% for L2/L3) and the combined relative IQR noise floor `(base.iqr + cur.iqr) / (2 * base_stat)`.
- SLA limits and VRAM growth thresholds remain unconditional.

### `reference/<gpu_slug>/` (Hardware / Driver Reference)

Stores per-model `l1_gemm_ref_<model_slug>.json` catalogs (`l1_gemm_ref_gemma4_12b.json`, `l1_gemm_ref_gemma4_26b.json`, `l1_gemm_ref_pplx_decider_4b.json`): autotuned cuBLASLt latency, MBU%, and MFU% across `BF16`, `FP8` (per-tensor), `MXFP8` (`VEC32_UE8M0`), and `NVFP4` (`VEC16_UE4M3`) for every unique 2D `(N, K)` weight shape extracted from a `.warp` file's `dense`, `embeddings`, and `readout` sections across `M ∈ {1, 2, 4, 8, 16, 32, 64, 512, 4096}`.

- Independent of Warp kernel code — custom GEMM kernels are compared against the matching model reference (`AGENTS.md` §3: no custom GEMM kernel merges unless it beats `l1_gemm_ref_<model_slug>.json` for the same shape and precision or provides a fusion `cuBLASLt` cannot express).
- Automatically **skipped** by `bench-suite` whenever the existing file matches the active `gpu_slug`, `cuda_version`, `driver_version`, and `.warp` `model_id`.
- Regenerate only when the GPU SKU, CUDA toolkit, NVIDIA driver, or target model changes.

## Commands

Build in **Release** mode first (`bench-diff` rejects non-`Release` results):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
```

### Check Against Baselines (Skips Matching `gemm_ref`)

`--warp-file` is repeatable to run all model-specific L1/L2/L3 suites in a single pass:

```bash
uv run --project tools bench-suite check \
  --warp-file .warp_golden/gemma4:12b-it-qat-mxfp8.warp \
  --warp-file .warp_golden/pplx-decider:4b.warp
```

Omit `--warp-file` to run only the model-independent suites (`l1_prober`, `l1_vmm`, `l1_attn`, `l1_gdn`, `l1_moe_gpu`, and `l1_moe_cpu`), or pass `--suites attn,gdn,moe_gpu,moe_cpu` to target specific suites.

### Regenerate Baselines and Stale References

```bash
uv run --project tools bench-suite update \
  --warp-file .warp_golden/gemma4:12b-it-qat-mxfp8.warp \
  --warp-file .warp_golden/pplx-decider:4b.warp
```

### Direct Tool Invocations

```bash
./build/warp-bench --level l1 --suite prober --output /tmp/l1_prober.json
./build/warp-bench --level l1 --suite vmm --output /tmp/l1_vmm.json
./build/warp-bench --level l1 --suite attn --output /tmp/l1_attn.json
./build/warp-bench --level l1 --suite gdn --output /tmp/l1_gdn.json
./build/warp-bench --level l1 --suite moe_gpu --output /tmp/l1_moe_gpu.json
./build/warp-bench --level l1 --suite moe_cpu --output /tmp/l1_moe_cpu.json
./build/warp-bench --level l1 --suite io --file .warp_golden/gemma4:12b-it-qat.warp --output /tmp/l1_io.json
./build/warp-bench --level l1 --suite gemm_ref --file .warp_golden/gemma4:12b-it-qat.warp --output /tmp/l1_gemm_ref_gemma4_12b.json
./build/warp-bench --level l1 --suite gemm_ref --file .warp_golden/gemma4:26b-a4b-it-qat.warp --output /tmp/l1_gemm_ref_gemma4_26b.json
./build/warp-bench --level l1 --suite gemm_ref --file .warp_golden/pplx-decider:4b.warp --output /tmp/l1_gemm_ref_pplx_decider_4b.json
./build/warp-bench --level l1 --suite gemm_int4 --file .warp_golden/gemma4:12b-it-qat.warp --reference benchmarks/reference/<gpu_slug>/l1_gemm_ref_gemma4_12b.json --output /tmp/l1_gemm_int4.json
./build/warp-bench --level l1 --suite gemm_sm120a --file .warp_golden/pplx-decider:4b.warp --reference benchmarks/reference/<gpu_slug>/l1_gemm_ref_pplx_decider_4b.json --output /tmp/l1_gemm_sm120a.json
./build/warp-bench --level l2 --model gemma4:12b-it-qat --file .warp_golden/gemma4:12b-it-qat-mxfp8.warp --output /tmp/l2_gemma4_12b.json
./build/warp-bench --level l2 --model pplx-decider:4b --file .warp_golden/pplx-decider:4b.warp --output /tmp/l2_pplx_decider_4b.json
uv run --project tools bench-serve --warp-bin target/release/warp --model pplx-decider:4b --model-path .warp_golden/pplx-decider:4b.warp --l2-baseline benchmarks/baselines/<gpu_slug>/l2_pplx_decider_4b.json --output /tmp/l3_pplx_decider_4b.json

uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_prober.json /tmp/l1_prober.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_gemm_int4.json /tmp/l1_gemm_int4.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_gemm_sm120a.json /tmp/l1_gemm_sm120a.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_attn.json /tmp/l1_attn.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_gdn.json /tmp/l1_gdn.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_moe_gpu.json /tmp/l1_moe_gpu.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l1_moe_cpu.json /tmp/l1_moe_cpu.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l2_gemma4_12b.json /tmp/l2_gemma4_12b.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l2_pplx_decider_4b.json /tmp/l2_pplx_decider_4b.json
uv run --project tools bench-diff --strict benchmarks/baselines/<gpu_slug>/l3_pplx_decider_4b.json /tmp/l3_pplx_decider_4b.json
```

## Recording Requirements (Spec §8.3)

- **Release builds only:** `build_type` must be `"Release"`.
- **Unthrottled runs only:** `throttled` must be `false` (`clocks_event_reasons & 0xE8 == 0`). `bench-suite update` refuses to write any JSON file if any suite reports `throttled == true` — let the GPU cool down or stop competing GPU workloads before retrying.
- **Version control:** commit updated files under `benchmarks/baselines/<gpu_slug>/` when intentional performance changes land, and commit `benchmarks/reference/<gpu_slug>/l1_gemm_ref_<model_slug>.json` whenever the GPU, CUDA version, driver version, or reference model changes.

## Recorded `rtx5060ti_16g` Snapshot

Recorded on NVIDIA GeForce RTX 5060 Ti 16 GB (36 SMs, 448 GB/s GDDR7 theoretical, PCIe Gen4 x8), Intel Core i5-13400F (6P+4E, 20 MiB L3, 9 workers, DDR4-3200), NVMe MSI M460 (3.55 GB/s raw `O_DIRECT`), CUDA 13.1, Driver `595.112.07`, Linux 7.0 (`throttled == false`, `Release`):

- **`l1_prober.json`:** `prober_run_latency` `p50 = 30.81 ms` (`p95 = 31.58 ms`, SLA `< 150 ms`); read-only `gddr7_bw_gbs = 418.8 GB/s` (`93.5%` of theoretical; `422.8 GB/s` / `94.4%` in `l1_io.json` and `l1_gemm_ref.json`); sustained `sm_clock_mhz = 2820 MHz` (with `warp-probe --json` also reporting `sm_clock_rated_mhz = 2602 MHz` and `nvml_max_sm_clock_mhz = 3090 MHz`); measured Tensor Core ceilings `bf16 = 51.8 TFLOPS`, `int8 = 207.1 TOPS`, `fp8 = 207.1 TFLOPS`, `nvfp4 = 414.2 TFLOPS`; `ddr_bw_gbs = 46.98 GB/s`; `pcie_h2d_gbs = 12.90 GB/s`; `pcie_d2h_gbs = 14.18 GB/s`.
- **`l1_vmm.json` (`2 MiB` VMM ioctl latency on pinned P-core, `unit = "us"`, `sla_limit = null`):** `vmm_unmap_2m` `p50 = 9.84 µs` (`p95 = 10.10 µs`); `vmm_map_set_access_2m` `p50 = 14.52 µs` (`p95 = 14.97 µs`); `vmm_remap_2m` (full quiesced `Unmap -> Map -> SetAccess` transition over TLB-warm LIFO) `p50 = 23.17 µs` (`p95 = 32.35 µs`).
- **`l1_io.json` (`512 MiB` slice of `gemma4:12b-it-qat.warp`, overlapped `32 MiB` `pin_range`):** `io_warp_open_latency` `p50 = 0.026 ms` (`p95 = 0.026 ms`, SLA `< 0.1 ms`); `io_odirect_post_register_bw` `p50 = 3.44 GB/s` (`97%` of NVMe ceiling); `io_odirect_pre_register_bw` `p50 = 2.30 GB/s`; `io_pread_post_register_bw` `p50 = 3.21 GB/s` (`p95 = 3.46 GB/s`); `io_post_vs_pre_register_speedup` `p50 = 1.49×`; `io_vram_stream_bw` `p50 = 3.34 GB/s`.
- **`l1_gemm_ref_gemma4_12b.json` (`gemma4:12b-it-qat`, 7 unique shapes × 9 `M` values × 4 precisions = 252 cases, 16-candidate autotune, `L2Flush` active):**
  - `BF16`: `[30720, 3840]` `M=1` `0.582 ms` (`96.0% MBU`), `M=4096` `19.21 ms` (`97.0% MFU`, `50.31 TFLOPS`; peak `50.72 TFLOPS` / `97.7% MFU` at `[3840, 15360]`); `lm_head [262144, 3840]` `M=1` `4.771 ms` (`99.8% MBU`).
  - `FP8` (per-tensor): `[30720, 3840]` `M=1` `0.301 ms` (`92.7% MBU`), `M=32` `0.315 ms` (`90.0% MBU`), `M=4096` `5.140 ms` (`90.8% MFU`, `188.03 TFLOPS`; peak `192.38 TFLOPS` / `92.9% MFU` at `[262144, 3840]`); `lm_head M=1` `2.460 ms` (`96.9% MBU`).
  - `MXFP8` (`VEC32_UE8M0`): `[30720, 3840]` `M=1` `0.312 ms` (`92.2% MBU`), `M=4096` `5.657 ms` (`82.5% MFU`, `170.82 TFLOPS`; peak `179.89 TFLOPS` / `86.9% MFU` at `[3840, 15360]`); `lm_head M=1` `2.540 ms` (`96.7% MBU`, saving `~2.23 ms/token` vs BF16).
  - `NVFP4` (`VEC16_UE4M3`): `[30720, 3840]` `M=1` `0.172 ms` (`91.3% MBU`), `M=4096` `2.861 ms` (`81.5% MFU`, `337.77 TFLOPS`; peak `359.65 TFLOPS` / `86.8% MFU` at `[3840, 15360]`); `lm_head M=1` `1.402 ms` (`95.6% MBU`).
- **`l1_gemm_int4.json` (`gemma4:12b-it-qat`, 133 cases: 6 unique `dense` `INT4_SYM_G32` shapes × 9 `M` values with `L2Flush` + `vs_bf16`/`vs_fp8` ratios + PDL CUDA Graph decode chain + Gate D fused prefill epilogues + `lm_head` `MXFP8`, `M_switch = 17`):**
  - `W4A16` decode (`M = 1..8`, cold L2, `Swap-AB m16n8k16 BF16 MMA` with `F16` G32 scales in FP32, bit-exact `M`-invariant): `80.5%–94.5% MBU` and **`3.21×–3.49×` vs `cuBLASLt BF16`** across all 6 shapes (`[3840, 4096]` `0.0266 ms` / `80.5%–81.5% MBU` / `3.23×`; `[3840, 8192]` `0.0488–0.0491 ms` / `87.4%–88.1% MBU` / `3.29×–3.36×`; `[3840, 15360]` `0.0880–0.0901 ms` / `89.9%–91.6% MBU` / `3.39×–3.44×`; `[8192, 3840]` `0.0512 ms` / `83.7%–84.5% MBU` / `3.21×–3.32×`; `[8704, 3840]` `0.0532–0.0549 ms` / `83.7%–85.9% MBU` / `3.27×–3.35×`; `[30720, 3840]` `0.1700–0.1761 ms` / `91.9%–94.5% MBU` / `3.41×–3.49×`). At `M = 16`: `67.2%–85.8% MBU`, `2.69×–3.17× vs BF16`.
  - `W4A8` transition & prefill (`M ≥ 17`, `act_q8_g32_bf16` + 3-schedule warp-specialized 2D TMA `m16n8k32.s8`; **cold-L2 end-to-end** including activation quantization and `L2Flush`, vs the standalone kernel-only Gate C sweep below):
    - `M = 32 / 64`: `61.3%–83.6% MBU`, `2.26×–3.05× vs BF16`. Single-wave `ST4_NP` (`64×128`, 4-stage, `> 51.2 KiB` SMEM enforcing 1 CTA/SM) cuts `N = 3840` latency by **`-9.5%` to `-18.1%`** (`[3840, 4096]` `0.0369 / 0.0389 ms` / `2.39× / 2.26×`; `[3840, 8192]` `0.0676 / 0.0696 ms` / `2.43× / 2.41×`; `[3840, 15360]` `0.1208 / 0.1249 ms` / `2.53× / 2.49×`); `[30720, 3840]` `0.1997 ms` / `3.05×` at `M = 32`, `0.2048 ms` / `2.99×` at `M = 64`.
    - `M = 512`: `82.8–103.3 TOPS` (`40.0%–49.9% MFU` vs `207.0 TOPS` INT8 ceiling), **`1.71×–2.06×` vs `cuBLASLt BF16`**, `0.54×–0.58× vs cuBLASLt FP8` (`[30720, 3840]` `1.169 ms` / `103.3 TOPS` / `49.9% MFU` / `2.06× vs BF16`).
    - `M = 4096`: `89.7–99.0 TOPS` (`43.3%–47.8% MFU`), **`1.77×–1.97×` vs `cuBLASLt BF16`**, `0.49×–0.54× vs cuBLASLt FP8` (`[8704, 3840]` `2.765 ms` / `99.0 TOPS` / `1.97× vs BF16`; `[3840, 4096]` `1.344 ms` / `95.9 TOPS` / `1.91× vs BF16`; `[30720, 3840]` `10.14 ms` / `95.3 TOPS` / `1.89× vs BF16`).
  - `PdlScope` decode chain (`M = 1`, cold-L2 14-kernel Gemma 4 SWA CUDA Graph over real weights, with `W4A16` static weight+scale prefetch before `pdl_wait()` and pre-epilogue `pdl_launch_dependents()`): plain `0.3420 ms` → PDL `0.3396 ms` (**`1.008×`**, `~2.4 µs/layer` saved, up from `1.006×` / `~2.0 µs/layer`, over the `~300 µs` GDDR7 weight-stream + `~40 µs` elementwise CUDA Graph).
  - Gate D fused prefill epilogues (interleaved A/B, cold L2):
    - `geglu_q8_g32_bf16` (`N = 15360`): `M = 512` `0.1065 ms` (`91.6% MBU`, **`1.48×`** speedup); `M = 4096` `0.8028 ms` (`97.2% MBU`, **`1.81×`** speedup).
    - `rmsnorm_q8_g32_f32` (`E = 3840`): `M = 512` `0.0307 ms` (`79.4% MBU`, **`1.27×`** speedup); `M = 4096` `0.2048 ms` (`95.2% MBU`, **`1.66×`** speedup).
  - `lm_head` `MXFP8` (`[262144, 3840]`, `M = 1`, cold L2, `act_mxfp8_g32_bf16` + `32 MiB` `TierBudget` `CublasLtExecutor` emitting `FP32` logits): `2.770 ms` (`90.7% MBU`, **`1.72×` vs `cuBLASLt BF16`**, saving `~2.00 ms/token` end-to-end).
- **`l1_attn.json` (33 model-independent cases: 27 paged over shuffled `64 KiB` `VA_KV` blocks + 6 non-paged `16Q/4KV HD=256`, `L2Flush` on decode & prep, `throttled == false`, `431.16 GB/s` GDDR7 / `51.77 TFLOPS` BF16):**
  - SWA `16Q/8KV HD=256 W=1024` (`UnifiedKV 64 KiB`): full prefill `512` `0.1090 ms` (`38.1% MFU`), `4K` `2.1130 ms` (**`55.0% MFU`**); chunked `q=512` across `32K/128K/256K` `0.3399–0.3422 ms` (`48.5%–48.8% MFU`, constant `290 MiB` VRAM); cold-L2 decode `4K..256K` `0.0286–0.0287 ms` (`68.0%–68.1% MBU`, `293 GB/s`).
  - Global `12b` `16Q/1KV HD=512` Split-D `k_eq_v` (`VOnly 64 KiB`): full prefill `512` `0.2496 ms` (`33.3% MFU`), `4K` `11.188 ms` (**`47.5% MFU`**); chunked `q=512` across `32K/128K/256K` `24.99 / 100.73 / 203.05 ms` (`41.8%–42.2% MFU`, `598 MiB` VRAM); cold-L2 decode `512/4K/32K/128K/256K` `0.0614 / 0.0696 / 0.1065 / 0.3666 / 0.6897 ms` (**`73.1% / 84.9% / 90.3% MBU`** at `32K/128K/256K`).
  - Global `26b` `16Q/2KV HD=512` Split-D `k_eq_v` (`VOnly 64 KiB`): cold-L2 decode `32K/128K/256K` `0.1945 / 0.6820 / 1.3271 ms` (**`80.1% / 91.3% / 93.8% MBU`**, `726 MiB` VRAM).
  - Gate B fused `attn_prep_and_kv_append_bf16` (cold L2): SWA `M=1` `0.0062 ms`, `M=512` `0.0532 ms` (`73.1% MBU`); Global `12b` `M=1` `0.0061 ms`, `M=512` `0.0531 ms` (`77.9% MBU`).
  - Phase 11 non-paged `16Q/4KV HD=256` (`attn_scale = 0.0625`, shared zero-duplication `fa2_prefill_core.cuh`): `bidirectional_varlen` `512` ungated `0.1371 ms` (**`60.5% MFU`**), `4×1024` gated `1.9668 ms` (**`67.5% MFU`**), `32K` Q-chunked (`2048` rows strictly inside `224 MiB` `VA_Scratch`) gated `488.65 ms` (**`69.5% MFU`**, `438 MiB` VRAM); analytical 2-span `isolated_questions` gated `2K+64×32` `7.488 ms` (**`53.5% MFU`**), `8K+255×32` `114.97 ms` (**`55.3% MFU`**); Gate E fused `attn_qkv_prep_gated_bf16` (`4K`, cold L2) `0.2232 ms` (**`87.2% MBU`**).
- **`l1_gdn.json` (13 model-independent GDN `16K/32V, hd=128, conv=4` cases, `HeadVK` + `CompactKvRaw`, `L2Flush` on decode/verify/commit, `throttled == false`, `431.16 GB/s` GDDR7 / `51.35 TFLOPS` BF16):**
  - Chunked prefill (fused `conv4 + SiLU` + double-BF16 `CK=16` 3-MMA + standalone `PdlScope` `gdn_out_norm_f32`): `512` `0.2718 ms` (`1.88M tok/s`, `13.5%` alg. MFU), `4×1024` varlen `2.3057 ms` (`1.78M tok/s`), `32K` transient inside `224 MiB` `VA_Scratch` `18.792 ms` (`1.74M tok/s`), `2K+32×32` `isolated` context+conv-tail fork `1.7530 ms` (`1.75M tok/s`), `GdnGate::Sigmoid` `4K` `2.4400 ms` (`1.68M tok/s`).
  - Cold-L2 single-step decode (`L2Flush`, `2 MiB` `GdnStatePool` VAs): `gdn_silu_decode_b1` **`14.34 µs` (`72.6% MBU` ≥ 70%)**, `gdn_sigmoid_decode_b1` **`14.34 µs` (`72.6% MBU` ≥ 70%)**, `gdn_silu_decode_b4` **`48.66 µs` (`84.7% MBU`)**.
  - Speculative verify + replay-on-commit (`L2Flush`, `NT = 8`, `K = 8` accepted, 1 layer): `gdn_verify_nt8_b1` **`26.59 µs`**, `gdn_commit_replay_k8_b1` **`16.38 µs` (`65.0% MBU`)**, `gdn_commit_replay_k8_b4` **`51.20 µs` (`83.2% MBU`)**.
  - Async `30L` `CheckpointDeferral` snapshot round-trip (`62.8125 MiB` atomic `S + conv4` ↔ `PinnedHostMemory::CudaPinned`): `gdn_snapshot_d2h_30l` **`4982.2 µs` (`4.98 ms`)**, `gdn_snapshot_h2d_30l` **`5217.1 µs` (`5.22 ms`)**.
- **`l2_gemma4_12b.json` (`gemma4:12b-it-qat-mxfp8.warp`, flat 17-function C99 C-ABI, Option A `MXFP8 lm_head` + UVA `embed_tokens`, 27 cases, `throttled == false`, `clocks_event_reasons == 0`, `Release`):**
  - Prefill (`C = 512`, `StaticRingCow` SWA `1600`-token straddle-safe ring): `pp512` **`3646.77 tok/s`** (`TTFT p50 = 140.40 ms`, `p95 = 142.50 ms`, `7396 MiB` VRAM); `pp4096` **`3222.95 tok/s`** (`TTFT p50 = 1270.88 ms`, `p95 = 1277.78 ms`, `8544 MiB`); `pp32768` **`2103.64 tok/s`** (`TTFT p50 = 15576.84 ms`, `p95 = 15739.89 ms`, `11584 MiB`); `pp4096_cached` **`TTFT p50 = 49.18 ms`** (`p95 = 49.68 ms`, `8832 MiB`, **`25.8×` speedup** over cold `pp4096`).
  - Decode (`FusedPostGraph` + `Sync` + CUDA Graphs): `tg128` `B=1/2/4` **`49.75 / 102.96 / 202.16 tok/s`** (`85.7% / 89.4% / 89.4% MBU`, `ITL p50 = 20.04 / 19.46 / 19.72 ms`, `p95 = 20.93 / 20.00 / 20.46 ms`, `7314 / 7398 / 7564 MiB` VRAM); `tg512` `B=1/2/4` **`50.67 / 99.12 / 188.78 tok/s`** (`88.0% / 87.6% / 86.3% MBU`, `ITL p50 = 19.80 / 20.31 / 21.18 ms`, `p95 = 20.70 / 21.72 / 22.38 ms`, `7442 / 7646 / 8056 MiB` VRAM; `decode_ceiling_tok_s = 57.56 tok/s`; **`graph_hits_pct = 100.0%`**, SLA `>= 99.0%`).
  - Constrained `llguidance` decode (`GraphOverlappedMask` + `MultiRowDecodeGraph` `ff_tokens`): `tg128_b1_llg_json` **`63.43 tok/s`** (`89.2% MBU`, `ITL p50/p95 = 19.15 / 19.80 ms`, direct CPU `39.81 / 45.05 µs/tok` hidden behind decode graph, `7292 MiB` VRAM); `tg128_b1_llg_tools` **`111.97 tok/s`** (`83.6% MBU`, `ITL p50/p95 = 20.20 / 21.60 ms`, direct CPU `36.32 / 38.23 µs/tok` hidden behind decode graph, `7384 MiB` VRAM).

## Phase 05 Empirical Silicon Gates (A–H, `rtx5060ti_16g`, Baseline `sm_120`)

Every architectural choice in `libwarp_kernels_dense_int4.a` and `CublasLtExecutor` was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1):

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | `CublasLtExecutor` decode reduction & workspace | Dual-`M` (`1` & `8`) invariance check; `NONE` or FP32 `COMPUTE_TYPE` split-K; `32 MiB` `TierBudget` | Rejects non-invariant decode algo `id=13` and pins invariant `id=21`; `OUTPUT_TYPE` split-K rejected (7-bit BF16 truncation). Decode FP32 split-K gains `1.78×–2.58×` on small-`N` routers while large Gemma 4 shapes pick `NONE` (`0 B`). `32 MiB` vs `64 MiB` workspace parity is `0.0%–0.5%` vs `l1_gemm_ref.json`. |
| **B** | `W4A8` unpack × rescale | `B-U2_SWAR` + `B-R1_I2F` | Beats Magic I2F by `+4.0%–8.5%` and `Q8_1` sum-folding by `+12%–19%` across `M = 512, 4096`. |
| **C** | `W4A8` TMA pipeline & tiling | Runtime `sm_count`-driven 3-schedule warp-specialized 2D TMA (all non-persistent): `128×128×128` 8+1 warps 3-stage (`~80 KiB` SMEM) when `K % 128 == 0`, `M > 64`, `tiles_128 ≥ 6 × sm_count`; `64×128×128` 4+1 warps 4-stage `ST4_NP` (`73.9 / 69.8 KiB > 51.2 KiB` enforcing 1 CTA/SM) when `tiles_64 ≤ sm_count`; `64×128×128` 4+1 warps 2-stage `ST2_NP` (2 CTAs/SM) otherwise | Bit-exact across all 3 tile schedules. Single-wave `ST4_NP` eliminates PDL double-packing and gains **`-9.5%` to `-18.1%`** on `N = 3840, M = 32/64`. Standalone kernel-only Gate C sweep reaches `97.0–110.4 TOPS` (**`89.2%`** of the **`123.7 TOPS`** isolated zero-load baseline `sm_120` software-scaled G32 `m16n8k32.s8` ceiling), while cold-L2 end-to-end `l1_gemm_int4.json` (including `act_q8_g32_bf16` + `L2Flush`) measures `82.8–103.3 TOPS` (`1.71×–2.06×` vs `cuBLASLt BF16`; `0.49×–0.58×` vs per-tensor unscaled `cuBLASLt FP8`; hardware block-scaled G32 MMA requires `sm_120a`, deferred to Phase 10). |
| **D** | Prefill epilogue fusions (`>2%` net bar) | **KEPT** `geglu_q8_g32_bf16` & `rmsnorm_q8_g32_f32`; **DROPPED** fused `gate_up + GeGLU → Q8` | Standalone fusions deliver `+45.6%–83.2%` (`+7.0%` net MLP) for `geglu_q8_g32_bf16` and `+57.5%–75.8%` for `rmsnorm_q8_g32_f32`. Fusing `GeGLU → Q8` into the `gate_up` `W4A8` epilogue regressed `-4.4%` to `-7.3%` across 5 architectures due to `ptxas` `IMMA` span collapse. |
| **E** | `W4A16` decode microarchitecture | Candidate **E2** (`Swap-AB m16n8k16 BF16 MMA` `window_gemm`, `PRMT` on activations, `cp.async` SMEM staging with static weight+scale prefetch before `pdl_wait()` & pre-epilogue `pdl_launch_dependents()`) | Single decode design (`0` spills, bit-exact `M`-invariant): `80.5%–94.5% MBU` / `3.21×–3.49×` vs `cuBLASLt BF16` at `M = 1..8`, beating vectorized `uint4` SIMT by `1.22×–2.99×` at `M = 8..64`, and improving 14-kernel Gemma 4 SWA PDL decode savings (`1.006× → 1.008×`, `~2.4 µs/layer`). |
| **F** | Per-SKU `M_switch` calibration | `kDefaultInt4MSwitch = 17` on RTX 5060 Ti | `M ≤ 16` stays in `TC=1` `W4A16` (beating `W4A8` by `15.7%–16.9%` at `M = 16`); `M ≥ 17` steps to `TC=2` where `W4A8` leads by `12.5%–13.5%` at `M = 17`, `22.4%` at `M = 32`, and `2.7×` at `M = 64`. |
| **G** | `.warp` v1 `codes_layout` (3-consumer gate) | Permanently locked **`row_k_lo_hi`** | Candidate `row_k_lop3` gained only `+0.25%` in decode `M = 1..16` (`+0.66%` overall, failing the `>3%` bar) and regressed `+4.51%–5.69%` on CPU AVX2/VNNI. Zero `.warp` format churn. |
| **H** | Post-FFN fused residual + next pre-norm | **KEPT** `residual_add_rmsnorm_scale_next_norm` | Bit-exact and faster across all decode regimes (`1.07×–1.21×` cold L2, `1.31×–1.36×` warm L2 eager, `1.25×–1.35×` CUDA Graph across `M = 1..8`). |

## Phase 06 Empirical Silicon Gates (A–F, `rtx5060ti_16g`, Baseline `sm_120`)

Every architectural choice in `libwarp_attn.a` and `libwarp_attn_host.a` was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1):

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | `VA_KV` sub-block geometry (`{16, 32, 64} KiB`) | Locked **`UnifiedKV 64 KiB`** (`8` tok/blk) for SWA and **`VOnly 64 KiB`** for Global `k_eq_v` (`64` tok/blk `12b`, `32` tok/blk `26b`) | `UnifiedKV 64 KiB` beats `SplitKV 64 KiB` by `+1.8%–+2.1%` in prefill/chunked, ties at `1.000×` in decode, and halves tail waste. `VOnly 64 KiB` beats `16/32 KiB` by `+0.3%–+0.9%` with `2×–4×` smaller block tables. |
| **B** | Fused `attn_prep_and_kv_append_bf16` vs standalone Phase 05 + `kv_cache_append` | **KEPT** vectorized `uint4` warp-per-head `attn_prep_and_kv_append_bf16` (`REG=56`, `0 B` SMEM, `0` `__syncthreads()`) alongside standalone `kv_cache_append_bf16` | Delivers **`1.63×–1.90×`** SWA decode (`M = 1..8`), **`2.23×–2.27×`** SWA `M = 4096` (`89.1%–91.4% MBU`), **`1.32×–1.50×`** Global decode (`M = 1..8`), and **`1.24×–1.36×`** Global `M = 512..4096` (`89.5%–91.5% MBU`). |
| **C** | Split-D `HD=512` `k_eq_v` unrotated-channel `k_norm` Q-folding vs full SMEM `Kt` | **ADOPTED `C1`** (unrotated `[64..255] ∪ [320..511]` `k_norm` folded into `Q` at CTA entry + `4.25 KiB` `K_rot` SMEM for `rotary_pairs ≤ 64`; automatic fallback to full `Kt` for `> 64`) | Passes real Layer 5 (`rel_l2 = 0.00419 < 0.01`, `+9.3% ≤ 10%`) and improves Layer 47 (`rel_l2 = 0.00553`, **`-16.7%` better**), speeding up Split-D prefill `1.51×` and decode `2.83×–2.97×`. |
| **D** | Split-D & FA2 tiling, SMEM pipeline & coalesced epilogue | Split-D prefill: `RG=4 (Br=64), Bc=16, 3-stage Vt, 70.25 KiB` total SMEM (`≤ 85.75 KiB`), `REG=128` + coalesced `uint4` SMEM epilogue; FA2 prefill (`2K+2V`, `Q`-in-regs, `Bc=32`): `HD=64`, `HD=128` (`Br=128`), `HD=256` (`Br=64, DS=2, 83 KiB` SMEM); base-2 `exp2f` + shift/mask KV indexing across all kernels | Split-D prefill reaches `24.38 TFLOPS` / `47.1% MFU` (**`1.54×`**). FA2 prefill reaches `76.3% MFU` (`HD=64`), `70.8% MFU` (`HD=128`), and **`25.87 TFLOPS` / `49.9% MFU`** (**`1.99×`**) on `HD=256`. |
| **E** | `split-KV` scheduling, coherent `LDG.E.256` & 1-warp combine | Locked `kAttnMinKvPerSplit = 256` (`2 × sm_count` scaling: `72` splits `12b`, `36` splits `26b`, `4` splits SWA `W=1024`), 1-stage `Vt` Q-folded decode (`24.75 KiB` dynamic SMEM, `3 CTAs/SM`, coherent `ld.global.L1::no_allocate.L2::evict_first.v4.b64`), `ROW-FAST` grid & 1-warp (`32` th) zero-`__syncthreads()` ascending FP32 combine | `12b` `32K/128K/256K` = **`74.9% / 87.6% / 92.0% MBU`** (`75.6% / 87.1% / 92.4%` Graph); `26b` `32K/128K/256K` = **`82.5% / 93.0% / 95.0% MBU`** (all `≥ 70%` cold L2). |
| **F** | SWA `16Q/8KV HD=256 W=1024` `G=2` decode: MMA vs `uint4` SIMT across `NT=1..8` | **ADOPTED `F2`** (single deterministic vectorized `uint4` SIMT warp-cooperative paged decode across all `HD ∈ {64, 128, 256}` & `NT = 1..8`, `0 B` dynamic SMEM, coherent `ld.global.L1::no_allocate.v4.u32`, `REG=64`, `4 CTAs/SM`) | **`0.0283 ms`** (`296.8 GB/s`, `70.2% MBU`) at `NT=1`, **`2.84×`** at `NT=4`, **`3.35×`** at `NT=8` (bit-exact `B`/`NT`-invariant), and **`78.3% MBU`** on `HD=128 G=2`. |

## Phase 07 Empirical Silicon Gates (A–E, `rtx5060ti_16g`, Baseline `sm_120`)

Every architectural choice in the Gemma 4 12B text runner (`libwarp_model_gemma4_12b.a`, `libwarp_scheduler*.a`, `libwarp_sampling_gpu.a`, and `warp-eval`) was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and losing A/B branches were pruned before locking the official `L2` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | SWA paging & prefix-cache (`reply_at`) coexistence | Locked **`StaticRingCow`** (`ring_capacity_tokens = 1600`, `+1` block straddle margin) | Swept all 6 workloads vs `DynamicLinear` (`ring = 0`): `pp4096` `+3.58%` (`3217 → 3332 tok/s`), `pp32768` `+0.73%`, `tg512_b1` **`+2.18%`** (`48.59 → 49.64 tok/s`, **`-0.423 ms/tok`**), `tg512_b2` `+0.59%`, `tg512_b4` `+1.23%`, `0 MiB` extra VRAM, `100%` `graph_hits`, and `48.74 ms` `pp4096_cached` TTFT. Sizing with `+(swa_block_tokens - 1)` rounds `1542 → 1600` (`200` ring blocks) so every unaligned chunk `≤ 512` is straddle-safe while bounding SWA block-table DMA to `O(W)`. |
| **B** | Prefill chunk size `C ∈ {128, 256, 512}` | Locked **`C = 512`** (`max_chunk_tokens = 512`) | Swept all prefill lengths at `0 MiB` extra VRAM inside the `224 MiB` `VA_Scratch` slab: `pp512` `3319 → 3467 → 3704 tok/s` (`+11.6% / +6.8%`), `pp4096` `2970 → 3095 → 3334 tok/s` (`+12.2% / +7.7%`), `pp32768` `1968 → 2006 → 2133 tok/s` (`+8.4% / +6.3%`). |
| **C** | GPU sampling tail fusion & CUDA Graph boundary | Locked **`FusedPostGraph`** (`sample_post_lm_head_fused_f32` chained after decode graph) | Post-graph beats both in-graph variants (`+0.6%–0.8%` on `B=2,4` and peak `B=1`) by operating only on `live_rows` with actual `max_top_logprobs` while keeping CUDA Graphs decoupled from sampling/bitmask state (`100%` `graph_hits`, `0 B` spills, clean `check_pdl_order.py`). Ties `SplitPostGraph` within `< 0.25%` noise while eliminating a kernel launch and greedy logit writeback. |
| **D** | `MXFP8 lm_head` + UVA `embed`, `warp-eval` `M_eval`, & `> 1024` SWA fidelity | Locked **Option A (`MXFP8 lm_head` + UVA `embed`)** default (retaining `--tied-bf16-lm-head`), **`M_eval = 64`**, & existing QAT `F16` / `MXFP8` scale lattices | **Speed & VRAM:** `MXFP8 lm_head` gains `+11.9%–13.1%` (`tg128_b1` `45.16 → 50.74 tok/s`, `tg512_b1` `44.13 → 49.76`, `tg512_b2` `88.28 → 99.36`, `tg512_b4` `173.12 → 193.77`), saving **`2.38–2.59 ms/tok`** and **`-928 MiB` VRAM** vs tied `BF16`. **`M_eval = 64`:** `1.72×` faster scoring than `M = 8` (`759.4 → 441.2 ms`), bit-exact PPL, zero `VA_Scratch` overflow up to `256K` ctx. **Fidelity (`1280`-token SWA-crossing natural prose, `ref_ppl = 8.8675`):** all 4 modes pass strictly `< 0.05 nats` (`MXFP8 W4A8` `0.04458`, `BF16 W4A8` `0.03011`, `MXFP8 W4A16` `0.03186`, `BF16 W4A16` `0.01440`; `got_ppl` within `0.02%–0.29%` of HF). Scale-lattice audit confirmed `0 / 15.7M` changed INT4 codes and `0.0%` suboptimal `UE8M0` groups. |
| **E** | Host-GPU overlap & metadata staging in decode | Locked **`Sync`** (KISS tie-breaker) | With `StaticRingCow` shrinking H2D staging to `~160 KiB` (`~13 µs`), `DoubleBufferedOverlap` measured only `+0.02%–0.22%` on `tg512_b{1,2,4}` (`< 0.5%` noise floor, worse `tg512_b1` p99 `21.53 → 22.89 ms`). Locking `Sync` removes duplicate pinned buffers and 4 extra `cudaEvent_t`s with zero throughput loss. |

## Phase 08 Empirical Silicon Gates (A–D, `rtx5060ti_16g`, Baseline `sm_120`)

Every architectural choice in the flat 17-function C99 C-ABI host/engine boundary (`libwarp_core_host.a`, `libwarp_core.a`, `libwarp_scheduler*.a`) and synchronous `llguidance` (`LlgMatcher*`) integration was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and all losing A/B branches and temporary `WARP_GATE_*` knobs were pruned before locking the official `L2` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | `llguidance` execution strategy (`GraphOverlappedMask` vs `OptimisticResample`) | Locked **`GraphOverlappedMask`** (retaining `validate_tokens` + `rollback` & `kSampleFlagPretransformed` unit-tested for Phase 16/23 speculative verification) | Ties `OptimisticResample` within `< 0.5%` on `B = 1, T = 0` (`tg128_b1_llg_json` `63.58–64.32` vs `63.87 tok/s`; `tg128_b1_llg_tools` `115.22–115.56` vs `115.87 tok/s`; `~27–35 µs` mask + `32 KiB` H2D on `mask_copy_stream_` is 100% hidden behind the `~19 ms` decode CUDA Graph; optimistic `validate_tokens` measured `1.69–3.96 µs < 5 µs`). On mixed `B = 2` (`T = 0` + `T = 0.8`, `top_logprobs = 20`), `GraphOverlappedMask` beats `OptimisticResample` by **`+7.6%`** on prose-to-JSON (`115.0` vs `106.9 tok/s`, `400.0` vs `430.5 ms`, `0%` vs `21.1%` rejection) and **`+6.0%`** on JSON (`121.2` vs `114.3 tok/s`, `2112.0` vs `2238.9 ms`, `0%` vs `1.9%` rejection), while guaranteeing **`0 / 3,680` (`0.0%`)** grammar-forbidden `top_logprobs` leaks vs **`65.7%–73.7%`** leaks (`440 / 670` and `3,070 / 4,166`) under `OptimisticResample`. |
| **B** | Multi-token `ff_tokens` injection (`MultiRowDecodeGraph` vs `PrefillChunkBurst` vs `StepByStepForced`) | Locked **`MultiRowDecodeGraph`** (`M ≤ 16` decode CUDA Graph buckets) | Highest effective throughput across both workloads: `tg128_b1_llg_json` **`63.92 tok/s`** (`+0.33%` vs `PrefillChunkBurst` `63.71`, **`1.22×`** vs `StepByStepForced` `52.32`) and `tg128_b1_llg_tools` **`115.56 tok/s`** (`+0.92%` vs `PrefillChunkBurst` `114.51` beyond `0.02%` IQR noise, **`2.33×`** vs `StepByStepForced` `49.68`). Keeps `ff_tokens` bursts inside P2 decode CUDA Graphs (preserving multi-slot concurrent batching) and exercises the `M > B` decode-graph seam for Phase 16 MTP. |
| **C** | `eventfd` coalescing × scheduler wait policy (`Dekker` vs `Unconditional` × `Blocking` vs `ShortPauseSpin`) | Locked **`DekkerCoalesced` + `Blocking`** | All 4 combinations tie within `< 0.5%` noise on live GPU `pp512` (`139.60–140.16 ms`), `tg128_b1` (`51.52–51.98 tok/s`), and `tg128_b4` (`204.43–204.76 tok/s`). Under 100K-event SPSC burst stress, `DekkerCoalesced` cuts `write(efd)` syscalls by **`94.1×`** (`1,071` vs `100,776`) and finishes **`3.97×` faster** (`8.03` vs `31.85 ms`, `0` lost wakeups). `Blocking` guarantees `~0.0%` CPU at rest without `ShortPauseSpin`'s periodic `35 µs` idle spin bursts (`1.7 µs` wake delta yields zero measurable `TTFT`/`ITL` gain). |
| **D** | Output slab pool layout (`MultiClass` vs `Unified4KiB`) & C-ABI `L2` non-regression | Locked **`MultiClass`** (`512 B` / `1 KiB` / `4 KiB`) | **`1.50 MiB`** vs `4.00 MiB` (`2.67×` leaner host RAM for 1,024 slots), isolates `512 B` `top_logprobs` streaming from `4 KiB` `SCORE_FORCED`/`EMBED` bursts, and matches/beats `Unified4KiB` (`tg128_b1` `51.98` vs `51.79 tok/s`, `tg128_b4` `204.32` vs `199.98 tok/s`, `tg128_b1_llg_json` `64.32` vs `62.71 tok/s`). Routing `warp-bench --level l2` 100% through the 17-function C-ABI passed `bench-diff --strict` against Phase 07 across all 21 baseline cases with **`+0.0 MiB` VRAM delta** and **`100.0%` `graph_hits`**. |

### Official `L2` Baseline (`benchmarks/baselines/rtx5060ti_16g/l2_gemma4_12b.json`)

Recorded on `gemma4:12b-it-qat-mxfp8.warp` through the 17-function C99 C-ABI (`Release`, `throttled == false`, `clocks_event_reasons == 0`, `schema_version == 1`, 27 cases):

| Case | Throughput p50 (tok/s) | Latency p50 / p95 (ms) | MBU% | Peak VRAM (MiB) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `l2_pp512` | `3646.77` | `140.40 / 142.50` (TTFT) | — | `7396` | Cold prefill, `C = 512` |
| `l2_pp4096` | `3222.95` | `1270.88 / 1277.78` (TTFT) | — | `8544` | Cold prefill, crosses `W = 1024` SWA |
| `l2_pp32768` | `2103.64` | `15576.84 / 15739.89` (TTFT) | — | `11584` | `32K` long-context prefill |
| `l2_pp4096_cached` | — | **`49.18 / 49.68`** (TTFT) | — | `8832` | Hybrid prefix cache hit (**`25.8×`** vs cold `pp4096`) |
| `l2_tg128_b1` | `49.75` | `20.04 / 20.93` (ITL) | `85.7%` | `7314` | `B = 1` decode |
| `l2_tg128_b2` | `102.96` | `19.46 / 20.00` (ITL) | `89.4%` | `7398` | `B = 2` decode |
| `l2_tg128_b4` | `202.16` | `19.72 / 20.46` (ITL) | `89.4%` | `7564` | `B = 4` decode |
| `l2_tg512_b1` | `50.67` | `19.80 / 20.70` (ITL) | `88.0%` | `7442` | Ceiling `57.56 tok/s`, **`graph_hits = 100.0%`** (SLA `>= 99.0%`) |
| `l2_tg512_b2` | `99.12` | `20.31 / 21.72` (ITL) | `87.6%` | `7646` | `B = 2` steady-state decode |
| `l2_tg512_b4` | `188.78` | `21.18 / 22.38` (ITL) | `86.3%` | `8056` | `B = 4` steady-state decode |
| `l2_tg128_b1_llg_json` | **`63.43`** | `19.15 / 19.80` (ITL) | `89.2%` | `7292` | Nested JSON Schema (`llg_cpu p50/p95 = 39.81 / 45.05 µs/tok`, overlapped; **`1.27×`** vs unconstrained `B = 1` via `ff_tokens`) |
| `l2_tg128_b1_llg_tools` | **`111.97`** | `20.20 / 21.60` (ITL) | `83.6%` | `7384` | Gemma 4 native tools Lark (`llg_cpu p50/p95 = 36.32 / 38.23 µs/tok`, overlapped; **`2.25×`** vs unconstrained `B = 1` via `ff_tokens`) |

## Phase 09 Empirical Silicon Gates (A–C, `rtx5060ti_16g`, `v0.1` Rust Host Complete)

Every non-obvious Rust Host / FFI / serving trade-off (`warp-ffi`, `warp-tokenizer`, `warp-server`, `warp`) was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and all losing A/B branches and temporary CLI knobs were pruned before locking the official `L3` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | Event delivery & async reactor (`AsyncFd` `guard.try_io` vs dedicated OS `PollerThread`) | Locked **`AsyncFd`** (`F_DUPFD_CLOEXEC` `OwnedFd` + Dekker initial drain + `guard.try_io`, `tokio 1.55`) | **`0.000%`** idle CPU vs `0.999%` (`PollerThread`), **`-0.49 ms`** ultra-short TTFT (`22.86` vs `23.35 ms` p50; `23.73` vs `24.33 ms` p95), **`-2.56 ms`** `pp512` TTFT (`136.90` vs `139.46 ms`, IQR `0.63` vs `0.99`), faster `B = 1` (`51.91` vs `51.46 tok/s`) and `B = 2` (`103.35` vs `103.01 tok/s`), with `0` extra OS threads. |
| **B** | Anti-injection tokenization (`DirectModelBypass` vs `DualTokenizer`) × prompt handoff (`Staged` zero-copy `StagingLease` vs `Direct` slice) × Rayon sizing | Locked **`DirectModelBypass` + `Staged` zero-copy `StagingLease` + `inline_threshold = 512 B` + lean private Rayon pool (`clamp(cores / 4, 2, 4)` = `2` on i5-13400F)** | `DirectModelBypass` saves **`361.8 MiB`** host RSS (`2752.6` vs `3114.4 MiB`, `-11.6%`, avoiding duplicating the 262K BPE vocab) and cuts `pp4096` TTFT by **`-30.3 ms`** (`1247.4` vs `1277.7 ms`) with bit-exact anti-injection parity across all 24 Gemma 4 special tokens. Zero-copy `StagingLease` beats direct slice handoff (`-0.22 ms` short TTFT, `-6.4 ms` `pp4096`, `+0.0 MiB` RSS) while exercising pinned lease RAII end-to-end. Combining `inline_threshold = 512 B` + `2` private Rayon threads delivered the fastest latency of all 5 swept configs (`22.83 ms` short TTFT p50 / `23.29 ms` p95, `1225.06 ms` `pp4096` p50). |
| **C** | `llguidance` upfront grammar compilation (`LruClone` capacity `64` via `llg_clone_matcher` vs `Fresh` `llg_new_matcher`) | Locked **`LruClone`** (bounded SHA-256 LRU capacity `64`, lock-free clone) | Beats `Fresh` across every workload for only `+0.2 MiB` RSS (`2752.6` vs `2752.4 MiB`): `1` tool **`-1.76 ms`** (`62.41` vs `64.17 ms`), `5` tools **`-2.69 ms` p50 / `-6.84 ms` p95** (`175.12 / 177.66` vs `177.81 / 184.50 ms`), `20` tools **`-8.86 ms`** (`714.71` vs `723.57 ms`), and JSON Schema **`-0.20 ms`** (`23.16` vs `23.36 ms`). Wiring `LlgTokenizerInitV2::tokenize_fn` enabled live `ff_tokens` fast-forwarding (`2.06×` on Gemma 4 tools over HTTP/SSE). |

### Official `L3` Baseline (`benchmarks/baselines/rtx5060ti_16g/l3_gemma4_12b.json`)

Recorded on the unified single portable **`warp`** binary (`warp serve` over HTTP/1.1 SSE with `TCP_NODELAY = 1`, `gemma4:12b-it-qat-mxfp8.warp`, `Release`, `throttled == false`, `clocks_event_reasons == 0`, `--strict-overhead` **PASS** against `l2_gemma4_12b.json`):

| Case | L2 p50 | L3 p50 | L3 p95 | L3 vs L2 Delta | MBU% | Peak VRAM (MiB) | Overhead Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `l3_pp512_ttft_ms` | `140.40 ms` | **`141.69 ms`** | `145.49 ms` | **`+1.30 ms`** | — | `7396` | `< +1.5 ms` **PASS** |
| `l3_tg128_b1_tok_s` | `49.75 tok/s` | **`51.01 tok/s`** | `51.06 tok/s` | **`+2.52%`** | `87.8%` | `7396` | `> -2.0%` **PASS** |
| `l3_tg128_b2_tok_s` | `102.96 tok/s` | **`101.32 tok/s`** | `101.89 tok/s` | **`-1.60%`** | `88.0%` | `7410` | `> -2.0%` **PASS** |
| `l3_tg128_b4_tok_s` | `202.16 tok/s` | **`200.48 tok/s`** | `201.14 tok/s` | **`-0.83%`** | `88.6%` | `7586` | `> -2.0%` **PASS** |
| `l3_tg128_b1_llg_json_tok_s` | `63.43 tok/s` | **`62.83 tok/s`** | `62.84 tok/s` | `-0.94%` | `89.1%` | `7586` | INFO (`ff_tokens`) |
| `l3_tg128_b1_llg_tools_tok_s` | `111.97 tok/s` | **`105.06 tok/s`** | `107.78 tok/s` | `-6.17%` | `86.3%` | `7590` | INFO (`ff_tokens`) |

*`v0.1` Tier Footprint (`rtx5060ti_16g`):* `warp-probe` measured `base_runtime_overhead_bytes = 732 MiB` (`0.715 GiB`); solo `gemma4:12b-it-qat-mxfp8.warp` (Option A `MXFP8 lm_head` + UVA `embed`) uses `6.68 GiB` VRAM weights + `1.875 GiB` pinned RAM (`7,396–7,990 MiB` peak VRAM across `pp512`–`pp32768`/`tg256 B=4`; tied-BF16 mode uses `7.59 GiB` weights), leaving ample KV headroom on 16/24/32/48–96 GB `sm_120` tiers (`§5.1`'s `8.02 GiB` adds Phase 16 MTP QAT + Phase 19 `UnifiedEmbedder`).

### Scenario 1 Competitive Comparison (`bench-compete`, `gemma4:12b-it-qat`, Non-MTP, `rtx5060ti_16g`)

Apples-to-apples sequential comparison on the same `RTX 5060 Ti 16 GB` (`sm_120`, CUDA 13.1/driver `595.112.07`, `throttled == false` on both engines, `temperature = 0`, `enable_thinking = false`, cold prefix cache disabled, `--max-context 40960`, `256/256` exact completion tokens, `5` timed passes after warmup):
- **`warp 0.1.0`:** `INT4_SYM_G32 + MXFP8 lm_head` (`BF16` KV, baseline `sm_120` INT8 Tensor Cores at `207 TOPS` for prefill)
- **`basalt v0.8.0`:** `NVFP4 MLP + FP8 Attn/Head` (`FP16` KV, `sm_120a` NVFP4 Tensor Cores at `414 TFLOPS` for MLP prefill; `--prompt-cache 0 --spec 0 --suffix-draft 0 --reproducible`)

| Case | `warp 0.1.0` | `basalt v0.8.0` | Ratio (`warp` vs `basalt`) | Process-Tree VRAM (`warp` / `basalt`) |
| :--- | ---: | ---: | ---: | ---: |
| `pp512` (`tok/s` / TTFT p50) | `3769.09` / `135.84 ms` | `4925.43` / `103.95 ms` | `0.77×` | `7396` / `9244 MiB` (`0.80×`) |
| `pp4096` (`tok/s` / TTFT p50) | `3382.13` / `1211.07 ms` | `4996.74` / `819.74 ms` | `0.68×` | `7764` / `10070 MiB` (`0.77×`) |
| `pp32768` (`tok/s` / TTFT p50) | `2219.73` / `14762.14 ms` | `2823.42` / `11605.80 ms` | `0.79×` | `7988` / `10294 MiB` (`0.78×`) |
| **`tg256_b1`** (`tok/s` / ITL p50 / p95) | **`52.13`** / **`19.19 / 19.54 ms`** (`90.1% MBU`) | `45.72` / `21.86 / 22.11 ms` (`79.0% MBU`) | **`1.14×` tok/s** / **`1.14×` ITL** | **`7988` / `9208 MiB` (`0.87×`)** |
| **`tg256_b4`** (`tok/s` / TTFT / ITL p50) | **`204.66`** / **`149.77 ms`** / **`19.55 ms`** (`91.7% MBU`) | `169.46` / `177.57 ms` / `23.54 ms` (`76.0% MBU`) | **`1.21×` tok/s** / **`1.19×` TTFT** / **`1.20×` ITL** | **`7990` / `9656 MiB` (`0.83×`)** |

*Takeaway:* On `v0.1`, `warp` beats `basalt v0.8.0` decisively in memory-bound decode (**`1.14×`** at `B = 1`, **`1.21×`** at `B = 4` with **`1.19×` lower `B = 4` TTFT** and **`1.20×` lower ITL**) while consuming **`1.19–2.25 GiB` (`13–23%`) less per-process-tree peak VRAM** (`7.80` vs `10.05 GiB`, measured strictly across each server's NVML process tree without unrelated desktop GPU usage). `basalt` leads in compute-bound prefill (`0.68×–0.79×`) because it uses `sm_120a` `414 TFLOPS` NVFP4 MLP Tensor Cores vs `v0.1`'s baseline `sm_120` `207 TOPS` INT8 `W4A8` prefill (`sm_120a-real` `NVFP4_PLANES` enters in Phase 10 / `v0.2`).

## Phase 10 Empirical Silicon Gates (A–E, `rtx5060ti_16g`, `sm_120` / `sm_120a-real`)

Every architectural choice in `CublasLtExecutor` (`NVFP4` & `FP8` two-level scaling + `POINTER_MODE_DEVICE`), `libwarp_kernels_sm120a.a` (`CUDA_ARCHITECTURES 120a-real`), `fp8_w8a16_window_gemm.cu`, and `libwarp_convert_gpu.a` was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and losing A/B candidates were pruned before locking the `l1_gemm_sm120a.json` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | `CublasLtExecutor` workspace (`32 MiB` vs `64 MiB`) & `POINTER_MODE_DEVICE` vs `Host` | Retained **`32 MiB`** (`TierBudget`) + **`POINTER_MODE_DEVICE`** for dynamic two-level NVFP4 `alpha` | Workspace parity `64/32 = 0.997×–1.002×` across all `pplx-decider:4b` shapes. `dev/host = 1.000×–1.009×` at prefill (`M = 512, 4096`), eliminating D2H sync with `100%` CUDA Graph capture safety. |
| **B** | `NVFP4_PLANES` MLP fusion (`nvfp4_gate_up_epilogue.cu` vs `cuBLASLt + swiglu_act_nvfp4` vs unfused vs split `gate`/`up`) | Retained **`nvfp4_gate_up_epilogue.cu`** (`nvfp4_gate_up_swiglu_{bf16,nvfp4}`) + **`fuse_gate_up = true`** default; **pruned `swiglu_act_nvfp4.cu`** | Dynamic (`B2` `nvfp4_gate_up_swiglu_bf16 + act_nvfp4_g16` vs `B1` `cuBLASLt + swiglu_act_nvfp4`) wins at `100%` of `M = 16..4096`: `1.03×` (`M = 16`), `1.06×` (`M = 64`), `1.11×` (`M = 512`), **`1.17×`** (`M = 2048..4096`: `2.331 ms` vs `2.734 ms`, **`1.26×`** vs unfused `2.936 ms`). Static (`B3` `nvfp4_gate_up_swiglu_nvfp4` vs `B4` `cuBLASLt + swiglu_act_nvfp4(fixed)`) wins at `100%` of `M = 16..4096`: `1.03×` (`M = 16`), `1.08×` (`M = 64`), `1.11×` (`M = 512`), **`1.34×`** (`M = 4096`: `1.802 ms` vs `2.422 ms`, **`1.63×`** vs unfused). Fused `gate_up_proj [18432, 2560]` beats split `[9216, 2560] × 2` by **`1.07×–1.49×`** with `0.00001` `rel_l2` delta and lower readout KL (`0.001006` vs `0.001207`). |
| **C** | Narrow-`M` `W4A16` & `W8A16` `window_gemm` vs `act_* + cuBLASLt` (`L2Flush`) | Locked **`kDefaultNvfp4MSwitch = 17`** (`M ≤ 16` `W4A16`) & **`kDefaultFp8MSwitch = 33`** (`M ≤ 32` `W8A16`) | `NVFP4 W4A16` beats `act_nvfp4_g16 + cuBLASLt` across `M = 1..16` by **`1.02×–1.09×`** on `[18432, 2560]` (`83–88% MBU`) and **`1.11×–1.25×`** on `[2560, 9216]` (`69–78% MBU`), crossing over at `M = 20` (`0.89×–0.95×`). `FP8 W8A16` beats `act_fp8 + cuBLASLt` across `M = 1..32` on **all 4 shapes**: **`1.50×–1.67×`** on `[1024, 2560]`, **`1.06×–1.41×`** on `[2560, 4096]`, **`1.07×–1.27×`** on `[4096, 2560]`, and **`1.06×–1.14×`** on `[8192, 2560]` (`81–85% MBU` on large shapes), crossing over at `M = 48` (`0.69×–0.84×`). |
| **D** | `RMSNorm(offset = 1.0) → act_{fp8,nvfp4_g16}` stage fusion | Retained **`rmsnorm_act_quant.cu`** (`rmsnorm_act_{fp8,nvfp4_g16}_{bf16,f32}`) | Static fusion delivers **`1.00×–3.48×`** for FP8 (`M = 4096`: `0.1216 → 0.0350 ms`) and **`1.01×–1.97×`** for NVFP4 (`M = 4096`: `0.1166 → 0.0593 ms`) across all `M = 1..4096`. Dynamic fusion delivers **`1.34×`** at `M = 1` (both) and **`1.88×`** (FP8) / **`1.53×`** (NVFP4) at `M = 4096`. |

### Gate E: Offline Quantization Quality & Wall-Time on `perplexity-ai/pplx-decider-flash-v1.3` (32L, 16 GB VRAM)

Evaluated end-to-end across all 32 transformer layers (`1`-layer streaming in `libwarp_convert_gpu.a`) against HF BF16 golden activations and BF16-emulated `readout` logits:

| Method (`NVFP4_PLANES` + `FP8`) | Wall-Time | `nvfp4_rel_l2` | `fp8_rel_l2` | Readout KL (nats) | Readout Cosine | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `rtn + fp8_absmax` | `20.7 s` | `0.06831` | `0.01620` | `0.008094` | `0.999720` | Baseline RTN |
| `4over6 + fp8_absmax` | `28.3 s` | `0.06306` | `0.01620` | `0.008393` | `0.999810` | Adaptive max-4/max-6 block MSE |
| `awq-lite-46 + fp8_absmax` | `28.7 s` | `0.05575` | `0.01620` | `0.004714` | `0.999847` | Activation-scaled 4/6 |
| `gptq + fp8_absmax` | `129.9 s` | `0.01760` | `0.01620` | `0.001580` | `0.999967` | GPU GPTQ (`actorder = None`) |
| `gptq-static + fp8_absmax` | `124.8 s` | `0.01761` | `0.01620` | `0.001207` | `0.999970` | GPU GPTQ (`actorder = static`) |
| `gptq-static + fp8_mse` | `131.2 s` | `0.01761` | `0.01589` | `0.000854` | `0.999970` | Grid-MSE FP8 scale |
| `gptq-static + fp8_absmax (fused)` | `124.8 s` | `0.01762` | `0.01620` | `0.001006` | `0.999975` | Fused `gate_up_proj [18432, 2560]` |
| **`gptq-static + fp8_gptq` (Auto winner)** | **`146.8 s`** | **`0.01761`** (`3.9×` vs RTN) | **`0.00382`** (`4.2×` vs absmax) | **`0.000588`** (`13.8×` vs RTN) | **`0.999983`** | **`mean_prob_diff = 0.00010`**, **`max_prob_diff = 0.0265`** (0 runtime overhead) |

### Official `l1_gemm_sm120a` Baseline (`benchmarks/baselines/rtx5060ti_16g/l1_gemm_sm120a.json`)

- **Reference catalog (`benchmarks/reference/rtx5060ti_16g/l1_gemm_ref_pplx_decider_4b.json`):** `297` autotuned `cuBLASLt` cases across all `9` unique `pplx-decider:4b` shapes (`dense`, `embeddings`, and `readout`) × `9` `M` values × `4` precisions (`throttled == false`, `Release`).
- **Recorded `l1_gemm_sm120a.json` (`135` cases on `pplx-decider:4b.warp`, `throttled == false`, `clocks_event_reasons == 0`, `Release`, `439.89 GB/s` GDDR7 / `413.00 TFLOPS` NVFP4 / `206.50 TFLOPS` FP8):**
  - **`NVFP4_PLANES` dispatch (`M_switch = 17`, cold L2 on `M ≤ 64`):** `W4A16` decode (`M = 1..16`) hits `0.0737–0.0798 ms` (`77.5%–82.0% MBU`) on `gate_up [18432, 2560]` and `0.0430–0.0471 ms` (`65.9%–70.6% MBU`, **`1.04×–1.14×`** vs pre-quantized `cuBLASLt NVFP4`) on `down [2560, 9216]`; prefill (`act_nvfp4_g16` + `CublasLtExecutor NVFP4 Device`) reaches `63.8%–67.1% MFU` (`0.183 / 1.394 ms`) on `[18432, 2560]` at `M = 512 / 4096`.
  - **`FP8` dispatch (`M_switch = 33`, cold L2 on `M ≤ 64`):** `W8A16` decode (`M = 1..32`) reaches `0.0123–0.0143 ms` (**`1.14×–1.34×`** vs pre-quantized `cuBLASLt FP8`) on `[1024, 2560]`, `0.0307–0.0410 ms` (`60.6%–78.4% MBU`, `0.85×–1.13×`) on `[2560, 4096]`, `0.0327–0.0369 ms` (`67.3%–74.2% MBU`, **`1.00×–1.13×`**) on `[4096, 2560]`, and `0.0614–0.0676 ms` (`72.9%–78.9% MBU`, `0.97×–1.07×`) on `[8192, 2560]`; prefill (`act_fp8` + `CublasLtExecutor FP8`) hits **`73.2% MFU`** (`1.137 ms`) on `[8192, 2560]` at `M = 4096`.
  - **Gate B MLP Fusion (`nvfp4_gate_up_epilogue.cu` + `cuBLASLt down_proj`):** dynamic mode delivers `0.130 ms` (**`1.07×`**) at `M = 64`, `0.312 ms` (**`1.06×`**) at `M = 512`, and `2.465 ms` (`56.9% MFU`, **`1.22×`** vs unfused) at `M = 4096`; static mode delivers `0.125 ms` (**`1.12×`**) at `M = 64`, `0.299 ms` (**`1.11×`**) at `M = 512`, and **`2.070 ms` (`67.8% MFU`, `1.42×` vs unfused)** at `M = 4096`.
  - **Gate D `RMSNorm(offset = 1.0) → act_{fp8,nvfp4_g16}` Fusion:** `0.0061 ms` (`1.16×–1.35×` across dynamic/static FP8 and NVFP4) at `M = 1`; at `M = 4096`, `1.12×` dynamic (`53.4% MBU`) / **`1.64×`** static (`83.2% MBU`) FP8 and `1.21×` dynamic (`42.6% MBU`) / **`1.83×`** static (`74.6% MBU`) NVFP4.
  - **`PdlScope` CUDA Graph full MLP chain (with `POINTER_MODE_DEVICE`):** `0.133 ms` (`69.3% MBU`) at `M = 64` and `0.328 ms` (`53.6% MFU`) at `M = 512`.
  - **Readout BF16 (`readout [255, 2560]`):** `0.0143 ms` at `M = 1` and `0.0158 ms` at `M = 8` (`< 0.2%` of the `< 9 ms` `P0-System1` SLA).

## Phase 11 Empirical Silicon Gates (A–E, `rtx5060ti_16g`, Baseline `sm_120`)

Every architectural choice in `libwarp_gdn.a` (`16K/32V, hd=128, conv=4`, `GdnGate::{Silu, Sigmoid}`) and the refactored non-paged `HD = 256` FA2 path in `libwarp_attn.a` (`fa2_prefill_core.cuh` + `fa2_nonpaged.cu`) was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and all losing A/B branches were pruned before locking `l1_gdn.json` and the extended `l1_attn.json` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | Chunked GDN prefill microarchitecture & state MMA precision (`sm_120`, `≤ 99 KiB` SMEM) | Locked **2K Double-BF16 hi/lo residual 3-MMA (`DV = 32, ST = 2`) + exact FP32 warp-shuffle `solve`/`mqk`** (`39.75 KiB` SMEM, 2 CTAs/SM, `0 B` spills) | Meets the `< 1e-4` 32K FP32 state parity bar with **`state rel_l2 = 4.529e-6`** @ `32K` (`2.32M tok/s` recurrence core, **`+30.2%`** faster than TF32 `m16n8k8` and **`3.0×`** faster than 1K Double-BF16). Single-BF16 (`2.42e-3`) and TF32 (`3.02e-4`) both failed the `< 1e-4` state accuracy contract. *cuBLASLt fusion exemption (`AGENTS.md §3`):* `gdn_prepare_dbl` + `gdn_chunk_dbl` fuse `conv4 + SiLU`, L2-norm, causal Gram, triangular WY solve, and register-resident inter-chunk FP32 state updates with zero HBM intermediate `h` states inside `VA_Scratch` (`224 MiB`), which `cuBLASLt` cannot express. |
| **B** | GDN state layout, decode/verify microarchitecture, & replay-commit record (`L2Flush`) | Locked **`HeadVK ([HV, V, K])`**, 1-CTA/head 512t `8 lanes/col × 4 float4` streaming `.cs` + `__cluster_dims__(2,1,1)`, and **`CompactKvRaw`** (`57,600 B/layer/row` = `1.648 MiB/row` @ 30L) | Single canonical layout shared across chunked prefill, decode/verify, and commit-replay (`0` layout transposes). Cold-L2 `B = 1` decode hits **`14.30 µs` (`74.2% MBU` ≥ 70%)** (`11.14 µs` / `95.4% MBU` steady-state), **`+57.3%`** faster than standalone 3-stage, while `HeadVK` beats `HeadKV` by **`+7.1%–+24.7%`** across verify/commit. `CompactKvRaw` saves **`-12.5%`** commit VRAM (`1.648` vs `1.88 MiB/row` @ 30L) with 100% bit-exact replay. |
| **C** | Prefill `conv4` & `RMSNormGated` fusion boundaries | **KEPT** fused `conv4 + SiLU` inside `gdn_recurrence_chunked` (`gdn_prepare_dbl` + `gdn_chunk_dbl`); **KEPT** `DV = 32, ST = 2` + standalone `PdlScope` `gdn_out_norm_f32` | Fusing `conv4 + SiLU` gains **`+2.9%` to `+20.6%`**, eliminates the `512 MiB` `[32K, 8192]` intermediate `mixed_qkv` buffer, and eliminates intermediate BF16 rounding (boosting 32K state accuracy from `2.4e-3` to **`4.5e-6`**). Keeping `DV = 32, ST = 2` + standalone `PdlScope` `gdn_out_norm_f32` beats `DV = 128` fused norm by **`+11.7%` to `+13.2%`** with `0 B` spills. |
| **D** | Non-paged `isolated_questions` tile scheduling (`1..255` Q, `ctx ∈ {256..32768}`) | Locked **per-segment Q-tiling + analytical 2-span KV iteration** (`AttnNonPagedQTileDesc`, `0 B` SMEM, `0 B` bitmask) | **`1.00×–1.65×`** faster across 16/16 `(ctx, M_q)` test points vs K/V gather + `bidirectional_varlen`, with zero mask RAM, mask-free interior tiles, and up to **`204×`** less VRAM — fitting `32K × 255` cleanly where gather OOMs at `32.7 GiB`. |
| **E** | Non-paged FA2 `o * sigmoid(gate)` epilogue & pre-attention Q/K prep (`HD = 256, 16Q/4KV`) | **KEPT** register-epilogue `GatedSigmoidStoreEpilogue` + fused `attn_qkv_prep_gated_bf16` (`(1 + w)` RMSNorm + partial NeoX RoPE) | Register-epilogue gating adds **`0 B` SMEM** (`82.0 KiB < 99.0 KiB`) and **`0` extra registers**, gaining up to **`+17.59%`** on packed varlen by removing a `[T, 4096]` BF16 round-trip. Fused `attn_qkv_prep_gated_bf16` beats standalone Phase 05 `rmsnorm + rope` by **`+25.3%` to `+33.0%` (`1.34×–1.49×`)** across `T = 64..32768`. |

## Phase 13 Empirical Silicon Gates (A–D, `rtx5060ti_16g`, `v0.2` Milestone Complete)

Every architectural trade-off in `MemoryGovernor`, `ModelResidencyManager`, hot in-place reconfiguration, and pure-CPU `feasibility` was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and all losing A/B branches were pruned before locking the official **`v0.2`** baselines:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **A** | Hot in-place reconfiguration (`Delta-Aware Selective` vs `Full Rebuild`) | Locked **(A2) Delta-Aware Selective Reconfiguration** | Preserves valid unpinned Prefix Cache and untouched buffers: `4K → 16K` **`1.349 ms`** vs `17.104 ms` (**`12.7×`**), `16K → 32K` **`1.460 ms`** vs `16.840 ms` (**`11.5×`**), `32K → 4K` **`1.212 ms`** vs `16.258 ms` (**`13.4×`**), `B1 → B4` **`0.890 ms`** vs `10.550 ms` (**`11.9×`**), `prefix_cache off → on` **`0.030 ms`** (**`272×`**), post-reconfig TTFT **`48.7 ms`** vs `1,041 ms` (**`21×`**), `0 B` leaks. Official `l2_hot_reconfig_pause_ms`: **`p50 = 1.146 ms`**, **`p95 = 1.549 ms`**. |
| **B** | Synchronous `warp_submit()` admission fast path (`Lock-Free CAS` vs `Mutex`) | Locked **(B2) Lock-Free `ModelAdmissionSlot` CAS** | Saturated `WARP_REFUSED_CAPACITY`: 1-thread p50 **`0.095 µs`** vs `0.134 µs` (**`1.41×`**); 4-thread p50/p95/p99 **`0.307 / 0.512 / 0.633 µs`** (`10.38M ops/s`) vs `0.437 / 2.254 / 5.006 µs` (`4.31M ops/s`, **`4.4×` lower p95**, **`7.9×` lower p99**, **`2.41×` throughput**). |
| **C** | Multi-arena parking & reservoir retention (`trim=false` LIFO + `DirectMemcpy` vs trim/staging) | Locked **(C1) LIFO Handle Retention (`trim = false`) + (C2) `DirectMemcpy`** | Unpark p50: `pplx` **`360.98 ms`** vs `375.72 ms`, `12b` MXFP8 **`1,023.65 ms`** vs `1,058.44 ms`, `12b` tied-BF16 2-arena **`1,171.51 ms`** vs `1,209.78 ms`; peer load **`-87.1 ms`** faster; `0 B` extra `CudaPinned`, `ru_majflt = 0`, `pplx M=82` concurrent p50/p95 **`10.83 / 12.30 ms`**. |
| **D** | Pure-CPU `< 1 ms` `feasibility` & `dry_run` solver (`Closed-Form O(1)` vs `BinarySearch`) | Locked **(D1) Closed-Form $O(1)$ Analytical Solver** | Warm p50 **`0.401 µs`** (`12b-mxfp8`), **`0.365 µs`** (`12b-bf16`, **`2.25×`** faster), **`0.071 µs`** (`pplx`); cold `.warp` open+meta+solve **`149–162 µs`** (`<< 1 ms`, zero GPU wake-up); **`0 B` drift** vs. live `warp_model_load`. |

### Official `v0.2` Baseline Closure (`rtx5060ti_16g`)

Verified with `0` regressions via `bench-diff --strict` across `l1_vmm`, `l2_gemma4_12b` (**`-1,846.0 MiB` / `-15.9%`** peak VRAM reduction on `l2_pp32768`: `11,584 → 9,738 MiB` + new `l2_hot_reconfig_pause_ms` `1.146 ms` p50), `l2_pplx_decider_4b` (`9.07 ms` M32 / `10.58 ms` `noul` / `138.03 q/s` `isolated` / `382.7 ms` unpark), `l3_gemma4_12b` (`+0.0 MiB` VRAM across all 12 cases, L3 vs L2 delta `≤ 0.25%` decode / `-0.31 ms` `pp512` TTFT), and `l3_pplx_decider_4b` (`11.00 ms` `noul` `< 12.0 ms` SLA / `142.52 q/s` `isolated`, `+0.0 MiB` VRAM).

## Phase 14 Empirical Silicon Gates (Wave-0 & Gates A–E, `rtx5060ti_16g`, `sm_120` / `sm_120a-real`)

Every architectural choice in `MoeArena` / `VA_MoE` (`libwarp_vmm_core.a` / `libwarp_vmm.a`), `libwarp_kernels_moe_gpu.a` (`sm_120`), and `libwarp_kernels_moe_sm120a.a` (`CUDA_ARCHITECTURES 120a-real`) was gated empirically on RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2, CUDA 13.1, `throttled == false`, `Release`), and losing A/B branches were pruned before locking the `l1_moe_gpu.json` baseline:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **Wave-0** | 2D-TMA over `cuMemMap` `2 MiB` page boundary + trailing `PROT_READ` Zero-Page | Locked **`CU_TENSOR_MAP_SWIZZLE_64B`** over `VA_MoE` compact hot slots | Passed `compute-sanitizer --tool memcheck --padding 65536` (`0 errors`) on `352 B` and `1056 B` pitches straddling `2 MiB` `cuMemMap` boundaries (`902–984 GB/s`, **`+25%–28%`** vs `CU_TENSOR_MAP_SWIZZLE_32B`). |
| **Gate A** | `HYBRID_ELASTIC` cold-expert host backing (`CudaPinned` vs `HostMlocked`) | Retained **`CudaPinned` (`PinnedWarpArena`)** for `HYBRID_ELASTIC`; **`FULL_RESIDENT`** keeps `0 B` host mirror + `O_DIRECT` reload | Single-expert background promotion: **`258.3 µs` (`12.96 GB/s`)** vs `427.5 µs` (`7.83 GB/s`, **`1.66×`** faster). Prefill streaming (32 cold experts): **`8.26 ms` (`12.96 GB/s`, `99.8%` overlap)** vs `11.86–12.74 ms` (**`1.44×–1.54×`** faster). 8-thread CPU read: **`42.15 GB/s`** vs `39.40 GB/s`. Stays pinned cleanly under Linux's default `8 MiB` `RLIMIT_MEMLOCK`. |
| **Gate B** | `INT4_SYM_G32` `W4A8` grouped Pass 1 (`128 × 704×2816`) | Retained **`(B1) EpilogueFusedQ8`**; **pruned `(B2) SplitBf16ActQ8`** | Wins across all grouped prefill sizes (`M ≥ 128` Zipf / `M ≥ 256` uniform): `1499.14` vs `1522.69 µs` (**`1.016×`**) at `M = 512` uniform; `1763.33` vs `1782.78 µs` (**`1.011×`**) at `M = 512` Zipf. Eliminates the `[max_padded, 2*I]` BF16 intermediate scratch buffer and 1 kernel launch per layer. |
| **Gate C** | `NVFP4_PLANES` `W4A4` grouped Pass 1 (`256 × 512×2048`) | Retained **`(C2) DirectNvfp4Epilogue`** default for calibrated static mid scales (`fixed_mid_global_scale > 0.0f`); kept **`(C1) Bf16Intermediate`** strictly for uncalibrated dynamic (`fixed_mid_global_scale == 0.0f`) execution | `(C2)` beats `(C1)` across all grouped prefill points (reaching **`76.5%`** of the GDDR7 streaming ceiling): `1399.8` vs `1444.8 µs` (**`1.032×`**) at `M = 256` uniform, `1401.9` vs `1450.0 µs` (**`1.034×`**) at `M = 512` uniform, `1224.7` vs `1260.5 µs` (**`1.029×`**) at `M = 256` Zipf, and `1402.9` vs `1449.0 µs` (**`1.033×`**) at `M = 512` Zipf, mirroring Phase 10's `nvfp4_gate_up_epilogue.cu` static/dynamic split. |
| **Gate D** | Batch/per-expert dispatch strategy (`M = 1..512`, uniform & Zipf, both geometries) | Eliminated **`(D3)` adaptive `BM = 32`** (locked fixed `BM = 64`); locked geometry-invariant 3-band `MoeDispatchMode` keyed by `avg_me = (M * top_k) / E` and `M_e_switch = 17` | Fixed `BM = 64` strictly beats `BM = 32` by **`4.5%–8.3%`**. 3-band dispatch: **`TileOnly`** (`avg_me < 4`) wins `26/26` low-load cells; **`HybridSplit`** (`4 ≤ avg_me < 16`, `SmallOnly W4A16 + LargeOnly Grouped BM = 64` at `M_e ≥ 17`) beats pure `W4A16` by **`5.8%–18.7%`** and pure grouped by **`0.7%–9.3%`** on Zipf; **`GroupedOnly`** (`avg_me ≥ 16`) beats hybrid by **`6.9%–11.2%`** while saving `~70–95 MiB` of tile scratch at `M = 512`. |
| **Gate E** | Narrow-`M` MoE router (`M = 1..16`, `L2Flush = 64 MiB`) | Retained **`(E1) cuBLASLt BF16 + top-K`**; **pruned `(E2) moe_router_fused_narrow_bf16`** | `(E1)` wins across ALL `M = 1..16` by **`1.25×–4.30×`**: `16.4–17.4 µs` vs `20.5–41.0 µs` on `128×2816` (`PreNormScaledSoftmax`) and `13.3–14.3 µs` vs `36.5–57.3 µs` on `256×2048` (`SoftmaxTopK`). |

## Phase 15 Empirical Silicon Gates (Gates A–E, `i5-13400F` + `rtx5060ti_16g`, `AVX2` / `AVX2+VNNI`)

Every microarchitectural, scheduling, activation, and GPU↔CPU overlap choice in pure-CPU **`libwarp_kernels_cpu.a`** (`ExpertPool` + POD-isolated `moe_kernels_avx2.cpp` / `moe_kernels_avx2_vnni.cpp`) and Phase 14's `ev_cold_worklist_ready` overlap seam was gated empirically on `Intel Core i5-13400F` (`(6 - 1) P + 4 E` = 9 workers + host `drain`, `20 MiB` LLC, DDR4-3200 `46.3–47.1 GB/s`, `LlcFlush = 44 MiB`) and `RTX 5060 Ti` (`sm_120`, `L2Flush = 64 MiB`, `throttled == false`, `Release`). All losing A/B branches (`-1,521` lines net) were pruned before locking `benchmarks/baselines/rtx5060ti_16g/l1_moe_cpu.json`:

| Gate | Component | Winning Decision | Measured Evidence & Rationale |
| :---: | :--- | :--- | :--- |
| **Gate A1** | Hybrid `6P + 4E` work partitioning (`DynamicSteal` vs `StaticSplit`) | Locked **`DynamicSteal`** (`alignas(128)` atomic tile cursor); **pruned `StaticSplit`** | Eliminates E-core tail straggling across `1..8` cold experts: **`+16.7%`** (`175.1` vs `210.2 µs`, `cold=1, NT=4`), **`+12.5%`** (`cold=2, NT=4`), **`+13.8%`** (`cold=4, NT=4`), and **`+19.8%`** (`110.8` vs `138.1 µs`, `65.2%` vs `52.3%` DDR BW, `cold=8, NT=4`), with `2–3×` tighter IQR. |
| **Gate A2** | `ExpertPool` worker wait/sleep policy (`30` back-to-back layers + `250 ms` idle check) | Locked unified **`SpinThenFutex` (`200 µs` bounded `_mm_pause()` spin + `begin_step()` / instant `quiesce()` futex park)** | Beats `PureFutex` (`174.20 µs` p50, **`175.11 µs` p95**, `0.53 µs` IQR, `82.9% DDR BW` vs `177.50 / 179.45 µs`, `81.4% DDR BW`), avoids `SpinThenFutex(50 µs)`'s `282.7 µs` p95 wakeup spike, and preserves **`~0.10%` idle CPU** (zero busy-spin leak under Pipeline B `P0-Ultra < 2 ms` / soak). |
| **Gate B** | `INT4_SYM_G32` (`704×2816`, `tile_n64_k32`, `stride = 352 B`) row/token blocking & prefetch (`iters = 60`) | Locked **`MR = 8` + `Direct` (`nt1`/`nt2`/`nt4`/`nt8`) + `_MM_HINT_T0`**; **pruned `Mr4`, `Strip2`, `Strip4`, `None`, `Nta`** | `#1` overall on `AVX2+VNNI` (`gm = 132.53 µs`: `113.3 / 130.7 / 157.2 µs` at `NT = 1 / 4 / 8`, beating `Nta` by `~6–10 µs` and `None` by `~3 µs`) while exploiting `tile_n64_k32` to decode 8 contiguous `F16` scales per `_mm_loadu_si128` + `F16C` `_mm256_cvtph_ps`. |
| **Gate C** | `NVFP4_PLANES` (`512×2048`, `128×4` atoms, `+12` bias-shifted `vpshufb`) activation quant, blocking & prefetch (`iters = 60`) | Locked **`G16` + `Strip4` (`NR ≤ 4` K-tile sub-strips) + `_MM_HINT_T0`**; **pruned `G32`, `G64`, `PackedXmm`, `Strip2`, `None`, `Nta`** | `#1` overall on `AVX2+VNNI` (`gm = 93.94 µs`: `70.8 / 88.6 / 132.1 µs` at `NT = 1 / 4 / 8`, beating `G64` `94.87 µs`, `G32` `96.43 µs`, and `PackedXmm` `96.13 µs`), `#1` at `NT = 8` on `AVX2` (`144.9 µs`), and matches `NVFP4` `G16` weight blocks 1:1 for maximum accuracy headroom (`cosine > 0.9999`, `rel_l2 < 0.015`). |
| **Gate D** | Exact `GeGLU` (`gelu_pytorch_tanh`) & `SwiGLU` (zero `--use_fast_math`, zero `STB_WEAK`) | Locked **`SimdPoly` (`cpu_moe_activation_avx2`, 23.0–23.1 bit FP64 accuracy)** on `AVX2`/`AVX2+VNNI`; kept C `<math.h>` strictly for `SSE2` fallback | **`5.77×–13.50×`** faster isolated `GeGLU` (`189.2 → 14.0 µs` at `NT = 8`), **`4.18×–12.37×`** faster `SwiGLU` (`100.8 → 8.15 µs`), delivering **`+1.7%` to `+6.4%`** end-to-end `ExpertPool` speedup with `0` `STB_WEAK`/COMDAT. |
| **Gate E** | Overlapped GPU `moe_tile` ‖ CPU `ExpertPool` transfer path (`ev_cold_worklist_ready`, `L2Flush + LlcFlush`) | Locked **`Ovl_E2`** (overlapped via `ev_cold_worklist_ready` + direct pinned-host UVA zero-copy read in `moe_merge_gpu_cpu_f32_to_bf16`) | Overlapped execution beats best serial (`min(Ser_E1, Ser_E2)`) by **`+18.1%–+23.0%`** on `INT4 704×2816` (`70.3%` hot: `379.0 → 310.4 µs`, `+18.1%` at `NT = 1`, to `582.5 → 448.5 µs`, `+23.0%` at `NT = 8`) and **`+7.6%–+9.5%`** on `NVFP4 512×2048` (`40.2%` hot: `334.9 → 304.3 µs`, `+9.1%` at `NT = 1`; `352.5 → 325.7 µs`, `+7.6%` at `NT = 2`; to `664.0 → 601.2 µs`, `+9.5%` at `NT = 8`). `Ovl_E2` wins `6/8` configs over explicit H2D `Ovl_E1` (up to `-14.3 µs`) while eliminating `d_y_cpu_f32` VRAM staging and 1 H2D launch. |

### Locked `l1_moe_cpu.json` Baseline (`i5-13400F` DDR4-3200, `LlcFlush = 44 MiB`, `throttled == false`)

- **`AVX2+VNNI` `INT4_SYM_G32` (`704×2816`, `3.35 MB` payload):** `NT = 1 → 8`: **`113.9 / 117.4 / 127.3 / 148.3 µs/expert`** (`62.4% DDR BW` at `NT = 1`, **`6.14×`** per-token DRAM amortization at `NT = 8`; **`+10.4%`** faster than `AVX2` `163.7 µs` at `NT = 8`).
- **`AVX2+VNNI` `NVFP4_PLANES` (`512×2048`, `1.77 MB` payload):** `NT = 1 → 8`: **`70.4 / 70.7 / 86.3 / 131.8 µs/expert`** (`53.3% DDR BW` at `NT = 1`, **`4.28×`** per-token DRAM amortization at `NT = 8`; **`+7.0%`** faster than `AVX2` `141.0 µs` at `NT = 8`).
