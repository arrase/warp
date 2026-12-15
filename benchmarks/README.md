# WarpInfer Benchmarks

Versioned `bench_result.v1.json` artifacts for non-regression gating and hardware speed-of-light references, organized per normalized `gpu_slug` (for example `rtx5060ti_16g`).

## Directory Structure

```text
benchmarks/
├── README.md
├── baselines/<gpu_slug>/      # Code-dependent non-regression gates
│   ├── l1_prober.json         # warp-bench --level l1 --suite prober
│   └── l1_io.json             # warp-bench --level l1 --suite io --file <model.warp>
└── reference/<gpu_slug>/      # Code-independent hardware/driver references
    └── l1_gemm_ref.json       # warp-bench --level l1 --suite gemm_ref --file <model.warp>
```

### `baselines/<gpu_slug>/` (Code-Dependent Gates)

Stores results for suites whose performance depends directly on WarpInfer code (`l1_prober`, `l1_io`, and future L1/L2/L3 kernel and engine suites).

- Always re-run during verification and compared with `tools/bench/bench_diff.py --strict`.
- Regression gating is noise-aware: a case fails only when its regression exceeds both the base threshold (3% for L1, 5% for L2/L3) and the combined relative IQR noise floor `(base.iqr + cur.iqr) / (2 * base_stat)`.
- SLA limits and VRAM growth thresholds remain unconditional.

### `reference/<gpu_slug>/` (Hardware / Driver Reference)

Stores `l1_gemm_ref.json`: autotuned cuBLASLt latency, MBU%, and MFU% across `BF16`, `FP8` (per-tensor), `MXFP8` (`VEC32_UE8M0`), and `NVFP4` (`VEC16_UE4M3`) for every unique 2D `(N, K)` weight shape extracted from a `.warp` file's `dense` and `embeddings` sections across `M ∈ {1, 2, 4, 8, 16, 32, 64, 512, 4096}`.

- Independent of WarpInfer kernel code — custom GEMM kernels are compared against this reference (`AGENTS.md` §3: no custom GEMM kernel merges unless it beats `l1_gemm_ref.json` for the same shape and precision or provides a fusion `cuBLASLt` cannot express).
- Automatically **skipped** by `bench_suite.py` whenever the existing file matches the active `gpu_slug`, `cuda_version`, `driver_version`, and `.warp` `model_id`.
- Regenerate only when the GPU SKU, CUDA toolkit, NVIDIA driver, or target model changes.

## Commands

Build in **Release** mode first (`bench_diff.py` rejects non-`Release` results):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
```

### Check Against Baselines (Skips Matching `gemm_ref`)

```bash
(cd tools/bench && uv run bench_suite.py check --warp-file ../../.warpinfer_golden/gemma4:12b-it-qat.warp)
```

Omit `--warp-file` to run only `l1_prober`.

### Regenerate Baselines and Stale References

```bash
(cd tools/bench && uv run bench_suite.py update --warp-file ../../.warpinfer_golden/gemma4:12b-it-qat.warp)
```

### Direct Tool Invocations

```bash
./build/warp-bench --level l1 --suite prober --output /tmp/l1_prober.json
./build/warp-bench --level l1 --suite io --file .warpinfer_golden/gemma4:12b-it-qat.warp --output /tmp/l1_io.json
./build/warp-bench --level l1 --suite gemm_ref --file .warpinfer_golden/gemma4:12b-it-qat.warp --output /tmp/l1_gemm_ref.json

(cd tools/bench && uv run bench_diff.py --strict ../../benchmarks/baselines/<gpu_slug>/l1_prober.json /tmp/l1_prober.json)
```

## Recording Requirements (Spec §8.3)

- **Release builds only:** `build_type` must be `"Release"`.
- **Unthrottled runs only:** `throttled` must be `false` (`clocks_event_reasons & 0xE8 == 0`). `bench_suite.py update` refuses to write any JSON file if any suite reports `throttled == true` — let the GPU cool down or stop competing GPU workloads before retrying.
- **Version control:** commit updated files under `benchmarks/baselines/<gpu_slug>/` when intentional performance changes land, and commit `benchmarks/reference/<gpu_slug>/l1_gemm_ref.json` whenever the GPU, CUDA version, driver version, or reference model changes.

## Recorded `rtx5060ti_16g` Snapshot

Recorded on NVIDIA GeForce RTX 5060 Ti 16 GB (36 SMs, 448 GB/s GDDR7 theoretical, PCIe Gen4 x8), Intel Core i5-13400F (6P+4E, 20 MiB L3, 9 workers, DDR4-3200), NVMe MSI M460 (3.55 GB/s raw `O_DIRECT`), CUDA 13.1, Driver `595.112.07`, Linux 7.0 (`throttled == false`, `Release`):

- **`l1_prober.json`:** `prober_run_latency` `p50 = 30.97 ms` (`p95 = 32.05 ms`, SLA `< 150 ms`); read-only `gddr7_bw_gbs = 422.8 GB/s` (`94.4%` of theoretical); sustained `sm_clock_mhz = 2807–2823 MHz` (`sm_clock_rated_mhz = 2602 MHz`, `nvml_max_sm_clock_mhz = 3090 MHz`); measured Tensor Core ceilings `bf16 ~51.8 TFLOPS`, `int8 ~207.0 TOPS`, `fp8 ~207.0 TFLOPS`, `nvfp4 ~414.0 TFLOPS`; `ddr_bw_gbs = 46.1–47.7 GB/s`; `pcie_h2d_gbs ~12.99 GB/s`; `pcie_d2h_gbs ~13.95–14.06 GB/s`.
- **`l1_io.json` (`512 MiB` slice of `gemma4:12b-it-qat.warp`, overlapped `32 MiB` `pin_range`):** `io_warp_open_latency` `p50 = 0.026 ms` (`p95 = 0.027 ms`, SLA `< 0.1 ms`); `io_odirect_post_register_bw` `p50 = 3.41 GB/s` (`96%` of NVMe ceiling); `io_odirect_pre_register_bw` `p50 = 2.27 GB/s`; `io_pread_post_register_bw` `p50 = 3.30 GB/s`; `io_post_vs_pre_register_speedup` `p50 = 1.50×`; `io_vram_stream_bw` `p50 = 3.34 GB/s`.
- **`l1_gemm_ref.json` (`gemma4:12b-it-qat`, 7 unique shapes × 9 `M` values × 4 precisions = 252 cases, 16-candidate autotune, `L2Flush` active):**
  - `BF16`: `[30720, 3840]` `M=1` `0.582 ms` (`96.0% MBU`), `M=4096` `19.21 ms` (`97.1% MFU`); `lm_head [262144, 3840]` `M=1` `4.769 ms` (`99.9% MBU`).
  - `FP8` (per-tensor): `[30720, 3840]` `M=1` `0.301 ms` (`92.7% MBU`), `M=32` `0.315 ms` (`90.0% MBU`), `M=4096` `5.141 ms` (`90.8% MFU`, `~188 TFLOPS`; `193.0 TFLOPS` / `93.2% MFU` at `[8192, 8192]`); `lm_head M=1` `2.463 ms` (`96.7% MBU`).
  - `MXFP8` (`VEC32_UE8M0`): `[30720, 3840]` `M=1` `0.313 ms` (`91.9% MBU`), `M=4096` `5.666 ms` (`82.4% MFU`, `~182.4 TFLOPS` at `[8192, 8192]`); `lm_head M=1` `2.536 ms` (`96.9% MBU`, saving `~2.23 ms/token` vs BF16).
  - `NVFP4` (`VEC16_UE4M3`): `[30720, 3840]` `M=1` `0.172 ms` (`91.3% MBU`), `M=4096` `2.860 ms` (`81.6% MFU`, `~338 TFLOPS`; `360.3 TFLOPS` / `87.0% MFU` at `[8192, 8192]`); `lm_head M=1` `1.403 ms` (`95.5% MBU`).
