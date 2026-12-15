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

- Independent of WarpInfer kernel code — custom GEMM kernels are compared against this reference.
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
