# Warp — Agent Guidelines

## 1. Project Overview & Source of Truth

Warp is an inference engine built with a C++20/CUDA core and a Rust host layer.

- **Authoritative specification:** [docs/design/warp_mvp_v1_spec.md](docs/design/warp_mvp_v1_spec.md)
- **Sprint roadmap:** [docs/phases/00_roadmap_index.md](docs/phases/00_roadmap_index.md)

Follow KISS and YAGNI strictly: implement only what the active sprint specifies and do not scaffold speculative code or empty directories for later sprints.

---

## 2. Target Scope & Hardware-Verified Extensibility

- **Strict target scope:** Warp exclusively targets **Linux x86-64** and **NVIDIA Blackwell (`sm_120`, CUDA 13.1+)**. Do not add support for other operating systems, CPU architectures, or non-`sm_120` GPU architectures.
- **Test-backed hardware code only:** Only implement hardware-specific code paths (e.g., CPU SIMD tiers, GPU features) that can be directly verified on real hardware. Do **not** ship untested ISA paths or speculative hardware backends.
- **Cleanly organized for future growth:** Keep interfaces, dispatch seams, and module boundaries clean and well-structured so the codebase can be easily extended in the future (e.g., additional CPU ISAs, model families, or contributor extensions) without premature abstractions or architectural lock-in.

---

## 3. Do Not Reinvent the Wheel & Reference Proven Implementations

- **Third-party libraries first:** Whenever a problem is not part of Warp's core custom compute/runtime differentiation, prefer mature, well-tested, actively maintained third-party libraries over hand-rolled implementations.
- **Learn from proven open-source implementations:** While Warp introduces novel ideas, many underlying components have already been solved successfully in established projects. Before building custom implementations from scratch, study and use proven reference implementations (respecting licenses) so our own code avoids known pitfalls and is robust from day one.

### Binding Architectural Exceptions (From the MVP Spec)

Do **not** pull third-party libraries where the specification explicitly forbids them.

### cuBLASLt Reference Gate for Custom GEMM Kernels

No custom GEMM kernel is merged unless it beats, in `warp-bench`, the `cuBLASLt` reference for the same shape and precision (`benchmarks/reference/<gpu_slug>/l1_gemm_ref.json`), or it provides a fusion `cuBLASLt` cannot express, documented with measurements in the PR.

---

## 4. Static Analysis Gate (SonarQube & CodeQL)

Every pull request and `main` merge must finish with **zero open SonarQube issues, zero unreviewed Security Hotspots, and zero open CodeQL alerts**.

- **Let deterministic scanners do the analysis:** Do **not** spend agent or review-subagent effort manually simulating or pre-auditing SonarQube/CodeQL style or complexity rules ahead of time. Push, let the deterministic CI, SonarQube Cloud, and CodeQL scanners report actual findings, and then fix what they flag.
- **Resolve every finding explicitly:** Never leave findings open just because the Quality Gate is green. Fix every actionable issue in code (keeping edits minimal and KISS); close a finding as `falsepositive` (with a concise technical justification) only when strictly required by an external ABI/API or architectural contract (e.g., ISO C99 FFI headers, CUDA `void*` device pointers, intentional immortal driver singletons, or logical mutators behind smart pointers).
- **Expect multiple iterations:** Refactoring for SonarQube frequently surfaces secondary findings on the next scan (e.g., Rule of Zero/Five, encapsulation, casts, `if` init-statements, nesting, cognitive complexity). After every push, wait for CI, SonarQube Cloud, and CodeQL to complete, re-query every open issue/hotspot/alert, and iterate until the count reaches **0**.
- **Re-verify `main` after merge:** After merging a PR, wait for the `main` workflows to finish and re-check both SonarQube (`branch="main"`) and CodeQL (`refs/heads/main`) so no issue or alert remains open on the default branch.

---

## 5. Mandatory Phase Verification Contract

Every pending sprint phase (`docs/phases/04_*.md`–`27_*.md`; Phases 01–03 were closed before this contract existed) must satisfy both its phase-specific verification section and the baseline contract below before being marked complete:

- **Strict `tests/cpu/` vs `tests/gpu/` separation:** Control logic, offset/alignment arithmetic, state machines, and deterministic fault/OOM injection belong in `tests/cpu/` using deterministic doubles (following `tests/cpu/fake_cublaslt.c` / `tests/cpu/fake_nvml.c` or injectable ops tables). Real `sm_120` / CUDA 13.1 silicon execution, VRAM pressure, hardware faults, and numerical accuracy belong in `tests/gpu/`.
- **Independent clean-room oracles:** Never generate expected values by running the newly written implementation and freezing its output. Validate numerical outputs and packed layouts against independent FP64/FP32 references packaged via `tools/golden/` and verified with `src/golden/` (and its Rust mirror `warp-golden` from Phase 17 onward).
- **Sentinel pre-fill (anti-zeroing):** Initialize every kernel or copy output buffer with a known non-zero sentinel garbage pattern before executing the operation under test so partial writes, skipped tails, or no-op launches cannot silently pass as zeros.
- **Mandatory red control / negative tests:** Every phase must include at least one negative test (following the `tests/gpu/red_control.cu` positive-control pattern) that injects a real invariant violation and verifies that the implementation or sanitizer catches it deterministically.
- **Zero relaxation and zero silent fallbacks:** Never loosen numerical tolerances, swallow CUDA/FFI error codes, or add unspecified CPU/alternative fallback paths (e.g., silent `cudaMalloc` fallback) to force a green test.
- **Targeted mutation check:** Before closing a phase, verify (and briefly report) that at least one intentional mutation in the critical path causes the new tests to fail, then revert the mutation before final verification.
- **Build & sanitizer RAM hygiene (`32 GiB` host):** Always cap parallel compilation jobs to `-j 4` (`cmake --build <dir> -j 4`, `ninja -C <dir> -j 4`, `cargo build -j 4`), never launch concurrent `cmake`/`nvcc`/`cargo` builds or `compute-sanitizer` runs (including across parallel subagents), and wrap `compute-sanitizer --tool racecheck` inside a cgroup v2 cap (`systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=2G`) with targeted small-grid `--gtest_filter` slices to prevent Linux OOM kills.
- **Mandatory exit gates:**
  - Full `ctest` suite (CPU + GPU on `sm_120`; `ctest -L cpu` + ASan/UBSan/LSan on headless CI).
  - **Host CPU ThreadSanitizer (`TSan`, `-fsanitize=thread`):** dedicated TSan build/pass (separate from ASan/LSan) over all multi-threaded and lock-free C++ host test targets (`SpscEventRing`, `EventFdNotifier`, `ControlChannel`, pools, scheduler/worker threads, CPU MoE `ExpertPool`, `io_uring`/caches) with `0` data races and a positive TSan red-control test verifying instrumentation is active (Phase 09 onward).
  - `tools/check_cu_includes.sh` and `tools/run_sanitizer.sh` (`compute-sanitizer --tool memcheck --padding 65536` with positive `red_control` checks).
  - Direct `compute-sanitizer` passes (`--tool memcheck` and `--tool initcheck`, plus `--tool racecheck` and `--tool synccheck` whenever the phase introduces or modifies kernels using synchronization, shared memory, or PDL) on clean GPU test binaries. **Important `racecheck`/`synccheck` rule:** never run unfiltered `--tool racecheck` across multi-layer end-to-end tests that call NVIDIA `cuBLASLt` GEMMs (instrumenting internal `cuBLASLt` kernels across hundreds of layers can consume `>40 GiB` RAM/swap and take hours). Always filter to Warp's own kernels via `--kernel-name kns=<prefix>` (e.g. `--kernel-name kns=vit_ --kernel-name kns=fa2_nonpaged`), and run heavy shared-memory kernels like `fa2_nonpaged` either under a targeted `--gtest_filter` or on their dedicated single-kernel unit test.
  - Clean `.clang-format` and `.clang-tidy` checks.
  - For every Rust crate touched by the phase (Phase 09 onward): `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo fmt --check`.
  - `uv run --project tools bench-diff` (`tools/bench/src/warp_bench/bench_diff.py`) non-regression verification whenever the phase touches memory, I/O, or hot compute kernels, alongside the Static Analysis Gate in `§4`.

---

## 6. Modularity, Visibility & Anti-Bloat Discipline

- **Bounded translation units & test files:** Split along cohesive responsibility seams instead of appending monolithically.
- **Strict header visibility:** Keep `include/warp.h` as the sole public C99 ABI header under `include/`. Place internal engine C++/CUDA headers in `src/internal/warp/` (keeping module-private details inside `src/<module>/`), and keep benchmark and golden harness headers isolated in `src/bench/` and `src/golden/`.
- **Zero anticipatory scaffolding:** Never add regions, abstractions, or hooks for later milestones (e.g., Phases 10–27) inside earlier sprints before the sprint that actually exercises them on real hardware.
- **No `.warp` format duplication in Rust:** When the Rust host enters (Phases 09/24/25), delegate `.warp` header/`meta` inspection (`< 1 ms`, CPU-only, zero GPU wake-up) and per-section `SHA-256` verification (OpenSSL hardware-accelerated + `O_DIRECT`/`FADV_DONTNEED`, zero page-cache pollution during concurrent inference) to the existing CPU-only `libwarp_format.a` layer rather than re-implementing `.warp` parsing in Rust.
