# WarpInfer — Agent Guidelines

## 1. Project Overview & Source of Truth

WarpInfer is an inference engine built with a C++20/CUDA core and a Rust host layer.

- **Authoritative specification:** [docs/design/warpinfer_mvp_v1_spec.md](docs/design/warpinfer_mvp_v1_spec.md)
- **Sprint roadmap:** [docs/phases/00_roadmap_index.md](docs/phases/00_roadmap_index.md)

Follow KISS and YAGNI strictly: implement only what the active sprint specifies and do not scaffold speculative code or empty directories for later sprints.

---

## 2. Target Scope & Hardware-Verified Extensibility

- **Strict target scope:** WarpInfer exclusively targets **Linux x86-64** and **NVIDIA Blackwell (`sm_120`, CUDA 13.1+)**. Do not add support for other operating systems, CPU architectures, or non-`sm_120` GPU architectures.
- **Test-backed hardware code only:** Only implement hardware-specific code paths (e.g., CPU SIMD tiers, GPU features) that can be directly verified on real hardware. Do **not** ship untested ISA paths or speculative hardware backends.
- **Cleanly organized for future growth:** Keep interfaces, dispatch seams, and module boundaries clean and well-structured so the codebase can be easily extended in the future (e.g., additional CPU ISAs, model families, or contributor extensions) without premature abstractions or architectural lock-in.

---

## 3. Do Not Reinvent the Wheel & Reference Proven Implementations

- **Third-party libraries first:** Whenever a problem is not part of WarpInfer's core custom compute/runtime differentiation, prefer mature, well-tested, actively maintained third-party libraries over hand-rolled implementations.
- **Learn from proven open-source implementations:** While WarpInfer introduces novel ideas, many underlying components have already been solved successfully in established projects. Before building custom implementations from scratch, study and use proven reference implementations (respecting licenses) so our own code avoids known pitfalls and is robust from day one.

### Binding Architectural Exceptions (From the MVP Spec)

Do **not** pull third-party libraries where the specification explicitly forbids them.
