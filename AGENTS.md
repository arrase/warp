# WarpInfer — Agent Guidelines

## 1. Project Overview & Source of Truth

WarpInfer is a Linux x86-64 inference engine targeting NVIDIA Blackwell (`sm_120`, CUDA 13.1), built with a C++20/CUDA core and a Rust host layer.

- **Authoritative specification:** [docs/design/warpinfer_mvp_v1_spec.md](docs/design/warpinfer_mvp_v1_spec.md)
- **Sprint roadmap:** [docs/phases/00_roadmap_index.md](docs/phases/00_roadmap_index.md)

Follow KISS and YAGNI strictly: implement only what the active sprint specifies and do not scaffold speculative code or empty directories for later sprints.

---

## 2. Third-Party Dependencies Policy

**Do not reinvent the wheel.** Whenever a problem is not part of WarpInfer's core custom compute/runtime differentiation, prefer mature, well-tested, actively maintained third-party libraries over hand-rolled implementations.

### Binding Architectural Exceptions (From the MVP Spec)

Do **not** pull third-party libraries where the specification explicitly forbids them.
