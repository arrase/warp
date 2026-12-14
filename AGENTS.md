# WarpInfer — Agent Guidelines

## 1. Project Overview & Source of Truth

WarpInfer is a Linux x86-64 inference engine targeting NVIDIA Blackwell (`sm_120`, CUDA 13.1), built with a C++20/CUDA core and a Rust host layer.

- **Authoritative specification:** [docs/desing/warpinfer_mvp_v1_spec.md](docs/desing/warpinfer_mvp_v1_spec.md)
- **Sprint roadmap:** [docs/fases/00_roadmap_index.md](docs/fases/00_roadmap_index.md)

Follow KISS and YAGNI strictly: implement only what the active sprint specifies and do not scaffold speculative code or empty directories for later sprints.

---

## 2. Project Language Policy

- **Project language is English:** all source code, headers, identifiers, comments, docstrings, unit/integration tests, CLI flags and output, error messages, logs, build scripts (`CMakeLists.txt`, shell/Python scripts, `pyproject.toml`, `Cargo.toml`), `README.md`, and git commit messages **must be written in English**.
- **Documentation exception:** the design specification and phase documents under `docs/` are maintained in **Spanish**. Keep edits inside `docs/` in Spanish to stay consistent with the existing documentation.

---

## 3. Third-Party Dependencies Policy

**Do not reinvent the wheel.** Whenever a problem is not part of WarpInfer's core custom compute/runtime differentiation, prefer mature, well-tested, actively maintained third-party libraries over hand-rolled implementations.

### Binding Architectural Exceptions (From the MVP Spec)

Do **not** pull third-party libraries where the specification explicitly forbids them.
