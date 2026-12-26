use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

use crate::engine::{PreparedModelConfig, WarpModelConfig};
use crate::error::{WarpError, check_status};
use crate::sys;

/// Inspects a `.warp` file or Safetensors model directory on the CPU (< 1 ms, zero GPU wake-up).
pub fn inspect_model_spec(path: &Path) -> Result<sys::warp_feasibility_model_spec_t, WarpError> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "path contains NUL"))?;
    let mut out = sys::warp_feasibility_model_spec_t::default();
    // SAFETY: `c_path` is a valid NUL-terminated string and `out` has valid `struct_size`.
    let status = unsafe { sys::warp_feasibility_inspect_path(c_path.as_ptr(), &mut out) };
    check_status(status)?;
    Ok(out)
}

/// Translates a `warp_prober_result_t` into an empty-engine CPU feasibility budget.
pub fn budget_from_prober(
    prober: &sys::warp_prober_result_t,
) -> Result<sys::warp_feasibility_budget_t, WarpError> {
    let mut out = sys::warp_feasibility_budget_t::default();
    // SAFETY: `prober` and `out` are initialized C-ABI structs with valid `struct_size`.
    let status = unsafe { sys::warp_feasibility_budget_from_prober(prober, &mut out) };
    check_status(status)?;
    Ok(out)
}

/// Evaluates model feasibility and memory footprint on the CPU without allocating GPU memory.
pub fn evaluate_feasibility(
    spec: &sys::warp_feasibility_model_spec_t,
    budget: &sys::warp_feasibility_budget_t,
    req_cfg: Option<&WarpModelConfig>,
) -> Result<sys::warp_feasibility_t, WarpError> {
    let prepared = match req_cfg {
        Some(cfg) => Some(PreparedModelConfig::new(cfg)?),
        None => None,
    };
    let raw_cfg = prepared.as_ref().map(PreparedModelConfig::to_raw);
    let raw_cfg_ptr = raw_cfg.as_ref().map_or(ptr::null(), ptr::from_ref);
    let mut out = sys::warp_feasibility_t::default();
    // SAFETY: `spec`, `budget`, optional `raw_cfg` (backed by `prepared`), and `out` remain live
    // for the full duration of `warp_feasibility_evaluate`.
    let status = unsafe { sys::warp_feasibility_evaluate(spec, budget, raw_cfg_ptr, &mut out) };
    check_status(status)?;
    Ok(out)
}
