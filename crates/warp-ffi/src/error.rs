use std::ffi::CStr;

use crate::sys;

pub fn status_message(status: sys::warp_status_t) -> &'static str {
    // SAFETY: warp_status_message always returns a static NUL-terminated ASCII literal.
    let ptr = unsafe { sys::warp_status_message(status) };
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("warp_status_message returned non-UTF-8")
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct WarpError {
    status: sys::warp_status_t,
    message: String,
}

impl WarpError {
    pub fn from_status(status: sys::warp_status_t) -> Self {
        Self {
            status,
            message: status_message(status).to_owned(),
        }
    }

    pub fn with_detail(status: sys::warp_status_t, detail: impl Into<String>) -> Self {
        Self {
            status,
            message: format!("{}: {}", status_message(status), detail.into()),
        }
    }

    pub fn status(&self) -> sys::warp_status_t {
        self.status
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn is_capacity_refused(&self) -> bool {
        self.status == sys::WARP_REFUSED_CAPACITY
    }

    pub fn is_not_found(&self) -> bool {
        self.status == sys::WARP_ERR_NOT_FOUND
    }

    pub fn is_invalid_arg(&self) -> bool {
        self.status == sys::WARP_ERR_INVALID_ARG
    }

    pub fn is_grammar_error(&self) -> bool {
        self.status == sys::WARP_ERR_GRAMMAR
    }
}

pub(crate) fn check_status(status: sys::warp_status_t) -> Result<(), WarpError> {
    if status == sys::WARP_OK {
        Ok(())
    } else {
        Err(WarpError::from_status(status))
    }
}
