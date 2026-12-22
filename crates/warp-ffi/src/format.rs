use std::ffi::{CString, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

use crate::error::{WarpError, check_status};
use crate::sys;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpFormatHeaderInfo {
    pub version: u32,
    pub arch_id: u32,
    pub section_count: u32,
    pub file_size: u64,
    pub header_crc32c: u32,
    pub header_sha256: [u8; 32],
}

pub struct WarpFormatFile {
    raw: NonNull<sys::warp_format_file_t>,
}

// SAFETY: `warp_format_file_t` wraps `warp::WarpFile`, whose header/index are immutable
// after open and whose reads use stateless `pread` with atomic direct-fd state.
unsafe impl Send for WarpFormatFile {}
unsafe impl Sync for WarpFormatFile {}

impl WarpFormatFile {
    pub fn open(path: &Path) -> Result<Self, WarpError> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "path contains NUL"))?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: `c_path` is a valid NUL-terminated string and `raw` is a valid out-pointer.
        let status = unsafe { sys::warp_format_open(c_path.as_ptr(), &mut raw) };
        check_status(status)?;
        let raw =
            NonNull::new(raw).ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INTERNAL))?;
        Ok(Self { raw })
    }

    pub fn header(&self) -> Result<WarpFormatHeaderInfo, WarpError> {
        let mut info = sys::warp_format_header_info_t::default();
        // SAFETY: `self.raw` is a live format handle and `info` has valid `struct_size`.
        let status = unsafe { sys::warp_format_header(self.raw.as_ptr(), &mut info) };
        check_status(status)?;
        Ok(WarpFormatHeaderInfo {
            version: info.version,
            arch_id: info.arch_id,
            section_count: info.section_count,
            file_size: info.file_size,
            header_crc32c: info.header_crc32c,
            header_sha256: info.header_sha256,
        })
    }

    pub fn section_size(&self, name: &str) -> Result<u64, WarpError> {
        let c_name = CString::new(name).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "section name contains NUL")
        })?;
        let mut bytes = 0u64;
        // SAFETY: `self.raw` is live, `c_name` is NUL-terminated, and `bytes` is valid.
        let status = unsafe {
            sys::warp_format_section_size(self.raw.as_ptr(), c_name.as_ptr(), &mut bytes)
        };
        check_status(status)?;
        Ok(bytes)
    }

    pub fn read_section(&self, name: &str) -> Result<Vec<u8>, WarpError> {
        let c_name = CString::new(name).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "section name contains NUL")
        })?;
        let mut size = 0u64;
        // SAFETY: `self.raw` is live, `c_name` is NUL-terminated, and `size` is valid.
        let status =
            unsafe { sys::warp_format_section_size(self.raw.as_ptr(), c_name.as_ptr(), &mut size) };
        check_status(status)?;
        if size == 0 {
            return Ok(Vec::new());
        }

        let capacity = usize::try_from(size).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_OUT_OF_MEMORY,
                "section exceeds addressable RAM",
            )
        })?;
        let mut buf = vec![0u8; capacity];
        let mut read_bytes = 0u64;
        // SAFETY: `buf` has `capacity == size` writable bytes.
        let status = unsafe {
            sys::warp_format_read_section(
                self.raw.as_ptr(),
                c_name.as_ptr(),
                buf.as_mut_ptr().cast::<c_void>(),
                size,
                &mut read_bytes,
            )
        };
        check_status(status)?;
        buf.truncate(usize::try_from(read_bytes).unwrap_or(capacity));
        Ok(buf)
    }

    pub fn read_section_text(&self, name: &str) -> Result<String, WarpError> {
        let bytes = self.read_section(name)?;
        String::from_utf8(bytes).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("section `{name}` is not UTF-8: {err}"),
            )
        })
    }
}

impl Drop for WarpFormatFile {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was allocated by `warp_format_open` and is closed once here.
        unsafe { sys::warp_format_close(self.raw.as_ptr()) };
    }
}
