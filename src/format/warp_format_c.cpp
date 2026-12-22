#include "warp/warp_format_c.h"

#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>

struct warp_format_file_t {
    warp::WarpFile file;
};

namespace {

static_assert(std::is_standard_layout_v<warp_format_header_info_t>);
static_assert(std::is_trivially_copyable_v<warp_format_header_info_t>);
static_assert(sizeof(warp_format_header_info_t) == 64U);
static_assert(offsetof(warp_format_header_info_t, struct_size) == 0U);
static_assert(offsetof(warp_format_header_info_t, version) == 4U);
static_assert(offsetof(warp_format_header_info_t, arch_id) == 8U);
static_assert(offsetof(warp_format_header_info_t, section_count) == 12U);
static_assert(offsetof(warp_format_header_info_t, file_size) == 16U);
static_assert(offsetof(warp_format_header_info_t, header_crc32c) == 24U);
static_assert(offsetof(warp_format_header_info_t, reserved) == 28U);
static_assert(offsetof(warp_format_header_info_t, header_sha256) == 32U);

template <typename Fn> [[nodiscard]] warp_status_t format_ffi_guard(Fn&& fn) noexcept {
    try {
        return std::forward<Fn>(fn)();
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }
}

[[nodiscard]] warp_status_t classify_open_error(std::string_view err) noexcept {
    if (err.starts_with("failed to ") || err.starts_with(".warp path is not a regular file")) {
        return WARP_ERR_IO;
    }
    return WARP_ERR_FORMAT;
}

[[nodiscard]] warp_status_t read_section_impl(const warp_format_file_t* file, const char* name,
                                              std::byte* out_buf, uint64_t buf_capacity,
                                              uint64_t* out_bytes) {
    if (out_bytes != nullptr) {
        *out_bytes = 0ULL;
    }
    if (file == nullptr || name == nullptr || name[0] == '\0' || out_bytes == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const warp::SectionEntry* sec = file->file.find_section(name);
    if (sec == nullptr) {
        return WARP_ERR_NOT_FOUND;
    }
    if (sec->size == 0ULL) {
        *out_bytes = 0ULL;
        return WARP_OK;
    }
    if (out_buf == nullptr || buf_capacity < sec->size) {
        return WARP_ERR_INVALID_ARG;
    }

    const warp::Result<warp::WarpReadStats> read_res = file->file.read_chunk_into(
        sec->offset, sec->size, out_buf, warp::WarpReadMode::BufferedOnly);
    if (!read_res.ok()) {
        return WARP_ERR_IO;
    }
    *out_bytes = read_res.value->bytes_read;
    return WARP_OK;
}

} // namespace

extern "C" {

warp_status_t warp_format_open(const char* path, warp_format_file_t** out_file) noexcept {
    return format_ffi_guard([path, out_file] {
        if (out_file == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_file = nullptr;
        if (path == nullptr || path[0] == '\0') {
            return WARP_ERR_INVALID_ARG;
        }

        warp::Result<warp::WarpFile> opened = warp::WarpFile::open(std::filesystem::path(path));
        if (!opened.ok()) {
            return classify_open_error(opened.error);
        }

        auto handle = std::make_unique<warp_format_file_t>(
            warp_format_file_t{.file = std::move(*opened.value)});
        *out_file = handle.release();
        return WARP_OK;
    });
}

void warp_format_close(warp_format_file_t* file) noexcept {
    std::unique_ptr<warp_format_file_t> owned(file);
    owned.reset();
}

warp_status_t warp_format_header(const warp_format_file_t* file,
                                 warp_format_header_info_t* out_info) noexcept {
    return format_ffi_guard([file, out_info] {
        if (file == nullptr || out_info == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (out_info->struct_size != sizeof(warp_format_header_info_t)) {
            return WARP_ERR_STRUCT_SIZE;
        }

        const warp::FileHeader& hdr = file->file.header();
        out_info->version = hdr.version;
        out_info->arch_id = hdr.arch_id;
        out_info->section_count = hdr.section_count;
        out_info->file_size = hdr.file_size;
        out_info->header_crc32c = hdr.header_crc32c;
        out_info->reserved = 0U;
        std::memcpy(out_info->header_sha256, hdr.header_sha256.data(),
                    sizeof(out_info->header_sha256));
        return WARP_OK;
    });
}

warp_status_t warp_format_section_size(const warp_format_file_t* file, const char* name,
                                       uint64_t* out_bytes) noexcept {
    return format_ffi_guard([file, name, out_bytes] {
        if (out_bytes != nullptr) {
            *out_bytes = 0ULL;
        }
        if (file == nullptr || name == nullptr || name[0] == '\0' || out_bytes == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        const warp::SectionEntry* sec = file->file.find_section(name);
        if (sec == nullptr) {
            return WARP_ERR_NOT_FOUND;
        }
        *out_bytes = sec->size;
        return WARP_OK;
    });
}

warp_status_t warp_format_read_section(const warp_format_file_t* file, const char* name,
                                       void* out_buf, uint64_t buf_capacity,
                                       uint64_t* out_bytes) noexcept {
    return format_ffi_guard([file, name, out_buf, buf_capacity, out_bytes] {
        return read_section_impl(file, name, static_cast<std::byte*>(out_buf), buf_capacity,
                                 out_bytes);
    });
}

} // extern "C"
