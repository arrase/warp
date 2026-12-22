#ifndef WARP_INTERNAL_WARP_FORMAT_C_H
#define WARP_INTERNAL_WARP_FORMAT_C_H

#include "warp.h"

#include <stdint.h>

#ifdef __cplusplus
#define WARP_FMT_NOEXCEPT noexcept
extern "C" {
#else
#define WARP_FMT_NOEXCEPT
#endif

typedef struct warp_format_file_t warp_format_file_t;

typedef struct warp_format_header_info_t {
    uint32_t struct_size;
    uint32_t version;
    uint32_t arch_id;
    uint32_t section_count;
    uint64_t file_size;
    uint32_t header_crc32c;
    uint32_t reserved;
    uint8_t header_sha256[32];
} warp_format_header_info_t;

warp_status_t warp_format_open(const char* path, warp_format_file_t** out_file) WARP_FMT_NOEXCEPT;

void warp_format_close(warp_format_file_t* file) WARP_FMT_NOEXCEPT;

warp_status_t warp_format_header(const warp_format_file_t* file,
                                 warp_format_header_info_t* out_info) WARP_FMT_NOEXCEPT;

warp_status_t warp_format_section_size(const warp_format_file_t* file, const char* name,
                                       uint64_t* out_bytes) WARP_FMT_NOEXCEPT;

warp_status_t warp_format_read_section(const warp_format_file_t* file, const char* name,
                                       void* out_buf, uint64_t buf_capacity,
                                       uint64_t* out_bytes) WARP_FMT_NOEXCEPT;

#undef WARP_FMT_NOEXCEPT

#ifdef __cplusplus
}
#endif

#endif /* WARP_INTERNAL_WARP_FORMAT_C_H */
