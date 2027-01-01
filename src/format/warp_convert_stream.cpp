#include "warp_convert_internal.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <limits>
#include <new>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

constexpr uint64_t kStreamChunkBytes = 1ULL * 1024ULL * 1024ULL;
constexpr uint64_t kTargetMxfp8ChunkBytes = 16ULL * 1024ULL * 1024ULL;

Result<bool> write_bytes_chunked(WarpWriter& writer, std::span<const std::byte> data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t len = std::min<size_t>(kStreamChunkBytes, data.size() - offset);
        if (auto res = writer.write_chunk(data.subspan(offset, len)); !res.ok()) {
            return res;
        }
        offset += len;
    }
    return Result<bool>::success(true);
}

Result<bool> validate_bf16_chunk_finite(std::span<const std::byte> chunk, std::string_view src_name,
                                        uint64_t elem_base) {
    if ((chunk.size() % sizeof(uint16_t)) != 0U) {
        return Result<bool>::failure(
            std::format("BF16 tensor '{}' byte size is not a multiple of 2", src_name));
    }
    const size_t elem_count = chunk.size() / sizeof(uint16_t);
    for (size_t i = 0; i < elem_count; ++i) {
        uint16_t raw = 0U;
        std::memcpy(&raw, chunk.subspan(i * sizeof(uint16_t), sizeof(raw)).data(), sizeof(raw));
        if ((raw & 0x7F80U) == 0x7F80U) {
            return Result<bool>::failure(
                std::format("non-finite BF16 value 0x{:04X} in tensor '{}' at element {}", raw,
                            src_name, elem_base + i));
        }
    }
    return Result<bool>::success(true);
}

Result<bool> stream_passthrough_tensor(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                       std::string_view src_name,
                                       bool validate_finite_bf16 = false) {
    auto bytes = ckpt.tensor_bytes(src_name);
    if (!bytes.ok()) {
        return Result<bool>::failure(std::move(bytes.error));
    }
    const std::span<const std::byte> data = *bytes.value;
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t chunk_len = std::min<size_t>(kStreamChunkBytes, data.size() - offset);
        const std::span<const std::byte> chunk = data.subspan(offset, chunk_len);
        if (validate_finite_bf16) {
            if (auto fin = validate_bf16_chunk_finite(chunk, src_name, offset / sizeof(uint16_t));
                !fin.ok()) {
                ckpt.advise_dontneed(src_name);
                return fin;
            }
        }
        auto res = writer.write_chunk(chunk);
        ckpt.advise_dontneed_subrange(src_name, static_cast<uint64_t>(offset),
                                      static_cast<uint64_t>(chunk_len));
        if (!res.ok()) {
            return res;
        }
        offset += chunk_len;
    }
    ckpt.advise_dontneed(src_name);
    return Result<bool>::success(true);
}

Result<bool> stream_passthrough_planned_tensor(WarpWriter& writer,
                                               const SafetensorsCheckpoint& ckpt,
                                               const PlannedTensor& pt, bool validate_finite_bf16) {
    if (pt.src_names.empty()) {
        return Result<bool>::failure(
            std::format("internal error: empty src_names for '{}'", pt.desc.name));
    }
    const bool check_bf16 = validate_finite_bf16 && (pt.desc.codec == WarpCodec::BF16);
    uint64_t total_bytes = 0ULL;
    for (const std::string& src_name : pt.src_names) {
        const TensorInfo* info = ckpt.find(src_name);
        if (info == nullptr) {
            return Result<bool>::failure(
                std::format("missing source tensor '{}' during streaming", src_name));
        }
        if (auto w = stream_passthrough_tensor(writer, ckpt, src_name, check_bf16); !w.ok()) {
            return w;
        }
        if (!checked_add_u64(total_bytes, info->nbytes, total_bytes)) {
            return Result<bool>::failure(
                std::format("byte size overflow streaming passthrough tensor '{}'", pt.desc.name));
        }
    }
    if (total_bytes != pt.desc.data_size) {
        return Result<bool>::failure(
            std::format("passthrough byte size mismatch for '{}' (expected {}, wrote {})",
                        pt.desc.name, pt.desc.data_size, total_bytes));
    }
    return Result<bool>::success(true);
}

Result<bool> write_readout_section(WarpWriter& writer, const ReadoutPlan& readout) {
    auto st_res = SafetensorsFile::open(readout.source_path);
    if (!st_res.ok()) {
        return Result<bool>::failure(std::move(st_res.error));
    }
    const SafetensorsFile& st = *st_res.value;
    auto bytes_res = st.tensor_bytes(readout.source_tensor_name);
    if (!bytes_res.ok()) {
        return Result<bool>::failure(std::move(bytes_res.error));
    }
    const std::span<const std::byte> data = *bytes_res.value;
    if (data.size() != readout.tensor.desc.data_size || (data.size() % sizeof(uint16_t)) != 0U) {
        return Result<bool>::failure("readout tensor byte size mismatch during streaming");
    }

    const size_t elem_count = data.size() / sizeof(uint16_t);
    for (size_t i = 0; i < elem_count; ++i) {
        uint16_t raw = 0U;
        const size_t byte_off = i * 2U;
        std::memcpy(&raw, data.subspan(byte_off, 2U).data(), sizeof(raw));
        if ((raw & 0x7F80U) == 0x7F80U) {
            st.advise_dontneed_tensor(readout.source_tensor_name);
            return Result<bool>::failure(
                std::format("non-finite BF16 value in readout tensor at element {}", i));
        }
    }

    auto sec_res = writer.write_section("readout", kWarpAlign4K, data);
    st.advise_dontneed_tensor(readout.source_tensor_name);
    if (!sec_res.ok()) {
        return Result<bool>::failure(std::move(sec_res.error));
    }
    return Result<bool>::success(true);
}

Result<bool> quantize_aligned_int4_slices(const SafetensorsCheckpoint& ckpt,
                                          const PlannedTensor& pt,
                                          std::span<const TensorInfo* const> slice_infos,
                                          size_t num_threads, std::span<uint8_t> codes_buf,
                                          std::span<uint16_t> scales_u16) {
    const uint64_t k = pt.desc.shape[1];
    const uint64_t half_k = k / 2ULL;
    const uint64_t k_groups = k / kWarpInt4GroupSize;

    uint64_t row_offset = 0;
    for (size_t i = 0; i < pt.src_names.size(); ++i) {
        const std::string& src_name = pt.src_names[i];
        const TensorInfo* info = slice_infos[i];
        const uint64_t slice_n = info->shape[0];
        auto bytes = ckpt.tensor_bytes(src_name);
        if (!bytes.ok()) {
            return Result<bool>::failure(std::move(bytes.error));
        }
        const auto codes_span = codes_buf.subspan(static_cast<size_t>(row_offset * half_k),
                                                  static_cast<size_t>(slice_n * half_k));
        const auto scales_span = scales_u16.subspan(static_cast<size_t>(row_offset * k_groups),
                                                    static_cast<size_t>(slice_n * k_groups));
        auto q_res = quantize_qat_int4_sym_g32(*bytes.value, info->dtype, slice_n, k, codes_span,
                                               scales_span, num_threads);
        ckpt.advise_dontneed(src_name);
        if (!q_res.ok()) {
            return Result<bool>::failure("failed to quantize '" + src_name + "': " + q_res.error);
        }
        row_offset += slice_n;
    }
    return Result<bool>::success(true);
}

Result<bool> quantize_unaligned_int4_slices(const SafetensorsCheckpoint& ckpt,
                                            const PlannedTensor& pt, DType first_dtype,
                                            size_t num_threads, std::span<uint8_t> codes_buf,
                                            std::span<uint16_t> scales_u16) {
    const uint64_t total_n = pt.desc.shape[0];
    const uint64_t k = pt.desc.shape[1];

    uint64_t total_elems = 0;
    uint64_t total_src_bytes = 0;
    if (!checked_mul_u64(total_n, k, total_elems) ||
        !checked_mul_u64(total_elems, static_cast<uint64_t>(dtype_size(first_dtype)),
                         total_src_bytes)) {
        return Result<bool>::failure("byte size overflow concatenating fused tensor '" +
                                     pt.desc.name + "'");
    }

    std::vector<std::byte> concat(static_cast<size_t>(total_src_bytes));
    size_t dst_off = 0;
    for (const std::string& src_name : pt.src_names) {
        auto bytes = ckpt.tensor_bytes(src_name);
        if (!bytes.ok()) {
            return Result<bool>::failure(std::move(bytes.error));
        }
        if (bytes.value->size() > concat.size() - dst_off) {
            return Result<bool>::failure("slice byte size mismatch for fused tensor '" +
                                         pt.desc.name + "'");
        }
        std::memcpy(concat.data() + dst_off, bytes.value->data(), bytes.value->size());
        dst_off += bytes.value->size();
        ckpt.advise_dontneed(src_name);
    }
    if (auto q_res = quantize_qat_int4_sym_g32(concat, first_dtype, total_n, k, codes_buf,
                                               scales_u16, num_threads);
        !q_res.ok()) {
        return q_res;
    }
    return Result<bool>::success(true);
}

Result<bool> quantize_planned_int4(const SafetensorsCheckpoint& ckpt, const PlannedTensor& pt,
                                   size_t num_threads, std::vector<uint8_t>& codes_buf,
                                   std::vector<std::byte>& scales_bytes,
                                   std::vector<uint16_t>& scales_u16) {
    const uint64_t total_n = pt.desc.shape[0];
    const uint64_t k = pt.desc.shape[1];
    const uint64_t k_groups = k / kWarpInt4GroupSize;

    codes_buf.resize(static_cast<size_t>(pt.desc.data_size));
    scales_u16.resize(static_cast<size_t>(total_n * k_groups));
    scales_bytes.resize(static_cast<size_t>(pt.desc.scales_size));

    bool all_slices_tile_aligned = true;
    bool all_same_dtype = true;
    DType first_dtype = DType::BF16;
    std::vector<const TensorInfo*> slice_infos;
    slice_infos.reserve(pt.src_names.size());
    for (size_t i = 0; i < pt.src_names.size(); ++i) {
        const TensorInfo* info = ckpt.find(pt.src_names[i]);
        if (info == nullptr) {
            return Result<bool>::failure("missing tensor during quantization: '" + pt.src_names[i] +
                                         "'");
        }
        slice_infos.push_back(info);
        if ((info->shape[0] % kWarpInt4ScaleTileN) != 0ULL) {
            all_slices_tile_aligned = false;
        }
        if (i == 0U) {
            first_dtype = info->dtype;
        } else if (info->dtype != first_dtype) {
            all_same_dtype = false;
        }
    }

    if (all_slices_tile_aligned) {
        if (auto res = quantize_aligned_int4_slices(ckpt, pt, slice_infos, num_threads, codes_buf,
                                                    scales_u16);
            !res.ok()) {
            return res;
        }
    } else {
        if (!all_same_dtype) {
            return Result<bool>::failure("fused tensor '" + pt.desc.name +
                                         "' has mixed source dtypes with unaligned row counts");
        }
        if (auto res = quantize_unaligned_int4_slices(ckpt, pt, first_dtype, num_threads, codes_buf,
                                                      scales_u16);
            !res.ok()) {
            return res;
        }
    }

    std::memcpy(scales_bytes.data(), scales_u16.data(), scales_bytes.size());
    return Result<bool>::success(true);
}

Result<bool> quantize_planned_backend(const SafetensorsCheckpoint& ckpt,
                                      const ConvertOptions& options,
                                      const ConvertQuantBackend* quant_backend,
                                      const PlannedTensor& pt, std::vector<std::byte>& src_scratch,
                                      std::vector<uint8_t>& codes_buf,
                                      std::vector<std::byte>& scales_bytes) {
    if (quant_backend == nullptr || quant_backend->quantize_tensor == nullptr) {
        return Result<bool>::failure("missing ConvertQuantBackend for '" + pt.desc.name + "'");
    }

    DType src_dtype = DType::BF16;
    auto src_res = load_planned_tensor_source(ckpt, pt, src_scratch, src_dtype);
    if (!src_res.ok()) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure(std::move(src_res.error));
    }

    codes_buf.resize(static_cast<size_t>(pt.desc.data_size));
    scales_bytes.resize(static_cast<size_t>(pt.desc.scales_size));
    if (pt.desc.codec == WarpCodec::NVFP4_PLANES) {
        // Sentinel pre-fill so any unwritten UE4M3 scale cell is caught immediately.
        std::ranges::fill(scales_bytes, std::byte{0xFFU});
    }

    const ConvertQuantRequest req{
        .tensor_name = pt.desc.name,
        .src_names = pt.src_names,
        .src_bytes = *src_res.value,
        .src_dtype = src_dtype,
        .codec = pt.desc.codec,
        .rows = pt.desc.shape[0],
        .cols = pt.desc.shape[1],
        .layer_index = pt.layer_index,
        .global_scale = pt.desc.global_scale,
        .nvfp4_method = resolve_tensor_nvfp4_method(options, pt.desc.section),
        .fp8_method = resolve_tensor_fp8_method(options, pt.desc.section),
    };
    ConvertQuantOutput out{
        .codes_out = codes_buf,
        .scales_out = scales_bytes,
        .global_scale_out = 0.0F,
    };

    auto q_res = quant_backend->quantize_tensor(quant_backend->ctx, req, out);
    advise_dontneed_planned_sources(ckpt, pt);
    if (!q_res.ok()) {
        return Result<bool>::failure(
            std::format("failed to quantize '{}': {}", pt.desc.name, q_res.error));
    }
    if (std::bit_cast<uint32_t>(out.global_scale_out) !=
        std::bit_cast<uint32_t>(pt.desc.global_scale)) {
        return Result<bool>::failure(
            std::format("quantization backend global_scale mismatch for '{}' (expected {}, got {})",
                        pt.desc.name, pt.desc.global_scale, out.global_scale_out));
    }
    if (pt.desc.codec == WarpCodec::NVFP4_PLANES) {
        for (size_t i = 0; i < scales_bytes.size(); ++i) {
            if (const auto b = std::to_integer<uint8_t>(scales_bytes[i]); b > kWarpNvfp4ScaleMax) {
                return Result<bool>::failure(std::format(
                    "NVFP4_PLANES backend emitted illegal UE4M3 scale byte 0x{:02X} (> 0x7E) for "
                    "'{}' at scales offset {}",
                    b, pt.desc.name, i));
            }
        }
    }
    return Result<bool>::success(true);
}

struct Mxfp8ChunkJob {
    std::span<const std::byte> src_data;
    uint64_t total_rows = 0;
    uint64_t cols = 0;
    uint64_t chunk_row0 = 0;
    uint64_t chunk_row1 = 0;
    std::span<uint8_t> codes_chunk;
    std::span<uint8_t> scales_buf;
    std::string_view tensor_name;
};

struct Mxfp8ChunkPoolState {
    const Mxfp8ChunkJob* job = nullptr;
    uint64_t chunk_tiles = 0;
    std::atomic<uint64_t> next_tile{0};
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
};

void run_mxfp8_chunk_worker(Mxfp8ChunkPoolState& state) noexcept {
    const Mxfp8ChunkJob& job = *state.job;
    try {
        std::vector<uint16_t> tile_bf16;
        while (!state.failed.load()) {
            const uint64_t local_tile = state.next_tile.fetch_add(1ULL);
            if (local_tile >= state.chunk_tiles) {
                return;
            }
            const uint64_t r0 = job.chunk_row0 + (local_tile * kWarpMxfp8ScaleTileRows);
            const uint64_t r1 = std::min<uint64_t>(job.chunk_row1, r0 + kWarpMxfp8ScaleTileRows);
            const uint64_t tile_rows = r1 - r0;
            const auto tile_elems = static_cast<size_t>(tile_rows * job.cols);
            tile_bf16.resize(tile_elems);
            const auto src_byte_offset = static_cast<size_t>(r0 * job.cols * sizeof(uint16_t));
            std::memcpy(tile_bf16.data(), job.src_data.data() + src_byte_offset,
                        tile_elems * sizeof(uint16_t));

            const auto codes_offset = static_cast<size_t>((r0 - job.chunk_row0) * job.cols);
            if (!quantize_mxfp8_g32_bf16_row_range(
                    tile_bf16, job.total_rows, job.cols, r0, r1,
                    job.codes_chunk.subspan(codes_offset, tile_elems), job.scales_buf)) {
                state.failed.store(true);
                return;
            }
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("MXFP8 quantization out of memory");
        state.failed.store(true);
    } catch (const std::exception&) {
        state.fatal_err.store("MXFP8 quantization threw unexpected exception");
        state.failed.store(true);
    }
}

Result<bool> quantize_mxfp8_chunk_tiles(const Mxfp8ChunkJob& job, size_t active_threads) {
    const uint64_t chunk_rows = job.chunk_row1 - job.chunk_row0;
    Mxfp8ChunkPoolState state;
    state.job = &job;
    state.chunk_tiles = (chunk_rows + kWarpMxfp8ScaleTileRows - 1ULL) / kWarpMxfp8ScaleTileRows;

    if (active_threads <= 1U) {
        run_mxfp8_chunk_worker(state);
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(active_threads - 1U);
        for (size_t i = 1; i < active_threads; ++i) {
            pool.emplace_back(run_mxfp8_chunk_worker, std::ref(state));
        }
        run_mxfp8_chunk_worker(state);
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        return Result<bool>::failure(fatal);
    }
    if (state.failed.load()) {
        return Result<bool>::failure("failed to quantize MXFP8 tensor '" +
                                     std::string(job.tensor_name) +
                                     "' (non-finite weight or invalid dimensions)");
    }
    return Result<bool>::success(true);
}

Result<bool> stream_mxfp8_tensor(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                 const PlannedTensor& pt, size_t num_threads,
                                 uint64_t& dense_written) {
    const uint64_t total_rows = pt.desc.shape[0];
    const uint64_t cols = pt.desc.shape[1];
    std::vector<std::byte> fused_src_scratch;
    DType src_dtype = DType::BF16;
    auto bytes_res = load_planned_tensor_source(ckpt, pt, fused_src_scratch, src_dtype);
    if (!bytes_res.ok()) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure(std::move(bytes_res.error));
    }
    if (src_dtype != DType::BF16) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure("MXFP8 tensor '" + pt.desc.name + "' requires BF16 source");
    }
    const std::span<const std::byte> src_data = *bytes_res.value;
    if (uint64_t expected_src_bytes = 0;
        !checked_mul_u64(pt.desc.data_size, sizeof(uint16_t), expected_src_bytes) ||
        src_data.size() != expected_src_bytes) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure("source byte size mismatch for MXFP8 tensor '" + pt.desc.name +
                                     "'");
    }
    const bool single_src = (pt.src_names.size() == 1U);
    const std::string_view single_src_name = single_src ? std::string_view(pt.src_names[0]) : "";

    std::vector<uint8_t> scales_buf(static_cast<size_t>(pt.desc.scales_size));

    uint64_t bytes_per_tile = 0;
    if (!checked_mul_u64(kWarpMxfp8ScaleTileRows, cols, bytes_per_tile) || bytes_per_tile == 0ULL) {
        advise_dontneed_planned_sources(ckpt, pt);
        return Result<bool>::failure("tile size overflow for MXFP8 tensor '" + pt.desc.name + "'");
    }
    const uint64_t tiles_per_chunk =
        std::max<uint64_t>(1ULL, kTargetMxfp8ChunkBytes / bytes_per_tile);
    const uint64_t chunk_rows_cap = tiles_per_chunk * kWarpMxfp8ScaleTileRows;

    const size_t hw = std::max<size_t>(1U, std::thread::hardware_concurrency());
    const size_t max_threads = std::max<size_t>(hw, 64U);
    const size_t requested = (num_threads == 0U) ? hw : std::min<size_t>(num_threads, max_threads);

    std::vector<uint8_t> codes_chunk;
    for (uint64_t chunk_row0 = 0; chunk_row0 < total_rows; chunk_row0 += chunk_rows_cap) {
        const uint64_t chunk_row1 = std::min<uint64_t>(total_rows, chunk_row0 + chunk_rows_cap);
        const uint64_t chunk_rows = chunk_row1 - chunk_row0;
        const uint64_t chunk_tiles =
            (chunk_rows + kWarpMxfp8ScaleTileRows - 1ULL) / kWarpMxfp8ScaleTileRows;
        const auto active_threads = static_cast<size_t>(std::min<uint64_t>(requested, chunk_tiles));

        codes_chunk.resize(static_cast<size_t>(chunk_rows * cols));
        const Mxfp8ChunkJob job{
            .src_data = src_data,
            .total_rows = total_rows,
            .cols = cols,
            .chunk_row0 = chunk_row0,
            .chunk_row1 = chunk_row1,
            .codes_chunk = codes_chunk,
            .scales_buf = scales_buf,
            .tensor_name = pt.desc.name,
        };
        if (auto q_res = quantize_mxfp8_chunk_tiles(job, active_threads); !q_res.ok()) {
            advise_dontneed_planned_sources(ckpt, pt);
            return q_res;
        }

        auto w = write_bytes_chunked(writer, std::as_bytes(std::span<const uint8_t>(codes_chunk)));
        if (single_src) {
            ckpt.advise_dontneed_subrange(single_src_name, chunk_row0 * cols * sizeof(uint16_t),
                                          chunk_rows * cols * sizeof(uint16_t));
        }
        if (!w.ok()) {
            advise_dontneed_planned_sources(ckpt, pt);
            return w;
        }
        dense_written += codes_chunk.size();
    }
    advise_dontneed_planned_sources(ckpt, pt);

    if (pt.desc.scales_offset > dense_written) {
        if (auto z = writer.write_zeros(pt.desc.scales_offset - dense_written); !z.ok()) {
            return z;
        }
        dense_written = pt.desc.scales_offset;
    }
    if (auto w = write_bytes_chunked(writer, std::as_bytes(std::span<const uint8_t>(scales_buf)));
        !w.ok()) {
        return w;
    }
    dense_written += pt.desc.scales_size;
    return Result<bool>::success(true);
}

struct DenseWriteSlot {
    const PlannedTensor* pt = nullptr;
    std::vector<uint8_t> codes;
    std::vector<std::byte> scales_bytes;
    std::binary_semaphore empty{1};
    std::binary_semaphore full{0};
};

Result<bool> write_dense_slot(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                              const DenseWriteSlot& slot, size_t num_threads,
                              bool validate_finite_bf16, uint64_t& dense_written) {
    const PlannedTensor& pt = *slot.pt;
    if (pt.desc.data_offset > dense_written) {
        if (auto z = writer.write_zeros(pt.desc.data_offset - dense_written); !z.ok()) {
            return z;
        }
        dense_written = pt.desc.data_offset;
    }

    using enum WarpCodec;
    if (pt.desc.codec == MXFP8) {
        return stream_mxfp8_tensor(writer, ckpt, pt, num_threads, dense_written);
    }

    if (pt.desc.codec == BF16 || pt.desc.codec == F16 || pt.desc.codec == F32 ||
        pt.desc.codec == I64) {
        if (auto w = stream_passthrough_planned_tensor(writer, ckpt, pt, validate_finite_bf16);
            !w.ok()) {
            return w;
        }
        dense_written += pt.desc.data_size;
        return Result<bool>::success(true);
    }

    if (auto w = write_bytes_chunked(writer, std::as_bytes(std::span<const uint8_t>(slot.codes)));
        !w.ok()) {
        return w;
    }
    dense_written += pt.desc.data_size;

    if (pt.desc.codec == FP8) {
        return Result<bool>::success(true);
    }

    if (pt.desc.scales_offset > dense_written) {
        if (auto z = writer.write_zeros(pt.desc.scales_offset - dense_written); !z.ok()) {
            return z;
        }
        dense_written = pt.desc.scales_offset;
    }
    if (auto w = write_bytes_chunked(writer, slot.scales_bytes); !w.ok()) {
        return w;
    }
    dense_written += pt.desc.scales_size;
    return Result<bool>::success(true);
}

struct DenseStreamState {
    WarpWriter* writer = nullptr;
    const SafetensorsCheckpoint* ckpt = nullptr;
    size_t num_threads = 0;
    bool validate_finite_bf16 = false;
    std::array<DenseWriteSlot, 2> slots;
    uint64_t dense_written = 0;
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::string writer_err;
};

void release_dense_slot(DenseWriteSlot*& held) noexcept {
    if (held != nullptr) {
        held->empty.release();
        held = nullptr;
    }
}

void run_dense_writer(DenseStreamState& state) noexcept {
    DenseWriteSlot* held = nullptr;
    try {
        size_t c_idx = 0;
        for (;;) {
            DenseWriteSlot& slot = state.slots[c_idx & 1U];
            slot.full.acquire();
            held = &slot;
            if (slot.pt == nullptr) {
                release_dense_slot(held);
                return;
            }
            if (auto res = write_dense_slot(*state.writer, *state.ckpt, slot, state.num_threads,
                                            state.validate_finite_bf16, state.dense_written);
                !res.ok()) {
                state.writer_err = std::move(res.error);
                state.failed.store(true);
                release_dense_slot(held);
                return;
            }
            release_dense_slot(held);
            ++c_idx;
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
        release_dense_slot(held);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.failed.store(true);
        release_dense_slot(held);
    }
}

struct LayerScopeGuard {
    const ConvertQuantBackend* backend = nullptr;
    int32_t active_layer = -1;

    explicit LayerScopeGuard(const ConvertQuantBackend* quant_backend) noexcept
        : backend(quant_backend) {}
    ~LayerScopeGuard() noexcept { close(); }

    LayerScopeGuard(const LayerScopeGuard&) = delete;
    LayerScopeGuard& operator=(const LayerScopeGuard&) = delete;
    LayerScopeGuard(LayerScopeGuard&&) = delete;
    LayerScopeGuard& operator=(LayerScopeGuard&&) = delete;

    void close() noexcept {
        if (active_layer >= 0 && backend != nullptr && backend->end_layer != nullptr) {
            backend->end_layer(backend->ctx, active_layer);
        }
        active_layer = -1;
    }

    Result<bool> transition(int32_t target_layer) {
        if (backend == nullptr || target_layer == active_layer) {
            return Result<bool>::success(true);
        }
        close();
        if (target_layer >= 0) {
            if (backend->begin_layer != nullptr) {
                if (auto res = backend->begin_layer(backend->ctx, target_layer); !res.ok()) {
                    return res;
                }
            }
            active_layer = target_layer;
        }
        return Result<bool>::success(true);
    }
};

Result<bool> prepare_dense_slot(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                                const ConvertQuantBackend* quant_backend, const PlannedTensor& pt,
                                std::vector<std::byte>& src_scratch,
                                std::vector<uint16_t>& int4_scales_scratch,
                                DenseWriteSlot& slot) noexcept {
    try {
        using enum WarpCodec;
        if (pt.desc.codec == INT4_SYM_G32) {
            return quantize_planned_int4(ckpt, pt, options.num_threads, slot.codes,
                                         slot.scales_bytes, int4_scales_scratch);
        }
        if (pt.desc.codec == FP8 || pt.desc.codec == NVFP4_PLANES) {
            return quantize_planned_backend(ckpt, options, quant_backend, pt, src_scratch,
                                            slot.codes, slot.scales_bytes);
        }
        return Result<bool>::success(true);
    } catch (const std::bad_alloc&) {
        return Result<bool>::failure("quantization out of memory");
    } catch (const std::exception&) {
        return Result<bool>::failure("quantization threw unexpected exception");
    }
}

std::string produce_dense_slots(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                                const ConvertQuantBackend* quant_backend,
                                std::span<const PlannedTensor> section_plan,
                                DenseStreamState& state) {
    LayerScopeGuard layer_guard{quant_backend};
    std::vector<std::byte> src_scratch;
    std::vector<uint16_t> int4_scales_scratch;

    size_t p_idx = 0;
    for (const PlannedTensor& pt : section_plan) {
        DenseWriteSlot& slot = state.slots[p_idx & 1U];
        slot.empty.acquire();
        if (state.failed.load()) {
            slot.empty.release();
            return {};
        }
        if (auto tr = layer_guard.transition(pt.layer_index); !tr.ok()) {
            slot.pt = nullptr;
            slot.full.release();
            return std::move(tr.error);
        }
        if (auto q = prepare_dense_slot(ckpt, options, quant_backend, pt, src_scratch,
                                        int4_scales_scratch, slot);
            !q.ok()) {
            slot.pt = nullptr;
            slot.full.release();
            return std::move(q.error);
        }
        slot.pt = &pt;
        slot.full.release();
        ++p_idx;
    }
    layer_guard.close();

    DenseWriteSlot& eof_slot = state.slots[p_idx & 1U];
    eof_slot.empty.acquire();
    if (!state.failed.load()) {
        eof_slot.pt = nullptr;
        eof_slot.full.release();
    } else {
        eof_slot.empty.release();
    }
    return {};
}

struct TensorSectionDesc {
    std::string_view name;
    std::span<const PlannedTensor> plan;
    uint64_t expected_bytes = 0ULL;
    uint32_t alignment = kWarpAlign2M;
    bool validate_finite_bf16 = false;
};

Result<bool> stream_tensor_section(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                   const TensorSectionDesc& section, const ConvertOptions& options,
                                   const ConvertQuantBackend* quant_backend) {
    if (auto b = writer.begin_section(section.name, section.alignment); !b.ok()) {
        return b;
    }

    DenseStreamState state;
    state.writer = &writer;
    state.ckpt = &ckpt;
    state.num_threads = options.num_threads;
    state.validate_finite_bf16 = section.validate_finite_bf16;
    std::string producer_err;

    {
        std::jthread writer_thread(run_dense_writer, std::ref(state));
        producer_err = produce_dense_slots(ckpt, options, quant_backend, section.plan, state);
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        return Result<bool>::failure(fatal);
    }
    if (!state.writer_err.empty()) {
        return Result<bool>::failure(std::move(state.writer_err));
    }
    if (!producer_err.empty()) {
        return Result<bool>::failure(std::move(producer_err));
    }
    if (state.dense_written < section.expected_bytes &&
        (section.expected_bytes - state.dense_written) < kWarpPlaneAlign) {
        if (auto z = writer.write_zeros(section.expected_bytes - state.dense_written); !z.ok()) {
            return z;
        }
        state.dense_written = section.expected_bytes;
    }
    if (state.dense_written != section.expected_bytes) {
        return Result<bool>::failure(
            std::format("internal error: section '{}' written byte count mismatch", section.name));
    }
    if (auto end_res = writer.end_section(); !end_res.ok()) {
        return Result<bool>::failure(std::move(end_res.error));
    }
    return Result<bool>::success(true);
}

struct ExpertWriteSlot {
    std::vector<std::byte> blob;
    bool eof = false;
    std::binary_semaphore empty{1};
    std::binary_semaphore full{0};
};

struct ExpertsStreamState {
    WarpWriter* writer = nullptr;
    std::array<ExpertWriteSlot, 2> slots;
    uint64_t experts_written = 0;
    std::atomic<bool> failed{false};
    std::atomic<const char*> fatal_err{nullptr};
    std::string writer_err;
};

void release_expert_slot(ExpertWriteSlot*& held) noexcept {
    if (held != nullptr) {
        held->empty.release();
        held = nullptr;
    }
}

void run_experts_writer(ExpertsStreamState& state) noexcept {
    ExpertWriteSlot* held = nullptr;
    try {
        size_t c_idx = 0;
        for (;;) {
            ExpertWriteSlot& slot = state.slots[c_idx & 1U];
            slot.full.acquire();
            held = &slot;
            if (slot.eof) {
                release_expert_slot(held);
                return;
            }
            if (auto res = write_bytes_chunked(*state.writer, slot.blob); !res.ok()) {
                state.writer_err = std::move(res.error);
                state.failed.store(true);
                release_expert_slot(held);
                return;
            }
            state.experts_written += slot.blob.size();
            release_expert_slot(held);
            ++c_idx;
        }
    } catch (const std::bad_alloc&) {
        state.fatal_err.store("worker out of memory");
        state.failed.store(true);
        release_expert_slot(held);
    } catch (const std::exception&) {
        state.fatal_err.store("worker threw unexpected exception");
        state.failed.store(true);
        release_expert_slot(held);
    }
}

struct Int4ExpertScratch {
    std::vector<uint8_t> gu_codes;
    std::vector<uint16_t> gu_scales;
    std::vector<uint8_t> dn_codes;
    std::vector<uint16_t> dn_scales;
};

struct Int4ExpertInput {
    std::span<const std::byte> gu_slice;
    DType gu_dtype = DType::BF16;
    std::span<const std::byte> dn_slice;
    DType dn_dtype = DType::BF16;
    size_t num_threads = 0U;
};

struct ExpertLayerSlices {
    std::span<const std::byte> gu_bytes;
    std::span<const std::byte> dn_bytes;
    uint64_t gate_slice_bytes = 0ULL;
    uint64_t gu_expert_bytes = 0ULL;
    uint64_t dn_expert_bytes = 0ULL;
};

struct ExpertProduceContext {
    const SafetensorsCheckpoint& ckpt;
    const ConvertOptions& options;
    const ConvertQuantBackend* quant_backend = nullptr;
    const MoePlan& moe_plan;
    ExpertsStreamState& state;
    Int4ExpertScratch int4_scratch;
    size_t next_slot = 0U;
};

struct LayerProduceStatus {
    std::string error;
    bool stop_without_eof = false;
};

// Signals consumer thread termination on the next double-buffered slot; skips signalling when
// the writer thread has already stopped due to a fatal I/O failure.
void signal_expert_stream_eof(ExpertsStreamState& state, size_t slot_idx) {
    ExpertWriteSlot& eof_slot = state.slots[slot_idx & 1U];
    eof_slot.empty.acquire();
    if (!state.failed.load()) {
        eof_slot.eof = true;
        eof_slot.full.release();
    } else {
        eof_slot.empty.release();
    }
}

Result<bool> quantize_int4_expert_blob(const MoeExpertBlobLayout& layout,
                                       const Int4ExpertInput& input, Int4ExpertScratch& scratch,
                                       std::span<std::byte> blob_out) {
    const uint64_t h = layout.hidden_size;
    const uint64_t inter = layout.intermediate_size;
    const uint64_t gate_up_rows = inter * 2ULL;
    const MoeExpertPlanes& planes = layout.planes;

    scratch.gu_codes.resize(static_cast<size_t>(planes.gate_up_codes_bytes));
    scratch.gu_scales.resize(static_cast<size_t>(planes.gate_up_scales_bytes / sizeof(uint16_t)));
    scratch.dn_codes.resize(static_cast<size_t>(planes.down_codes_bytes));
    scratch.dn_scales.resize(static_cast<size_t>(planes.down_scales_bytes / sizeof(uint16_t)));

    if (auto q = quantize_qat_int4_sym_g32(input.gu_slice, input.gu_dtype, gate_up_rows, h,
                                           scratch.gu_codes, scratch.gu_scales, input.num_threads);
        !q.ok()) {
        return q;
    }
    if (auto q = quantize_qat_int4_sym_g32(input.dn_slice, input.dn_dtype, h, inter,
                                           scratch.dn_codes, scratch.dn_scales, input.num_threads);
        !q.ok()) {
        return q;
    }

    std::memcpy(blob_out
                    .subspan(static_cast<size_t>(planes.gate_codes_offset),
                             static_cast<size_t>(planes.gate_up_codes_bytes))
                    .data(),
                scratch.gu_codes.data(), static_cast<size_t>(planes.gate_up_codes_bytes));
    std::memcpy(blob_out
                    .subspan(static_cast<size_t>(planes.gate_scales_offset),
                             static_cast<size_t>(planes.gate_up_scales_bytes))
                    .data(),
                scratch.gu_scales.data(), static_cast<size_t>(planes.gate_up_scales_bytes));
    std::memcpy(blob_out
                    .subspan(static_cast<size_t>(planes.down_codes_offset),
                             static_cast<size_t>(planes.down_codes_bytes))
                    .data(),
                scratch.dn_codes.data(), static_cast<size_t>(planes.down_codes_bytes));
    std::memcpy(blob_out
                    .subspan(static_cast<size_t>(planes.down_scales_offset),
                             static_cast<size_t>(planes.down_scales_bytes))
                    .data(),
                scratch.dn_scales.data(), static_cast<size_t>(planes.down_scales_bytes));
    if (layout.tail_pad_bytes > 0ULL) {
        std::ranges::fill(blob_out.subspan(static_cast<size_t>(layout.payload_bytes),
                                           static_cast<size_t>(layout.tail_pad_bytes)),
                          std::byte{0});
    }
    return Result<bool>::success(true);
}

// Loads and validates the 3D source tensors for one MoE layer before per-expert slicing.
// Evicts already-mapped source pages immediately if validation fails.
Result<ExpertLayerSlices> load_expert_layer_slices(const SafetensorsCheckpoint& ckpt,
                                                   const MoeExpertBlobLayout& layout,
                                                   const MoeLayerPlan& layer, uint32_t layer_idx) {
    auto gu_res = ckpt.tensor_bytes(layer.gate_up_src_name);
    if (!gu_res.ok()) {
        return Result<ExpertLayerSlices>::failure(std::move(gu_res.error));
    }
    auto dn_res = ckpt.tensor_bytes(layer.down_src_name);
    if (!dn_res.ok()) {
        ckpt.advise_dontneed(layer.gate_up_src_name);
        return Result<ExpertLayerSlices>::failure(std::move(dn_res.error));
    }

    const uint64_t gate_slice_bytes = static_cast<uint64_t>(layout.intermediate_size) *
                                      static_cast<uint64_t>(layout.hidden_size) *
                                      static_cast<uint64_t>(dtype_size(layer.gate_up_dtype));
    const uint64_t gu_expert_bytes = gate_slice_bytes * 2ULL;
    const uint64_t dn_expert_bytes = static_cast<uint64_t>(layout.hidden_size) *
                                     static_cast<uint64_t>(layout.intermediate_size) *
                                     static_cast<uint64_t>(dtype_size(layer.down_dtype));

    if (gu_res.value->size() !=
            static_cast<size_t>(static_cast<uint64_t>(layout.num_experts) * gu_expert_bytes) ||
        dn_res.value->size() !=
            static_cast<size_t>(static_cast<uint64_t>(layout.num_experts) * dn_expert_bytes)) {
        ckpt.advise_dontneed(layer.gate_up_src_name);
        ckpt.advise_dontneed(layer.down_src_name);
        return Result<ExpertLayerSlices>::failure(
            std::format("3D expert tensor byte size mismatch on layer {}", layer_idx));
    }

    return Result<ExpertLayerSlices>::success(ExpertLayerSlices{
        .gu_bytes = *gu_res.value,
        .dn_bytes = *dn_res.value,
        .gate_slice_bytes = gate_slice_bytes,
        .gu_expert_bytes = gu_expert_bytes,
        .dn_expert_bytes = dn_expert_bytes,
    });
}

Result<bool> quantize_expert_blob_from_views(ExpertProduceContext& ctx, uint32_t layer_idx,
                                             const MoeExpertSourceView& src,
                                             std::span<const std::byte> fused_gu_slice,
                                             std::vector<std::byte>& blob_out) {
    const MoeExpertBlobLayout& layout = ctx.moe_plan.layout;
    try {
        blob_out.resize(static_cast<size_t>(layout.blob_stride_bytes));
        if (layout.codec == WarpCodec::NVFP4_PLANES) {
            const auto scale_base = static_cast<size_t>(
                ((static_cast<uint64_t>(layer_idx) * layout.num_experts) + src.expert_index) *
                kWarpMoeNvfp4GlobalScalesPerExpert);
            const std::array<float, kWarpMoeNvfp4GlobalScalesPerExpert> exp_scales{
                ctx.moe_plan.global_scales[scale_base + 0U],
                ctx.moe_plan.global_scales[scale_base + 1U],
                ctx.moe_plan.global_scales[scale_base + 2U],
            };
            return quantize_moe_nvfp4_expert_blob(*ctx.quant_backend, layout, src, exp_scales,
                                                  blob_out, ctx.options.nvfp4_method);
        }

        std::vector<std::byte> gu_concat;
        std::span<const std::byte> gu_span = fused_gu_slice;
        if (gu_span.empty()) {
            gu_concat.resize(src.gate_bytes.size() + src.up_bytes.size());
            std::memcpy(gu_concat.data(), src.gate_bytes.data(), src.gate_bytes.size());
            std::memcpy(gu_concat.data() + src.gate_bytes.size(), src.up_bytes.data(),
                        src.up_bytes.size());
            gu_span = gu_concat;
        }
        const Int4ExpertInput input{
            .gu_slice = gu_span,
            .gu_dtype = src.gate_up_dtype,
            .dn_slice = src.down_bytes,
            .dn_dtype = src.down_dtype,
            .num_threads = ctx.options.num_threads,
        };
        return quantize_int4_expert_blob(layout, input, ctx.int4_scratch, blob_out);
    } catch (const std::bad_alloc&) {
        return Result<bool>::failure("expert quantization out of memory");
    }
}

// Quantizes a single MoE expert into a double-buffer slot and drops source sub-ranges from the
// kernel page cache immediately to bound RSS during streaming conversion.
Result<bool> quantize_expert_slot_blob(ExpertProduceContext& ctx, const MoeLayerPlan& layer,
                                       uint32_t layer_idx, uint32_t expert_idx,
                                       const ExpertLayerSlices& slices,
                                       std::vector<std::byte>& blob_out) {
    const uint64_t gu_off = static_cast<uint64_t>(expert_idx) * slices.gu_expert_bytes;
    const uint64_t dn_off = static_cast<uint64_t>(expert_idx) * slices.dn_expert_bytes;
    const auto gu_slice = slices.gu_bytes.subspan(static_cast<size_t>(gu_off),
                                                  static_cast<size_t>(slices.gu_expert_bytes));
    const auto dn_slice = slices.dn_bytes.subspan(static_cast<size_t>(dn_off),
                                                  static_cast<size_t>(slices.dn_expert_bytes));

    const MoeExpertSourceView src{
        .layer_index = layer.layer_index,
        .expert_index = expert_idx,
        .gate_bytes = gu_slice.subspan(0U, static_cast<size_t>(slices.gate_slice_bytes)),
        .up_bytes = gu_slice.subspan(static_cast<size_t>(slices.gate_slice_bytes),
                                     static_cast<size_t>(slices.gate_slice_bytes)),
        .down_bytes = dn_slice,
        .gate_up_dtype = layer.gate_up_dtype,
        .down_dtype = layer.down_dtype,
    };
    Result<bool> q_res = quantize_expert_blob_from_views(ctx, layer_idx, src, gu_slice, blob_out);

    ctx.ckpt.advise_dontneed_subrange(layer.gate_up_src_name, gu_off, slices.gu_expert_bytes);
    ctx.ckpt.advise_dontneed_subrange(layer.down_src_name, dn_off, slices.dn_expert_bytes);
    return q_res;
}

// Quantizes a single 2D per-expert MoE slot directly from its 3 source tensors and evicts pages.
Result<bool> quantize_expert_slot_blob_2d(ExpertProduceContext& ctx, const MoeLayerPlan& layer,
                                          uint32_t layer_idx, uint32_t expert_idx,
                                          std::vector<std::byte>& blob_out) {
    const MoeExpertBlobLayout& layout = ctx.moe_plan.layout;
    const MoePerExpertNames& names = layer.per_expert_src_names[expert_idx];
    const uint64_t gate_slice_bytes = static_cast<uint64_t>(layout.intermediate_size) *
                                      static_cast<uint64_t>(layout.hidden_size) *
                                      static_cast<uint64_t>(dtype_size(layer.gate_up_dtype));
    const uint64_t dn_expert_bytes = static_cast<uint64_t>(layout.hidden_size) *
                                     static_cast<uint64_t>(layout.intermediate_size) *
                                     static_cast<uint64_t>(dtype_size(layer.down_dtype));

    auto g_res = ctx.ckpt.tensor_bytes(names.gate_src_name);
    if (!g_res.ok()) {
        return Result<bool>::failure(std::move(g_res.error));
    }
    auto u_res = ctx.ckpt.tensor_bytes(names.up_src_name);
    if (!u_res.ok()) {
        ctx.ckpt.advise_dontneed(names.gate_src_name);
        return Result<bool>::failure(std::move(u_res.error));
    }
    auto d_res = ctx.ckpt.tensor_bytes(names.down_src_name);
    if (!d_res.ok()) {
        ctx.ckpt.advise_dontneed(names.gate_src_name);
        ctx.ckpt.advise_dontneed(names.up_src_name);
        return Result<bool>::failure(std::move(d_res.error));
    }
    if (g_res.value->size() != gate_slice_bytes || u_res.value->size() != gate_slice_bytes ||
        d_res.value->size() != dn_expert_bytes) {
        ctx.ckpt.advise_dontneed(names.gate_src_name);
        ctx.ckpt.advise_dontneed(names.up_src_name);
        ctx.ckpt.advise_dontneed(names.down_src_name);
        return Result<bool>::failure(std::format(
            "2D expert tensor byte size mismatch on layer {} expert {}", layer_idx, expert_idx));
    }

    const MoeExpertSourceView src{
        .layer_index = layer.layer_index,
        .expert_index = expert_idx,
        .gate_bytes = *g_res.value,
        .up_bytes = *u_res.value,
        .down_bytes = *d_res.value,
        .gate_up_dtype = layer.gate_up_dtype,
        .down_dtype = layer.down_dtype,
    };
    Result<bool> q_res = quantize_expert_blob_from_views(ctx, layer_idx, src, {}, blob_out);

    ctx.ckpt.advise_dontneed(names.gate_src_name);
    ctx.ckpt.advise_dontneed(names.up_src_name);
    ctx.ckpt.advise_dontneed(names.down_src_name);
    return q_res;
}

// Streams all experts of a single MoE layer through the double-buffered writer queue.
// Preserves the semaphore EOF contract: failures while holding a slot terminate the consumer via
// that slot directly; pre-slot failures defer EOF signalling to produce_expert_slots.
LayerProduceStatus produce_layer_experts(ExpertProduceContext& ctx, const MoeLayerPlan& layer,
                                         uint32_t layer_idx, LayerScopeGuard& layer_guard) {
    const MoeExpertBlobLayout& layout = ctx.moe_plan.layout;
    if (layout.codec == WarpCodec::NVFP4_PLANES) {
        if (auto tr = layer_guard.transition(layer.layer_index); !tr.ok()) {
            return {.error = std::move(tr.error), .stop_without_eof = false};
        }
    }

    if (!layer.per_expert_src_names.empty()) {
        for (uint32_t e = 0U; e < layout.num_experts; ++e) {
            ExpertWriteSlot& slot = ctx.state.slots[ctx.next_slot & 1U];
            slot.empty.acquire();
            if (ctx.state.failed.load()) {
                slot.empty.release();
                return {.error = {}, .stop_without_eof = true};
            }
            if (auto q_res = quantize_expert_slot_blob_2d(ctx, layer, layer_idx, e, slot.blob);
                !q_res.ok()) {
                slot.eof = true;
                slot.full.release();
                return {
                    .error = std::format("failed to quantize expert [layer={}, expert={}]: {}",
                                         layer_idx, e, q_res.error),
                    .stop_without_eof = true,
                };
            }
            slot.eof = false;
            slot.full.release();
            ++ctx.next_slot;
        }
        return {};
    }

    auto slices_res = load_expert_layer_slices(ctx.ckpt, layout, layer, layer_idx);
    if (!slices_res.ok()) {
        return {.error = std::move(slices_res.error), .stop_without_eof = false};
    }

    for (uint32_t e = 0U; e < layout.num_experts; ++e) {
        ExpertWriteSlot& slot = ctx.state.slots[ctx.next_slot & 1U];
        slot.empty.acquire();
        if (ctx.state.failed.load()) {
            slot.empty.release();
            ctx.ckpt.advise_dontneed(layer.gate_up_src_name);
            ctx.ckpt.advise_dontneed(layer.down_src_name);
            return {.error = {}, .stop_without_eof = true};
        }

        if (auto q_res =
                quantize_expert_slot_blob(ctx, layer, layer_idx, e, *slices_res.value, slot.blob);
            !q_res.ok()) {
            slot.eof = true;
            slot.full.release();
            ctx.ckpt.advise_dontneed(layer.gate_up_src_name);
            ctx.ckpt.advise_dontneed(layer.down_src_name);
            return {
                .error = std::format("failed to quantize expert [layer={}, expert={}]: {}",
                                     layer_idx, e, q_res.error),
                .stop_without_eof = true,
            };
        }

        slot.eof = false;
        slot.full.release();
        ++ctx.next_slot;
    }

    ctx.ckpt.advise_dontneed(layer.gate_up_src_name);
    ctx.ckpt.advise_dontneed(layer.down_src_name);
    return {};
}

// Drives layer-by-layer expert quantization onto the double-buffered writer thread and ensures
// the consumer always observes an EOF marker before joining.
std::string produce_expert_slots(const SafetensorsCheckpoint& ckpt, const ConvertOptions& options,
                                 const ConvertQuantBackend* quant_backend, const MoePlan& moe_plan,
                                 ExpertsStreamState& state) {
    const bool is_nvfp4 = (moe_plan.layout.codec == WarpCodec::NVFP4_PLANES);
    LayerScopeGuard layer_guard{is_nvfp4 ? quant_backend : nullptr};
    ExpertProduceContext ctx{
        .ckpt = ckpt,
        .options = options,
        .quant_backend = quant_backend,
        .moe_plan = moe_plan,
        .state = state,
        .int4_scratch = {},
        .next_slot = 0U,
    };

    if (is_nvfp4 && (quant_backend == nullptr || quant_backend->quantize_tensor == nullptr)) {
        signal_expert_stream_eof(state, ctx.next_slot);
        return "missing ConvertQuantBackend for NVFP4_PLANES experts";
    }

    for (uint32_t layer_idx = 0U; layer_idx < moe_plan.layers.size(); ++layer_idx) {
        LayerProduceStatus status =
            produce_layer_experts(ctx, moe_plan.layers[layer_idx], layer_idx, layer_guard);
        if (status.stop_without_eof) {
            return std::move(status.error);
        }
        if (!status.error.empty()) {
            signal_expert_stream_eof(state, ctx.next_slot);
            return std::move(status.error);
        }
    }

    layer_guard.close();
    signal_expert_stream_eof(state, ctx.next_slot);
    return {};
}

Result<bool> stream_experts_section(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                    const ConvertOptions& options, const MoePlan& moe_plan,
                                    const ConvertQuantBackend* quant_backend) {
    if (auto b = writer.begin_section(kSectionExperts, kWarpAlign2M); !b.ok()) {
        return b;
    }

    ExpertsStreamState state;
    state.writer = &writer;
    std::string producer_err;
    {
        std::jthread writer_thread(run_experts_writer, std::ref(state));
        producer_err = produce_expert_slots(ckpt, options, quant_backend, moe_plan, state);
    }

    if (const char* fatal = state.fatal_err.load(); fatal != nullptr) {
        return Result<bool>::failure(fatal);
    }
    if (!state.writer_err.empty()) {
        return Result<bool>::failure(std::move(state.writer_err));
    }
    if (!producer_err.empty()) {
        return Result<bool>::failure(std::move(producer_err));
    }
    if (state.experts_written != moe_plan.layout.total_experts_bytes) {
        return Result<bool>::failure("internal error: experts written byte count mismatch");
    }
    if (auto end_res = writer.end_section(); !end_res.ok()) {
        return Result<bool>::failure(std::move(end_res.error));
    }
    return Result<bool>::success(true);
}

constexpr uint64_t kPleStreamChunkRows = 65536ULL;

struct PlePagePacker {
    std::array<std::byte, ple::kPlePageBytes> carry_page{};
    uint32_t carry_rows = 0U;
    std::vector<std::byte> batch_buf;
    uint64_t bytes_written = 0ULL;

    Result<bool> push_rows(WarpWriter& writer, std::span<const uint8_t> packed_rows,
                           uint64_t row_count) {
        constexpr uint64_t kRowBytes = ple::kPleRowBytes;
        constexpr uint32_t kRowsPerPage = ple::kPlePagePackedRowsPer4K;
        constexpr uint64_t kPagePayloadBytes = static_cast<uint64_t>(kRowsPerPage) * kRowBytes;
        constexpr uint64_t kPageTailBytes = ple::kPlePageBytes - kPagePayloadBytes;

        uint64_t row_cursor = 0ULL;

        if (carry_rows > 0U && row_count > 0ULL) {
            const uint32_t need = kRowsPerPage - carry_rows;
            const auto take = static_cast<uint32_t>(std::min<uint64_t>(need, row_count));
            std::memcpy(carry_page.data() + (static_cast<size_t>(carry_rows) * kRowBytes),
                        packed_rows.data(), static_cast<size_t>(take) * kRowBytes);
            carry_rows += take;
            row_cursor += take;
            if (carry_rows == kRowsPerPage) {
                std::memset(carry_page.data() + kPagePayloadBytes, 0, kPageTailBytes);
                if (auto w = writer.write_chunk(carry_page); !w.ok()) {
                    return w;
                }
                bytes_written += ple::kPlePageBytes;
                carry_rows = 0U;
            }
        }

        const uint64_t rem_rows = row_count - row_cursor;
        if (const uint64_t full_pages = rem_rows / kRowsPerPage; full_pages > 0ULL) {
            batch_buf.resize(static_cast<size_t>(full_pages * ple::kPlePageBytes));
            for (uint64_t p = 0ULL; p < full_pages; ++p) {
                const uint64_t src_row = row_cursor + (p * kRowsPerPage);
                std::byte* const dst_page = batch_buf.data() + (p * ple::kPlePageBytes);
                std::memcpy(dst_page, packed_rows.data() + (src_row * kRowBytes),
                            kPagePayloadBytes);
                std::memset(dst_page + kPagePayloadBytes, 0, kPageTailBytes);
            }
            if (auto w = write_bytes_chunked(writer, batch_buf); !w.ok()) {
                return w;
            }
            bytes_written += batch_buf.size();
            row_cursor += full_pages * kRowsPerPage;
        }

        if (const uint64_t tail = row_count - row_cursor; tail > 0ULL) {
            std::memcpy(carry_page.data(), packed_rows.data() + (row_cursor * kRowBytes),
                        static_cast<size_t>(tail * kRowBytes));
            carry_rows = static_cast<uint32_t>(tail);
        }
        return Result<bool>::success(true);
    }

    Result<bool> flush_tail(WarpWriter& writer) {
        if (carry_rows == 0U) {
            return Result<bool>::success(true);
        }
        const size_t filled_bytes =
            static_cast<size_t>(carry_rows) * static_cast<size_t>(ple::kPleRowBytes);
        std::memset(carry_page.data() + filled_bytes, 0, ple::kPlePageBytes - filled_bytes);
        if (auto w = writer.write_chunk(carry_page); !w.ok()) {
            return w;
        }
        bytes_written += ple::kPlePageBytes;
        carry_rows = 0U;
        return Result<bool>::success(true);
    }
};

Result<bool> stream_ple_section(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                const ConvertOptions& options, const PlePlan& ple_plan) {
    if (auto b = writer.begin_section(kSectionPle, kWarpAlign2M); !b.ok()) {
        return b;
    }

    const uint64_t row_bytes = iq4_nl_row_bytes(ple_plan.row_dim);
    std::vector<uint8_t> packed_chunk;
    PlePagePacker page_packer;

    for (const PleShardSource& src : ple_plan.sources) {
        auto bytes_res = ckpt.tensor_bytes(src.src_name);
        if (!bytes_res.ok()) {
            return Result<bool>::failure(std::move(bytes_res.error));
        }
        const std::span<const std::byte> src_data = *bytes_res.value;
        const uint64_t src_row_bytes =
            static_cast<uint64_t>(ple_plan.row_dim) * static_cast<uint64_t>(dtype_size(src.dtype));
        if (uint64_t expected_src_bytes = 0ULL;
            !checked_mul_u64(src.row_count, src_row_bytes, expected_src_bytes) ||
            src_data.size() != expected_src_bytes) {
            ckpt.advise_dontneed(src.src_name);
            return Result<bool>::failure(
                std::format("PLE shard '{}' byte size mismatch during streaming", src.src_name));
        }

        for (uint64_t r0 = 0ULL; r0 < src.row_count; r0 += kPleStreamChunkRows) {
            const uint64_t chunk_rows = std::min<uint64_t>(kPleStreamChunkRows, src.row_count - r0);
            const uint64_t chunk_src_off = r0 * src_row_bytes;
            const uint64_t chunk_src_len = chunk_rows * src_row_bytes;

            packed_chunk.resize(static_cast<size_t>(chunk_rows * row_bytes));
            auto q_res = quantize_iq4_nl_rows(src_data.subspan(static_cast<size_t>(chunk_src_off),
                                                               static_cast<size_t>(chunk_src_len)),
                                              src.dtype, chunk_rows, ple_plan.row_dim, packed_chunk,
                                              options.num_threads);
            ckpt.advise_dontneed_subrange(src.src_name, chunk_src_off, chunk_src_len);
            if (!q_res.ok()) {
                ckpt.advise_dontneed(src.src_name);
                return Result<bool>::failure(std::format("failed to quantize PLE shard '{}': {}",
                                                         src.src_name, q_res.error));
            }

            if (auto w = page_packer.push_rows(writer, packed_chunk, chunk_rows); !w.ok()) {
                ckpt.advise_dontneed(src.src_name);
                return w;
            }
        }
        ckpt.advise_dontneed(src.src_name);
    }

    if (auto f = page_packer.flush_tail(writer); !f.ok()) {
        return f;
    }

    if (page_packer.bytes_written != ple_plan.section_size) {
        return Result<bool>::failure(
            std::format("internal error: ple written byte count mismatch (expected {}, wrote {})",
                        ple_plan.section_size, page_packer.bytes_written));
    }
    if (auto end_res = writer.end_section(); !end_res.ok()) {
        return Result<bool>::failure(std::move(end_res.error));
    }
    return Result<bool>::success(true);
}

struct PlannedSectionSizes {
    uint64_t meta = 0;
    uint64_t tokenizer = 0;
    uint64_t tensor_index = 0;
    uint64_t readout = 0;
    uint64_t experts_layout = 0;
    uint64_t experts_scales = 0;
    uint64_t experts_prof = 0;
    uint64_t drafter_vocab = 0;
    uint64_t gemma4_unified = 0;
    uint64_t embeddings = 0;
    uint64_t dense = 0;
    uint64_t experts = 0;
    uint64_t ple = 0;
    uint64_t drafter_mtp = 0;
    uint64_t drafter_dflash2 = 0;
    uint64_t vision = 0;
    uint64_t audio = 0;
};

uint64_t compute_planned_warp_file_size(const PlannedSectionSizes& sizes) noexcept {
    uint64_t cur = kWarpHeaderSize;
    uint64_t stored = 0;
    const auto sections = std::to_array<std::pair<uint64_t, uint32_t>>({
        {sizes.meta, kWarpAlign4K},
        {sizes.tokenizer, kWarpAlign4K},
        {sizes.tensor_index, kWarpAlign4K},
        {sizes.readout, kWarpAlign4K},
        {sizes.experts_layout, kWarpAlign4K},
        {sizes.experts_scales, kWarpAlign4K},
        {sizes.experts_prof, kWarpAlign4K},
        {sizes.drafter_vocab, kWarpAlign4K},
        {sizes.gemma4_unified, kWarpAlign4K},
        {sizes.embeddings, kWarpAlign2M},
        {sizes.dense, kWarpAlign2M},
        {sizes.experts, kWarpAlign2M},
        {sizes.ple, kWarpAlign2M},
        {sizes.drafter_mtp, kWarpAlign2M},
        {sizes.drafter_dflash2, kWarpAlign2M},
        {sizes.vision, kWarpAlign2M},
        {sizes.audio, kWarpAlign2M},
    });
    for (const auto& [sz, align] : sections) {
        if (sz == 0ULL) {
            continue;
        }
        if (!checked_round_up_u64(cur, align, cur) ||
            !checked_round_up_u64(sz, kWarpAlign4K, stored) || !checked_add_u64(cur, stored, cur)) {
            return 0ULL;
        }
    }
    return cur;
}

PlannedSectionSizes build_planned_section_sizes(const StreamMetaSections& meta_sections,
                                                const LayoutPlan& layout) noexcept {
    PlannedSectionSizes sizes{
        .meta = meta_sections.meta_text.size(),
        .tokenizer = meta_sections.tokenizer_bytes.size(),
        .tensor_index = meta_sections.tensor_index_text.size(),
        .readout = layout.readout_size,
        .embeddings = layout.embeddings_size,
        .dense = layout.dense_size,
    };
    if (layout.moe_plan.has_value()) {
        const MoePlan& moe = *layout.moe_plan;
        sizes.experts_layout = moe.layout_json_text.size();
        sizes.experts_scales = moe.layout.experts_scales_bytes;
        sizes.experts_prof = moe.prof_bytes.size();
        sizes.experts = moe.layout.total_experts_bytes;
    }
    if (layout.ple_plan.has_value()) {
        sizes.ple = layout.ple_plan->section_size;
    }
    if (layout.drafter_plan.has_value()) {
        sizes.drafter_vocab = layout.drafter_plan->vocab_section_bytes.size();
        if (layout.drafter_plan->section_name == kSectionDrafterDflash2) {
            sizes.drafter_dflash2 = layout.drafter_plan->section_size;
        } else {
            sizes.drafter_mtp = layout.drafter_plan->section_size;
        }
    }
    if (layout.vision_plan.has_value()) {
        sizes.vision = layout.vision_plan->section_size;
    }
    if (layout.audio_plan.has_value()) {
        sizes.audio = layout.audio_plan->section_size;
    }
    if (layout.unified_plan.has_value()) {
        sizes.gemma4_unified = layout.unified_plan->section_size;
    }
    return sizes;
}

Result<bool> write_moe_metadata_sections(WarpWriter& writer, const MoePlan& moe) {
    if (auto s = writer.write_section(kSectionExpertsLayout, kWarpAlign4K,
                                      std::as_bytes(std::span<const char>(moe.layout_json_text)));
        !s.ok()) {
        return Result<bool>::failure(std::move(s.error));
    }
    if (moe.layout.experts_scales_bytes > 0ULL) {
        const auto scales_span = std::as_bytes(std::span<const float>(moe.global_scales));
        if (scales_span.size() != moe.layout.experts_scales_bytes) {
            return Result<bool>::failure("internal error: experts.scales byte size mismatch");
        }
        if (auto s = writer.write_section(kSectionExpertsScales, kWarpAlign4K, scales_span);
            !s.ok()) {
            return Result<bool>::failure(std::move(s.error));
        }
    }
    if (auto s = writer.write_section(kSectionExpertsProf, kWarpAlign4K, moe.prof_bytes); !s.ok()) {
        return Result<bool>::failure(std::move(s.error));
    }
    return Result<bool>::success(true);
}

Result<bool> stream_embeddings_section(WarpWriter& writer, const SafetensorsCheckpoint& ckpt,
                                       const ConvertOptions& options, const LayoutPlan& layout,
                                       const ConvertQuantBackend* quant_backend,
                                       bool validate_finite_bf16) {
    const PlannedTensor& embed_plan = layout.embed_plan;
    if (embed_plan.desc.codec != WarpCodec::BF16 && embed_plan.desc.codec != WarpCodec::F16 &&
        embed_plan.desc.codec != WarpCodec::F32) {
        const std::array<PlannedTensor, 1> single{embed_plan};
        return stream_tensor_section(writer, ckpt,
                                     TensorSectionDesc{
                                         .name = "embeddings",
                                         .plan = single,
                                         .expected_bytes = layout.embeddings_size,
                                         .alignment = kWarpAlign2M,
                                         .validate_finite_bf16 = validate_finite_bf16,
                                     },
                                     options, quant_backend);
    }

    if (auto b = writer.begin_section("embeddings", kWarpAlign2M); !b.ok()) {
        return Result<bool>::failure(std::move(b.error));
    }
    if (auto w =
            stream_passthrough_tensor(writer, ckpt, embed_plan.src_names[0], validate_finite_bf16);
        !w.ok()) {
        return Result<bool>::failure(std::move(w.error));
    }
    if (auto e = writer.end_section(); !e.ok()) {
        return Result<bool>::failure(std::move(e.error));
    }
    return Result<bool>::success(true);
}

Result<bool> stream_optional_trailing_sections(WarpWriter& writer,
                                               const SafetensorsCheckpoint& ckpt,
                                               const ConvertOptions& options,
                                               const LayoutPlan& layout,
                                               const ConvertQuantBackend* quant_backend,
                                               const SafetensorsCheckpoint* drafter_ckpt) {
    if (layout.moe_plan.has_value()) {
        if (auto e = stream_experts_section(writer, ckpt, options, *layout.moe_plan, quant_backend);
            !e.ok()) {
            return Result<bool>::failure(std::move(e.error));
        }
    }
    if (layout.ple_plan.has_value()) {
        if (auto p = stream_ple_section(writer, ckpt, options, *layout.ple_plan); !p.ok()) {
            return Result<bool>::failure(std::move(p.error));
        }
    }
    if (layout.drafter_plan.has_value()) {
        const DrafterPlan& drafter = *layout.drafter_plan;
        if (drafter_ckpt == nullptr) {
            return Result<bool>::failure(std::format(
                "internal error: missing drafter checkpoint for {} section", drafter.section_name));
        }
        const ConvertQuantBackend* dr_backend = drafter.use_quant_backend ? quant_backend : nullptr;
        if (auto dr = stream_tensor_section(writer, *drafter_ckpt,
                                            TensorSectionDesc{
                                                .name = drafter.section_name,
                                                .plan = drafter.tensors,
                                                .expected_bytes = drafter.section_size,
                                                .validate_finite_bf16 =
                                                    drafter.validate_finite_bf16,
                                            },
                                            options, dr_backend);
            !dr.ok()) {
            return Result<bool>::failure(std::move(dr.error));
        }
    }
    if (layout.vision_plan.has_value()) {
        if (auto vis = stream_tensor_section(writer, ckpt,
                                             TensorSectionDesc{
                                                 .name = kSectionVision,
                                                 .plan = layout.vision_plan->tensors,
                                                 .expected_bytes = layout.vision_plan->section_size,
                                                 .validate_finite_bf16 = true,
                                             },
                                             options, nullptr);
            !vis.ok()) {
            return Result<bool>::failure(std::move(vis.error));
        }
    }
    if (layout.audio_plan.has_value()) {
        if (auto aud = stream_tensor_section(writer, ckpt,
                                             TensorSectionDesc{
                                                 .name = kSectionAudio,
                                                 .plan = layout.audio_plan->tensors,
                                                 .expected_bytes = layout.audio_plan->section_size,
                                                 .validate_finite_bf16 = true,
                                             },
                                             options, nullptr);
            !aud.ok()) {
            return Result<bool>::failure(std::move(aud.error));
        }
    }
    return Result<bool>::success(true);
}

} // namespace

Result<WarpWriteSummary> stream_warp_sections(const ConvertOptions& options, WarpArchId arch_id,
                                              const SafetensorsCheckpoint& ckpt,
                                              const StreamMetaSections& meta_sections,
                                              const LayoutPlan& layout,
                                              const ConvertQuantBackend* quant_backend,
                                              const SafetensorsCheckpoint* drafter_ckpt) {
    auto writer_res = WarpWriter::create(options.output_path, arch_id);
    if (!writer_res.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(writer_res.error));
    }
    WarpWriter& writer = *writer_res.value;

    const PlannedSectionSizes planned_sizes = build_planned_section_sizes(meta_sections, layout);
    if (const uint64_t planned_total = compute_planned_warp_file_size(planned_sizes);
        planned_total > 0ULL) {
        writer.preallocate(planned_total);
    }

    if (auto s = writer.write_section(
            "meta", kWarpAlign4K, std::as_bytes(std::span<const char>(meta_sections.meta_text)));
        !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }
    if (auto s = writer.write_section("tokenizer", kWarpAlign4K, meta_sections.tokenizer_bytes);
        !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }
    if (auto s = writer.write_section(
            "tensors.index", kWarpAlign4K,
            std::as_bytes(std::span<const char>(meta_sections.tensor_index_text)));
        !s.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(s.error));
    }
    if (layout.readout_plan.has_value()) {
        if (auto r = write_readout_section(writer, *layout.readout_plan); !r.ok()) {
            return Result<WarpWriteSummary>::failure(std::move(r.error));
        }
    }
    if (layout.moe_plan.has_value()) {
        if (auto m = write_moe_metadata_sections(writer, *layout.moe_plan); !m.ok()) {
            return Result<WarpWriteSummary>::failure(std::move(m.error));
        }
    }
    if (layout.drafter_plan.has_value() && !layout.drafter_plan->vocab_section_bytes.empty()) {
        if (auto v = writer.write_section(
                kSectionDrafterVocab, kWarpAlign4K,
                std::as_bytes(std::span<const uint8_t>(layout.drafter_plan->vocab_section_bytes)));
            !v.ok()) {
            return Result<WarpWriteSummary>::failure(std::move(v.error));
        }
    }
    if (layout.unified_plan.has_value()) {
        const TensorSectionDesc unified_sec{
            .name = kSectionGemma4Unified,
            .plan = layout.unified_plan->tensors,
            .expected_bytes = layout.unified_plan->section_size,
            .alignment = kWarpAlign4K,
            .validate_finite_bf16 = true,
        };
        if (auto uni = stream_tensor_section(writer, ckpt, unified_sec, options, nullptr);
            !uni.ok()) {
            return Result<WarpWriteSummary>::failure(std::move(uni.error));
        }
    }
    const bool strict_bf16 = (arch_id == WarpArchId::EMBEDDING_GEMMA2);
    if (auto emb =
            stream_embeddings_section(writer, ckpt, options, layout, quant_backend, strict_bf16);
        !emb.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(emb.error));
    }
    if (auto d = stream_tensor_section(writer, ckpt,
                                       TensorSectionDesc{
                                           .name = "dense",
                                           .plan = layout.dense_plan,
                                           .expected_bytes = layout.dense_size,
                                           .validate_finite_bf16 = strict_bf16,
                                       },
                                       options, quant_backend);
        !d.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(d.error));
    }
    if (auto trail = stream_optional_trailing_sections(writer, ckpt, options, layout, quant_backend,
                                                       drafter_ckpt);
        !trail.ok()) {
        return Result<WarpWriteSummary>::failure(std::move(trail.error));
    }
    return writer.finalize();
}

} // namespace warp::detail
