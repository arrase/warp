#include "dflash2_head_topk.hpp"
#include "golden.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

constexpr int32_t kSentinelId = -777;
constexpr uint32_t kSentinelNanBits = 0x7FC01234U;
constexpr int kScratchSentinelByte = 0xA5;
constexpr int32_t kTopK = 16;

[[nodiscard]] float sentinel_nan() noexcept {
    float v = 0.0F;
    std::memcpy(&v, &kSentinelNanBits, sizeof(v));
    return v;
}

[[nodiscard]] uint32_t f32_bits(float v) noexcept {
    uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// Clean-room FP64 OCP FP8 E4M3FN decoder (independent of CUDA FP8 headers).
[[nodiscard]] double decode_e4m3_f64(uint8_t code) noexcept {
    if ((code & 0x7FU) == 0x7FU) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double sign = ((code & 0x80U) != 0U) ? -1.0 : 1.0;
    const int exp = static_cast<int>((code >> 3U) & 0x0FU);
    const int mant = static_cast<int>(code & 0x07U);
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    return sign * std::ldexp(1.0 + (static_cast<double>(mant) / 8.0), exp - 7);
}

[[nodiscard]] std::array<double, 256U> build_e4m3_lut() noexcept {
    std::array<double, 256U> lut{};
    for (uint32_t c = 0U; c < 256U; ++c) {
        lut[c] = decode_e4m3_f64(static_cast<uint8_t>(c));
    }
    return lut;
}

[[nodiscard]] uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

// Generates a finite E4M3 code in modest dynamic range (exponents 4..8, signed) avoiding NaN
// codes 0x7F and 0xFF.
[[nodiscard]] uint8_t random_finite_e4m3(uint32_t& rng) noexcept {
    const uint32_t r = xorshift32(rng);
    const uint8_t sign = static_cast<uint8_t>((r & 1U) << 7U);
    const uint8_t exp = static_cast<uint8_t>(3U + ((r >> 1U) % 7U)); // 3..9 -> 2^-4 .. 2^2
    const uint8_t mant = static_cast<uint8_t>((r >> 8U) & 0x07U);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(exp << 3U) | mant);
}

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    explicit DevBuf(size_t n) : count(n) {
        if (n > 0U) {
            void* raw = nullptr;
            EXPECT_EQ(cudaMalloc(&raw, n * sizeof(T)), cudaSuccess);
            ptr = static_cast<T*>(raw);
        }
    }
    explicit DevBuf(const std::vector<T>& src) : DevBuf(src.size()) { upload(src); }
    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& src) const {
        ASSERT_EQ(src.size(), count);
        if (count > 0U) {
            ASSERT_EQ(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> dst(count);
        if (count > 0U) {
            EXPECT_EQ(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }
        return dst;
    }

    void fill_value(T value) const {
        const std::vector<T> host(count, value);
        upload(host);
    }

    void fill_bytes(int byte_val) const {
        if (count > 0U) {
            ASSERT_EQ(cudaMemset(ptr, byte_val, count * sizeof(T)), cudaSuccess);
        }
    }
};

struct RefTopK {
    std::vector<int32_t> ids;
    std::vector<float> logits;
};

// Independent FP64 host reference with exact descending score + ascending token_id tie-breaking.
[[nodiscard]] RefTopK compute_reference_topk(const std::vector<__nv_bfloat16>& x_bf16,
                                             const std::vector<uint8_t>& lm_head_fp8,
                                             float scale_inv, const std::vector<int32_t>& row_ids,
                                             int32_t cols, int32_t hidden_size, int32_t vocab_size,
                                             int32_t top_k) {
    static const std::array<double, 256U> kLut = build_e4m3_lut();

    std::vector<int32_t> valid_ids;
    valid_ids.reserve(row_ids.size());
    for (const int32_t id : row_ids) {
        if (id >= 0 && id < vocab_size) {
            valid_ids.push_back(id);
        }
    }

    std::vector<double> x_f64(static_cast<size_t>(cols) * static_cast<size_t>(hidden_size));
    for (size_t i = 0U; i < x_f64.size(); ++i) {
        x_f64[i] = static_cast<double>(__bfloat162float(x_bf16[i]));
    }

    RefTopK out;
    out.ids.assign(static_cast<size_t>(cols) * static_cast<size_t>(top_k), -1);
    out.logits.assign(static_cast<size_t>(cols) * static_cast<size_t>(top_k),
                      -std::numeric_limits<float>::infinity());

    struct Candidate {
        float score = 0.0F;
        int32_t id = -1;
    };
    std::vector<Candidate> cands(valid_ids.size());

    for (int32_t c = 0; c < cols; ++c) {
        const double* const x_row = x_f64.data() + (static_cast<size_t>(c) * hidden_size);
        for (size_t r = 0U; r < valid_ids.size(); ++r) {
            const int32_t tok_id = valid_ids[r];
            const uint8_t* const w_row =
                lm_head_fp8.data() + (static_cast<size_t>(tok_id) * hidden_size);
            double dot = 0.0;
            for (int32_t k = 0; k < hidden_size; ++k) {
                dot += x_row[k] * kLut[w_row[k]];
            }
            const float score = static_cast<float>(dot * static_cast<double>(scale_inv));
            cands[r] = {.score = (score == 0.0F) ? 0.0F : score, .id = tok_id};
        }

        const size_t keep = std::min<size_t>(static_cast<size_t>(top_k), cands.size());
        std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep),
                          cands.end(), [](const Candidate& a, const Candidate& b) {
                              if (a.score != b.score) {
                                  return a.score > b.score;
                              }
                              return a.id < b.id;
                          });

        for (size_t rank = 0U; rank < keep; ++rank) {
            const size_t idx = (static_cast<size_t>(c) * static_cast<size_t>(top_k)) + rank;
            out.ids[idx] = cands[rank].id;
            out.logits[idx] = cands[rank].score;
        }
    }
    return out;
}

void verify_bit_exact_parity(const std::vector<int32_t>& ids_a, const std::vector<float>& logits_a,
                             const std::vector<int32_t>& ids_b, const std::vector<float>& logits_b,
                             const char* label) {
    ASSERT_EQ(ids_a.size(), ids_b.size()) << label;
    ASSERT_EQ(logits_a.size(), logits_b.size()) << label;
    for (size_t i = 0U; i < ids_a.size(); ++i) {
        EXPECT_EQ(ids_a[i], ids_b[i]) << label << " id mismatch at idx=" << i;
        EXPECT_EQ(f32_bits(logits_a[i]), f32_bits(logits_b[i]))
            << label << " logit bits mismatch at idx=" << i << " a=" << logits_a[i]
            << " b=" << logits_b[i];
    }
}

void verify_against_reference(const std::vector<int32_t>& got_ids,
                              const std::vector<float>& got_logits, const RefTopK& ref,
                              int32_t cols, int32_t top_k, float max_logit_tol, const char* label) {
    ASSERT_EQ(got_ids.size(), ref.ids.size()) << label;
    ASSERT_EQ(got_logits.size(), ref.logits.size()) << label;
    for (int32_t c = 0; c < cols; ++c) {
        for (int32_t r = 0; r < top_k; ++r) {
            const size_t idx = (static_cast<size_t>(c) * static_cast<size_t>(top_k)) + r;
            EXPECT_NE(got_ids[idx], kSentinelId)
                << label << " untouched sentinel id at col=" << c << " rank=" << r;
            EXPECT_FALSE(std::isnan(got_logits[idx]))
                << label << " untouched NaN sentinel logit at col=" << c << " rank=" << r;
            EXPECT_EQ(got_ids[idx], ref.ids[idx])
                << label << " id mismatch at col=" << c << " rank=" << r
                << " got_logit=" << got_logits[idx] << " ref_logit=" << ref.logits[idx];
            if (ref.ids[idx] < 0) {
                EXPECT_TRUE(std::isinf(got_logits[idx]) && got_logits[idx] < 0.0F)
                    << label << " expected -INF for empty slot at col=" << c << " rank=" << r;
            } else {
                const float err = std::fabs(got_logits[idx] - ref.logits[idx]);
                EXPECT_LE(err, max_logit_tol)
                    << label << " logit error at col=" << c << " rank=" << r
                    << " got=" << got_logits[idx] << " ref=" << ref.logits[idx];
            }
        }
    }
}

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

TEST(Dflash2HeadTopKGpuTest, NegativeControlsAndScratchSizing) {
    // Scratch sizing invalid cases.
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(0, 7, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(-128, 7, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(127, 7, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(25000, 7, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(25088, 0, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(25088, -7, 16), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(25088, 7, 0), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(25088, 7, 17), 0U);
    EXPECT_EQ(dflash2_head_topk_scratch_bytes(3000000, 28, 16), 0U);

    // Valid production scratch sizes (must stay within 4 MiB working scratch even for cols = 112).
    const size_t s7 = dflash2_head_topk_scratch_bytes(25088, 7, 16);
    const size_t s14 = dflash2_head_topk_scratch_bytes(25088, 14, 16);
    const size_t s21 = dflash2_head_topk_scratch_bytes(25088, 21, 16);
    const size_t s28 = dflash2_head_topk_scratch_bytes(25088, 28, 16);
    const size_t s112 = dflash2_head_topk_scratch_bytes(25088, 112, 16);
    EXPECT_GT(s7, 0U);
    EXPECT_EQ(s14, 2U * s7);
    EXPECT_EQ(s21, 3U * s7);
    EXPECT_GT(s28, s21);
    EXPECT_LE(s112, 4U * 1024U * 1024U);

    // Allocate minimal valid device buffers for negative API control tests.
    constexpr int32_t kRows = 128;
    constexpr int32_t kCols = 7;
    constexpr int32_t kHidden = 64;
    constexpr int32_t kVocab = 128;
    const size_t req_scratch = dflash2_head_topk_scratch_bytes(kRows, kCols, kTopK);
    ASSERT_GT(req_scratch, 0U);

    const DevBuf<__nv_bfloat16> d_x(static_cast<size_t>(kCols * kHidden));
    const DevBuf<uint8_t> d_w(static_cast<size_t>(kVocab * kHidden));
    const DevBuf<float> d_scale(1U);
    const DevBuf<int32_t> d_row_ids(static_cast<size_t>(kRows));
    DevBuf<int32_t> d_ids_out(static_cast<size_t>(kCols * kTopK));
    DevBuf<float> d_logits_out(static_cast<size_t>(kCols * kTopK));
    DevBuf<uint8_t> d_scratch(req_scratch);

    Dflash2HeadTopKParams base{};
    base.d_x_bf16 = d_x.ptr;
    base.d_lm_head_fp8 = d_w.ptr;
    base.d_lm_head_scale_inv = d_scale.ptr;
    base.d_row_ids = d_row_ids.ptr;
    base.padded_rows = kRows;
    base.cols = kCols;
    base.hidden_size = kHidden;
    base.vocab_size = kVocab;
    base.top_k = kTopK;
    base.d_topk_ids_out = d_ids_out.ptr;
    base.d_topk_logits_out = d_logits_out.ptr;
    base.d_scratch = d_scratch.ptr;
    base.scratch_bytes = req_scratch;

    auto expect_invalid_both = [](const Dflash2HeadTopKParams& p, const char* what) {
        EXPECT_EQ(dflash2_head_topk_fp8_sm120(p, nullptr), WARP_ERR_INVALID_ARG) << what;
    };

    {
        Dflash2HeadTopKParams p = base;
        p.padded_rows = 127;
        expect_invalid_both(p, "padded_rows % 128 != 0 (127)");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.padded_rows = 192;
        expect_invalid_both(p, "padded_rows % 128 != 0 (192)");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.padded_rows = 0;
        expect_invalid_both(p, "padded_rows == 0");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.cols = 0;
        expect_invalid_both(p, "cols == 0");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.hidden_size = 96;
        expect_invalid_both(p, "hidden_size % 64 != 0");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.vocab_size = 0;
        expect_invalid_both(p, "vocab_size == 0");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.top_k = 0;
        expect_invalid_both(p, "top_k == 0");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.top_k = 17;
        expect_invalid_both(p, "top_k > 16");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.scratch_bytes = req_scratch - 1U;
        expect_invalid_both(p, "scratch_bytes too small");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_x_bf16 = nullptr;
        expect_invalid_both(p, "null d_x_bf16");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_lm_head_fp8 = nullptr;
        expect_invalid_both(p, "null d_lm_head_fp8");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_lm_head_scale_inv = nullptr;
        expect_invalid_both(p, "null d_lm_head_scale_inv");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_row_ids = nullptr;
        expect_invalid_both(p, "null d_row_ids");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_topk_ids_out = nullptr;
        expect_invalid_both(p, "null d_topk_ids_out");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_topk_logits_out = nullptr;
        expect_invalid_both(p, "null d_topk_logits_out");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_scratch = nullptr;
        expect_invalid_both(p, "null d_scratch");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_x_bf16 = base.d_x_bf16 + 1;
        expect_invalid_both(p, "misaligned d_x_bf16");
    }
    {
        Dflash2HeadTopKParams p = base;
        p.d_lm_head_fp8 = base.d_lm_head_fp8 + 1;
        expect_invalid_both(p, "misaligned d_lm_head_fp8");
    }
}

TEST(Dflash2HeadTopKGpuTest, SyntheticSweepSm120AndSm120aExactParity) {
    struct CaseSpec {
        int32_t padded_rows;
        int32_t cols;
        int32_t hidden_size;
        int32_t vocab_size;
        uint32_t seed;
    };

    // Exercises:
    // - cols = 7, 14, 21 (sliced Capacity = 8, 16, 24)
    // - cols = 28, 40 (wide MMA TileColumns = 32, 64)
    // - cols = 70 (multi-chunk 64 + 6 crossing wide MMA + sliced)
    // - padded_rows = 128 (direct merge, no intermediate reduce)
    // - padded_rows = 4224 (33*128 -> exercises 32-way reduce_kernel + merge_kernel)
    // - hidden_size = 64 (non-multiple of 256), 256, and 2048 (production hidden)
    const std::vector<CaseSpec> cases = {
        {.padded_rows = 4224, .cols = 7, .hidden_size = 256, .vocab_size = 4500, .seed = 101U},
        {.padded_rows = 4224, .cols = 14, .hidden_size = 256, .vocab_size = 4500, .seed = 202U},
        {.padded_rows = 4224, .cols = 21, .hidden_size = 256, .vocab_size = 4500, .seed = 303U},
        {.padded_rows = 4224, .cols = 28, .hidden_size = 256, .vocab_size = 4500, .seed = 404U},
        {.padded_rows = 512, .cols = 40, .hidden_size = 256, .vocab_size = 600, .seed = 505U},
        {.padded_rows = 512, .cols = 70, .hidden_size = 256, .vocab_size = 600, .seed = 606U},
        {.padded_rows = 128, .cols = 7, .hidden_size = 64, .vocab_size = 200, .seed = 707U},
        {.padded_rows = 256, .cols = 7, .hidden_size = 2048, .vocab_size = 300, .seed = 808U},
        {.padded_rows = 256, .cols = 28, .hidden_size = 2048, .vocab_size = 300, .seed = 909U},
    };

    for (const CaseSpec& cs : cases) {
        uint32_t rng = cs.seed;
        const float scale_inv = 0.0025F;

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(cs.cols) *
                                       static_cast<size_t>(cs.hidden_size));
        for (__nv_bfloat16& v : h_x) {
            const float f =
                (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
            v = __float2bfloat16_rn(f);
        }

        std::vector<uint8_t> h_w(static_cast<size_t>(cs.vocab_size) *
                                 static_cast<size_t>(cs.hidden_size));
        for (uint8_t& b : h_w) {
            b = random_finite_e4m3(rng);
        }

        // Build row_ids with valid unique token IDs + middle -1 sentinels + 64-row -1 tail.
        std::vector<int32_t> perm(static_cast<size_t>(cs.vocab_size));
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = perm.size() - 1U; i > 0U; --i) {
            const size_t j = xorshift32(rng) % (i + 1U);
            std::swap(perm[i], perm[j]);
        }

        std::vector<int32_t> h_row_ids(static_cast<size_t>(cs.padded_rows), -1);
        const int32_t tail_start = cs.padded_rows - 64;
        size_t perm_pos = 0U;
        for (int32_t r = 0; r < tail_start; ++r) {
            // Insert -1 sentinels inside dynamic ctx slots (every 17th slot) while ensuring plenty
            // of valid entries.
            if (r >= 32 && (r % 17) == 0) {
                h_row_ids[static_cast<size_t>(r)] = -1;
            } else {
                h_row_ids[static_cast<size_t>(r)] = perm[perm_pos++];
            }
        }

        const RefTopK ref = compute_reference_topk(h_x, h_w, scale_inv, h_row_ids, cs.cols,
                                                   cs.hidden_size, cs.vocab_size, kTopK);

        const size_t scratch_sz = dflash2_head_topk_scratch_bytes(cs.padded_rows, cs.cols, kTopK);
        ASSERT_GT(scratch_sz, 0U);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(h_w);
        const DevBuf<float> d_scale(std::vector<float>{scale_inv});
        const DevBuf<int32_t> d_row_ids(h_row_ids);
        DevBuf<int32_t> d_ids_out(static_cast<size_t>(cs.cols * kTopK));
        DevBuf<float> d_logits_out(static_cast<size_t>(cs.cols * kTopK));
        DevBuf<uint8_t> d_scratch(scratch_sz);

        Dflash2HeadTopKParams params{};
        params.d_x_bf16 = d_x.ptr;
        params.d_lm_head_fp8 = d_w.ptr;
        params.d_lm_head_scale_inv = d_scale.ptr;
        params.d_row_ids = d_row_ids.ptr;
        params.padded_rows = cs.padded_rows;
        params.cols = cs.cols;
        params.hidden_size = cs.hidden_size;
        params.vocab_size = cs.vocab_size;
        params.top_k = kTopK;
        params.d_topk_ids_out = d_ids_out.ptr;
        params.d_topk_logits_out = d_logits_out.ptr;
        params.d_scratch = d_scratch.ptr;
        params.scratch_bytes = scratch_sz;
        params.use_pdl = false;

        // Sentinel pre-fill + run baseline sm_120 (Gate B2 winner: 1.00x parity vs sm_120a).
        d_ids_out.fill_value(kSentinelId);
        d_logits_out.fill_value(sentinel_nan());
        d_scratch.fill_bytes(kScratchSentinelByte);
        ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, nullptr), WARP_OK);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::vector<int32_t> sm120_ids = d_ids_out.download();
        const std::vector<float> sm120_logits = d_logits_out.download();

        const std::string tag = "rows=" + std::to_string(cs.padded_rows) +
                                " cols=" + std::to_string(cs.cols) +
                                " H=" + std::to_string(cs.hidden_size);
        verify_against_reference(sm120_ids, sm120_logits, ref, cs.cols, kTopK, 5.0e-4F,
                                 tag.c_str());
    }
}

TEST(Dflash2HeadTopKGpuTest, DeterministicExactTieBreakingLowerIdWins) {
    constexpr int32_t kRows = 512;
    constexpr int32_t kHidden = 256;
    constexpr int32_t kVocab = 1024;
    constexpr float kScaleInv = 0.125F;

    // 40 distinct token IDs placed in scrambled order across all 4 producer CTAs (128-row) / 8
    // producer CTAs (64-row), all pointing to identical FP8 weight rows so scores tie bit-exactly.
    const std::vector<int32_t> tied_ids = {
        950, 12,  777, 3,   420, 19,  88,  0,   512, 7,   640, 25,  101, 4,   333, 15,  999, 2,
        61,  808, 11,  270, 5,   144, 73,  9,   600, 31,  18,  45,  222, 6,   10,  1,   89,  14,
        77,  13,  8,   16,
    };
    std::vector<int32_t> expected_sorted = tied_ids;
    std::sort(expected_sorted.begin(), expected_sorted.end());

    // Build weights: every tied row has identical FP8 bytes (E4M3 0x38 = +1.0); all other rows
    // have E4M3 0xB8 = -1.0 so tied rows strictly dominate for positive x, tie at 0 for zero x,
    // and tie at negative scores for negative x (when all non-tied rows are -1 sentinels).
    std::vector<uint8_t> h_w(static_cast<size_t>(kVocab) * static_cast<size_t>(kHidden), 0xB8U);
    for (const int32_t id : tied_ids) {
        std::fill_n(h_w.data() + (static_cast<size_t>(id) * kHidden), kHidden, uint8_t{0x38U});
    }

    // Place tied_ids scattered across all 512 slots, with -1 sentinels everywhere else.
    std::vector<int32_t> h_row_ids(static_cast<size_t>(kRows), -1);
    for (size_t i = 0U; i < tied_ids.size(); ++i) {
        const size_t slot = ((i * 11U) + 3U) % static_cast<size_t>(kRows - 64);
        h_row_ids[slot] = tied_ids[i];
    }

    for (const int32_t cols : {7, 28}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(cols) * static_cast<size_t>(kHidden));
        for (int32_t c = 0; c < cols; ++c) {
            // Mix positive (+0.5), exact zero (+0.0 / -0.0), and negative (-0.5) columns.
            float val = 0.5F;
            if ((c % 3) == 1) {
                val = ((c & 1) != 0) ? -0.0F : 0.0F;
            } else if ((c % 3) == 2) {
                val = -0.5F;
            }
            std::fill_n(h_x.data() + (static_cast<size_t>(c) * kHidden), kHidden,
                        __float2bfloat16_rn(val));
        }

        const size_t scratch_sz = dflash2_head_topk_scratch_bytes(kRows, cols, kTopK);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(h_w);
        const DevBuf<float> d_scale(std::vector<float>{kScaleInv});
        const DevBuf<int32_t> d_row_ids(h_row_ids);
        DevBuf<int32_t> d_ids_out(static_cast<size_t>(cols * kTopK));
        DevBuf<float> d_logits_out(static_cast<size_t>(cols * kTopK));
        DevBuf<uint8_t> d_scratch(scratch_sz);

        Dflash2HeadTopKParams params{};
        params.d_x_bf16 = d_x.ptr;
        params.d_lm_head_fp8 = d_w.ptr;
        params.d_lm_head_scale_inv = d_scale.ptr;
        params.d_row_ids = d_row_ids.ptr;
        params.padded_rows = kRows;
        params.cols = cols;
        params.hidden_size = kHidden;
        params.vocab_size = kVocab;
        params.top_k = kTopK;
        params.d_topk_ids_out = d_ids_out.ptr;
        params.d_topk_logits_out = d_logits_out.ptr;
        params.d_scratch = d_scratch.ptr;
        params.scratch_bytes = scratch_sz;

        d_ids_out.fill_value(kSentinelId);
        d_logits_out.fill_value(sentinel_nan());
        d_scratch.fill_bytes(kScratchSentinelByte);
        ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, nullptr), WARP_OK);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const std::vector<int32_t> got_ids = d_ids_out.download();
        const std::vector<float> got_logits = d_logits_out.download();
        for (int32_t c = 0; c < cols; ++c) {
            float expected_score = 16.0F; // 256 * 0.5 * 1.0 * 0.125
            if ((c % 3) == 1) {
                expected_score = 0.0F;
            } else if ((c % 3) == 2) {
                expected_score = -16.0F;
            }
            for (int32_t r = 0; r < kTopK; ++r) {
                const size_t idx = (static_cast<size_t>(c) * kTopK) + static_cast<size_t>(r);
                EXPECT_EQ(got_ids[idx], expected_sorted[static_cast<size_t>(r)])
                    << "cols=" << cols << " col=" << c << " rank=" << r;
                EXPECT_FLOAT_EQ(got_logits[idx], expected_score)
                    << "cols=" << cols << " col=" << c << " rank=" << r;
            }
        }
    }
}

TEST(Dflash2HeadTopKGpuTest, SentinelOobSafetyAndUnderfilledShortlist) {
    // Tightly allocated vocab_size = 16 with only 5 valid rows scattered among 251 (-1 / -42)
    // sentinels. Exercises zero OOB reads under compute-sanitizer --tool memcheck --padding 65536
    // and verifies unused ranks emit id == -1 and logit == -INFINITY.
    constexpr int32_t kRows = 256;
    constexpr int32_t kHidden = 128;
    constexpr int32_t kVocab = 16;
    constexpr float kScaleInv = 0.25F;

    uint32_t rng = 4242U;
    std::vector<uint8_t> h_w(static_cast<size_t>(kVocab * kHidden));
    for (uint8_t& b : h_w) {
        b = random_finite_e4m3(rng);
    }

    std::vector<int32_t> h_row_ids(static_cast<size_t>(kRows), -1);
    h_row_ids[0] = -42;
    h_row_ids[5] = 15;
    h_row_ids[63] = 2;
    h_row_ids[128] = 9;
    h_row_ids[190] = 0;
    h_row_ids[255] = 7;

    for (const int32_t cols : {7, 28}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(cols * kHidden));
        for (__nv_bfloat16& v : h_x) {
            const float f =
                (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
            v = __float2bfloat16_rn(f);
        }

        const RefTopK ref =
            compute_reference_topk(h_x, h_w, kScaleInv, h_row_ids, cols, kHidden, kVocab, kTopK);
        const size_t scratch_sz = dflash2_head_topk_scratch_bytes(kRows, cols, kTopK);

        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(h_w);
        const DevBuf<float> d_scale(std::vector<float>{kScaleInv});
        const DevBuf<int32_t> d_row_ids(h_row_ids);
        DevBuf<int32_t> d_ids_out(static_cast<size_t>(cols * kTopK));
        DevBuf<float> d_logits_out(static_cast<size_t>(cols * kTopK));
        DevBuf<uint8_t> d_scratch(scratch_sz);

        Dflash2HeadTopKParams params{};
        params.d_x_bf16 = d_x.ptr;
        params.d_lm_head_fp8 = d_w.ptr;
        params.d_lm_head_scale_inv = d_scale.ptr;
        params.d_row_ids = d_row_ids.ptr;
        params.padded_rows = kRows;
        params.cols = cols;
        params.hidden_size = kHidden;
        params.vocab_size = kVocab;
        params.top_k = kTopK;
        params.d_topk_ids_out = d_ids_out.ptr;
        params.d_topk_logits_out = d_logits_out.ptr;
        params.d_scratch = d_scratch.ptr;
        params.scratch_bytes = scratch_sz;

        d_ids_out.fill_value(kSentinelId);
        d_logits_out.fill_value(sentinel_nan());
        d_scratch.fill_bytes(kScratchSentinelByte);
        ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, nullptr), WARP_OK);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::vector<int32_t> sm120_ids = d_ids_out.download();
        const std::vector<float> sm120_logits = d_logits_out.download();

        verify_against_reference(sm120_ids, sm120_logits, ref, cols, kTopK, 5.0e-4F, "underfilled");
    }
}

TEST(Dflash2HeadTopKGpuTest, PdlAndCudaGraphReplayBitExact) {
    constexpr int32_t kRows = 4224;
    constexpr int32_t kHidden = 256;
    constexpr int32_t kVocab = 4500;
    constexpr float kScaleInv = 0.004F;

    uint32_t rng = 7777U;
    std::vector<uint8_t> h_w(static_cast<size_t>(kVocab * kHidden));
    for (uint8_t& b : h_w) {
        b = random_finite_e4m3(rng);
    }
    std::vector<int32_t> h_row_ids(static_cast<size_t>(kRows), -1);
    for (int32_t r = 0; r < kRows - 64; ++r) {
        h_row_ids[static_cast<size_t>(r)] = r;
    }

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    for (const int32_t cols : {7, 28}) {
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(cols * kHidden));
        for (__nv_bfloat16& v : h_x) {
            const float f =
                (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
            v = __float2bfloat16_rn(f);
        }

        const size_t scratch_sz = dflash2_head_topk_scratch_bytes(kRows, cols, kTopK);
        const DevBuf<__nv_bfloat16> d_x(h_x);
        const DevBuf<uint8_t> d_w(h_w);
        const DevBuf<float> d_scale(std::vector<float>{kScaleInv});
        const DevBuf<int32_t> d_row_ids(h_row_ids);
        DevBuf<int32_t> d_ids_out(static_cast<size_t>(cols * kTopK));
        DevBuf<float> d_logits_out(static_cast<size_t>(cols * kTopK));
        DevBuf<uint8_t> d_scratch(scratch_sz);

        Dflash2HeadTopKParams params{};
        params.d_x_bf16 = d_x.ptr;
        params.d_lm_head_fp8 = d_w.ptr;
        params.d_lm_head_scale_inv = d_scale.ptr;
        params.d_row_ids = d_row_ids.ptr;
        params.padded_rows = kRows;
        params.cols = cols;
        params.hidden_size = kHidden;
        params.vocab_size = kVocab;
        params.top_k = kTopK;
        params.d_topk_ids_out = d_ids_out.ptr;
        params.d_topk_logits_out = d_logits_out.ptr;
        params.d_scratch = d_scratch.ptr;
        params.scratch_bytes = scratch_sz;

        // Eager without PDL.
        params.use_pdl = false;
        d_ids_out.fill_value(kSentinelId);
        d_logits_out.fill_value(sentinel_nan());
        d_scratch.fill_bytes(kScratchSentinelByte);
        ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, stream), WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const std::vector<int32_t> eager_ids = d_ids_out.download();
        const std::vector<float> eager_logits = d_logits_out.download();

        // Capture & replay inside PdlScope with use_pdl = true.
        params.use_pdl = true;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        {
            const warp::PdlScope pdl_scope;
            EXPECT_EQ(dflash2_head_topk_fp8_sm120(params, stream), WARP_OK);
        }
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_NE(graph, nullptr);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0ULL), cudaSuccess);

        d_ids_out.fill_value(kSentinelId);
        d_logits_out.fill_value(sentinel_nan());
        d_scratch.fill_bytes(kScratchSentinelByte);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const std::vector<int32_t> graph_ids = d_ids_out.download();
        const std::vector<float> graph_logits = d_logits_out.download();

        EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);

        verify_bit_exact_parity(eager_ids, eager_logits, graph_ids, graph_logits,
                                "pdl_graph_sm120");
    }

    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(Dflash2HeadTopKGpuTest, RealGoldenTraceDflash2Parity) {
    const std::filesystem::path trace_dir =
        source_root() / ".warp_golden" / "phase23" / "dflash2_trace_real";
    const std::filesystem::path warp_path =
        source_root() / ".warp_golden" / "qwen4:35b-a3b.warp";

    if (!std::filesystem::exists(trace_dir) || !std::filesystem::exists(warp_path)) {
        GTEST_SKIP() << "Missing .warp_golden/phase23/dflash2_trace_real or qwen4:35b-a3b.warp";
    }

    auto pkg_res = GoldenPackage::open(trace_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto norm_res = pkg.read_f32("trace.final_norm_f32");
    ASSERT_TRUE(norm_res.ok()) << norm_res.error;
    auto row_ids_res = pkg.read_i32("inputs.row_ids_padded_i32");
    ASSERT_TRUE(row_ids_res.ok()) << row_ids_res.error;
    auto scale_res = pkg.read_f32("inputs.lm_head_scale_inv_f32");
    ASSERT_TRUE(scale_res.ok()) << scale_res.error;
    auto golden_ids_res = pkg.read_i32("trace.head_topk_ids_i32");
    ASSERT_TRUE(golden_ids_res.ok()) << golden_ids_res.error;
    auto golden_logits_res = pkg.read_f32("trace.head_topk_logits_f32");
    ASSERT_TRUE(golden_logits_res.ok()) << golden_logits_res.error;

    constexpr int32_t kCols = 7;
    constexpr int32_t kHidden = 2048;
    constexpr int32_t kVocab = 248320;
    constexpr int32_t kPaddedRows = 25088;

    ASSERT_EQ(norm_res.value->size(), static_cast<size_t>(kCols * kHidden));
    ASSERT_EQ(row_ids_res.value->size(), static_cast<size_t>(kPaddedRows));
    ASSERT_EQ(scale_res.value->size(), 1U);
    ASSERT_EQ(golden_ids_res.value->size(), static_cast<size_t>(kCols * kTopK));
    ASSERT_EQ(golden_logits_res.value->size(), static_cast<size_t>(kCols * kTopK));

    // Read real FP8 lm_head.weight [248320, 2048] from qwen4:35b-a3b.warp.
    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;
    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;

    const WarpTensorDesc* lm_head_desc = nullptr;
    for (const WarpTensorDesc& t : idx_res.value->tensors) {
        if (t.name == "model.language_model.lm_head.weight") {
            lm_head_desc = &t;
            break;
        }
    }
    ASSERT_NE(lm_head_desc, nullptr) << "qwen4:35b-a3b.warp missing lm_head.weight";
    ASSERT_EQ(lm_head_desc->codec, WarpCodec::FP8);
    ASSERT_EQ(lm_head_desc->shape.size(), 2U);
    ASSERT_EQ(lm_head_desc->shape[0], static_cast<uint64_t>(kVocab));
    ASSERT_EQ(lm_head_desc->shape[1], static_cast<uint64_t>(kHidden));
    EXPECT_FLOAT_EQ(lm_head_desc->global_scale, (*scale_res.value)[0]);

    const SectionEntry* dense_sec = wf.find_section(lm_head_desc->section);
    ASSERT_NE(dense_sec, nullptr);
    std::vector<uint8_t> h_lm_head(static_cast<size_t>(lm_head_desc->data_size));
    auto rd_res = wf.read_range_into(
        dense_sec->offset + lm_head_desc->data_offset, lm_head_desc->data_size,
        reinterpret_cast<std::byte*>(h_lm_head.data()), 1U, WarpReadMode::BufferedOnly);
    ASSERT_TRUE(rd_res.ok()) << rd_res.error;

    std::vector<__nv_bfloat16> h_x7(static_cast<size_t>(kCols * kHidden));
    for (size_t i = 0U; i < h_x7.size(); ++i) {
        h_x7[i] = __float2bfloat16_rn((*norm_res.value)[i]);
    }

    // Tile 4 copies for cols = 28 to cross-check wide-MMA parity against cols = 7 sliced on real
    // Qwen4 weights.
    constexpr int32_t kColsWide = 28;
    std::vector<__nv_bfloat16> h_x28(static_cast<size_t>(kColsWide * kHidden));
    for (int32_t rep = 0; rep < 4; ++rep) {
        std::copy(h_x7.begin(), h_x7.end(),
                  h_x28.begin() + (static_cast<std::ptrdiff_t>(rep) * kCols * kHidden));
    }

    const size_t scratch_sz = dflash2_head_topk_scratch_bytes(kPaddedRows, kColsWide, kTopK);
    ASSERT_GT(scratch_sz, 0U);

    const DevBuf<uint8_t> d_lm_head(h_lm_head);
    const DevBuf<float> d_scale(*scale_res.value);
    const DevBuf<int32_t> d_row_ids(*row_ids_res.value);
    const DevBuf<__nv_bfloat16> d_x7(h_x7);
    const DevBuf<__nv_bfloat16> d_x28(h_x28);
    DevBuf<int32_t> d_ids_out(static_cast<size_t>(kColsWide * kTopK));
    DevBuf<float> d_logits_out(static_cast<size_t>(kColsWide * kTopK));
    DevBuf<uint8_t> d_scratch(scratch_sz);

    Dflash2HeadTopKParams params{};
    params.d_x_bf16 = d_x7.ptr;
    params.d_lm_head_fp8 = d_lm_head.ptr;
    params.d_lm_head_scale_inv = d_scale.ptr;
    params.d_row_ids = d_row_ids.ptr;
    params.padded_rows = kPaddedRows;
    params.cols = kCols;
    params.hidden_size = kHidden;
    params.vocab_size = kVocab;
    params.top_k = kTopK;
    params.d_topk_ids_out = d_ids_out.ptr;
    params.d_topk_logits_out = d_logits_out.ptr;
    params.d_scratch = d_scratch.ptr;
    params.scratch_bytes = scratch_sz;
    params.use_pdl = true;

    // 1. Sliced cols = 7: baseline sm_120 (Gate B2 winner).
    d_ids_out.fill_value(kSentinelId);
    d_logits_out.fill_value(sentinel_nan());
    d_scratch.fill_bytes(kScratchSentinelByte);
    ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, nullptr), WARP_OK);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<int32_t> sm120_ids = d_ids_out.download();
    std::vector<float> sm120_logits = d_logits_out.download();
    sm120_ids.resize(static_cast<size_t>(kCols * kTopK));
    sm120_logits.resize(static_cast<size_t>(kCols * kTopK));

    // 3. Wide MMA cols = 28 (4 tiled copies of cols = 7): verify exact parity with sliced cols = 7.
    params.d_x_bf16 = d_x28.ptr;
    params.cols = kColsWide;
    d_ids_out.fill_value(kSentinelId);
    d_logits_out.fill_value(sentinel_nan());
    d_scratch.fill_bytes(kScratchSentinelByte);
    ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, nullptr), WARP_OK);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<int32_t> wide_ids = d_ids_out.download();
    const std::vector<float> wide_logits = d_logits_out.download();
    for (int32_t rep = 0; rep < 4; ++rep) {
        const size_t base = static_cast<size_t>(rep) * static_cast<size_t>(kCols * kTopK);
        for (size_t i = 0U; i < static_cast<size_t>(kCols * kTopK); ++i) {
            EXPECT_EQ(wide_ids[base + i], sm120_ids[i]) << "wide rep=" << rep << " idx=" << i;
            EXPECT_NEAR(wide_logits[base + i], sm120_logits[i], 1.0e-4F)
                << "wide rep=" << rep << " idx=" << i;
        }
    }

    // 4. Verify every returned (id, logit) matches clean-room FP64 dot product over BF16 input
    //    and strict descending score / ascending ID ordering.
    const std::array<double, 256U> lut = build_e4m3_lut();
    const double scale_d = static_cast<double>((*scale_res.value)[0]);
    for (int32_t c = 0; c < kCols; ++c) {
        for (int32_t r = 0; r < kTopK; ++r) {
            const size_t idx = (static_cast<size_t>(c) * kTopK) + static_cast<size_t>(r);
            const int32_t tok_id = sm120_ids[idx];
            ASSERT_GE(tok_id, 0);
            ASSERT_LT(tok_id, kVocab);
            const uint8_t* const w_row =
                h_lm_head.data() + (static_cast<size_t>(tok_id) * static_cast<size_t>(kHidden));
            double dot = 0.0;
            for (int32_t k = 0; k < kHidden; ++k) {
                const double xv = static_cast<double>(
                    __bfloat162float(h_x7[(static_cast<size_t>(c) * kHidden) + k]));
                dot += xv * lut[w_row[k]];
            }
            const float expected = static_cast<float>(dot * scale_d);
            EXPECT_NEAR(sm120_logits[idx], expected, 2.0e-4F) << "col=" << c << " rank=" << r;
            if (r > 0) {
                const size_t prev = idx - 1U;
                const bool ordered =
                    (sm120_logits[prev] > sm120_logits[idx]) ||
                    (sm120_logits[prev] == sm120_logits[idx] && sm120_ids[prev] < tok_id);
                EXPECT_TRUE(ordered) << "unsorted output at col=" << c << " rank=" << r;
            }
        }
    }

    // 5. Verify parity against golden trace.head_topk_ids_i32 & trace.head_topk_logits_f32
    //    (FP64-input oracle vs BF16-rounded input).
    const std::vector<int32_t>& g_ids = *golden_ids_res.value;
    const std::vector<float>& g_logits = *golden_logits_res.value;
    for (int32_t c = 0; c < kCols; ++c) {
        const size_t row_off = static_cast<size_t>(c) * static_cast<size_t>(kTopK);
        EXPECT_EQ(sm120_ids[row_off], g_ids[row_off]) << "Top-1 ID mismatch at row=" << c;

        std::unordered_set<int32_t> golden_set(
            g_ids.begin() + static_cast<std::ptrdiff_t>(row_off),
            g_ids.begin() + static_cast<std::ptrdiff_t>(row_off + kTopK));
        int overlap = 0;
        for (int32_t r = 0; r < kTopK; ++r) {
            if (golden_set.contains(sm120_ids[row_off + static_cast<size_t>(r)])) {
                ++overlap;
            }
        }
        EXPECT_GE(overlap, 14) << "Top-16 ID overlap too low at row=" << c;
    }

    std::vector<double> ref_logits_f64(g_logits.size());
    std::vector<double> got_logits_f64(sm120_logits.size());
    for (size_t i = 0U; i < g_logits.size(); ++i) {
        ref_logits_f64[i] = static_cast<double>(g_logits[i]);
        got_logits_f64[i] = static_cast<double>(sm120_logits[i]);
    }
    const std::array<uint64_t, 2U> shape = {static_cast<uint64_t>(kCols),
                                            static_cast<uint64_t>(kTopK)};
    const Tolerances tol{
        .max_abs_err = 0.05,
        .max_rel_l2_err = 5.0e-3,
        .min_cosine_similarity = 0.9999,
    };
    const CompareReport report = compare_tensors(ref_logits_f64, got_logits_f64, shape, tol);
    EXPECT_TRUE(report.passed) << report.error << " max_abs=" << report.metrics.max_abs_err
                               << " rel_l2=" << report.metrics.rel_l2_err
                               << " cos=" << report.metrics.cosine_similarity;
}

// Fill FP8 E4M3 weights on GPU with deterministic finite signed codes (exponents 4..7, zero NaNs).
__global__ void fill_finite_e4m3_kernel(uint32_t* dst_u32, size_t count_u32) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count_u32; i += stride) {
        uint32_t x = static_cast<uint32_t>(i * 2654435761U) ^ 0x9E3779B9U;
        x ^= x >> 16U;
        const uint32_t b0 = (x & 0x9FU) | 0x20U;
        const uint32_t b1 = ((x >> 8U) & 0x9FU) | 0x20U;
        const uint32_t b2 = ((x >> 16U) & 0x9FU) | 0x20U;
        const uint32_t b3 = ((x >> 24U) & 0x9FU) | 0x20U;
        dst_u32[i] = b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
    }
}

TEST(Dflash2HeadTopKGpuTest, GateB2HeadTopKBenchmarkAB) {
    constexpr int32_t kVocab = 248320;
    constexpr int32_t kPaddedRows = 25088;
    constexpr int32_t kActiveRows = 25024; // 24,000 static + 1,024 dynamic ctx (+ 64 -1 tail)
    constexpr int32_t kHidden = 2048;
    constexpr int32_t kMaxCols = 14;
    constexpr int kWarmup = 5;
    constexpr int kIters = 30;
    constexpr size_t kCublasWsBytes = 32ULL * 1024ULL * 1024ULL;
    constexpr float kScaleInv = 0.0008545F;

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    int l2_bytes_attr = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&l2_bytes_attr, cudaDevAttrL2CacheSize, 0), cudaSuccess);
    const size_t flush_bytes =
        std::max<size_t>(2ULL * 1024ULL * 1024ULL, static_cast<size_t>(l2_bytes_attr) * 2U);
    DevBuf<uint8_t> d_l2_flush(flush_bytes);
    ASSERT_EQ(cudaMemsetAsync(d_l2_flush.ptr, 0, flush_bytes, stream), cudaSuccess);

    const size_t lm_bytes = static_cast<size_t>(kVocab) * static_cast<size_t>(kHidden);
    DevBuf<uint8_t> d_lm_head(lm_bytes);
    {
        const size_t count_u32 = lm_bytes / sizeof(uint32_t);
        constexpr uint32_t kThreads = 256U;
        const auto blocks =
            static_cast<uint32_t>(std::min<size_t>(65535U, (count_u32 + kThreads - 1U) / kThreads));
        fill_finite_e4m3_kernel<<<blocks, kThreads, 0U, stream>>>(
            reinterpret_cast<uint32_t*>(d_lm_head.ptr), count_u32);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }

    uint32_t rng = 0x51525354U;
    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(kMaxCols) * static_cast<size_t>(kHidden));
    for (__nv_bfloat16& v : h_x) {
        const float f = (static_cast<float>(xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
        v = __float2bfloat16_rn(f);
    }
    std::vector<int32_t> h_row_ids(static_cast<size_t>(kPaddedRows), -1);
    for (int32_t r = 0; r < kActiveRows; ++r) {
        h_row_ids[static_cast<size_t>(r)] = (r * 9) % kVocab;
    }

    const size_t scratch_sz = dflash2_head_topk_scratch_bytes(kPaddedRows, kMaxCols, kTopK);
    ASSERT_GT(scratch_sz, 0U);

    const DevBuf<__nv_bfloat16> d_x(h_x);
    const DevBuf<float> d_scale(std::vector<float>{kScaleInv});
    const DevBuf<int32_t> d_row_ids(h_row_ids);
    DevBuf<int32_t> d_ids_out(static_cast<size_t>(kMaxCols * kTopK));
    DevBuf<float> d_logits_out(static_cast<size_t>(kMaxCols * kTopK));
    DevBuf<uint8_t> d_scratch(scratch_sz);

    // Full [cols x 248320] CublasLtExecutor FP8 lm_head resources (AGENTS.md §3 Gate B2).
    DevBuf<uint8_t> d_act_fp8(static_cast<size_t>(kMaxCols) * static_cast<size_t>(kHidden));
    DevBuf<float> d_act_scale(1U);
    DevBuf<uint8_t> d_act_amax(warp::kernels::kActAmaxScratchBytes);
    DevBuf<float> d_logits_full(static_cast<size_t>(kMaxCols) * static_cast<size_t>(kVocab));
    DevBuf<uint8_t> d_cublas_ws(kCublasWsBytes);
    ASSERT_EQ(cudaMemsetAsync(d_cublas_ws.ptr, 0, kCublasWsBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    const bool has_cublas = warp::CublasLtSession::shared().available();
    warp::CublasLtPipelineState cublas_pipe;
    warp::CublasLtExecutor cublas_exec(warp::CublasLtSession::shared());
    const warp::CublasLtAlgoKey full_lm_key{
        .precision = warp::CublasLtPrecision::FP8,
        .n = static_cast<uint64_t>(kVocab),
        .k = static_cast<uint64_t>(kHidden),
        .regime = warp::CublasLtRegime::Decode,
        .output_dtype = warp::CublasLtOutputDtype::FP32,
        .output_layout = warp::CublasLtOutputLayout::RowMajor,
        .pointer_mode = warp::CublasLtPointerMode::Host,
    };
    if (has_cublas) {
        ASSERT_EQ(cublas_pipe.init(warp::CublasLtSession::shared(),
                                   reinterpret_cast<std::byte*>(d_cublas_ws.ptr), kCublasWsBytes),
                  WARP_OK);
        const warp::CublasLtPrepareSpec spec{
            .key = full_lm_key,
            .weight_sample = reinterpret_cast<const std::byte*>(d_lm_head.ptr),
        };
        ASSERT_EQ(cublas_exec.prepare_one(cublas_pipe, spec, stream), WARP_OK);
    }

    int flush_byte = 0;
    auto flush_l2 = [&]() {
        flush_byte = (flush_byte + 1) & 0xFF;
        ASSERT_EQ(cudaMemsetAsync(d_l2_flush.ptr, flush_byte, flush_bytes, stream), cudaSuccess);
    };

    struct TimingStats {
        float p50_us = 0.0F;
        float mean_us = 0.0F;
    };

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

    auto bench_l2_cold = [&](auto&& fn) -> TimingStats {
        for (int i = 0; i < kWarmup; ++i) {
            flush_l2();
            fn();
        }
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::array<float, kIters> samples{};
        double sum = 0.0;
        for (int i = 0; i < kIters; ++i) {
            flush_l2();
            EXPECT_EQ(cudaEventRecord(ev_start, stream), cudaSuccess);
            fn();
            EXPECT_EQ(cudaEventRecord(ev_stop, stream), cudaSuccess);
            EXPECT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
            float ms = 0.0F;
            EXPECT_EQ(cudaEventElapsedTime(&ms, ev_start, ev_stop), cudaSuccess);
            samples[static_cast<size_t>(i)] = ms * 1000.0F;
            sum += static_cast<double>(samples[static_cast<size_t>(i)]);
        }
        std::sort(samples.begin(), samples.end());
        const float p50 = 0.5F * (samples[(kIters / 2) - 1] + samples[kIters / 2]);
        return {.p50_us = p50, .mean_us = static_cast<float>(sum / static_cast<double>(kIters))};
    };

    for (const int32_t cols : {7, 14}) {
        Dflash2HeadTopKParams params{};
        params.d_x_bf16 = d_x.ptr;
        params.d_lm_head_fp8 = d_lm_head.ptr;
        params.d_lm_head_scale_inv = d_scale.ptr;
        params.d_row_ids = d_row_ids.ptr;
        params.padded_rows = kPaddedRows;
        params.cols = cols;
        params.hidden_size = kHidden;
        params.vocab_size = kVocab;
        params.top_k = kTopK;
        params.d_topk_ids_out = d_ids_out.ptr;
        params.d_topk_logits_out = d_logits_out.ptr;
        params.d_scratch = d_scratch.ptr;
        params.scratch_bytes = scratch_sz;
        params.use_pdl = true;

        const TimingStats t_sm120 = bench_l2_cold([&]() {
            const warp::PdlScope pdl;
            ASSERT_EQ(dflash2_head_topk_fp8_sm120(params, stream), WARP_OK);
        });

        TimingStats t_cublas_gemm{};
        TimingStats t_cublas_e2e{};
        if (has_cublas) {
            // Prime FP8 activations once for pure GEMM timing.
            ASSERT_EQ(warp::kernels::act_fp8_bf16(d_x.ptr, d_act_fp8.ptr, d_act_scale.ptr, cols,
                                                  kHidden, d_act_amax.ptr,
                                                  warp::kernels::kActAmaxScratchBytes, stream),
                      WARP_OK);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

            const warp::CublasLtOperands ops{
                .m = static_cast<uint64_t>(cols),
                .weight = reinterpret_cast<const std::byte*>(d_lm_head.ptr),
                .activation = reinterpret_cast<const std::byte*>(d_act_fp8.ptr),
                .output = reinterpret_cast<std::byte*>(d_logits_full.ptr),
                .residual = nullptr,
                .weight_scales = reinterpret_cast<const std::byte*>(d_scale.ptr),
                .activation_scales = reinterpret_cast<const std::byte*>(d_act_scale.ptr),
                .alpha = 1.0F,
                .beta = 0.0F,
                .output_ld = static_cast<uint64_t>(kVocab),
            };
            t_cublas_gemm = bench_l2_cold([&]() {
                ASSERT_EQ(cublas_exec.execute(cublas_pipe, full_lm_key, ops, stream), WARP_OK);
            });
            t_cublas_e2e = bench_l2_cold([&]() {
                const warp::PdlScope pdl;
                ASSERT_EQ(warp::kernels::act_fp8_bf16(d_x.ptr, d_act_fp8.ptr, d_act_scale.ptr, cols,
                                                      kHidden, d_act_amax.ptr,
                                                      warp::kernels::kActAmaxScratchBytes, stream),
                          WARP_OK);
                ASSERT_EQ(cublas_exec.execute(cublas_pipe, full_lm_key, ops, stream), WARP_OK);
            });
        }

        const float speedup_vs_full =
            (t_sm120.p50_us > 0.0F) ? (t_cublas_e2e.p50_us / t_sm120.p50_us) : 0.0F;

        std::cout << std::format(
            "[Gate B2 HeadTopK A/B] vocab={} padded_rows={} hidden={} cols={} "
            "(L2Flush={} MiB, {} iters): sm120={:.2f} us (mean {:.2f}) | "
            "full_cublaslt_fp8_gemm={:.2f} us | full_cublaslt_fp8_act+gemm={:.2f} us "
            "(speedup_vs_full={:.2f}x)\n",
            kVocab, kPaddedRows, kHidden, cols, flush_bytes / (1024U * 1024U), kIters,
            t_sm120.p50_us, t_sm120.mean_us, t_cublas_gemm.p50_us, t_cublas_e2e.p50_us,
            speedup_vs_full);

        EXPECT_GT(t_sm120.p50_us, 0.0F);
        if (has_cublas) {
            EXPECT_LT(t_sm120.p50_us, t_cublas_e2e.p50_us);
        }
    }

    EXPECT_EQ(cudaEventDestroy(ev_stop), cudaSuccess);
    EXPECT_EQ(cudaEventDestroy(ev_start), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
} // namespace warp::speculative_dflash2
