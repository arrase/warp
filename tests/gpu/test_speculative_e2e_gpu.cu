#include "gemma4_12b/gemma4_12b_runner.hpp"
#include "gemma4_26b/gemma4_26b_runner.hpp"
#include "golden.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/pdl_state.hpp"
#include "warp/sampling/sampling_gpu.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"
#include "warp/speculative/draft_policy.hpp"
#include "warp/speculative/neural_drafter.hpp"
#include "warp/speculative/speculative_types.hpp"
#include "warp/speculative/speculative_verify.hpp"
#include "warp/speculative/suffix_drafter.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <llguidance.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

constexpr int kSentinelByte = 0xA5;
constexpr uint32_t kTokEos = 1U;
constexpr uint32_t kTokToolResponse = 50U;
constexpr uint32_t kTokTurnEnd = 106U;
constexpr size_t kMoePages70Pct = 4290U;

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::filesystem::path gemma4_12b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

[[nodiscard]] std::filesystem::path gemma4_26b_warp_path() {
    return source_root() / ".warp_golden" / "gemma4:26b-a4b-it-qat.warp";
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t p_opts{};
        p_opts.struct_size = sizeof(warp_prober_options_t);
        p_opts.device_index = 0;
        p_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        warp_prober_result_t res{};
        res.struct_size = sizeof(warp_prober_result_t);
        EXPECT_EQ(warp_prober_run(&p_opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

[[nodiscard]] std::unique_ptr<core::PipelineARuntime> create_test_runtime() {
    auto rt_res = core::PipelineARuntime::create(cached_gpu_prober(), 0);
    EXPECT_TRUE(rt_res.ok()) << rt_res.error;
    return rt_res.ok() ? std::move(*rt_res.value) : nullptr;
}

template <typename T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0U;

    explicit DevBuf(size_t n = 0U) : count(n) {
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
    DevBuf(DevBuf&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), count(std::exchange(other.count, 0U)) {}
    DevBuf& operator=(DevBuf&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) {
                (void)cudaFree(ptr);
            }
            ptr = std::exchange(other.ptr, nullptr);
            count = std::exchange(other.count, 0U);
        }
        return *this;
    }

    [[nodiscard]] size_t bytes() const noexcept { return count * sizeof(T); }

    void upload(const std::vector<T>& src, cudaStream_t stream = nullptr) const {
        ASSERT_EQ(src.size(), count);
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemcpyAsync(ptr, src.data(), bytes(), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    [[nodiscard]] std::vector<T> download(cudaStream_t stream = nullptr) const {
        std::vector<T> dst(count);
        if (count == 0U) {
            return dst;
        }
        EXPECT_EQ(cudaMemcpyAsync(dst.data(), ptr, bytes(), cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return dst;
    }

    void fill_sentinel(int byte_val = kSentinelByte, cudaStream_t stream = nullptr) const {
        if (count == 0U) {
            return;
        }
        ASSERT_EQ(cudaMemsetAsync(ptr, byte_val, bytes(), stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
};

struct StreamGuard {
    cudaStream_t handle = nullptr;
    StreamGuard() {
        EXPECT_EQ(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), cudaSuccess);
    }
    ~StreamGuard() {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
        }
    }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

__global__ void fill_peaked_draft_logits_kernel(float* dst, int vocab_size, int32_t peak0,
                                                int32_t peak1, int32_t peak2, int32_t peak3,
                                                float base_val) {
    const int idx = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)) +
                    static_cast<int>(threadIdx.x);
    if (idx < vocab_size) {
        float v = base_val;
        if (idx == peak0) {
            v = 6.0F;
        } else if (idx == peak1) {
            v = 5.4F;
        } else if (idx == peak2) {
            v = 4.9F;
        } else if (idx == peak3) {
            v = 4.5F;
        }
        dst[idx] = v;
    }
}

[[nodiscard]] int32_t sample_ref_categorical(std::span<const double> probs, float u) noexcept {
    double cdf = 0.0;
    int32_t last = 0;
    for (size_t i = 0U; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last = static_cast<int32_t>(i);
            cdf += probs[i];
            if (cdf > static_cast<double>(u)) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last;
}

struct DistMetrics {
    double tvd = 0.0;
    double chi_square = 0.0;
};

[[nodiscard]] DistMetrics compute_dist_metrics(std::span<const uint64_t> counts, uint64_t total,
                                               std::span<const double> expected_p) noexcept {
    DistMetrics m{};
    const auto n = static_cast<double>(total);
    for (size_t i = 0U; i < counts.size(); ++i) {
        const double emp = static_cast<double>(counts[i]) / n;
        m.tvd += 0.5 * std::abs(emp - expected_p[i]);
        const double exp_cnt = expected_p[i] * n;
        if (exp_cnt > 0.0) {
            const double diff = static_cast<double>(counts[i]) - exp_cnt;
            m.chi_square += (diff * diff) / exp_cnt;
        }
    }
    return m;
}

// ---- llguidance test tokenizer helper (mirrors test_llguidance_gpu) ----

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

struct LlgMatcherDeleter {
    void operator()(LlgMatcher* matcher) const noexcept { llg_free_matcher(matcher); }
};
using UniqueLlgMatcher = std::unique_ptr<LlgMatcher, LlgMatcherDeleter>;

[[nodiscard]] bool is_byte_fallback_piece(std::string_view piece, uint8_t& out_byte) noexcept {
    if (piece.size() != 6U || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
        piece[5] != '>') {
        return false;
    }
    auto hex_val = [](char ch) noexcept -> int {
        if (ch >= '0' && ch <= '9') {
            return ch - '0';
        }
        if (ch >= 'A' && ch <= 'F') {
            return 10 + (ch - 'A');
        }
        if (ch >= 'a' && ch <= 'f') {
            return 10 + (ch - 'a');
        }
        return -1;
    };
    const int hi = hex_val(piece[3]);
    const int lo = hex_val(piece[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

class GreedyVocabTokenizer {
  public:
    GreedyVocabTokenizer(const WarpVocabTable& vocab,
                         const std::unordered_set<int32_t>& special_ids) {
        byte_tokens_.fill(0U);
        const size_t vocab_size = vocab.vocab_size();
        piece_map_.reserve(vocab_size);
        for (size_t id = 0U; id < vocab_size; ++id) {
            const auto i32_id = static_cast<int32_t>(id);
            if (special_ids.contains(i32_id)) {
                continue;
            }
            const std::string_view raw = vocab.raw_piece(i32_id);
            if (raw.empty()) {
                continue;
            }
            uint8_t byte_val = 0U;
            if (is_byte_fallback_piece(raw, byte_val)) {
                byte_tokens_[byte_val] = static_cast<uint32_t>(id);
                continue;
            }
            std::string decoded = vocab.decode_piece(i32_id);
            if (!decoded.empty()) {
                max_piece_len_ = std::max(max_piece_len_, decoded.size());
                piece_map_.try_emplace(std::move(decoded), static_cast<uint32_t>(id));
            }
        }
    }

    static size_t tokenize_cb(const void* user_data, const uint8_t* input, size_t input_len,
                              uint32_t* out_tokens, size_t out_cap) noexcept {
        const auto* self = static_cast<const GreedyVocabTokenizer*>(user_data);
        size_t count = 0U;
        size_t pos = 0U;
        while (pos < input_len) {
            uint32_t tok = self->byte_tokens_[input[pos]];
            size_t step = 1U;
            const size_t max_len = std::min(input_len - pos, self->max_piece_len_);
            for (size_t len = max_len; len >= 1U; --len) {
                const std::string_view cand(reinterpret_cast<const char*>(input + pos), len);
                if (const auto it = self->piece_map_.find(cand); it != self->piece_map_.end()) {
                    tok = it->second;
                    step = len;
                    break;
                }
            }
            if (out_tokens != nullptr && count < out_cap) {
                out_tokens[count] = tok;
            }
            ++count;
            pos += step;
        }
        return count;
    }

  private:
    StringMap<uint32_t> piece_map_;
    std::array<uint32_t, 256> byte_tokens_{};
    size_t max_piece_len_ = 1U;
};

struct LlgHelper {
    std::string tokenizer_json;
    WarpVocabTable vocab;
    std::unique_ptr<GreedyVocabTokenizer> greedy_tok;
    UniqueLlgTokenizer llg_tok;

    void init_from_warp(const std::filesystem::path& warp_path) {
        auto opened = WarpFile::open(warp_path);
        ASSERT_TRUE(opened.ok()) << opened.error;
        auto tok_res = opened.value->read_section_text("tokenizer");
        ASSERT_TRUE(tok_res.ok()) << tok_res.error;
        tokenizer_json = std::move(*tok_res.value);

        auto vocab_res = WarpVocabTable::parse_tokenizer_json(tokenizer_json);
        ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
        vocab = std::move(*vocab_res.value);

        std::unordered_set<int32_t> special_ids;
        const nlohmann::json tok_doc = nlohmann::json::parse(tokenizer_json, nullptr, false);
        ASSERT_FALSE(tok_doc.is_discarded());
        if (const auto it = tok_doc.find("added_tokens"); it != tok_doc.end() && it->is_array()) {
            for (const nlohmann::json& item : *it) {
                if (item.is_object() && item.value("special", false) && item.contains("id") &&
                    item["id"].is_number_integer()) {
                    special_ids.insert(static_cast<int32_t>(item["id"].get<int64_t>()));
                }
            }
        }

        greedy_tok = std::make_unique<GreedyVocabTokenizer>(vocab, special_ids);
        const std::array<LlgToken, 2> extra_eos = {kTokEos, kTokToolResponse};
        LlgTokenizerInitV2 init{};
        init.struct_size = sizeof(LlgTokenizerInitV2);
        init.vocab_size = static_cast<uint32_t>(vocab.vocab_size());
        init.tok_eos = kTokTurnEnd;
        init.tokenizer_json = tokenizer_json.c_str();
        init.tokenize_fn = &GreedyVocabTokenizer::tokenize_cb;
        init.tokenize_user_data = greedy_tok.get();
        init.use_approximate_greedy_tokenize_fn = false;
        init.tok_eos_extra = extra_eos.data();
        init.tok_eos_extra_count = static_cast<uint32_t>(extra_eos.size());

        std::array<char, 512> err_buf{};
        llg_tok.reset(llg_new_tokenizer_v2(&init, err_buf.data(), err_buf.size()));
        ASSERT_NE(llg_tok, nullptr) << "llg_new_tokenizer_v2 failed: " << err_buf.data();
    }

    [[nodiscard]] std::vector<int32_t> encode(std::string_view marked_text) const {
        const auto* bytes = reinterpret_cast<const uint8_t*>(marked_text.data());
        const size_t n =
            llg_tokenize_bytes_marker(llg_tok.get(), bytes, marked_text.size(), nullptr, 0U);
        EXPECT_GT(n, 0U);
        std::vector<uint32_t> raw(n);
        const size_t written = llg_tokenize_bytes_marker(llg_tok.get(), bytes, marked_text.size(),
                                                         raw.data(), raw.size());
        EXPECT_EQ(written, n);
        std::vector<int32_t> out(n);
        for (size_t i = 0U; i < n; ++i) {
            out[i] = static_cast<int32_t>(raw[i]);
        }
        return out;
    }

    [[nodiscard]] UniqueLlgMatcher make_matcher(const char* kind, const char* grammar) const {
        LlgConstraintInit init{};
        llg_constraint_init_set_defaults(&init, llg_tok.get());
        init.log_stderr_level = 0U;
        init.log_buffer_level = 0U;
        UniqueLlgMatcher m(llg_new_matcher(&init, kind, grammar));
        EXPECT_NE(m, nullptr);
        if (m != nullptr) {
            EXPECT_FALSE(llg_matcher_is_error(m.get()))
                << (llg_matcher_get_error(m.get()) != nullptr ? llg_matcher_get_error(m.get())
                                                              : "");
        }
        return m;
    }
};

// ---- Test NeuralDrafter overlay when a golden .warp has not yet embedded drafter/mtp ----
// Exercises the exact NeuralDrafter CUDA contract (d_target_x_norm, frozen block tables,
// anchor_position == kv_len_before, PointMass & FullDistribution GPU draft logits) while
// seamlessly deferring to the real embedded Gemma4MtpDrafter whenever present in the .warp.
class SyntheticGpuNeuralDrafter final : public speculative::NeuralDrafter {
  public:
    explicit SyntheticGpuNeuralDrafter(int vocab_size) : vocab_size_(vocab_size) {}

    void set_oracle_tokens(std::vector<int32_t> tokens, int prompt_len) {
        oracle_tokens_ = std::move(tokens);
        prompt_len_ = prompt_len;
    }

    [[nodiscard]] int max_draft_tokens() const noexcept override {
        return speculative::kMaxSpecDraftTokens;
    }
    [[nodiscard]] bool is_ready() const noexcept override { return enabled_; }
    [[nodiscard]] bool provides_draft_distributions() const noexcept override { return true; }
    [[nodiscard]] uint64_t vram_bytes() const noexcept override {
        return enabled_ ? static_cast<uint64_t>(internal_logits_.bytes()) : 0ULL;
    }
    [[nodiscard]] warp_status_t set_enabled(bool enabled) noexcept override {
        enabled_ = enabled;
        if (!enabled_) {
            internal_logits_ = DevBuf<float>{};
        }
        return WARP_OK;
    }
    [[nodiscard]] warp_status_t prepare_for_capture(int /*max_kv_len*/,
                                                    cudaStream_t /*stream*/) override {
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t draft_tokens(const speculative::NeuralDraftRequest& request,
                                             speculative::NeuralDraftResult& out,
                                             cudaStream_t stream) override {
        out = speculative::NeuralDraftResult{};
        if (!enabled_) {
            return WARP_ERR_BUSY;
        }
        if (request.draft_len <= 0 || request.draft_len > speculative::kMaxSpecDraftTokens ||
            request.d_target_x_norm == nullptr || request.kv_len_before <= 0 ||
            request.anchor_position != request.kv_len_before || request.anchor_token_id < 0 ||
            request.anchor_token_id >= vocab_size_ || request.d_swa_block_table == nullptr ||
            request.d_global_block_table == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        const auto t0 = std::chrono::steady_clock::now();
        out.proposal.draft_len = request.draft_len;
        out.proposal.source = speculative::DraftSource::Neural;
        out.proposal.has_draft_probs = request.output_draft_probs;

        // Predict tokens from oracle when aligned (yielding realistic high acceptance rates),
        // with deterministic fallback tokens so both acceptance and rejection paths execute.
        const int gen_offset = request.kv_len_before - prompt_len_;
        std::array<std::array<int32_t, 4U>, static_cast<size_t>(speculative::kMaxSpecDraftTokens)>
            cand_peaks{};
        for (int k = 0; k < request.draft_len; ++k) {
            int32_t tok = -1;
            const int oracle_idx = gen_offset + 1 + k;
            if (!oracle_tokens_.empty() && oracle_idx >= 0 &&
                static_cast<size_t>(oracle_idx) < oracle_tokens_.size() &&
                ((gen_offset + k) % 5 != 3)) {
                tok = oracle_tokens_[static_cast<size_t>(oracle_idx)];
            } else {
                tok = static_cast<int32_t>((static_cast<uint64_t>(request.anchor_token_id) +
                                            static_cast<uint64_t>(request.anchor_position) +
                                            static_cast<uint64_t>(k) + 7ULL) %
                                           static_cast<uint64_t>(vocab_size_));
            }
            const auto ku = static_cast<size_t>(k);
            cand_peaks[ku] = {
                tok,
                (tok + 1) % vocab_size_,
                (tok + 2) % vocab_size_,
                (tok + 3) % vocab_size_,
            };
            if (request.output_draft_probs && request.temperature > 0.0F) {
                // Draw stochastically from softmax(logits / T) over the 4-peak distribution
                // matching fill_peaked_draft_logits_kernel (tail at -20.0F contributes < 1e-11).
                const std::array<double, 4U> peak_vals = {6.0, 5.4, 4.9, 4.5};
                std::array<double, 4U> probs{};
                double sum_p = 0.0;
                for (size_t i = 0U; i < 4U; ++i) {
                    probs[i] = std::exp((peak_vals[i] - peak_vals[0]) /
                                        static_cast<double>(request.temperature));
                    sum_p += probs[i];
                }
                for (double& p : probs) {
                    p /= sum_p;
                }
                const float u = speculative::philox_uniform_f32(request.seed ^ 0x4D545044ULL,
                                                                (request.step_idx * 16ULL) + ku);
                const int32_t pick = sample_ref_categorical(probs, u);
                out.proposal.token_ids[ku] = cand_peaks[ku][static_cast<size_t>(pick)];
                ++stochastic_draws_;
                if (pick != 0) {
                    ++non_greedy_draws_;
                }
            } else {
                out.proposal.token_ids[ku] = tok;
            }
        }

        if (request.output_draft_probs) {
            float* dst = request.d_draft_logits_out;
            if (dst == nullptr) {
                const size_t need = static_cast<size_t>(speculative::kMaxSpecDraftTokens) *
                                    static_cast<size_t>(vocab_size_);
                if (internal_logits_.count < need) {
                    internal_logits_ = DevBuf<float>(need);
                }
                dst = internal_logits_.ptr;
            }
            constexpr int kThreads = 256;
            const int blocks = (vocab_size_ + kThreads - 1) / kThreads;
            for (int k = 0; k < request.draft_len; ++k) {
                const auto ku = static_cast<size_t>(k);
                float* row_dst = dst + (ku * static_cast<size_t>(vocab_size_));
                fill_peaked_draft_logits_kernel<<<blocks, kThreads, 0, stream>>>(
                    row_dst, vocab_size_, cand_peaks[ku][0], cand_peaks[ku][1], cand_peaks[ku][2],
                    cand_peaks[ku][3], -20.0F);
            }
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return WARP_ERR_CUDA;
            }
            out.d_draft_logits = dst;
        }

        const auto t1 = std::chrono::steady_clock::now();
        out.drafter_time_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        ++draft_calls_;
        return WARP_OK;
    }

    [[nodiscard]] uint64_t draft_calls() const noexcept { return draft_calls_; }
    [[nodiscard]] uint64_t stochastic_draws() const noexcept { return stochastic_draws_; }
    [[nodiscard]] uint64_t non_greedy_draws() const noexcept { return non_greedy_draws_; }

  private:
    int vocab_size_ = 0;
    bool enabled_ = true;
    std::vector<int32_t> oracle_tokens_;
    int prompt_len_ = 0;
    DevBuf<float> internal_logits_;
    uint64_t draft_calls_ = 0ULL;
    uint64_t stochastic_draws_ = 0ULL;
    uint64_t non_greedy_draws_ = 0ULL;
};

class DrafterOverlayBackend final : public PipeAModelBackend {
  public:
    DrafterOverlayBackend(std::unique_ptr<PipeAModelBackend> inner,
                          std::unique_ptr<SyntheticGpuNeuralDrafter> overlay)
        : inner_(std::move(inner)), overlay_(std::move(overlay)) {}

    [[nodiscard]] const EngineModelInfo& model_info() const noexcept override {
        return inner_->model_info();
    }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const noexcept override {
        return inner_->dialect();
    }
    [[nodiscard]] const WarpVocabTable& vocab_table() const noexcept override {
        return inner_->vocab_table();
    }
    [[nodiscard]] BackendAttnGeometry attn_geometry() const noexcept override {
        return inner_->attn_geometry();
    }
    [[nodiscard]] BackendRuntimeRefs runtime_refs() noexcept override {
        return inner_->runtime_refs();
    }
    [[nodiscard]] BackendOutputBuffers output_buffers() noexcept override {
        return inner_->output_buffers();
    }
    [[nodiscard]] warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                    cudaStream_t stream) override {
        return inner_->prepare_for_capture(max_decode_rows, max_kv_len, stream);
    }
    [[nodiscard]] warp_status_t forward_prefill_chunk(const PrefillRunArgs& args,
                                                      uint16_t* d_final_norm_bf16_out,
                                                      bool compute_all_norm_rows,
                                                      cudaStream_t stream) override {
        return inner_->forward_prefill_chunk(args, d_final_norm_bf16_out, compute_all_norm_rows,
                                             stream);
    }
    [[nodiscard]] warp_status_t forward_decode_batch(const DecodeRunArgs& args, float* d_logits_out,
                                                     cudaStream_t stream) override {
        return inner_->forward_decode_batch(args, d_logits_out, stream);
    }
    [[nodiscard]] warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out,
                                                     cudaStream_t stream) override {
        return inner_->forward_lm_head_rows(d_norm_bf16, rows, d_logits_f32_out, stream);
    }
    [[nodiscard]] warp_status_t reconfigure(const SchedulerConfig& new_cfg,
                                            size_t new_swa_max_pages,
                                            size_t new_global_max_pages) override {
        SchedulerConfig inner_cfg = new_cfg;
        if (inner_->neural_drafter() == nullptr &&
            inner_cfg.speculative == WARP_SPECULATIVE_ENABLED) {
            inner_cfg.speculative = WARP_SPECULATIVE_AUTO;
        }
        const warp_status_t st =
            inner_->reconfigure(inner_cfg, new_swa_max_pages, new_global_max_pages);
        if (st == WARP_OK && overlay_ != nullptr) {
            const bool want = (new_cfg.speculative == WARP_SPECULATIVE_AUTO ||
                               new_cfg.speculative == WARP_SPECULATIVE_ENABLED);
            (void)overlay_->set_enabled(want);
        }
        return st;
    }
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas() override {
        return inner_->weight_arenas();
    }
    [[nodiscard]] BackendMemoryStats memory_stats() const noexcept override {
        BackendMemoryStats st = inner_->memory_stats();
        if (inner_->neural_drafter() == nullptr) {
            st.vram_drafter_bytes = (overlay_ != nullptr) ? overlay_->vram_bytes() : 0ULL;
        }
        return st;
    }
    void invalidate_graphs() noexcept override { inner_->invalidate_graphs(); }
    void on_weights_parked() noexcept override { inner_->on_weights_parked(); }
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept override {
        return inner_->on_weights_reactivated();
    }
    [[nodiscard]] TargetFrozenKvViews target_frozen_kv_views() const noexcept override {
        return inner_->target_frozen_kv_views();
    }
    [[nodiscard]] speculative::NeuralDrafter* neural_drafter() noexcept override {
        if (auto* d = inner_->neural_drafter(); d != nullptr) {
            return d;
        }
        return overlay_.get();
    }
    [[nodiscard]] warp_status_t on_slots_committed(std::span<const SlotCommitDesc> commits,
                                                   cudaStream_t stream) noexcept override {
        return inner_->on_slots_committed(commits, stream);
    }
    [[nodiscard]] warp_status_t on_slot_allocated(size_t slot_idx, uint64_t request_id,
                                                  cudaStream_t stream) noexcept override {
        return inner_->on_slot_allocated(slot_idx, request_id, stream);
    }
    void on_slot_released(size_t slot_idx, uint64_t request_id) noexcept override {
        inner_->on_slot_released(slot_idx, request_id);
    }
    [[nodiscard]] warp_status_t on_prefix_hit_restore(size_t slot_idx, PrefixHash key,
                                                      int hit_tokens, int32_t& out_mrope_delta,
                                                      cudaStream_t stream) noexcept override {
        return inner_->on_prefix_hit_restore(slot_idx, key, hit_tokens, out_mrope_delta, stream);
    }
    [[nodiscard]] warp_status_t on_prefix_publish_snapshot(size_t slot_idx, PrefixHash key,
                                                           int published_tokens,
                                                           int32_t mrope_delta,
                                                           cudaStream_t stream) noexcept override {
        return inner_->on_prefix_publish_snapshot(slot_idx, key, published_tokens, mrope_delta,
                                                  stream);
    }
    [[nodiscard]] bool has_prefix_snapshot(PrefixHash key) const noexcept override {
        return inner_->has_prefix_snapshot(key);
    }
    void on_prefix_snapshot_evicted(PrefixHash key) noexcept override {
        inner_->on_prefix_snapshot_evicted(key);
    }
    void clear_cache() noexcept override { inner_->clear_cache(); }
    void fill_gdn_cache_metrics(EngineMetrics& out) const noexcept override {
        inner_->fill_gdn_cache_metrics(out);
    }
    [[nodiscard]] warp::gdn::GdnStatePool* gdn_state_pool() noexcept override {
        return inner_->gdn_state_pool();
    }
    [[nodiscard]] warp::MoeArena* moe_arena() noexcept override { return inner_->moe_arena(); }
    void fill_moe_metrics(EngineMetrics& out) const noexcept override {
        inner_->fill_moe_metrics(out);
    }

  private:
    std::unique_ptr<PipeAModelBackend> inner_;
    std::unique_ptr<SyntheticGpuNeuralDrafter> overlay_;
};

struct TestEngineBundle {
    std::unique_ptr<PipeAEngineFacade> facade;
    SchedulerPipeA* scheduler = nullptr;
    PipeAModelBackend* raw_backend = nullptr;
    SyntheticGpuNeuralDrafter* synth_drafter = nullptr;
    bool uses_real_mtp = false;
};

[[nodiscard]] TestEngineBundle create_12b_spec_engine(core::PipelineARuntime& runtime,
                                                      const SchedulerConfig& sched_cfg) {
    models::gemma4_12b::Gemma4_12bOptions opts{};
    opts.warp_path = gemma4_12b_warp_path();
    opts.scheduler = sched_cfg;
    opts.runtime = &runtime;
    if (opts.scheduler.speculative == WARP_SPECULATIVE_ENABLED) {
        opts.scheduler.speculative = WARP_SPECULATIVE_AUTO;
    }

    auto be_res = models::gemma4_12b::Gemma4_12bBackend::create(opts);
    EXPECT_TRUE(be_res.ok()) << be_res.error;
    if (!be_res.ok()) {
        return {};
    }

    std::unique_ptr<PipeAModelBackend> backend = std::move(*be_res.value);
    TestEngineBundle bundle{};
    bundle.uses_real_mtp = (backend->neural_drafter() != nullptr);
    if (!bundle.uses_real_mtp) {
        auto synth = std::make_unique<SyntheticGpuNeuralDrafter>(backend->model_info().vocab_size);
        (void)synth->set_enabled(sched_cfg.speculative != WARP_SPECULATIVE_DISABLED &&
                                 sched_cfg.speculative != WARP_SPECULATIVE_SUFFIX_ONLY);
        bundle.synth_drafter = synth.get();
        backend = std::make_unique<DrafterOverlayBackend>(std::move(backend), std::move(synth));
    }
    bundle.raw_backend = backend.get();

    auto eng_res = SchedulerPipeA::create(std::move(backend), sched_cfg);
    EXPECT_TRUE(eng_res.ok()) << eng_res.error;
    if (!eng_res.ok()) {
        return {};
    }
    bundle.facade = std::move(*eng_res.value);
    bundle.scheduler = static_cast<SchedulerPipeA*>(bundle.facade.get());
    return bundle;
}

[[nodiscard]] TestEngineBundle create_26b_spec_engine(core::PipelineARuntime& runtime,
                                                      const SchedulerConfig& sched_cfg) {
    models::gemma4_26b::Gemma4_26bOptions opts{};
    opts.warp_path = gemma4_26b_warp_path();
    opts.scheduler = sched_cfg;
    opts.scheduler.moe_max_pages = kMoePages70Pct;
    opts.scheduler.is_hybrid_elastic = true;
    opts.runtime = &runtime;
    if (opts.scheduler.speculative == WARP_SPECULATIVE_ENABLED) {
        opts.scheduler.speculative = WARP_SPECULATIVE_AUTO;
    }

    auto be_res = models::gemma4_26b::Gemma4_26bBackend::create(opts);
    EXPECT_TRUE(be_res.ok()) << be_res.error;
    if (!be_res.ok()) {
        return {};
    }

    std::unique_ptr<PipeAModelBackend> backend = std::move(*be_res.value);
    TestEngineBundle bundle{};
    bundle.uses_real_mtp = (backend->neural_drafter() != nullptr);
    if (!bundle.uses_real_mtp) {
        auto synth = std::make_unique<SyntheticGpuNeuralDrafter>(backend->model_info().vocab_size);
        (void)synth->set_enabled(sched_cfg.speculative != WARP_SPECULATIVE_DISABLED &&
                                 sched_cfg.speculative != WARP_SPECULATIVE_SUFFIX_ONLY);
        bundle.synth_drafter = synth.get();
        backend = std::make_unique<DrafterOverlayBackend>(std::move(backend), std::move(synth));
    }
    bundle.raw_backend = backend.get();

    auto eng_res = SchedulerPipeA::create(std::move(backend), opts.scheduler);
    EXPECT_TRUE(eng_res.ok()) << eng_res.error;
    if (!eng_res.ok()) {
        return {};
    }
    bundle.facade = std::move(*eng_res.value);
    bundle.scheduler = static_cast<SchedulerPipeA*>(bundle.facade.get());
    return bundle;
}

[[nodiscard]] std::vector<StepEvent> run_single_req(PipeAEngineFacade& engine,
                                                    const GenerationRequest& req) {
    std::vector<StepEvent> events;
    EXPECT_EQ(engine.submit(req), WARP_OK);
    EXPECT_EQ(engine.run_until_idle([&](const StepEvent& ev) { events.push_back(ev); }), WARP_OK);
    return events;
}

[[nodiscard]] std::vector<int32_t> extract_tokens(std::span<const StepEvent> events) {
    std::vector<int32_t> toks;
    toks.reserve(events.size());
    for (const StepEvent& ev : events) {
        if (ev.token_id >= 0) {
            toks.push_back(ev.token_id);
        }
    }
    return toks;
}

[[nodiscard]] std::string decode_stripping_eos(const WarpVocabTable& vocab,
                                               std::span<const int32_t> tokens) {
    std::vector<int32_t> filtered;
    filtered.reserve(tokens.size());
    for (const int32_t tok : tokens) {
        if (tok == static_cast<int32_t>(kTokEos) || tok == static_cast<int32_t>(kTokTurnEnd) ||
            tok == static_cast<int32_t>(kTokToolResponse)) {
            break;
        }
        filtered.push_back(tok);
    }
    return vocab.decode_tokens(filtered);
}

void assert_zero_kv_leaks(PipeAModelBackend& backend, size_t base_swa, size_t base_global,
                          const char* label) {
    const BackendRuntimeRefs rt = backend.runtime_refs();
    EXPECT_EQ(rt.swa_kv_arena->live_blocks(), base_swa) << label << " SWA KV block leak";
    EXPECT_EQ(rt.global_kv_arena->live_blocks(), base_global) << label << " Global KV block leak";
}

// ============================================================================
// 1. Standalone GPU Speculative Verification Kernel Tests (Greedy, Forced, Bitmask)
// ============================================================================
TEST(SpeculativeE2eGpu, VerifyKernelGreedyForcedAndBitmaskZeroLeak) {
    StreamGuard stream;
    constexpr int kVocab = 128;
    constexpr int kRows = 5;
    constexpr int kMaskWords = (kVocab + 31) / 32;

    std::vector<float> h_logits(static_cast<size_t>(kRows * kVocab), -5.0F);
    // Row 0: argmax = 17, draft = 17 -> Normal greedy accepts.
    h_logits[(0 * kVocab) + 17] = 8.0F;
    h_logits[(0 * kVocab) + 33] = 4.0F;
    // Row 1: argmax = 42, draft = 10 -> Normal greedy rejects & emits 42.
    h_logits[(1 * kVocab) + 42] = 7.5F;
    h_logits[(1 * kVocab) + 10] = 3.0F;
    // Row 2: argmax = 55, draft = 55 -> ForceZeroAccept rejects & emits 55.
    h_logits[(2 * kVocab) + 55] = 9.0F;
    // Row 3: argmax = 60, draft = 25 -> ForceFullAccept accepts 25 (allowed by mask).
    h_logits[(3 * kVocab) + 60] = 9.0F;
    h_logits[(3 * kVocab) + 25] = 2.0F;
    // Row 4: argmax = 80 (masked out!), allowed = {12, 13}, draft = 80 -> ForceFullAccept MUST
    // reject forbidden draft 80 and emit 12 with 0% forbidden top_logprobs!
    h_logits[(4 * kVocab) + 80] = 12.0F;
    h_logits[(4 * kVocab) + 12] = 5.0F;
    h_logits[(4 * kVocab) + 13] = 3.5F;

    std::vector<uint32_t> h_mask_row4(kMaskWords, 0U);
    h_mask_row4[12 / 32] |= (1U << (12 % 32));
    h_mask_row4[13 / 32] |= (1U << (13 % 32));

    DevBuf<float> d_logits(h_logits);
    DevBuf<uint32_t> d_mask_row4(h_mask_row4);
    DevBuf<sampling::SpecVerifyRowOutput> d_out(kRows);
    d_out.fill_sentinel(kSentinelByte, stream.handle);
    DevBuf<uint8_t> d_scratch(sampling::sampling_scratch_bytes(kRows));

    std::vector<sampling::SpecVerifyRowParams> h_params(kRows);
    for (int r = 0; r < kRows; ++r) {
        h_params[static_cast<size_t>(r)].sample_params.temperature = 0.0F;
        h_params[static_cast<size_t>(r)].sample_params.top_logprobs = 5U;
    }
    h_params[0].draft_token_id = 17;
    h_params[0].forced_mode = 0U;
    h_params[1].draft_token_id = 10;
    h_params[1].forced_mode = 0U;
    h_params[2].draft_token_id = 55;
    h_params[2].forced_mode = 1U; // ForceZeroAccept
    h_params[3].draft_token_id = 25;
    h_params[3].forced_mode = 2U; // ForceFullAccept
    h_params[4].draft_token_id = 80;
    h_params[4].forced_mode = 2U; // ForceFullAccept but masked out!
    h_params[4].sample_params.d_bitmask = d_mask_row4.ptr;

    DevBuf<sampling::SpecVerifyRowParams> d_params(h_params);

    {
        const PdlScope pdl_scope;
        ASSERT_EQ(sampling::speculative_verify_and_resample_f32(
                      d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                      d_scratch.bytes(), kRows, kVocab, 5U, 30.0F, stream.handle),
                  WARP_OK);
    }
    const auto out = d_out.download(stream.handle);

    EXPECT_EQ(out[0].accepted, 1U);
    EXPECT_EQ(out[0].token_result.sampled_id, 17);
    EXPECT_TRUE(std::isfinite(out[0].token_result.sampled_logprob));

    EXPECT_EQ(out[1].accepted, 0U);
    EXPECT_EQ(out[1].token_result.sampled_id, 42);
    EXPECT_TRUE(std::isfinite(out[1].token_result.sampled_logprob));

    EXPECT_EQ(out[2].accepted, 0U);
    EXPECT_EQ(out[2].token_result.sampled_id, 55);

    EXPECT_EQ(out[3].accepted, 1U);
    EXPECT_EQ(out[3].token_result.sampled_id, 25);
    EXPECT_LT(out[3].token_result.sampled_logprob, 0.0F);
    EXPECT_TRUE(std::isfinite(out[3].token_result.sampled_logprob));

    // Row 4 grammar protection: forbidden draft 80 MUST be rejected; top_logprobs only {12, 13}.
    EXPECT_EQ(out[4].accepted, 0U);
    EXPECT_EQ(out[4].token_result.sampled_id, 12);
    EXPECT_EQ(out[4].token_result.top_count, 2U);
    EXPECT_EQ(out[4].token_result.top_entries[0].token_id, 12);
    EXPECT_EQ(out[4].token_result.top_entries[1].token_id, 13);
    for (uint32_t k = 0U; k < out[4].token_result.top_count; ++k) {
        const int32_t tid = out[4].token_result.top_entries[k].token_id;
        EXPECT_TRUE(tid == 12 || tid == 13) << "forbidden token leaked into top_logprobs: " << tid;
    }

    // Negative argument checks.
    EXPECT_EQ(sampling::speculative_verify_and_resample_f32(
                  nullptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr, d_scratch.bytes(),
                  kRows, kVocab, 5U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sampling::speculative_verify_and_resample_f32(d_logits.ptr, d_params.ptr, nullptr,
                                                            d_out.ptr, d_scratch.ptr, 64U, kRows,
                                                            kVocab, 5U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(sampling::speculative_verify_and_resample_f32(
                  d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr, d_scratch.bytes(),
                  kRows, kVocab, 25U, 30.0F, stream.handle),
              WARP_ERR_INVALID_ARG);
}

// ============================================================================
// 2. GPU Lossless Stochastic Monte Carlo Invariance (PointMass + FullDistribution + Red Control)
// ============================================================================
TEST(SpeculativeE2eGpu, VerifyKernelStochasticMonteCarloPointMassAndFullDist) {
    StreamGuard stream;
    constexpr int kVocab = 8;
    constexpr float kTemp = 0.8F;
    constexpr int kBatch = 256;
    constexpr int kIters = 400; // 102,400 independent GPU samples per mode
    constexpr uint64_t kTotalTrials = static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);

    // Mask out tokens 6 and 7 to verify post-mask renormalization & zero-leak under T > 0!
    const std::array<float, kVocab> raw_target_logits = {
        0.4F, 1.1F, 1.8F, 2.0F, 1.5F, 0.9F, 6.0F, 5.5F,
    };
    const std::array<float, kVocab> raw_draft_logits = {
        2.4F, 1.9F, 0.8F, 0.2F, 1.2F, 1.0F, -4.0F, -4.0F,
    };
    const std::vector<uint32_t> h_mask = {0x3FU}; // allow tokens 0..5, forbid 6..7

    // Independent FP64 oracle for masked target p'_r and draft q_r.
    std::array<double, kVocab> target_p{};
    std::array<double, kVocab> draft_q{};
    {
        double max_p = -1e30;
        double max_q = -1e30;
        for (int v = 0; v < 6; ++v) {
            max_p = std::max(max_p, static_cast<double>(raw_target_logits[v]) / kTemp);
        }
        for (int v = 0; v < kVocab; ++v) {
            max_q = std::max(max_q, static_cast<double>(raw_draft_logits[v]) / kTemp);
        }
        double sum_p = 0.0;
        double sum_q = 0.0;
        for (int v = 0; v < 6; ++v) {
            target_p[v] = std::exp((static_cast<double>(raw_target_logits[v]) / kTemp) - max_p);
            sum_p += target_p[v];
        }
        for (int v = 0; v < kVocab; ++v) {
            draft_q[v] = std::exp((static_cast<double>(raw_draft_logits[v]) / kTemp) - max_q);
            sum_q += draft_q[v];
        }
        for (int v = 0; v < kVocab; ++v) {
            target_p[v] /= sum_p;
            draft_q[v] /= sum_q;
        }
    }

    std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
    for (int r = 0; r < kBatch; ++r) {
        std::copy(raw_target_logits.begin(), raw_target_logits.end(),
                  h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
    }

    DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
    DevBuf<float> d_draft_logits(
        std::vector<float>(raw_draft_logits.begin(), raw_draft_logits.end()));
    DevBuf<uint32_t> d_mask(h_mask);
    DevBuf<sampling::SpecVerifyRowParams> d_params(kBatch);
    DevBuf<sampling::SpecVerifyRowOutput> d_out(kBatch);
    DevBuf<uint8_t> d_scratch(sampling::sampling_scratch_bytes(kBatch));

    auto run_mode = [&](sampling::SpecRejectMode mode, uint64_t seed,
                        std::array<uint64_t, kVocab>& counts) {
        counts.fill(0ULL);
        std::vector<sampling::SpecVerifyRowParams> h_params(kBatch);
        for (int it = 0; it < kIters; ++it) {
            d_logits.upload(h_logits_batch, stream.handle);
            d_out.fill_sentinel(kSentinelByte, stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                       static_cast<uint64_t>(r);
                auto& rp = h_params[static_cast<size_t>(r)];
                rp = sampling::SpecVerifyRowParams{};
                rp.sample_params.temperature = kTemp;
                rp.sample_params.top_p = 1.0F;
                rp.sample_params.seed = seed;
                rp.sample_params.step_idx = trial;
                rp.sample_params.top_logprobs = 4U;
                rp.sample_params.d_bitmask = d_mask.ptr;
                rp.draft_temperature = kTemp;
                rp.reject_mode = static_cast<uint8_t>(mode);
                if (mode == sampling::SpecRejectMode::PointMass) {
                    // Skewed fixed draft token (including masked-out token 6 on half the rows).
                    rp.draft_token_id = ((r & 1) == 0) ? 0 : 6;
                    rp.d_draft_logits = nullptr;
                } else {
                    const float u_d = speculative::philox_uniform_f32(seed + 999ULL, trial);
                    rp.draft_token_id = sample_ref_categorical(draft_q, u_d);
                    rp.d_draft_logits = d_draft_logits.ptr;
                }
            }
            d_params.upload(h_params, stream.handle);
            {
                const PdlScope pdl_scope;
                ASSERT_EQ(sampling::speculative_verify_and_resample_f32(
                              d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                              d_scratch.bytes(), kBatch, kVocab, 4U, 0.0F, stream.handle),
                          WARP_OK);
            }
            const auto out = d_out.download(stream.handle);
            for (int r = 0; r < kBatch; ++r) {
                const int32_t tok = out[static_cast<size_t>(r)].token_result.sampled_id;
                ASSERT_GE(tok, 0);
                ASSERT_LT(tok, 6) << "grammar-forbidden token emitted: " << tok;
                ++counts[static_cast<size_t>(tok)];
                if (it == 0) {
                    const auto& res = out[static_cast<size_t>(r)].token_result;
                    for (uint32_t k = 0U; k < res.top_count; ++k) {
                        ASSERT_LT(res.top_entries[k].token_id, 6)
                            << "forbidden top_logprobs leak: " << res.top_entries[k].token_id;
                    }
                }
            }
        }
    };

    std::array<uint64_t, kVocab> pm_counts{};
    ASSERT_NO_FATAL_FAILURE(run_mode(sampling::SpecRejectMode::PointMass, 4242ULL, pm_counts));
    const DistMetrics pm_dist = compute_dist_metrics(pm_counts, kTotalTrials, target_p);
    std::cout << "[SpecKernel PointMass] tvd=" << pm_dist.tvd << " chi2=" << pm_dist.chi_square
              << "\n";
    EXPECT_LT(pm_dist.tvd, 0.008);
    EXPECT_LT(pm_dist.chi_square, 24.0);

    std::array<uint64_t, kVocab> fd_counts{};
    ASSERT_NO_FATAL_FAILURE(
        run_mode(sampling::SpecRejectMode::FullDistribution, 7777ULL, fd_counts));
    const DistMetrics fd_dist = compute_dist_metrics(fd_counts, kTotalTrials, target_p);
    std::cout << "[SpecKernel FullDist]  tvd=" << fd_dist.tvd << " chi2=" << fd_dist.chi_square
              << "\n";
    EXPECT_LT(fd_dist.tvd, 0.008);
    EXPECT_LT(fd_dist.chi_square, 24.0);

    // Mandatory red-control: emitted counts MUST NOT match the skewed draft distribution q.
    const DistMetrics red_dist = compute_dist_metrics(fd_counts, kTotalTrials, draft_q);
    EXPECT_GT(red_dist.tvd, 0.25);
    EXPECT_GT(red_dist.chi_square, 1000.0);
}

TEST(SpeculativeE2eGpu, VerifyKernelGrammarTruncatedFullDistributionLossless) {
    StreamGuard stream;
    constexpr int kVocab = 64;
    constexpr int kMaskWords = (kVocab + 31) / 32;
    constexpr float kTemp = 1.0F;
    constexpr int kBatch = 256;
    constexpr int kIters = 100; // 25,600 independent GPU trials
    constexpr uint64_t kTotalTrials = static_cast<uint64_t>(kBatch) * static_cast<uint64_t>(kIters);

    // Grammar allows only subset A = {0, 1}; token 2 is forbidden despite carrying 50% of
    // unmasked draft probability mass and the highest raw target logit.
    std::vector<uint32_t> h_mask(kMaskWords, 0U);
    h_mask[0] = 0x3U;

    std::vector<float> raw_target_logits(kVocab, -30.0F);
    raw_target_logits[0] = 0.0F;
    raw_target_logits[1] = 0.0F;
    raw_target_logits[2] = 6.0F;

    // Unmasked draft distribution q = (0.4, 0.1, 0.5, ~0, ...); conditional q(. | A) = (0.8, 0.2).
    std::vector<float> raw_draft_logits(kVocab, -40.0F);
    raw_draft_logits[0] = std::log(0.4F);
    raw_draft_logits[1] = std::log(0.1F);
    raw_draft_logits[2] = std::log(0.5F);

    std::vector<double> expected_p(kVocab, 0.0);
    expected_p[0] = 0.5;
    expected_p[1] = 0.5;

    std::vector<double> unmasked_q(kVocab, 0.0);
    unmasked_q[0] = 0.4;
    unmasked_q[1] = 0.1;
    unmasked_q[2] = 0.5;

    std::vector<double> cond_q(kVocab, 0.0);
    cond_q[0] = 0.8;
    cond_q[1] = 0.2;

    std::vector<float> h_logits_batch(static_cast<size_t>(kBatch * kVocab));
    for (int r = 0; r < kBatch; ++r) {
        std::copy(raw_target_logits.begin(), raw_target_logits.end(),
                  h_logits_batch.begin() + static_cast<ptrdiff_t>(r * kVocab));
    }

    DevBuf<float> d_logits(static_cast<size_t>(kBatch * kVocab));
    DevBuf<float> d_draft_logits(raw_draft_logits);
    DevBuf<uint32_t> d_mask(h_mask);
    DevBuf<sampling::SpecVerifyRowParams> d_params(kBatch);
    DevBuf<sampling::SpecVerifyRowOutput> d_out(kBatch);
    DevBuf<uint8_t> d_scratch(sampling::sampling_scratch_bytes(kBatch));

    std::vector<uint64_t> total_counts(kVocab, 0ULL);
    std::vector<uint64_t> surviving_counts(kVocab, 0ULL);
    uint64_t surviving_total = 0ULL;
    uint64_t forbidden_emitted = 0ULL;
    uint64_t forbidden_top_lp = 0ULL;

    std::vector<sampling::SpecVerifyRowParams> h_params(kBatch);
    std::vector<uint8_t> row_survived(kBatch, 0U);
    constexpr uint64_t kSeed = 9191ULL;

    for (int it = 0; it < kIters; ++it) {
        d_logits.upload(h_logits_batch, stream.handle);
        d_out.fill_sentinel(kSentinelByte, stream.handle);
        for (int r = 0; r < kBatch; ++r) {
            const uint64_t trial = (static_cast<uint64_t>(it) * static_cast<uint64_t>(kBatch)) +
                                   static_cast<uint64_t>(r);
            const float u_d = speculative::philox_uniform_f32(kSeed + 777ULL, trial);
            const int32_t proposed = sample_ref_categorical(unmasked_q, u_d);
            const bool survived = (proposed == 0 || proposed == 1);
            row_survived[static_cast<size_t>(r)] = survived ? 1U : 0U;

            auto& rp = h_params[static_cast<size_t>(r)];
            rp = sampling::SpecVerifyRowParams{};
            rp.sample_params.temperature = kTemp;
            rp.sample_params.top_p = 1.0F;
            rp.sample_params.seed = kSeed;
            rp.sample_params.step_idx = trial;
            rp.sample_params.top_logprobs = 4U;
            rp.sample_params.d_bitmask = d_mask.ptr;
            rp.draft_temperature = kTemp;
            if (survived) {
                // Exact validate_tokens survivor: verify with d_bitmask + unmasked d_draft_logits.
                rp.draft_token_id = proposed;
                rp.d_draft_logits = d_draft_logits.ptr;
                rp.reject_mode = static_cast<uint8_t>(sampling::SpecRejectMode::FullDistribution);
            } else {
                // Exact validate_tokens truncation: forbidden token 2 becomes bonus row.
                rp.draft_token_id = -1;
                rp.d_draft_logits = nullptr;
                rp.reject_mode = static_cast<uint8_t>(sampling::SpecRejectMode::PointMass);
            }
        }
        d_params.upload(h_params, stream.handle);
        {
            const PdlScope pdl_scope;
            ASSERT_EQ(sampling::speculative_verify_and_resample_f32(
                          d_logits.ptr, d_params.ptr, nullptr, d_out.ptr, d_scratch.ptr,
                          d_scratch.bytes(), kBatch, kVocab, 4U, 0.0F, stream.handle),
                      WARP_OK);
        }
        const auto out = d_out.download(stream.handle);
        for (int r = 0; r < kBatch; ++r) {
            const auto ru = static_cast<size_t>(r);
            const int32_t tok = out[ru].token_result.sampled_id;
            ASSERT_GE(tok, 0);
            ASSERT_LT(tok, kVocab);
            if (tok != 0 && tok != 1) {
                ++forbidden_emitted;
            }
            ++total_counts[static_cast<size_t>(tok)];
            if (row_survived[ru] != 0U) {
                ++surviving_counts[static_cast<size_t>(tok)];
                ++surviving_total;
            }
            if (it == 0) {
                const auto& res = out[ru].token_result;
                for (uint32_t k = 0U; k < res.top_count; ++k) {
                    const int32_t tid = res.top_entries[k].token_id;
                    if (tid != 0 && tid != 1) {
                        ++forbidden_top_lp;
                    }
                }
            }
        }
    }

    EXPECT_EQ(forbidden_emitted, 0ULL);
    EXPECT_EQ(forbidden_top_lp, 0ULL);
    ASSERT_GT(surviving_total, kTotalTrials / 3ULL);

    const DistMetrics overall_dist = compute_dist_metrics(total_counts, kTotalTrials, expected_p);
    const DistMetrics surviving_dist =
        compute_dist_metrics(surviving_counts, surviving_total, expected_p);
    const DistMetrics red_cond_q = compute_dist_metrics(surviving_counts, surviving_total, cond_q);
    std::cout << "[SpecKernel GrammarTruncated FullDist] overall_tvd=" << overall_dist.tvd
              << " surviving_tvd=" << surviving_dist.tvd << " red_cond_q_tvd=" << red_cond_q.tvd
              << " total=(" << total_counts[0] << "," << total_counts[1] << ")"
              << " surviving=(" << surviving_counts[0] << "," << surviving_counts[1] << "/"
              << surviving_total << ")\n";
    // Without conditional draft masking, overall_tvd is ~0.15 and surviving_tvd is ~0.30.
    EXPECT_LT(overall_dist.tvd, 0.03);
    EXPECT_LT(surviving_dist.tvd, 0.03);
    EXPECT_GT(red_cond_q.tvd, 0.20);

    // Defensive edge cases:
    //  Row 0: forbidden draft token passed directly without truncation MUST be rejected.
    //  Row 1: all allowed draft logits are -INFINITY (only forbidden token 2 finite) ->
    //         draft_lse is -INFINITY, safely falls back to PointMass with zero forbidden tokens.
    constexpr int kEdgeRows = 2;
    std::vector<float> h_edge_logits(static_cast<size_t>(kEdgeRows * kVocab));
    std::copy(raw_target_logits.begin(), raw_target_logits.end(), h_edge_logits.begin());
    std::copy(raw_target_logits.begin(), raw_target_logits.end(),
              h_edge_logits.begin() + static_cast<ptrdiff_t>(kVocab));

    std::vector<float> h_all_masked_draft(kVocab, -std::numeric_limits<float>::infinity());
    h_all_masked_draft[2] = 5.0F;

    DevBuf<float> d_edge_logits(h_edge_logits);
    DevBuf<float> d_all_masked_draft(h_all_masked_draft);
    DevBuf<sampling::SpecVerifyRowOutput> d_edge_out(kEdgeRows);
    d_edge_out.fill_sentinel(kSentinelByte, stream.handle);

    std::vector<sampling::SpecVerifyRowParams> h_edge_params(kEdgeRows);
    h_edge_params[0].sample_params.temperature = kTemp;
    h_edge_params[0].sample_params.top_p = 1.0F;
    h_edge_params[0].sample_params.seed = 1234ULL;
    h_edge_params[0].sample_params.step_idx = 0ULL;
    h_edge_params[0].sample_params.d_bitmask = d_mask.ptr;
    h_edge_params[0].draft_token_id = 2; // forbidden!
    h_edge_params[0].d_draft_logits = d_draft_logits.ptr;
    h_edge_params[0].draft_temperature = kTemp;
    h_edge_params[0].reject_mode = static_cast<uint8_t>(sampling::SpecRejectMode::FullDistribution);

    h_edge_params[1] = h_edge_params[0];
    h_edge_params[1].draft_token_id = 0; // allowed, but draft_lse over A is -INFINITY
    h_edge_params[1].d_draft_logits = d_all_masked_draft.ptr;

    DevBuf<sampling::SpecVerifyRowParams> d_edge_params(h_edge_params);
    {
        const PdlScope pdl_scope;
        ASSERT_EQ(sampling::speculative_verify_and_resample_f32(
                      d_edge_logits.ptr, d_edge_params.ptr, nullptr, d_edge_out.ptr, d_scratch.ptr,
                      d_scratch.bytes(), kEdgeRows, kVocab, 0U, 0.0F, stream.handle),
                  WARP_OK);
    }
    const auto edge_out = d_edge_out.download(stream.handle);
    EXPECT_EQ(edge_out[0].accepted, 0U);
    EXPECT_TRUE(edge_out[0].token_result.sampled_id == 0 ||
                edge_out[0].token_result.sampled_id == 1);
    EXPECT_TRUE(std::isfinite(edge_out[0].token_result.sampled_logprob));

    EXPECT_TRUE(edge_out[1].token_result.sampled_id == 0 ||
                edge_out[1].token_result.sampled_id == 1);
    EXPECT_TRUE(std::isfinite(edge_out[1].token_result.sampled_logprob));
}

// ============================================================================
// 3. Gemma 4 12B E2E: Greedy Parity (Prose + Code), 0%/100% Forced Streaks, Zero KV Leaks
// ============================================================================
TEST(SpeculativeE2eGpu, Gemma4_12bGreedyParityForcedStreaksAndReconfigure) {
    if (!std::filesystem::is_regular_file(gemma4_12b_warp_path())) {
        GTEST_SKIP() << "missing " << gemma4_12b_warp_path();
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(gemma4_12b_warp_path()));

    const std::vector<int32_t> prose_prompt = llg.encode(
        "\xFF<bos>\xFF<|turn>user\n"
        "Explain in two concise sentences why light scatters in the atmosphere.\xFF<turn|>\n"
        "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    // Repetitive code prompt guaranteed to activate SuffixDrafter alongside NeuralDrafter.
    const std::vector<int32_t> code_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\n"
                   "Continue this exact C++ repetition pattern:\n"
                   "int alpha_0 = compute_value(0); int alpha_1 = compute_value(1); "
                   "int alpha_2 = compute_value(2); int alpha_3 = compute_value(3); "
                   "int alpha_4 = compute_value(4); int alpha_5 = compute_value(5);\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    SchedulerConfig cfg{};
    cfg.max_batch = 4;
    cfg.max_context_tokens = 2048;
    cfg.max_chunk_tokens = 512;
    cfg.eval_lm_head_micro_batch = 16;
    cfg.enable_prefix_cache = false;
    cfg.enable_cuda_graphs = true;
    cfg.speculative = WARP_SPECULATIVE_DISABLED;

    TestEngineBundle bundle = create_12b_spec_engine(*runtime, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    EXPECT_EQ(bundle.scheduler->active_speculative_mode(), WARP_SPECULATIVE_DISABLED);

    const size_t base_swa = bundle.raw_backend->runtime_refs().swa_kv_arena->live_blocks();
    const size_t base_glob = bundle.raw_backend->runtime_refs().global_kv_arena->live_blocks();

    // 3a. Non-speculative greedy T = 0 baselines.
    auto make_greedy_req = [](uint64_t id, const std::vector<int32_t>& prompt, int max_new) {
        GenerationRequest req{};
        req.request_id = id;
        req.prompt_tokens = prompt;
        req.max_new_tokens = max_new;
        req.sampling.temperature = 0.0F;
        req.sampling.top_logprobs = 4U;
        req.reasoning.enable_thinking = false;
        return req;
    };

    const auto off_prose_ev =
        run_single_req(*bundle.facade, make_greedy_req(1ULL, prose_prompt, 32));
    const auto off_prose_toks = extract_tokens(off_prose_ev);
    ASSERT_GT(off_prose_toks.size(), 8U);
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-off-prose");

    const auto off_code_ev = run_single_req(*bundle.facade, make_greedy_req(2ULL, code_prompt, 32));
    const auto off_code_toks = extract_tokens(off_code_ev);
    ASSERT_GT(off_code_toks.size(), 8U);
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-off-code");

    // 3b. Hot-reconfigure to Speculative ON (MTP/Neural + FlatSuffixTree, Compact6 buckets).
    SchedulerConfig on_cfg = cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    EXPECT_EQ(bundle.scheduler->active_speculative_mode(), WARP_SPECULATIVE_ENABLED);

    if (bundle.synth_drafter != nullptr) {
        bundle.synth_drafter->set_oracle_tokens(off_prose_toks,
                                                static_cast<int>(prose_prompt.size()));
    }

    // Prose greedy parity (FlatSuffixTree + Neural).
    const auto on_prose_ev =
        run_single_req(*bundle.facade, make_greedy_req(3ULL, prose_prompt, 32));
    const auto on_prose_toks = extract_tokens(on_prose_ev);
    EXPECT_EQ(on_prose_toks, off_prose_toks) << "12b prose greedy divergence with speculation ON";
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-on-prose");

    const EngineMetrics m_prose = bundle.facade->metrics();
    EXPECT_GT(m_prose.spec.verify_steps_total, 0ULL);
    EXPECT_GT(m_prose.spec.draft_tokens_total, 0ULL);

    // Code greedy parity (FlatSuffixTree + Neural).
    if (bundle.synth_drafter != nullptr) {
        bundle.synth_drafter->set_oracle_tokens(off_code_toks,
                                                static_cast<int>(code_prompt.size()));
    }
    const auto on_code_ev = run_single_req(*bundle.facade, make_greedy_req(4ULL, code_prompt, 32));
    const auto on_code_toks = extract_tokens(on_code_ev);
    EXPECT_EQ(on_code_toks, off_code_toks)
        << "12b code greedy divergence with FlatSuffixTree + Neural";
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-on-code");

    // 3c. Forced 0% acceptance streak (ForceZeroAccept): exact greedy parity + 0 accepted + 0 KV leaks.
    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceZeroAccept);
    const EngineMetrics before_zero = bundle.facade->metrics();
    const auto zero_ev = run_single_req(*bundle.facade, make_greedy_req(5ULL, prose_prompt, 20));
    const auto zero_toks = extract_tokens(zero_ev);
    const EngineMetrics after_zero = bundle.facade->metrics();

    EXPECT_GT(after_zero.spec.draft_tokens_total, before_zero.spec.draft_tokens_total);
    EXPECT_EQ(after_zero.spec.accepted_tokens_total, before_zero.spec.accepted_tokens_total)
        << "ForceZeroAccept must accept 0 draft tokens";
    ASSERT_LE(zero_toks.size(), off_prose_toks.size());
    EXPECT_EQ(zero_toks, std::vector<int32_t>(off_prose_toks.begin(),
                                              off_prose_toks.begin() +
                                                  static_cast<ptrdiff_t>(zero_toks.size())));
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-force-zero");

    // 3d. Forced 100% acceptance streak (ForceFullAccept): all drafts accepted + 0 KV leaks.
    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceFullAccept);
    const EngineMetrics before_full = bundle.facade->metrics();
    const auto full_ev = run_single_req(*bundle.facade, make_greedy_req(6ULL, prose_prompt, 20));
    const EngineMetrics after_full = bundle.facade->metrics();

    const uint64_t full_drafted =
        after_full.spec.draft_tokens_total - before_full.spec.draft_tokens_total;
    const uint64_t full_accepted =
        after_full.spec.accepted_tokens_total - before_full.spec.accepted_tokens_total;
    EXPECT_GT(full_drafted, 0ULL);
    EXPECT_EQ(full_accepted, full_drafted) << "ForceFullAccept must accept 100% of draft tokens";
    EXPECT_FALSE(full_ev.empty());
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-force-full");

    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::Normal);

    // 3e. Hot-reconfigure back to DISABLED releases drafter VRAM cleanly.
    ASSERT_EQ(bundle.facade->reconfigure(
                  cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    EXPECT_EQ(bundle.scheduler->active_speculative_mode(), WARP_SPECULATIVE_DISABLED);
    EXPECT_EQ(bundle.facade->memory_snapshot().vram_drafter_bytes, 0ULL);
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-reconfig-off");
}

// ============================================================================
// 4. Gemma 4 12B E2E: Stochastic T = 0.8 (PointMass & FullDistribution) + distribution_agreement
// ============================================================================
TEST(SpeculativeE2eGpu, Gemma4_12bStochasticPointMassAndFullDistribution) {
    if (!std::filesystem::is_regular_file(gemma4_12b_warp_path())) {
        GTEST_SKIP() << "missing " << gemma4_12b_warp_path();
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(gemma4_12b_warp_path()));

    const std::vector<int32_t> prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\n"
                   "List three colors and explain one.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    SchedulerConfig cfg{};
    cfg.max_batch = 2;
    cfg.max_context_tokens = 1024;
    cfg.max_chunk_tokens = 512;
    cfg.eval_lm_head_micro_batch = 16;
    cfg.enable_prefix_cache = false;
    cfg.enable_cuda_graphs = true;
    cfg.speculative = WARP_SPECULATIVE_ENABLED;

    TestEngineBundle bundle = create_12b_spec_engine(*runtime, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    const size_t base_swa = bundle.raw_backend->runtime_refs().swa_kv_arena->live_blocks();
    const size_t base_glob = bundle.raw_backend->runtime_refs().global_kv_arena->live_blocks();

    const std::vector<int32_t> repeat_prompt = llg.encode(
        "\xFF<bos>\xFF<|turn>user\n"
        "Continue this list with identical formatting:\n"
        "item_1: red color\nitem_2: blue color\nitem_3: green color\nitem_4: yellow color\n"
        "item_5: red color\nitem_6: blue color\nitem_7: green color\nitem_8: yellow color\n"
        "\xFF<turn|>\n\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    // Production Gate E3 auto-selection:
    //  - WARP_SPECULATIVE_ENABLED (Neural MTP) auto-selects FullDistribution (d_draft_logits != nullptr)
    //  - WARP_SPECULATIVE_SUFFIX_ONLY (SuffixDrafter) auto-selects PointMass (d_draft_logits == nullptr)
    for (const warp_speculative_mode_t spec_mode :
         {WARP_SPECULATIVE_ENABLED, WARP_SPECULATIVE_SUFFIX_ONLY}) {
        SchedulerConfig run_cfg = cfg;
        run_cfg.speculative = spec_mode;
        ASSERT_EQ(bundle.facade->reconfigure(
                      run_cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                      bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
                  WARP_OK);
        EXPECT_EQ(bundle.scheduler->active_speculative_mode(), spec_mode);

        GenerationRequest req{};
        req.request_id = (spec_mode == WARP_SPECULATIVE_ENABLED) ? 10ULL : 11ULL;
        req.prompt_tokens = (spec_mode == WARP_SPECULATIVE_SUFFIX_ONLY) ? repeat_prompt : prompt;
        req.max_new_tokens = 24;
        req.sampling.temperature = 0.8F;
        req.sampling.top_p = 0.95F;
        req.sampling.seed = 2026ULL;
        req.sampling.top_logprobs = 5U;
        req.reasoning.enable_thinking = false;

        const auto events = run_single_req(*bundle.facade, req);
        const auto toks = extract_tokens(events);
        ASSERT_GT(toks.size(), 4U);
        for (const StepEvent& ev : events) {
            EXPECT_EQ(ev.status, WARP_OK);
            EXPECT_TRUE(std::isfinite(ev.logprob));
            EXPECT_GT(ev.top_count, 0U);
        }
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-stoch-run");

        // Verify generated sequence logits agree strictly (< 0.05 nats KLD) between multi-row
        // W4A16 decode scoring (C=1) and chunked prefill scoring (C=16).
        std::vector<int32_t> full_seq = req.prompt_tokens;
        full_seq.insert(full_seq.end(), toks.begin(), toks.end());
        ForcedScoreRequest fs_ref{};
        fs_ref.token_ids = full_seq;
        fs_ref.chunk_size = 16;
        fs_ref.lm_head_micro_batch = 16;
        fs_ref.capture_full_logits = true;
        ForcedScoreResult ref_out{};
        ASSERT_EQ(bundle.facade->score_forced(fs_ref, ref_out), WARP_OK);

        ForcedScoreRequest fs_dec = fs_ref;
        fs_dec.chunk_size = 1;
        ForcedScoreResult dec_out{};
        ASSERT_EQ(bundle.facade->score_forced(fs_dec, dec_out), WARP_OK);

        const DistributionAgreementReport dist = distribution_agreement(
            ref_out.full_logits, dec_out.full_logits, static_cast<int64_t>(full_seq.size()),
            static_cast<int64_t>(bundle.facade->model_info().vocab_size), 0.05, 1e-3);
        EXPECT_TRUE(dist.passed) << dist.error;
    }

    // Multi-slot B = 2 stochastic FullDistribution (auto-selected for Neural MTP).
    ASSERT_EQ(bundle.facade->reconfigure(
                  cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    for (uint64_t i = 0ULL; i < 2ULL; ++i) {
        GenerationRequest req{};
        req.request_id = 20ULL + i;
        req.prompt_tokens = prompt;
        req.max_new_tokens = 16;
        req.sampling.temperature = 0.8F;
        req.sampling.seed = 3000ULL + i;
        req.reasoning.enable_thinking = false;
        ASSERT_EQ(bundle.facade->submit(req), WARP_OK);
    }
    std::unordered_map<uint64_t, std::vector<int32_t>> b2_toks;
    ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
        EXPECT_EQ(ev.status, WARP_OK);
        if (ev.token_id >= 0) {
            b2_toks[ev.request_id].push_back(ev.token_id);
        }
    }),
              WARP_OK);
    EXPECT_GT(b2_toks[20ULL].size(), 4U);
    EXPECT_GT(b2_toks[21ULL].size(), 4U);
    if (bundle.synth_drafter != nullptr) {
        EXPECT_GT(bundle.synth_drafter->draft_calls(), 0ULL);
        EXPECT_GT(bundle.synth_drafter->stochastic_draws(), 0U);
        EXPECT_GT(bundle.synth_drafter->non_greedy_draws(), 0U)
            << "FullDistribution T=0.8 must forward temperature/seed and sample stochastically";
    }
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-stoch-b2-fulldist");
}

// ============================================================================
// 5. Gemma 4 12B E2E: llguidance JSON Schema + Gemma 4 <|"|> Tool Grammar + Speculation
// ============================================================================
TEST(SpeculativeE2eGpu, Gemma4_12bLlguidanceJsonAndToolGrammarWithSpeculation) {
    if (!std::filesystem::is_regular_file(gemma4_12b_warp_path())) {
        GTEST_SKIP() << "missing " << gemma4_12b_warp_path();
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(gemma4_12b_warp_path()));

    SchedulerConfig cfg{};
    cfg.max_batch = 2;
    cfg.max_context_tokens = 1024;
    cfg.max_chunk_tokens = 512;
    cfg.eval_lm_head_micro_batch = 16;
    cfg.enable_prefix_cache = false;
    cfg.enable_cuda_graphs = true;
    cfg.speculative = WARP_SPECULATIVE_ENABLED;

    TestEngineBundle bundle = create_12b_spec_engine(*runtime, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    const size_t base_swa = bundle.raw_backend->runtime_refs().swa_kv_arena->live_blocks();
    const size_t base_glob = bundle.raw_backend->runtime_refs().global_kv_arena->live_blocks();

    constexpr const char* kJsonSchema =
        R"({"type":"object","properties":{)"
        R"("city":{"type":"string","minLength":2,"maxLength":24},)"
        R"("temp_c":{"type":"integer","minimum":-50,"maximum":60},)"
        R"("sunny":{"type":"boolean"})"
        R"(},"required":["city","temp_c","sunny"],"additionalProperties":false})";

    const std::vector<int32_t> json_prompt = llg.encode(
        "\xFF<bos>\xFF<|turn>user\n"
        "Return weather JSON for Madrid with city, temp_c (24), and sunny (true).\xFF<turn|>\n"
        "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    // Verify independent step-by-step grammar validity & 0% forbidden top_logprobs leak.
    auto verify_constrained_run = [&](const std::vector<StepEvent>& events, const char* kind,
                                      const char* grammar, const char* label) {
        ASSERT_FALSE(events.empty()) << label;
        UniqueLlgMatcher oracle = llg.make_matcher(kind, grammar);
        ASSERT_NE(oracle, nullptr);
        const size_t mask_bytes = llg_matcher_get_mask_byte_size(oracle.get());
        std::vector<uint32_t> mask_words(mask_bytes / sizeof(uint32_t), 0U);

        for (size_t i = 0U; i < events.size(); ++i) {
            const StepEvent& ev = events[i];
            EXPECT_EQ(ev.status, WARP_OK) << label << " step " << i;
            if (ev.token_id < 0) {
                continue;
            }
            if (llg_matcher_is_stopped(oracle.get())) {
                break;
            }
            ASSERT_EQ(llg_matcher_compute_mask_into(oracle.get(), mask_words.data(), mask_bytes), 0)
                << label;
            const auto utok = static_cast<uint32_t>(ev.token_id);
            const bool tok_allowed = ((mask_words[utok >> 5U] >> (utok & 31U)) & 1U) != 0U;
            EXPECT_TRUE(tok_allowed) << label << " grammar-invalid token emitted: " << ev.token_id;

            // 0% forbidden top_logprobs leak invariant.
            for (uint32_t k = 0U; k < ev.top_count; ++k) {
                const int32_t tid = ev.top_logprobs[k].token_id;
                ASSERT_GE(tid, 0);
                const auto ut = static_cast<uint32_t>(tid);
                const bool allowed = ((mask_words[ut >> 5U] >> (ut & 31U)) & 1U) != 0U;
                EXPECT_TRUE(allowed)
                    << label << " forbidden top_logprobs token leaked at step " << i << ": " << tid;
            }
            ASSERT_EQ(llg_matcher_consume_token(oracle.get(), utok), 0) << label;
        }
    };

    for (const float temp : {0.0F, 0.8F}) {
        const auto snap_before = bundle.scheduler->draft_policy_slot_snapshot(0U);
        const auto stats_before = bundle.scheduler->draft_policy_stats();

        UniqueLlgMatcher matcher = llg.make_matcher("json_schema", kJsonSchema);
        GenerationRequest req{};
        req.request_id = (temp == 0.0F) ? 100ULL : 101ULL;
        req.prompt_tokens = json_prompt;
        req.max_new_tokens = 96;
        req.sampling.temperature = temp;
        req.sampling.seed = 4242ULL;
        req.sampling.top_logprobs = 5U;
        req.reasoning.enable_thinking = false;
        req.grammar_matcher = matcher.release(); // ownership transferred to SchedulerPipeA

        std::vector<StepEvent> events;
        bool observed_mid_run_snapshot = false;
        ASSERT_EQ(bundle.facade->submit(req), WARP_OK);
        ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            events.push_back(ev);
            if (!ev.is_finished) {
                const auto mid = bundle.scheduler->draft_policy_slot_snapshot(0U);
                EXPECT_FLOAT_EQ(mid.tau_neural_ewma, snap_before.tau_neural_ewma);
                EXPECT_FLOAT_EQ(mid.tau_suffix_ewma, snap_before.tau_suffix_ewma);
                observed_mid_run_snapshot = true;
            }
        }),
                  WARP_OK);
        const auto stats_after = bundle.scheduler->draft_policy_stats();

        ASSERT_NO_FATAL_FAILURE(verify_constrained_run(events, "json_schema", kJsonSchema,
                                                       (temp == 0.0F) ? "json-T0" : "json-T0.8"));

        // Verify valid JSON decoded output.
        const std::string decoded = decode_stripping_eos(llg.vocab, extract_tokens(events));
        const nlohmann::json parsed = nlohmann::json::parse(decoded, nullptr, false);
        EXPECT_FALSE(parsed.is_discarded()) << "invalid JSON output: " << decoded;

        // Verify DraftPolicy strictly excluded grammar_mutated windows from EWMA updates mid-run!
        EXPECT_TRUE(observed_mid_run_snapshot);
        EXPECT_GT(stats_after.grammar_mutated_windows, stats_before.grammar_mutated_windows);
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-llg-json");
    }

    // Gemma 4 <|"|> raw-string tool grammar with speculative decoding.
    constexpr const char* kToolLark =
        "start: <[48]> \"call:get_weather{city:\" raw_str \",unit:\" unit_str \"}\" <[49]>\n"
        "raw_str: <[52]> RAW_TEXT <[52]>\n"
        "unit_str: <[52]> UNIT_VAL <[52]>\n"
        "RAW_TEXT: /[A-Za-z ]{2,16}/\n"
        "UNIT_VAL: \"celsius\" | \"fahrenheit\"\n";
    const std::vector<int32_t> tool_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\n"
                   "Call get_weather for Paris in celsius.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    {
        UniqueLlgMatcher matcher = llg.make_matcher("lark", kToolLark);
        GenerationRequest req{};
        req.request_id = 102ULL;
        req.prompt_tokens = tool_prompt;
        req.max_new_tokens = 48;
        req.sampling.temperature = 0.0F;
        req.sampling.top_logprobs = 5U;
        req.reasoning.enable_thinking = false;
        req.grammar_matcher = matcher.release();

        const auto events = run_single_req(*bundle.facade, req);
        ASSERT_NO_FATAL_FAILURE(verify_constrained_run(events, "lark", kToolLark, "tool-lark-T0"));
        const std::string decoded = llg.vocab.decode_tokens(extract_tokens(events));
        EXPECT_NE(decoded.find("call:get_weather{city:"), std::string::npos) << decoded;
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-llg-tool");
    }
}

// ============================================================================
// 6. Gemma 4 12B E2E: Mid-Generation answer_now, cancel, and Multi-Slot B = 2 / B = 4 Parity
// ============================================================================
TEST(SpeculativeE2eGpu, Gemma4_12bAnswerNowCancelAndMultiSlotBatchParity) {
    if (!std::filesystem::is_regular_file(gemma4_12b_warp_path())) {
        GTEST_SKIP() << "missing " << gemma4_12b_warp_path();
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(gemma4_12b_warp_path()));

    const std::vector<int32_t> thought_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>system\n\xFF<|think|>\n\xFF<turn|>\n"
                   "\xFF<|turn>user\nSolve step by step: what is 137 * 29 + 418?\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n");

    const std::vector<int32_t> p0 =
        llg.encode("\xFF<bos>\xFF<|turn>user\nCount from 1 to 10.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");
    const std::vector<int32_t> p1 =
        llg.encode("\xFF<bos>\xFF<|turn>user\nName four planets in the solar system.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");
    const std::vector<int32_t> p2 =
        llg.encode("\xFF<bos>\xFF<|turn>user\nWhat is the capital of France?\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");
    const std::vector<int32_t> p3 =
        llg.encode("\xFF<bos>\xFF<|turn>user\nWrite a haiku about snow.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    SchedulerConfig cfg{};
    cfg.max_batch = 4;
    cfg.max_context_tokens = 2048;
    cfg.max_chunk_tokens = 512;
    cfg.eval_lm_head_micro_batch = 16;
    cfg.enable_prefix_cache = false;
    cfg.enable_cuda_graphs = true;
    cfg.speculative = WARP_SPECULATIVE_ENABLED;

    TestEngineBundle bundle = create_12b_spec_engine(*runtime, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    const size_t base_swa = bundle.raw_backend->runtime_refs().swa_kv_arena->live_blocks();
    const size_t base_glob = bundle.raw_backend->runtime_refs().global_kv_arena->live_blocks();

    // 6a. Mid-generation answer_now during Thought phase with speculation ON.
    {
        GenerationRequest req{};
        req.request_id = 200ULL;
        req.prompt_tokens = thought_prompt;
        req.max_new_tokens = 48;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = true;
        req.reasoning.prompt_opens_thought = true;
        ASSERT_EQ(bundle.facade->submit(req), WARP_OK);

        bool requested_answer_now = false;
        bool saw_answer_phase = false;
        size_t emitted = 0U;
        ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            ++emitted;
            if (ev.phase == sampling::ReasoningPhase::Answer) {
                saw_answer_phase = true;
            }
            if (!requested_answer_now && emitted >= 4U && !ev.is_finished) {
                requested_answer_now = true;
                EXPECT_EQ(bundle.facade->answer_now(200ULL), WARP_OK);
            }
        }),
                  WARP_OK);
        EXPECT_TRUE(requested_answer_now);
        EXPECT_TRUE(saw_answer_phase);
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-answer-now");
    }

    // 6b. Mid-generation cancel inside callback with speculation ON -> 0 KV leaks.
    {
        GenerationRequest req{};
        req.request_id = 201ULL;
        req.prompt_tokens = p0;
        req.max_new_tokens = 64;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = false;
        ASSERT_EQ(bundle.facade->submit(req), WARP_OK);

        bool cancelled = false;
        size_t emitted = 0U;
        ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            ++emitted;
            if (!cancelled && emitted >= 3U && !ev.is_finished) {
                cancelled = true;
                EXPECT_EQ(bundle.facade->cancel(201ULL), WARP_OK);
            }
        }),
                  WARP_OK);
        EXPECT_TRUE(cancelled);
        EXPECT_LT(emitted, 64U);
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-mid-cancel");
    }

    // 6c. Solo non-speculative greedy oracles for 4 prompts.
    SchedulerConfig off_cfg = cfg;
    off_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  off_cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);

    const std::array<std::vector<int32_t>, 4U> prompts = {p0, p1, p2, p3};
    std::array<std::vector<int32_t>, 4U> solo_oracles{};
    for (size_t i = 0U; i < 4U; ++i) {
        GenerationRequest req{};
        req.request_id = 300ULL + i;
        req.prompt_tokens = prompts[i];
        req.max_new_tokens = 20;
        req.sampling.temperature = 0.0F;
        req.reasoning.enable_thinking = false;
        solo_oracles[i] = extract_tokens(run_single_req(*bundle.facade, req));
        ASSERT_FALSE(solo_oracles[i].empty());
    }

    // Switch back to Speculative ON and verify exact per-slot greedy parity for B = 2 and B = 4
    // (exercising sum_i NT_i <= 16 clamping across 4 concurrent speculative slots!).
    ASSERT_EQ(bundle.facade->reconfigure(
                  cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);

    for (const size_t batch_n : {size_t{2U}, size_t{4U}}) {
        std::unordered_map<uint64_t, std::vector<int32_t>> got;
        for (size_t i = 0U; i < batch_n; ++i) {
            GenerationRequest req{};
            req.request_id = (batch_n * 100ULL) + i;
            req.prompt_tokens = prompts[i];
            req.max_new_tokens = 20;
            req.sampling.temperature = 0.0F;
            req.reasoning.enable_thinking = false;
            ASSERT_EQ(bundle.facade->submit(req), WARP_OK);
        }
        ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            EXPECT_EQ(ev.status, WARP_OK);
            if (ev.token_id >= 0) {
                got[ev.request_id].push_back(ev.token_id);
            }
        }),
                  WARP_OK);
        for (size_t i = 0U; i < batch_n; ++i) {
            EXPECT_EQ(got[(batch_n * 100ULL) + i], solo_oracles[i])
                << "B=" << batch_n << " slot " << i << " greedy parity mismatch";
        }
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-multislot");
    }

    // 6d. B = 16 (>= kMaxSpecBatchRows) with speculation ON must smoothly fall back to standard
    //     decode instead of returning WARP_ERR_INVALID_ARG.
    {
        SchedulerConfig b16_cfg = cfg;
        b16_cfg.max_batch = 16;
        b16_cfg.max_context_tokens = 256;
        b16_cfg.enable_cuda_graphs = false;
        ASSERT_EQ(bundle.facade->reconfigure(
                      b16_cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                      bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
                  WARP_OK);
        std::unordered_map<uint64_t, size_t> b16_counts;
        for (uint64_t i = 0ULL; i < 16ULL; ++i) {
            GenerationRequest req{};
            req.request_id = 1600ULL + i;
            req.prompt_tokens = prompts[static_cast<size_t>(i % 4ULL)];
            req.max_new_tokens = 2;
            req.sampling.temperature = 0.0F;
            req.reasoning.enable_thinking = false;
            ASSERT_EQ(bundle.facade->submit(req), WARP_OK);
        }
        ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            EXPECT_EQ(ev.status, WARP_OK);
            if (ev.token_id >= 0) {
                ++b16_counts[ev.request_id];
            }
        }),
                  WARP_OK);
        for (uint64_t i = 0ULL; i < 16ULL; ++i) {
            EXPECT_EQ(b16_counts[1600ULL + i], 2U) << "B=16 slot " << i << " failed";
        }
        assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "12b-b16-fallback");
    }
}

// ============================================================================
// 7. Gemma 4 26B-A4B HYBRID_ELASTIC (70% Hot) Speculative E2E Parity, Streaks, B=2 & llguidance
// ============================================================================
TEST(SpeculativeE2eGpu, Gemma4_26bHybridElastic70PctSpeculativeE2e) {
    if (!std::filesystem::is_regular_file(gemma4_26b_warp_path())) {
        GTEST_SKIP() << "missing " << gemma4_26b_warp_path();
    }

    auto runtime = create_test_runtime();
    ASSERT_NE(runtime, nullptr);

    LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(gemma4_26b_warp_path()));

    const std::vector<int32_t> prose_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\n"
                   "Explain briefly why the sky appears blue.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    const std::vector<int32_t> code_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\n"
                   "Continue this exact sequence with no explanation:\n"
                   "val_0 = f(0);\nval_1 = f(1);\nval_2 = f(2);\nval_3 = f(3);\nval_4 = f(4);\n"
                   "\xFF<turn|>\n\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    SchedulerConfig cfg{};
    cfg.max_batch = 2;
    cfg.max_context_tokens = 1024;
    cfg.max_chunk_tokens = 512;
    cfg.eval_lm_head_micro_batch = 16;
    cfg.enable_prefix_cache = false;
    cfg.enable_cuda_graphs = false; // HYBRID_ELASTIC runs eager + Ovl_E2
    cfg.speculative = WARP_SPECULATIVE_DISABLED;
    cfg.moe_max_pages = kMoePages70Pct;
    cfg.is_hybrid_elastic = true;

    TestEngineBundle bundle = create_26b_spec_engine(*runtime, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    const EngineMemorySnapshot mem_snap = bundle.facade->memory_snapshot();
    EXPECT_NE(bundle.facade->moe_arena(), nullptr);
    EXPECT_GT(mem_snap.vram_moe_bytes, 0ULL);
    EXPECT_GT(mem_snap.moe_hot_experts, 0U);
    EXPECT_EQ(mem_snap.moe_total_experts, 30U * 128U);

    const size_t base_swa = bundle.raw_backend->runtime_refs().swa_kv_arena->live_blocks();
    const size_t base_glob = bundle.raw_backend->runtime_refs().global_kv_arena->live_blocks();

    auto make_greedy = [](uint64_t id, const std::vector<int32_t>& prompt, int max_new) {
        GenerationRequest req{};
        req.request_id = id;
        req.prompt_tokens = prompt;
        req.max_new_tokens = max_new;
        req.sampling.temperature = 0.0F;
        req.sampling.top_logprobs = 4U;
        req.reasoning.enable_thinking = false;
        return req;
    };

    // 7a. Non-speculative greedy baselines on 26B HYBRID_ELASTIC.
    const auto off_prose =
        extract_tokens(run_single_req(*bundle.facade, make_greedy(1ULL, prose_prompt, 16)));
    const auto off_code =
        extract_tokens(run_single_req(*bundle.facade, make_greedy(2ULL, code_prompt, 16)));
    ASSERT_GT(off_prose.size(), 4U);
    ASSERT_GT(off_code.size(), 4U);
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-off");

    // 7b. Enable Speculation on 26B HYBRID_ELASTIC.
    SchedulerConfig on_cfg = cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, bundle.raw_backend->runtime_refs().swa_kv_arena->max_pages(),
                  bundle.raw_backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    EXPECT_EQ(bundle.scheduler->active_speculative_mode(), WARP_SPECULATIVE_ENABLED);

    if (bundle.synth_drafter != nullptr) {
        bundle.synth_drafter->set_oracle_tokens(off_prose, static_cast<int>(prose_prompt.size()));
    }
    const auto on_prose =
        extract_tokens(run_single_req(*bundle.facade, make_greedy(3ULL, prose_prompt, 16)));
    EXPECT_EQ(on_prose, off_prose) << "26b HYBRID_ELASTIC prose greedy parity mismatch";
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-on-prose");

    // Verify speculative + MoE telemetry counters are populated.
    const EngineMetrics m = bundle.facade->metrics();
    EXPECT_GT(m.spec.verify_steps_total, 0ULL);
    EXPECT_GT(m.spec.draft_tokens_total, 0ULL);
    EXPECT_GT(m.moe.cold_experts_total, 0ULL);
    EXPECT_GT(m.moe.cpu_time_us, 0ULL);

    // 7c. Forced 0% and 100% streaks on 26B HYBRID_ELASTIC with 0 leaked KV blocks.
    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceZeroAccept);
    const auto zero_prose =
        extract_tokens(run_single_req(*bundle.facade, make_greedy(4ULL, prose_prompt, 12)));
    ASSERT_LE(zero_prose.size(), off_prose.size());
    EXPECT_EQ(zero_prose,
              std::vector<int32_t>(off_prose.begin(),
                                   off_prose.begin() + static_cast<ptrdiff_t>(zero_prose.size())));
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-force-zero");

    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceFullAccept);
    const auto full_prose =
        extract_tokens(run_single_req(*bundle.facade, make_greedy(5ULL, prose_prompt, 12)));
    EXPECT_FALSE(full_prose.empty());
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-force-full");

    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::Normal);

    // 7d. Multi-slot B = 2 greedy parity on 26B HYBRID_ELASTIC.
    std::unordered_map<uint64_t, std::vector<int32_t>> b2_got;
    ASSERT_EQ(bundle.facade->submit(make_greedy(10ULL, prose_prompt, 16)), WARP_OK);
    ASSERT_EQ(bundle.facade->submit(make_greedy(11ULL, code_prompt, 16)), WARP_OK);
    ASSERT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
        EXPECT_EQ(ev.status, WARP_OK);
        if (ev.token_id >= 0) {
            b2_got[ev.request_id].push_back(ev.token_id);
        }
    }),
              WARP_OK);
    EXPECT_EQ(b2_got[10ULL], off_prose);
    EXPECT_EQ(b2_got[11ULL], off_code);
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-b2");

    // 7e. llguidance JSON Schema on 26B HYBRID_ELASTIC with speculation ON.
    constexpr const char* kSimpleJson =
        R"({"type":"object","properties":{"ok":{"type":"boolean"},"count":{"type":"integer","minimum":1,"maximum":9}},"required":["ok","count"],"additionalProperties":false})";
    const std::vector<int32_t> json_prompt =
        llg.encode("\xFF<bos>\xFF<|turn>user\nReturn JSON {\"ok\":true,\"count\":3}.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    UniqueLlgMatcher matcher = llg.make_matcher("json_schema", kSimpleJson);
    GenerationRequest jreq{};
    jreq.request_id = 12ULL;
    jreq.prompt_tokens = json_prompt;
    jreq.max_new_tokens = 32;
    jreq.sampling.temperature = 0.0F;
    jreq.sampling.top_logprobs = 4U;
    jreq.reasoning.enable_thinking = false;
    jreq.grammar_matcher = matcher.release();

    const auto jev = run_single_req(*bundle.facade, jreq);
    const std::string jstr = decode_stripping_eos(llg.vocab, extract_tokens(jev));
    const nlohmann::json jparsed = nlohmann::json::parse(jstr, nullptr, false);
    EXPECT_FALSE(jparsed.is_discarded()) << "26b invalid JSON: " << jstr;
    assert_zero_kv_leaks(*bundle.raw_backend, base_swa, base_glob, "26b-llg-json");
}

} // namespace
} // namespace warp::scheduler
