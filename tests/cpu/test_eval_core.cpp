#include "eval_core.hpp"
#include "warp/hash.hpp"
#include "warp/warp_vocab.hpp"

#include <gtest/gtest.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::eval {
namespace {

using scheduler::EngineMetrics;
using scheduler::EngineModelInfo;
using scheduler::ForcedScoreRequest;
using scheduler::ForcedScoreResult;
using scheduler::GenerationRequest;
using scheduler::PipeAEngineFacade;
using scheduler::StepCallback;
using scheduler::StepEvent;

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0ULL};
        const uint64_t id = counter.fetch_add(1ULL, std::memory_order_relaxed);
        path = std::filesystem::temp_directory_path() /
               ("warp_test_eval_core_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct SyntheticTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<std::byte> bytes;
};

template <typename T>
SyntheticTensor make_tensor(std::string name, std::string dtype, std::vector<uint64_t> shape,
                            std::span<const T> values) {
    SyntheticTensor t;
    t.name = std::move(name);
    t.dtype = std::move(dtype);
    t.shape = std::move(shape);
    const auto raw = std::as_bytes(values);
    t.bytes.assign(raw.begin(), raw.end());
    return t;
}

std::string format_shape_json(std::span<const uint64_t> shape) {
    std::string out = "[";
    for (size_t i = 0U; i < shape.size(); ++i) {
        if (i > 0U) {
            out += ",";
        }
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

void write_synthetic_golden_package(const std::filesystem::path& dir,
                                    const std::vector<SyntheticTensor>& tensors) {
    std::filesystem::create_directories(dir);
    std::string sf_header = "{";
    std::vector<std::byte> payload;
    uint64_t cursor = 0ULL;
    for (size_t i = 0U; i < tensors.size(); ++i) {
        const SyntheticTensor& t = tensors[i];
        const uint64_t end = cursor + static_cast<uint64_t>(t.bytes.size());
        if (i > 0U) {
            sf_header += ",";
        }
        sf_header += std::format(R"("{}":{{"dtype":"{}","shape":{},"data_offsets":[{},{}]}})",
                                 t.name, t.dtype, format_shape_json(t.shape), cursor, end);
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        cursor = end;
    }
    sf_header += "}";

    const std::filesystem::path sf_path = dir / "tensors.safetensors";
    {
        std::ofstream out(sf_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        const auto hdr_len = static_cast<uint64_t>(sf_header.size());
        out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        out.write(sf_header.data(), static_cast<std::streamsize>(sf_header.size()));
        if (!payload.empty()) {
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
        }
    }

    const auto hash_res = sha256_file(sf_path);
    ASSERT_TRUE(hash_res.ok()) << hash_res.error;

    std::string tensors_json = "[";
    for (size_t i = 0U; i < tensors.size(); ++i) {
        if (i > 0U) {
            tensors_json += ",";
        }
        tensors_json +=
            std::format(R"({{"name":"{}","file":"tensors.safetensors","dtype":"{}","shape":{}}})",
                        tensors[i].name, tensors[i].dtype, format_shape_json(tensors[i].shape));
    }
    tensors_json += "]";

    const std::string manifest = std::format(
        R"({{"schema_version":1,"repo_id":"warp/synthetic-eval","revision":"v1","files_sha256":{{"tensors.safetensors":"{}"}},"tensors":{}}})",
        *hash_res.value, tensors_json);
    std::ofstream m_out(dir / "manifest.json", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(m_out.is_open());
    m_out << manifest;
}

struct FakeScoreOutput {
    std::vector<float> target_logprobs;
    std::vector<int32_t> argmax_ids;
    uint32_t prefix_hit_tokens = 0U;
    size_t chunk_split = 512U;
};

struct CapturedClassifyPayload {
    warp_request_t req{};
    warp_classify_payload_header_t hdr{};
    std::vector<int32_t> tokens;
    std::vector<int32_t> seq_offsets;
    std::vector<int32_t> seg_lengths;
    std::vector<int32_t> markers;
};

class FakeCApiEngine {
  public:
    FakeCApiEngine() {
        efd_ = ::eventfd(0U, EFD_NONBLOCK | EFD_CLOEXEC);
        EXPECT_GE(efd_, 0);
        model_info.struct_size = sizeof(warp_model_info_t);
        model_info.residency = WARP_RESIDENCY_VRAM_ACTIVE;
        std::strncpy(model_info.model_id, "synthetic-test-model", WARP_MODEL_ID_MAX_LEN - 1U);
        model_info.vocab_size = 16U;
        model_info.hidden_size = 32U;
        model_info.num_layers = 2U;
        model_info.max_context_tokens = 4096U;
        model_info.max_batch = 1U;
        model_info.max_chunk_tokens = 512U;
        model_info.uses_mxfp8_lm_head = 1U;
        model_info.vram_weights_bytes = 512ULL * 1024ULL * 1024ULL;

        current_metrics.struct_size = sizeof(warp_engine_metrics_t);
        current_metrics.decode_steps = 10ULL;
        current_metrics.graph_launches = 10ULL;
        current_metrics.vram_weights_bytes = 512ULL * 1024ULL * 1024ULL;
        current_metrics.vram_kv_bytes = 16ULL * 1024ULL * 1024ULL;
    }

    ~FakeCApiEngine() {
        if (efd_ >= 0) {
            ::close(efd_);
        }
    }

    FakeCApiEngine(const FakeCApiEngine&) = delete;
    FakeCApiEngine& operator=(const FakeCApiEngine&) = delete;

    [[nodiscard]] warp_engine_t* handle() noexcept {
        return reinterpret_cast<warp_engine_t*>(this);
    }

    [[nodiscard]] static WarpCApiOps ops() noexcept {
        return WarpCApiOps{
            .event_fd = &c_event_fd,
            .models_query = &c_models_query,
            .staging_acquire = &c_staging_acquire,
            .staging_release = &c_staging_release,
            .submit = &c_submit,
            .drain_events = &c_drain_events,
            .output_release = &c_output_release,
            .cancel = &c_cancel,
            .answer_now = &c_answer_now,
            .metrics = &c_metrics,
            .cache_clear = &c_cache_clear,
            .status_message = &c_status_message,
        };
    }

    warp_model_info_t model_info{};
    warp_engine_metrics_t current_metrics{};

    warp_status_t force_submit_error = WARP_OK;
    warp_status_t force_drain_error = WARP_OK;
    bool force_stall_classify = false;
    int empty_drains_before_events = 0;

    // Generation scripting
    std::vector<StepEvent> scripted_events;
    std::function<std::vector<StepEvent>(int pass_idx, const warp_request_t&)> gen_script_fn;
    std::vector<StepEvent> answer_now_override_events;

    // Score scripting
    std::function<warp_status_t(int pass_idx, const warp_request_t&, FakeScoreOutput&)> score_fn;

    // Classify scripting
    std::function<warp_status_t(int call_idx, const CapturedClassifyPayload&, std::vector<float>&)>
        classify_fn;
    std::vector<CapturedClassifyPayload> captured_classify;

    // Recorded calls
    int submit_count = 0;
    int clear_cache_count = 0;
    int answer_now_count = 0;
    std::vector<uint64_t> cancelled_req_ids;
    uint64_t last_answer_now_req_id = 0ULL;
    size_t answer_now_emitted_so_far = 0U;
    std::vector<uint32_t> seen_chunk_sizes;
    std::vector<uint32_t> seen_micro_batches;
    std::vector<bool> seen_prefix_cache;
    uint64_t total_staging_acquires = 0ULL;
    uint64_t total_output_slabs_issued = 0ULL;

    [[nodiscard]] size_t live_staging_leases() const noexcept { return staging_leases_.size(); }
    [[nodiscard]] size_t live_output_slabs() const noexcept { return output_slabs_.size(); }

  private:
    static FakeCApiEngine* from(warp_engine_t* eng) noexcept {
        return reinterpret_cast<FakeCApiEngine*>(eng);
    }

    void signal_efd() const noexcept {
        const uint64_t one = 1ULL;
        const ssize_t written = ::write(efd_, &one, sizeof(one));
        (void)written;
    }

    uint64_t alloc_slab(std::vector<std::byte> bytes, void*& out_data) {
        const uint64_t h = next_slab_handle_++;
        auto buf = std::make_unique<std::vector<std::byte>>(std::move(bytes));
        out_data = buf->data();
        output_slabs_.emplace(h, std::move(buf));
        ++total_output_slabs_issued;
        return h;
    }

    warp_event_t build_token_event(uint64_t req_id, uint32_t step_idx, const StepEvent& se,
                                   uint32_t req_top_logprobs) {
        warp_event_t ev{};
        ev.request_id = req_id;
        ev.token_id = se.token_id;
        ev.logprob = se.logprob;
        ev.step_index = step_idx;
        ev.status = static_cast<uint32_t>(se.status);
        ev.flags = WARP_EVENT_FLAG_NONE;
        if (se.is_finished) {
            ev.flags |= WARP_EVENT_FLAG_FINISHED;
        }
        if (se.is_forced) {
            ev.flags |= WARP_EVENT_FLAG_FORCED;
        }
        ev.event_kind =
            static_cast<uint8_t>(se.status != WARP_OK ? WARP_EVENT_ERROR : WARP_EVENT_TOKEN);
        ev.reasoning_phase = static_cast<uint8_t>(se.phase);
        ev.finish_reason =
            static_cast<uint8_t>(se.is_finished ? WARP_FINISH_STOP : WARP_FINISH_NONE);

        if (req_top_logprobs > 0U && se.status == WARP_OK) {
            const uint32_t n = std::min<uint32_t>(req_top_logprobs, WARP_MAX_TOP_LOGPROBS);
            std::vector<std::byte> raw(static_cast<size_t>(n) * sizeof(warp_top_logprob_t));
            auto* dst = reinterpret_cast<warp_top_logprob_t*>(raw.data());
            for (uint32_t k = 0U; k < n; ++k) {
                dst[k] = warp_top_logprob_t{
                    .token_id = se.token_id + static_cast<int32_t>(k),
                    .logprob = se.logprob - (0.05F * static_cast<float>(k)),
                };
            }
            void* ptr = nullptr;
            ev.output_slab_handle = alloc_slab(std::move(raw), ptr);
            ev.output_slab_data = ptr;
            ev.output_slab_bytes = n * static_cast<uint32_t>(sizeof(warp_top_logprob_t));
            ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_TOP_LOGPROBS);
            ev.top_logprobs_count = static_cast<uint16_t>(n);
        }
        return ev;
    }

    // Enqueues scripted token events (or immediate completion for max_new_tokens == 0).
    void enqueue_generate_events(int pass_idx, const warp_request_t& req) {
        active_req_id_ = req.request_id;
        active_top_logprobs_ = req.top_logprobs;
        emitted_in_pass_ = 0U;
        pending_events_.clear();

        if (req.max_new_tokens == 0U) {
            warp_event_t ev{};
            ev.request_id = req.request_id;
            ev.token_id = -1;
            ev.status = static_cast<uint32_t>(WARP_OK);
            ev.flags = WARP_EVENT_FLAG_FINISHED;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
            ev.finish_reason = static_cast<uint8_t>(WARP_FINISH_LENGTH);
            pending_events_.push_back(ev);
            signal_efd();
            return;
        }

        const std::vector<StepEvent> steps =
            gen_script_fn ? gen_script_fn(pass_idx, req) : scripted_events;
        for (size_t i = 0U; i < steps.size(); ++i) {
            pending_events_.push_back(build_token_event(req.request_id, static_cast<uint32_t>(i),
                                                        steps[i], req.top_logprobs));
        }
        signal_efd();
    }

    // Builds one WARP_EVENT_SCORE_CHUNK event backed by a synthetic output slab.
    warp_event_t build_score_chunk_event(uint64_t req_id, const FakeScoreOutput& score_out,
                                         size_t offset, size_t count, bool is_final) {
        std::vector<std::byte> raw(count * sizeof(warp_score_entry_t));
        auto* entries = reinterpret_cast<warp_score_entry_t*>(raw.data());
        for (size_t k = 0U; k < count; ++k) {
            entries[k] = warp_score_entry_t{
                .target_logprob = score_out.target_logprobs[offset + k],
                .argmax_id = (offset + k < score_out.argmax_ids.size())
                                 ? score_out.argmax_ids[offset + k]
                                 : 0,
            };
        }
        void* ptr = nullptr;
        const uint64_t slab_h = alloc_slab(std::move(raw), ptr);

        warp_event_t ev{};
        ev.request_id = req_id;
        ev.output_slab_handle = slab_h;
        ev.output_slab_data = ptr;
        ev.token_id = -1;
        ev.step_index = static_cast<uint32_t>(offset);
        ev.output_slab_bytes = static_cast<uint32_t>(count * sizeof(warp_score_entry_t));
        ev.status = static_cast<uint32_t>(WARP_OK);
        ev.aux_u32 = score_out.prefix_hit_tokens;
        ev.flags = is_final ? WARP_EVENT_FLAG_FINISHED : WARP_EVENT_FLAG_NONE;
        ev.top_logprobs_count = static_cast<uint16_t>(count);
        ev.event_kind = static_cast<uint8_t>(WARP_EVENT_SCORE_CHUNK);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_SCORE_CHUNK);
        ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
        ev.finish_reason = static_cast<uint8_t>(is_final ? WARP_FINISH_STOP : WARP_FINISH_NONE);
        return ev;
    }

    // Executes scripted forced-score callback and enqueues chunked slab events (or error/empty).
    warp_status_t enqueue_score_events(int pass_idx, const warp_request_t& req) {
        seen_chunk_sizes.push_back(req.score_chunk_size);
        seen_micro_batches.push_back(req.score_lm_head_micro_batch);
        seen_prefix_cache.push_back((req.flags & WARP_REQ_FLAG_USE_PREFIX_CACHE) != 0U);
        if (!score_fn) {
            return WARP_ERR_INTERNAL;
        }
        FakeScoreOutput score_out{};
        if (const warp_status_t st = score_fn(pass_idx, req, score_out); st != WARP_OK) {
            warp_event_t ev{};
            ev.request_id = req.request_id;
            ev.token_id = -1;
            ev.status = static_cast<uint32_t>(st);
            ev.flags = WARP_EVENT_FLAG_FINISHED;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
            ev.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
            pending_events_.push_back(ev);
            signal_efd();
            return WARP_OK;
        }

        const size_t total = score_out.target_logprobs.size();
        const size_t split = std::max<size_t>(1U, score_out.chunk_split);
        for (size_t offset = 0U; offset < total; offset += split) {
            const size_t n = std::min(split, total - offset);
            pending_events_.push_back(build_score_chunk_event(req.request_id, score_out, offset, n,
                                                              /*is_final=*/offset + n >= total));
        }
        if (total == 0U) {
            warp_event_t ev{};
            ev.request_id = req.request_id;
            ev.token_id = -1;
            ev.status = static_cast<uint32_t>(WARP_OK);
            ev.flags = WARP_EVENT_FLAG_FINISHED;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_COMPLETE);
            ev.finish_reason = static_cast<uint8_t>(WARP_FINISH_STOP);
            pending_events_.push_back(ev);
        }
        signal_efd();
        return WARP_OK;
    }

    // Deserializes staged classify payload and enqueues WARP_EVENT_CLASSIFY (or WARP_EVENT_ERROR).
    warp_status_t enqueue_classify_events(int call_idx, const warp_request_t& req,
                                          std::span<const std::byte> staged_bytes) {
        if (staged_bytes.size() < sizeof(warp_classify_payload_header_t)) {
            return WARP_ERR_INVALID_ARG;
        }
        CapturedClassifyPayload cap{};
        cap.req = req;
        std::memcpy(&cap.hdr, staged_bytes.data(), sizeof(cap.hdr));

        auto read_i32_vec = [&](uint32_t offset, uint32_t count, std::vector<int32_t>& dst) {
            const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(int32_t);
            if (static_cast<uint64_t>(offset) + bytes > staged_bytes.size()) {
                return false;
            }
            dst.resize(count);
            if (bytes > 0ULL) {
                std::memcpy(dst.data(), staged_bytes.data() + offset, static_cast<size_t>(bytes));
            }
            return true;
        };
        if (!read_i32_vec(cap.hdr.tokens_byte_offset, cap.hdr.total_tokens, cap.tokens) ||
            !read_i32_vec(cap.hdr.seq_offsets_byte_offset, cap.hdr.num_seqs_or_units + 1U,
                          cap.seq_offsets) ||
            !read_i32_vec(cap.hdr.markers_byte_offset, cap.hdr.num_questions, cap.markers)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (cap.hdr.mode == static_cast<uint32_t>(WARP_CLASSIFY_MODE_ISOLATED) &&
            !read_i32_vec(cap.hdr.seg_lengths_byte_offset, cap.hdr.num_segments, cap.seg_lengths)) {
            return WARP_ERR_INVALID_ARG;
        }
        captured_classify.push_back(cap);

        if (force_stall_classify) {
            return WARP_OK;
        }
        if (!classify_fn) {
            return WARP_ERR_INTERNAL;
        }
        std::vector<float> logits;
        if (const warp_status_t st = classify_fn(call_idx, cap, logits); st != WARP_OK) {
            warp_event_t ev{};
            ev.request_id = req.request_id;
            ev.token_id = -1;
            ev.status = static_cast<uint32_t>(st);
            ev.flags = WARP_EVENT_FLAG_FINISHED;
            ev.event_kind = static_cast<uint8_t>(WARP_EVENT_ERROR);
            ev.finish_reason = static_cast<uint8_t>(WARP_FINISH_ERROR);
            pending_events_.push_back(ev);
            signal_efd();
            return WARP_OK;
        }

        const size_t raw_bytes = logits.size() * sizeof(float);
        std::vector<std::byte> raw(raw_bytes);
        if (raw_bytes > 0U) {
            std::memcpy(raw.data(), logits.data(), raw_bytes);
        }
        void* ptr = nullptr;
        const uint64_t slab_h = alloc_slab(std::move(raw), ptr);

        warp_event_t ev{};
        ev.request_id = req.request_id;
        ev.output_slab_handle = slab_h;
        ev.output_slab_data = ptr;
        ev.token_id = -1;
        ev.step_index = 0U;
        ev.output_slab_bytes = static_cast<uint32_t>(raw_bytes);
        ev.status = static_cast<uint32_t>(WARP_OK);
        ev.aux_u32 = static_cast<uint32_t>(logits.size());
        ev.flags = WARP_EVENT_FLAG_FINISHED;
        ev.event_kind = static_cast<uint8_t>(WARP_EVENT_CLASSIFY);
        ev.output_slab_kind = static_cast<uint8_t>(WARP_SLAB_CLASSIFY);
        ev.reasoning_phase = static_cast<uint8_t>(WARP_PHASE_ANSWER);
        ev.finish_reason = static_cast<uint8_t>(WARP_FINISH_STOP);
        pending_events_.push_back(ev);
        signal_efd();
        return WARP_OK;
    }

    // Validates staging lease ownership handoff and dispatches scripted generation/score/classify.
    warp_status_t on_submit(const warp_request_t& req) {
        EXPECT_EQ(req.struct_size, sizeof(warp_request_t));
        if (force_submit_error != WARP_OK) {
            return force_submit_error;
        }
        std::vector<std::byte> staged_copy;
        if (req.staging_lease_handle != 0ULL) {
            const auto it = staging_leases_.find(req.staging_lease_handle);
            if (it == staging_leases_.end()) {
                return WARP_ERR_INVALID_HANDLE;
            }
            if (req.task_kind == static_cast<uint32_t>(WARP_TASK_CLASSIFY)) {
                staged_copy = *it->second;
            }
            // Engine takes ownership and frees lease upon completion.
            staging_leases_.erase(it);
        }

        const int pass_idx = submit_count++;
        pending_empty_drains_ = empty_drains_before_events;

        if (req.task_kind == static_cast<uint32_t>(WARP_TASK_GENERATE)) {
            enqueue_generate_events(pass_idx, req);
            return WARP_OK;
        }
        if (req.task_kind == static_cast<uint32_t>(WARP_TASK_CLASSIFY)) {
            return enqueue_classify_events(pass_idx, req, staged_copy);
        }
        return enqueue_score_events(pass_idx, req);
    }

    static warp_status_t c_event_fd(warp_engine_t* eng, warp_pipeline_t pipe,
                                    int* out_fd) noexcept {
        if (pipe != WARP_PIPELINE_A || out_fd == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        *out_fd = from(eng)->efd_;
        return WARP_OK;
    }

    static warp_status_t c_models_query(warp_engine_t* eng, warp_model_info_t* out_models,
                                        uint32_t capacity, uint32_t* out_count) noexcept {
        auto* self = from(eng);
        *out_count = 1U;
        if (capacity > 0U && out_models != nullptr) {
            EXPECT_EQ(out_models[0].struct_size, sizeof(warp_model_info_t));
            out_models[0] = self->model_info;
        }
        return WARP_OK;
    }

    static warp_status_t c_staging_acquire(warp_engine_t* eng, uint64_t size_bytes,
                                           warp_staging_lease_t* out_lease) noexcept {
        auto* self = from(eng);
        EXPECT_EQ(out_lease->struct_size, sizeof(warp_staging_lease_t));
        const uint64_t h = self->next_staging_handle_++;
        auto buf = std::make_unique<std::vector<std::byte>>(static_cast<size_t>(size_bytes));
        out_lease->handle = h;
        out_lease->data = buf->data();
        out_lease->capacity_bytes = size_bytes;
        self->staging_leases_.emplace(h, std::move(buf));
        ++self->total_staging_acquires;
        return WARP_OK;
    }

    static warp_status_t c_staging_release(warp_engine_t* eng, uint64_t handle) noexcept {
        auto* self = from(eng);
        const auto it = self->staging_leases_.find(handle);
        if (it == self->staging_leases_.end()) {
            return WARP_ERR_INVALID_HANDLE;
        }
        self->staging_leases_.erase(it);
        return WARP_OK;
    }

    static warp_status_t c_submit(warp_engine_t* eng, const warp_request_t* req) noexcept {
        return from(eng)->on_submit(*req);
    }

    static warp_status_t c_drain_events(warp_engine_t* eng, warp_pipeline_t pipe,
                                        warp_event_t* out_events, uint32_t capacity,
                                        uint32_t* out_count) noexcept {
        auto* self = from(eng);
        if (pipe != WARP_PIPELINE_A) {
            return WARP_ERR_UNSUPPORTED;
        }
        *out_count = 0U;
        if (self->force_drain_error != WARP_OK) {
            return self->force_drain_error;
        }
        if (self->pending_empty_drains_ > 0) {
            --self->pending_empty_drains_;
            self->signal_efd();
            return WARP_OK;
        }
        uint32_t n = 0U;
        while (n < capacity && !self->pending_events_.empty()) {
            out_events[n++] = self->pending_events_.front();
            self->pending_events_.pop_front();
            ++self->emitted_in_pass_;
        }
        *out_count = n;
        return WARP_OK;
    }

    static warp_status_t c_output_release(warp_engine_t* eng, uint64_t slab_handle) noexcept {
        auto* self = from(eng);
        const auto it = self->output_slabs_.find(slab_handle);
        if (it == self->output_slabs_.end()) {
            return WARP_ERR_INVALID_HANDLE;
        }
        self->output_slabs_.erase(it);
        return WARP_OK;
    }

    static warp_status_t c_cancel(warp_engine_t* eng, uint64_t request_id) noexcept {
        from(eng)->cancelled_req_ids.push_back(request_id);
        return WARP_OK;
    }

    static warp_status_t c_answer_now(warp_engine_t* eng, uint64_t request_id) noexcept {
        auto* self = from(eng);
        if (request_id != self->active_req_id_) {
            return WARP_ERR_INVALID_ARG;
        }
        ++self->answer_now_count;
        self->last_answer_now_req_id = request_id;
        self->answer_now_emitted_so_far = self->emitted_in_pass_;
        if (!self->answer_now_override_events.empty()) {
            // Release any slab handles attached to replaced unconsumed events.
            for (const warp_event_t& ev : self->pending_events_) {
                if (ev.output_slab_handle != 0ULL) {
                    self->output_slabs_.erase(ev.output_slab_handle);
                }
            }
            self->pending_events_.clear();
            uint32_t step = static_cast<uint32_t>(self->emitted_in_pass_);
            for (const StepEvent& se : self->answer_now_override_events) {
                self->pending_events_.push_back(
                    self->build_token_event(request_id, step++, se, self->active_top_logprobs_));
            }
            self->signal_efd();
        }
        return WARP_OK;
    }

    static warp_status_t c_metrics(warp_engine_t* eng,
                                   warp_engine_metrics_t* out_metrics) noexcept {
        auto* self = from(eng);
        EXPECT_EQ(out_metrics->struct_size, sizeof(warp_engine_metrics_t));
        *out_metrics = self->current_metrics;
        out_metrics->staging_leases_live = self->staging_leases_.size();
        out_metrics->output_slabs_live = self->output_slabs_.size();
        return WARP_OK;
    }

    static warp_status_t c_cache_clear(warp_engine_t* eng, const char*) noexcept {
        ++from(eng)->clear_cache_count;
        return WARP_OK;
    }

    static const char* c_status_message(warp_status_t st) noexcept {
        switch (st) {
        case WARP_OK:
            return "WARP_OK";
        case WARP_REFUSED_CAPACITY:
            return "WARP_REFUSED_CAPACITY";
        case WARP_ERR_INVALID_HANDLE:
            return "WARP_ERR_INVALID_HANDLE";
        default:
            return "WARP_ERR_TEST";
        }
    }

    int efd_ = -1;
    uint64_t next_staging_handle_ = 1ULL;
    uint64_t next_slab_handle_ = 1001ULL;
    uint64_t active_req_id_ = 0ULL;
    uint32_t active_top_logprobs_ = 0U;
    size_t emitted_in_pass_ = 0U;
    int pending_empty_drains_ = 0;
    std::unordered_map<uint64_t, std::unique_ptr<std::vector<std::byte>>> staging_leases_;
    std::unordered_map<uint64_t, std::unique_ptr<std::vector<std::byte>>> output_slabs_;
    std::deque<warp_event_t> pending_events_;
};

class FakeDistributionFacade final : public PipeAEngineFacade {
  public:
    EngineModelInfo info{
        .model_id = "synthetic-test-model",
        .vocab_size = 16,
        .hidden_size = 32,
        .num_layers = 2,
        .max_context_tokens = 4096,
        .uses_mxfp8_lm_head = true,
        .vram_weights_bytes = 512ULL * 1024ULL * 1024ULL,
    };
    EngineMetrics current_metrics{
        .decode_steps = 10ULL,
        .graph_launches = 10ULL,
        .vram_weights_bytes = 512ULL * 1024ULL * 1024ULL,
        .vram_kv_bytes = 16ULL * 1024ULL * 1024ULL,
    };
    sampling::ReasoningDialect model_dialect{};

    std::function<warp_status_t(int pass_idx, const ForcedScoreRequest&, ForcedScoreResult&)>
        score_fn;
    int clear_cache_count = 0;
    std::vector<int> seen_chunk_sizes;

    [[nodiscard]] warp_status_t submit(const GenerationRequest&) override {
        return WARP_ERR_UNSUPPORTED;
    }
    [[nodiscard]] warp_status_t step(const StepCallback&) override { return WARP_ERR_UNSUPPORTED; }
    [[nodiscard]] warp_status_t run_until_idle(const StepCallback&) override {
        return WARP_ERR_UNSUPPORTED;
    }
    [[nodiscard]] warp_status_t cancel(uint64_t) override { return WARP_ERR_UNSUPPORTED; }
    [[nodiscard]] warp_status_t answer_now(uint64_t) override { return WARP_ERR_UNSUPPORTED; }
    [[nodiscard]] warp_status_t clear_cache() override {
        ++clear_cache_count;
        return WARP_OK;
    }
    [[nodiscard]] warp_status_t score_forced(const ForcedScoreRequest& req,
                                             ForcedScoreResult& out) override {
        const int pass_idx = static_cast<int>(seen_chunk_sizes.size());
        seen_chunk_sizes.push_back(req.chunk_size);
        if (!score_fn) {
            return WARP_ERR_INTERNAL;
        }
        return score_fn(pass_idx, req, out);
    }
    [[nodiscard]] EngineMetrics metrics() const override { return current_metrics; }
    [[nodiscard]] const EngineModelInfo& model_info() const override { return info; }
    [[nodiscard]] const sampling::ReasoningDialect& dialect() const override {
        return model_dialect;
    }
};

TEST(EvalCoreCliTest, ParsesAllFlagsDefaultsAndPrefixCacheOverrides) {
    // Driverless --help / -h works with zero other flags.
    {
        const std::array<std::string_view, 1> args{"--help"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_TRUE(res.options.show_help);
        EXPECT_NE(eval_cli_usage().find("--file"), std::string_view::npos);
        EXPECT_NE(eval_cli_usage().find("--answer-now-at"), std::string_view::npos);
    }
    {
        const std::array<std::string_view, 1> args{"-h"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok());
        EXPECT_TRUE(res.options.show_help);
    }

    // Minimal generate defaults: prefix cache defaults ON for generate.
    {
        const std::array<std::string_view, 4> args{"--file", "m.warp", "--tokens", "2,10,20"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::Generate);
        EXPECT_EQ(res.options.repeat, 1);
        EXPECT_EQ(res.options.runtime.chunk_sizes, (std::vector<int>{512}));
        EXPECT_EQ(res.options.runtime.lm_head_micro_batch, 64);
        EXPECT_EQ(res.options.max_tokens, 128);
        EXPECT_EQ(res.options.runtime.max_context, 32768);
        EXPECT_EQ(res.options.runtime.device_index, 0);
        EXPECT_FALSE(res.options.runtime.tied_bf16_lm_head);
        EXPECT_TRUE(res.options.effective_prefix_cache());
        EXPECT_FALSE(res.options.runtime.no_cuda_graphs);
        EXPECT_DOUBLE_EQ(res.options.gates.max_nats, 0.05);
        EXPECT_DOUBLE_EQ(res.options.gates.near_tie_tol, 1e-3);
        EXPECT_EQ(res.options.answer_now_at, -1);
        EXPECT_TRUE(res.options.reasoning.enable_thinking);
    }

    // Scoring mode defaults: prefix cache defaults OFF unless --prefix-cache is passed.
    {
        const std::array<std::string_view, 6> args{"--file",   "m.warp",   "--mode",
                                                   "ppl-gate", "--tokens", "2,10,20"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::PplGate);
        EXPECT_FALSE(res.options.effective_prefix_cache());

        const warp_model_config_t mcfg = make_model_config(res.options, "eval_model", "m.warp");
        EXPECT_EQ(mcfg.struct_size, sizeof(warp_model_config_t));
        EXPECT_NE(mcfg.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE, 0U);
        EXPECT_EQ(mcfg.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS, 0U);
        EXPECT_EQ(mcfg.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD, 0U);
    }

    // Full flag exercise.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "model.warp",
            "--mode",
            "forced-score",
            "--golden",
            "/tmp/golden_dir",
            "--tokens",
            "2,4,6",
            "--tokens-json",
            "/tmp/toks.json",
            "--repeat",
            "3",
            "--chunk-sizes",
            "512,256",
            "--lm-head-micro-batch",
            "32",
            "--max-tokens",
            "64",
            "--max-context",
            "8192",
            "--device",
            "1",
            "--tied-bf16-lm-head",
            "--prefix-cache",
            "--no-cuda-graphs",
            "--max-nats",
            "0.04",
            "--max-ppl",
            "12.5",
            "--max-ppl-ratio",
            "1.02",
            "--near-tie-tol",
            "0.005",
            "--temperature",
            "0.7",
            "--top-k",
            "40",
            "--top-p",
            "0.95",
            "--min-p",
            "0.05",
            "--seed",
            "123456789",
            "--top-logprobs",
            "5",
            "--no-thinking",
            "--reasoning-effort",
            "high",
            "--reasoning-budget",
            "64",
            "--answer-room",
            "16",
            "--soft-stop",
            "8",
            "--thinking-loop-tokens",
            "24",
            "--answer-now-at",
            "4",
            "--prompt-opens-thought",
            "--json",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        const EvalCliOptions& o = res.options;
        EXPECT_EQ(o.warp_path, "model.warp");
        EXPECT_EQ(o.mode, EvalMode::ForcedScore);
        EXPECT_EQ(o.golden_dir, "/tmp/golden_dir");
        EXPECT_EQ(o.repeat, 3);
        EXPECT_EQ(o.runtime.chunk_sizes, (std::vector<int>{512, 256}));
        EXPECT_EQ(o.runtime.lm_head_micro_batch, 32);
        EXPECT_EQ(o.max_tokens, 64);
        EXPECT_EQ(o.runtime.max_context, 8192);
        EXPECT_EQ(o.runtime.device_index, 1);
        EXPECT_TRUE(o.runtime.tied_bf16_lm_head);
        EXPECT_TRUE(o.effective_prefix_cache());
        EXPECT_TRUE(o.runtime.no_cuda_graphs);
        EXPECT_DOUBLE_EQ(o.gates.max_nats, 0.04);
        ASSERT_TRUE(o.gates.max_ppl.has_value());
        EXPECT_DOUBLE_EQ(*o.gates.max_ppl, 12.5);
        ASSERT_TRUE(o.gates.max_ppl_ratio.has_value());
        EXPECT_DOUBLE_EQ(*o.gates.max_ppl_ratio, 1.02);
        EXPECT_DOUBLE_EQ(o.gates.near_tie_tol, 0.005);
        EXPECT_FLOAT_EQ(o.sampling.temperature, 0.7F);
        EXPECT_EQ(o.sampling.top_k, 40);
        EXPECT_FLOAT_EQ(o.sampling.top_p, 0.95F);
        EXPECT_FLOAT_EQ(o.sampling.min_p, 0.05F);
        EXPECT_EQ(o.sampling.seed, 123456789ULL);
        EXPECT_EQ(o.sampling.top_logprobs, 5U);
        EXPECT_FALSE(o.reasoning.enable_thinking);
        EXPECT_EQ(o.reasoning.reasoning_effort, sampling::ReasoningEffort::High);
        EXPECT_EQ(o.reasoning.reasoning_budget_tokens, 64);
        EXPECT_EQ(o.reasoning.answer_room, 16);
        EXPECT_EQ(o.reasoning.soft_stop_tokens, 8);
        EXPECT_EQ(o.reasoning.thinking_loop_tokens, 24);
        EXPECT_EQ(o.answer_now_at, 4);
        EXPECT_TRUE(o.reasoning.prompt_opens_thought);
        EXPECT_TRUE(o.json_output);

        const scheduler::SchedulerConfig scfg = make_scheduler_config(o);
        EXPECT_EQ(scfg.max_batch, 1);
        EXPECT_EQ(scfg.max_context_tokens, 8192);
        EXPECT_EQ(scfg.max_chunk_tokens, 512);
        EXPECT_EQ(scfg.eval_lm_head_micro_batch, 32);
        EXPECT_TRUE(scfg.enable_prefix_cache);
        EXPECT_FALSE(scfg.enable_cuda_graphs);

        const warp_model_config_t mcfg = make_model_config(o, "eval_model", "model.warp");
        EXPECT_EQ(mcfg.struct_size, sizeof(warp_model_config_t));
        EXPECT_EQ(mcfg.max_batch, 1U);
        EXPECT_EQ(mcfg.max_context_tokens, 8192U);
        EXPECT_EQ(mcfg.max_chunk_tokens, 512U);
        EXPECT_EQ(mcfg.eval_lm_head_micro_batch, 32U);
        EXPECT_EQ(mcfg.flags & WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE, 0U);
        EXPECT_NE(mcfg.flags & WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS, 0U);
        EXPECT_NE(mcfg.flags & WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD, 0U);
        EXPECT_EQ(mcfg.target_residency, static_cast<uint32_t>(WARP_TARGET_RESIDENCY_VRAM_ACTIVE));
        EXPECT_EQ(mcfg.kv_codec, static_cast<uint32_t>(WARP_KV_CODEC_AUTO));
        EXPECT_EQ(mcfg.speculative, static_cast<uint32_t>(WARP_SPECULATIVE_AUTO));
        EXPECT_EQ(mcfg.priority, static_cast<uint32_t>(WARP_MODEL_PRIORITY_AUTO));
    }

    EXPECT_EQ(eval_mode_name(EvalMode::DistributionAgreement), "distribution-agreement");
    EXPECT_EQ(reasoning_effort_name(sampling::ReasoningEffort::Medium), "medium");
}

TEST(EvalCoreCliTest, RejectsInvalidFlagsMissingRequiredAndBadValues) {
    {
        const std::array<std::string_view, 2> args{"--tokens", "1,2"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 2> args{"--file", "m.warp"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 5> args{"--file", "m.warp", "--tokens", "1,2",
                                                   "--bogus"};
        const EvalCliParseResult res = parse_eval_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_TRUE(res.show_usage);
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "bad-mode"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "forced-score"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp", "--tokens",
                                                   "1,2",    "--mode", "distribution-agreement"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 8> args{"--file", "m.warp",   "--tokens",        "1,2",
                                                   "--mode", "ppl-gate", "--max-ppl-ratio", "1.05"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",   "--tokens",
                                                   "1,2",    "--repeat", "0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",        "--tokens",
                                                   "1,2",    "--chunk-sizes", "512,0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",     "--tokens",
                                                   "1,2",    "--max-nats", "0"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{
            "--file", "m.warp", "--tokens", "1,2", "--reasoning-effort", "ultra"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",         "--tokens",
                                                   "1,2",    "--top-logprobs", "21"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const std::array<std::string_view, 6> args{"--file", "m.warp",          "--tokens",
                                                   "1,2",    "--answer-now-at", "-1"};
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
}

TEST(EvalCoreTokenLoadTest, ParsesCsvJsonArrayObjectAndRespectsPriority) {
    const auto csv_ok = parse_tokens_csv(" 2, 105 ,2364 ");
    ASSERT_TRUE(csv_ok.ok()) << csv_ok.error;
    EXPECT_EQ(*csv_ok.value, (std::vector<int32_t>{2, 105, 2364}));

    EXPECT_FALSE(parse_tokens_csv("").ok());
    EXPECT_FALSE(parse_tokens_csv("1,,2").ok());
    EXPECT_FALSE(parse_tokens_csv("1,-5").ok());
    EXPECT_FALSE(parse_tokens_csv("1,abc").ok());

    ScopedTempDir tmp;
    const auto arr_path = tmp.path / "arr.json";
    {
        std::ofstream out(arr_path);
        out << "[2, 7, 9]";
    }
    const auto arr_res = load_tokens_json(arr_path);
    ASSERT_TRUE(arr_res.ok()) << arr_res.error;
    EXPECT_EQ(*arr_res.value, (std::vector<int32_t>{2, 7, 9}));

    const auto obj_path = tmp.path / "obj.json";
    {
        std::ofstream out(obj_path);
        out << R"({"token_ids": [2, 11, 13, 17]})";
    }
    const auto obj_res = load_tokens_json(obj_path);
    ASSERT_TRUE(obj_res.ok()) << obj_res.error;
    EXPECT_EQ(*obj_res.value, (std::vector<int32_t>{2, 11, 13, 17}));

    const auto bad_path = tmp.path / "bad.json";
    {
        std::ofstream out(bad_path);
        out << R"({"token_ids": [2, true]})";
    }
    EXPECT_FALSE(load_tokens_json(bad_path).ok());
    EXPECT_FALSE(load_tokens_json(tmp.path / "missing.json").ok());

    const auto golden_dir = tmp.path / "golden";
    const std::array<int32_t, 3> golden_toks{2, 3, 4};
    write_synthetic_golden_package(
        golden_dir, {make_tensor<int32_t>("prompt_token_ids", "I32", {3ULL}, golden_toks)});

    EvalCliOptions opts{};
    opts.mode = EvalMode::PplGate;
    opts.golden_dir = golden_dir;
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{2, 3, 4}));

    opts.tokens_json_path = obj_path;
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{2, 11, 13, 17}));

    opts.tokens_csv = "5,6";
    EXPECT_EQ(*load_eval_tokens(opts).value, (std::vector<int32_t>{5, 6}));

    EvalCliOptions single{};
    single.tokens_csv = "2";
    single.mode = EvalMode::Generate;
    EXPECT_TRUE(load_eval_tokens(single).ok());
    single.mode = EvalMode::PplGate;
    EXPECT_FALSE(load_eval_tokens(single).ok());
}

TEST(EvalCoreGenerateTest, GeneratesDecodesRepeatsTopLogprobsAndHandlesAnswerNow) {
    const auto vocab_res = WarpVocabTable::parse_tokenizer_json(
        R"({"model":{"vocab":{"<bos>":2,"Hello":3,"\u2581world":4,"!":5,"<close>":6,"Done":7}}})");
    ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
    const WarpVocabTable& vocab = *vocab_res.value;

    // 1) --repeat 2 with --no-prefix-cache + --top-logprobs 5 releases all slabs & staging leases.
    {
        FakeCApiEngine eng;
        eng.empty_drains_before_events = 1;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.25F, .phase = sampling::ReasoningPhase::Answer},
            StepEvent{.token_id = 4, .logprob = -0.50F, .phase = sampling::ReasoningPhase::Answer},
            StepEvent{.token_id = 5,
                      .logprob = -0.10F,
                      .phase = sampling::ReasoningPhase::Answer,
                      .is_finished = true},
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;
        opts.sampling.top_logprobs = 5U;
        opts.runtime.prefix_cache_override = false;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops(), &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(sum.passes_executed, 2);
        EXPECT_EQ(eng.clear_cache_count, 1);
        EXPECT_EQ(eng.total_staging_acquires, 2ULL);
        EXPECT_EQ(eng.total_output_slabs_issued, 6ULL);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{3, 4, 5}));
        EXPECT_EQ(sum.decoded_text, "Hello world!");
        EXPECT_DOUBLE_EQ(sum.graph_hits_pct, 100.0);
        EXPECT_EQ(sum.vram_weights_bytes, eng.model_info.vram_weights_bytes);

        const std::string json = eval_summary_to_json(sum);
        EXPECT_NE(json.find("\"mode\": \"generate\""), std::string::npos);
        EXPECT_NE(json.find("\"passed\": true"), std::string::npos);
        EXPECT_NE(json.find("\"decoded_text\": \"Hello world!\""), std::string::npos);

        const std::string text = eval_summary_to_text(sum);
        EXPECT_NE(text.find("status=PASS"), std::string::npos);
        EXPECT_NE(text.find("Hello world!"), std::string::npos);
    }

    // 2) --answer-now-at 2 triggers deterministically after 2 emitted tokens even with poll waits.
    {
        FakeCApiEngine eng;
        eng.empty_drains_before_events = 2;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.2F, .phase = sampling::ReasoningPhase::Thought},
            StepEvent{.token_id = 4, .logprob = -0.3F, .phase = sampling::ReasoningPhase::Thought},
            StepEvent{.token_id = 5,
                      .logprob = -0.4F,
                      .phase = sampling::ReasoningPhase::Thought,
                      .is_finished = true},
        };
        eng.answer_now_override_events = {
            StepEvent{.token_id = 6,
                      .logprob = -0.05F,
                      .phase = sampling::ReasoningPhase::Forcing,
                      .is_forced = true},
            StepEvent{.token_id = 7,
                      .logprob = -0.15F,
                      .phase = sampling::ReasoningPhase::Answer,
                      .is_finished = true},
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3,4";
        opts.repeat = 1;
        opts.answer_now_at = 2;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops(), &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.answer_now_triggered);
        EXPECT_EQ(eng.answer_now_count, 1);
        EXPECT_EQ(eng.last_answer_now_req_id, 1ULL);
        EXPECT_EQ(eng.answer_now_emitted_so_far, 2U);
        EXPECT_EQ(sum.forced_token_count, 1U);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{3, 4, 6, 7}));
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 3) --answer-now-at 0 triggers immediately after submit before first token.
    {
        FakeCApiEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.2F, .is_finished = true},
        };
        eng.answer_now_override_events = {
            StepEvent{.token_id = 6, .logprob = -0.1F, .is_finished = true, .is_forced = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.answer_now_at = 0;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops(), &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.answer_now_triggered);
        EXPECT_EQ(eng.answer_now_count, 1);
        EXPECT_EQ(sum.generated_tokens, (std::vector<int32_t>{6}));
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }

    // 4) --max-tokens 0 handles WARP_EVENT_COMPLETE with 0 emitted tokens.
    {
        FakeCApiEngine eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.max_tokens = 0;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops(), &vocab);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.generated_tokens.empty());
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }
}

TEST(EvalCoreGenerateTest, RedControlsRepeatMismatchNaNLogprobAndFailedSubmitLeaseRelease) {
    // 1-ULP logprob drift on pass 2 fails bit-exact check with exact index.
    {
        FakeCApiEngine eng;
        eng.gen_script_fn = [](int pass, const warp_request_t&) {
            const float lp1 = (pass == 0) ? -0.5F : std::nextafter(-0.5F, 0.0F);
            return std::vector<StepEvent>{
                StepEvent{.token_id = 3, .logprob = -0.25F},
                StepEvent{.token_id = 4, .logprob = lp1, .is_finished = true},
            };
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 1"), std::string::npos) << sum.error;
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }

    // Token mismatch on pass 2 fails bit-exact check.
    {
        FakeCApiEngine eng;
        eng.gen_script_fn = [](int pass, const warp_request_t&) {
            return std::vector<StepEvent>{
                StepEvent{.token_id = (pass == 0) ? 3 : 9, .logprob = -0.25F, .is_finished = true},
            };
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 2;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 0"), std::string::npos) << sum.error;
    }

    // NaN logprob fails strictly and still releases top_logprobs slabs cleanly.
    {
        FakeCApiEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3,
                      .logprob = std::numeric_limits<float>::quiet_NaN(),
                      .is_finished = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.sampling.top_logprobs = 4U;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("non-finite"), std::string::npos) << sum.error;
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }

    // Failed warp_submit returns error AND releases pre-acquired staging lease (0 leaks!).
    {
        FakeCApiEngine eng;
        eng.force_submit_error = WARP_REFUSED_CAPACITY;
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("WARP_REFUSED_CAPACITY"), std::string::npos) << sum.error;
        EXPECT_EQ(eng.total_staging_acquires, 1ULL);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }
}

TEST(EvalCorePplGateTest, PassesRepeatChunkSizesMultiSlabAndCatchesRedControls) {
    // 1) --repeat 2 with --chunk-sizes 512,256 bit-exact pass + multi-chunk SCORE_CHUNK slabs.
    {
        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.5F, -1.5F, -1.0F};
            out.argmax_ids = {3, 4, 5};
            out.chunk_split = 2U; // Streams across 2 separate WARP_EVENT_SCORE_CHUNK slabs.
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;
        opts.runtime.chunk_sizes = {512, 256};
        opts.gates.max_ppl = 3.0;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(sum.passes_executed, 2);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<uint32_t>{512U, 256U}));
        EXPECT_EQ(eng.total_output_slabs_issued, 4ULL);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        ASSERT_TRUE(sum.got_ppl.has_value());
        EXPECT_NEAR(*sum.got_ppl, std::exp(1.0), 1e-6);
    }

    // 2) 1-ULP logprob mismatch on pass 2 fails strictly with exact index.
    {
        FakeCApiEngine eng;
        eng.score_fn = [](int pass, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.5F, (pass == 0) ? -1.5F : std::nextafter(-1.5F, 0.0F), -1.0F};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 1"), std::string::npos) << sum.error;
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 3) argmax_ids mismatch on pass 2 fails strictly with exact index.
    {
        FakeCApiEngine eng;
        eng.score_fn = [](int pass, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.5F, -1.5F, -1.0F};
            out.argmax_ids = {3, 4, (pass == 0) ? 5 : 9};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";
        opts.repeat = 2;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("index 2"), std::string::npos) << sum.error;
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 4) NaN and Inf red controls.
    for (const float bad : std::array<float, 2>{std::numeric_limits<float>::quiet_NaN(),
                                                -std::numeric_limits<float>::infinity()}) {
        FakeCApiEngine eng;
        eng.score_fn = [bad](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.5F, bad, -1.0F};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.tokens_csv = "2,3,4,5";

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 5) --max-ppl-ratio against golden ref_metrics: pass and failure red control.
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 2> ref_metrics{1.0F, static_cast<float>(std::exp(1.0))};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_metrics", "F32", {2ULL}, ref_metrics)});

        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-1.15F, -1.15F, -1.15F};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.golden_dir = tmp.path;

        const EvalRunSummary fail_sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(fail_sum.passed);
        EXPECT_NE(fail_sum.error.find("max_ppl_ratio"), std::string::npos) << fail_sum.error;

        opts.gates.max_ppl_ratio = 1.20;
        const EvalRunSummary ok_sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(ok_sum.passed) << ok_sum.error;
        ASSERT_TRUE(ok_sum.ref_ppl.has_value());
        EXPECT_NEAR(*ok_sum.ref_ppl, std::exp(1.0), 1e-5);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }
}

TEST(EvalCoreForcedScoreTest, PassesUnderGateAndCatchesDivergenceAndCorruption) {
    ScopedTempDir tmp;
    const std::array<int32_t, 6> toks{2, 3, 4, 5, 6, 7};
    const std::array<float, 5> ref_lp{-0.5F, -1.0F, -0.75F, -1.25F, -0.6F};
    write_synthetic_golden_package(
        tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                   make_tensor<float>("ref_target_logprobs", "F32", {5ULL}, ref_lp)});

    // 1) Pass < 0.05 nats + --repeat 2 with --chunk-sizes 512,256 dispatch check.
    {
        FakeCApiEngine eng;
        eng.score_fn = [&](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.51F, -1.01F, -0.76F, -1.26F, -0.61F};
            out.argmax_ids = {3, 4, 5, 6, 7};
            out.chunk_split = 3U;
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;
        opts.runtime.chunk_sizes = {512, 256};
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<uint32_t>{512U, 256U}));
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_TRUE(sum.forced_score->passed);
        EXPECT_NEAR(sum.forced_score->abs_delta_nats.mean, 0.01, 1e-5);
        EXPECT_NE(eval_summary_to_json(sum).find("\"mean_abs_nats\""), std::string::npos);
        EXPECT_NE(eval_summary_to_text(sum).find("forced_score:"), std::string::npos);
    }

    // 2) Red control: mean delta >= 0.05 nats fails strictly.
    {
        FakeCApiEngine eng;
        eng.score_fn = [&](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.56F, -1.06F, -0.81F, -1.31F, -0.66F};
            out.argmax_ids = {3, 4, 5, 6, 7};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_FALSE(sum.forced_score->passed);
        EXPECT_GE(sum.forced_score->abs_delta_nats.mean, 0.05);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 3) Red control: target length / shift corruption (5 tokens vs 5 ref_target_logprobs).
    {
        FakeCApiEngine eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.tokens_csv = "2,3,4,5,6";

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("does not match"), std::string::npos) << sum.error;
    }

    // 4) Red control: corrupted golden file (SHA-256 mismatch).
    {
        ScopedTempDir bad_dir;
        write_synthetic_golden_package(
            bad_dir.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                           make_tensor<float>("ref_target_logprobs", "F32", {5ULL}, ref_lp)});
        std::fstream f(bad_dir.path / "tensors.safetensors",
                       std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        f.seekg(-1, std::ios::end);
        char byte = 0;
        f.read(&byte, 1);
        byte ^= 0x01;
        f.seekp(-1, std::ios::end);
        f.write(&byte, 1);
        f.close();

        FakeCApiEngine eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = bad_dir.path;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("SHA-256"), std::string::npos) << sum.error;
    }
}

TEST(EvalCoreDistributionAgreementTest, SlicesTrailingRowsPassesAndCatchesKldFailure) {
    ScopedTempDir tmp;
    constexpr int32_t kVocab = 4;
    const std::array<int32_t, 6> toks{0, 1, 2, 3, 1, 2};
    const std::array<float, 12> ref_logits{
        2.0F,  0.5F, -1.0F, 0.0F,  // row 3
        0.1F,  3.0F, 0.2F,  -0.5F, // row 4
        -0.4F, 0.0F, 2.5F,  1.0F,  // row 5
    };
    write_synthetic_golden_package(
        tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {6ULL}, toks),
                   make_tensor<float>("lm_head_logits", "F32", {3ULL, 4ULL}, ref_logits)});

    // 0) Rejects calling run_eval_c_abi for DistributionAgreement.
    {
        FakeCApiEngine c_eng;
        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        const EvalRunSummary sum =
            run_eval_c_abi(opts, c_eng.handle(), "synthetic-test-model", c_eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_NE(sum.error.find("distribution-agreement"), std::string::npos) << sum.error;
    }

    // 1) Pass: leading rows [0..2] differ wildly, trailing rows [3..5] match closely.
    {
        FakeDistributionFacade eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int, const ForcedScoreRequest& req, ForcedScoreResult& out) {
            EXPECT_TRUE(req.capture_full_logits);
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), -25.0F);
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = ref_logits[i] + 0.01F;
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_distribution_agreement(opts, eng);
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        ASSERT_TRUE(sum.distribution.has_value());
        EXPECT_TRUE(sum.distribution->passed);
        EXPECT_EQ(sum.distribution->total_rows, 3ULL);
        EXPECT_EQ(sum.distribution->top1_matches, 3ULL);
        EXPECT_LT(sum.distribution->kld_nats.mean, 1e-6);
        EXPECT_NE(eval_summary_to_json(sum).find("\"mean_kld_nats\""), std::string::npos);
        EXPECT_NE(eval_summary_to_text(sum).find("distribution:"), std::string::npos);
    }

    // 2) Red control: corrupted trailing logits force KLD >= 0.05 -> passed == false.
    {
        FakeDistributionFacade eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), 0.0F);
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = -ref_logits[i];
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum = run_distribution_agreement(opts, eng);
        EXPECT_FALSE(sum.passed);
        ASSERT_TRUE(sum.distribution.has_value());
        EXPECT_FALSE(sum.distribution->passed);
        EXPECT_GE(sum.distribution->kld_nats.mean, 0.05);
    }

    // 3) Red control: --repeat 2 full_logits 1-bit drift on pass 2 fails repeat check.
    {
        FakeDistributionFacade eng;
        eng.info.vocab_size = kVocab;
        eng.score_fn = [&](int pass, const ForcedScoreRequest&, ForcedScoreResult& out) {
            out.target_logprobs = {-0.4, -0.5, -0.6, -0.3, -0.2};
            out.argmax_ids = {1, 2, 3, 1, 2};
            out.full_logits.assign(6U * static_cast<size_t>(kVocab), 0.0F);
            for (size_t i = 0U; i < ref_logits.size(); ++i) {
                out.full_logits[(3U * static_cast<size_t>(kVocab)) + i] = ref_logits[i];
            }
            if (pass == 1) {
                out.full_logits.back() = std::nextafter(out.full_logits.back(), 10.0F);
            }
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::DistributionAgreement;
        opts.golden_dir = tmp.path;
        opts.repeat = 2;

        const EvalRunSummary sum = run_distribution_agreement(opts, eng);
        EXPECT_FALSE(sum.passed);
        EXPECT_FALSE(sum.repeat_matched);
        EXPECT_NE(sum.error.find("full_logits"), std::string::npos) << sum.error;
    }
}

TEST(EvalCoreRepeatAndJsonSafetyTest,
     RepeatClearsCacheEvenWithPrefixCacheAndJsonHandlesInvalidUtf8) {
    // 1) --repeat 3 clears cache before every pass > 0 even when prefix_cache_override == true
    //    (both Generate and ForcedScore modes).
    {
        FakeCApiEngine eng;
        eng.scripted_events = {
            StepEvent{.token_id = 3, .logprob = -0.25F, .is_finished = true},
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::Generate;
        opts.tokens_csv = "2,3";
        opts.repeat = 3;
        opts.runtime.prefix_cache_override = true;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_EQ(eng.clear_cache_count, 2);
    }
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 3> ref_lp{-0.5F, -1.0F, -0.75F};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_target_logprobs", "F32", {3ULL}, ref_lp)});

        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-0.5F, -1.0F, -0.75F};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.repeat = 3;
        opts.runtime.prefix_cache_override = true;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_EQ(eng.clear_cache_count, 2);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 2) ppl-gate against golden ref_ppl clears cache before pass 0 when prefix cache is not
    //    explicitly enabled, and rejects a warm-cache hit when comparing against full ref_ppl.
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 4> toks{2, 3, 4, 5};
        const std::array<float, 2> ref_metrics{1.0F, static_cast<float>(std::exp(1.0))};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {4ULL}, toks),
                       make_tensor<float>("ref_metrics", "F32", {2ULL}, ref_metrics)});

        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            out.target_logprobs = {-1.0F, -1.0F, -1.0F};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };
        EvalCliOptions opts{};
        opts.mode = EvalMode::PplGate;
        opts.golden_dir = tmp.path;

        const EvalRunSummary ok_sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(ok_sum.passed) << ok_sum.error;
        EXPECT_EQ(eng.clear_cache_count, 1);

        // Warm prefix cache hit on ppl-gate with ref_ppl must fail cleanly.
        FakeCApiEngine warm_eng;
        warm_eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            out.prefix_hit_tokens = 2U;
            out.target_logprobs = {-1.0F};
            out.argmax_ids = {5};
            return WARP_OK;
        };
        opts.runtime.prefix_cache_override = true;
        const EvalRunSummary warm_sum =
            run_eval_c_abi(opts, warm_eng.handle(), "synthetic-test-model", warm_eng.ops());
        EXPECT_FALSE(warm_sum.passed);
        EXPECT_NE(warm_sum.error.find("prefix cache"), std::string::npos) << warm_sum.error;
        EXPECT_EQ(warm_eng.live_output_slabs(), 0U);
    }

    // 3) Invalid UTF-8 bytes in decoded_text must serialize to valid JSON without throwing.
    {
        EvalRunSummary sum{};
        sum.mode = EvalMode::Generate;
        sum.passed = true;
        sum.decoded_text = std::string("ok\xFF\xFE\xC3!");

        const std::string json_out = eval_summary_to_json(sum);
        EXPECT_NE(json_out.find("\"decoded_text\""), std::string::npos);
        EXPECT_NE(json_out.find("\xEF\xBF\xBD"), std::string::npos);
    }
}

TEST(EvalCoreEceGateTest, ParsesCliFlagsAliasAndRejectsMissingOrInvalidArgs) {
    // --mode ece_gate with required flags and defaults.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--mode",
            "ece_gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
            "--dataset",
            "/tmp/dataset.json",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::EceGate);
        EXPECT_EQ(eval_mode_name(res.options.mode), "ece_gate");
        EXPECT_EQ(res.options.warp_path, "candidate.warp");
        EXPECT_EQ(res.options.ref_safetensors_path, "/tmp/ref_dir");
        EXPECT_EQ(res.options.dataset_path, "/tmp/dataset.json");
        EXPECT_DOUBLE_EQ(res.options.gates.ece_threshold, 0.015);
        EXPECT_EQ(res.options.gates.ece_bins, 15U);
        EXPECT_FALSE(res.options.effective_prefix_cache());
    }

    // --ece-gate alias + custom threshold/bins + --json.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--ece-gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
            "--dataset",
            "/tmp/dataset.json",
            "--ece-threshold",
            "0.02",
            "--ece-bins",
            "20",
            "--json",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::EceGate);
        EXPECT_DOUBLE_EQ(res.options.gates.ece_threshold, 0.02);
        EXPECT_EQ(res.options.gates.ece_bins, 20U);
        EXPECT_TRUE(res.options.json_output);
    }

    // Negative controls: missing --ref-safetensors, missing --dataset, missing --file, bad values.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--mode",
            "ece_gate",
            "--dataset",
            "/tmp/dataset.json",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("--ref-safetensors"), std::string::npos);
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--ece-gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("--dataset"), std::string::npos);
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--ece-gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
            "--dataset",
            "/tmp/dataset.json",
        });
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--ece-gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
            "--dataset",
            "/tmp/dataset.json",
            "--ece-threshold",
            "0",
        });
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "candidate.warp",
            "--ece-gate",
            "--ref-safetensors",
            "/tmp/ref_dir",
            "--dataset",
            "/tmp/dataset.json",
            "--ece-bins",
            "0",
        });
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
}

TEST(EvalCoreEceGateTest, LoadsClassifyDatasetJsonAndRejectsInvalidSchemas) {
    ScopedTempDir tmp;
    const auto valid_path = tmp.path / "valid_dataset.json";
    {
        std::ofstream out(valid_path);
        out << R"({
            "schema_version": 1,
            "dataset_id": "unit_test_v1",
            "temperature": 1.3302962111834522,
            "num_items": 2,
            "items": [
                {
                    "id": "sep_choice_0",
                    "mode": "separate",
                    "question_type": "choice",
                    "option_count": 3,
                    "label": 2,
                    "tokens": [10, 20, 30, 40],
                    "cu_seqlens": [0, 4],
                    "marker_offsets": [3]
                },
                {
                    "id": "iso_noul_0",
                    "mode": "isolated",
                    "question_type": "noul",
                    "option_count": 2,
                    "label": 1,
                    "tokens": [1, 2, 3, 4, 5],
                    "unit_seg_offsets": [0, 2],
                    "seg_lengths": [3, 2],
                    "marker_offsets": [4]
                }
            ]
        })";
    }

    const auto loaded = load_classify_dataset(valid_path);
    ASSERT_TRUE(loaded.ok()) << loaded.error;
    EXPECT_EQ(loaded.value->dataset_id, "unit_test_v1");
    EXPECT_DOUBLE_EQ(loaded.value->temperature, 1.3302962111834522);
    ASSERT_EQ(loaded.value->items.size(), 2U);
    EXPECT_EQ(loaded.value->items[0].mode, WARP_CLASSIFY_MODE_SEPARATE);
    EXPECT_EQ(loaded.value->items[0].question_type, ClassifyQuestionType::Choice);
    EXPECT_EQ(loaded.value->items[0].option_count, 3U);
    EXPECT_EQ(loaded.value->items[0].label, 2U);
    EXPECT_EQ(loaded.value->items[0].seq_offsets, (std::vector<int32_t>{0, 4}));
    EXPECT_TRUE(loaded.value->items[0].seg_lengths.empty());
    EXPECT_EQ(loaded.value->items[1].mode, WARP_CLASSIFY_MODE_ISOLATED);
    EXPECT_EQ(loaded.value->items[1].question_type, ClassifyQuestionType::Noul);
    EXPECT_EQ(loaded.value->items[1].seq_offsets, (std::vector<int32_t>{0, 2}));
    EXPECT_EQ(loaded.value->items[1].seg_lengths, (std::vector<int32_t>{3, 2}));
    EXPECT_EQ(loaded.value->items[1].markers, (std::vector<int32_t>{4}));

    // Negative controls: bad temperature, label >= K, K < 2, noul with K=3, out-of-bounds marker.
    const std::array<std::string_view, 5> bad_docs = {
        R"({"temperature": 0.0, "items": [{"mode":"separate","question_type":"choice","option_count":2,"label":0,"tokens":[1,2],"cu_seqlens":[0,2],"marker_offsets":[1]}]})",
        R"({"temperature": 1.0, "items": [{"mode":"separate","question_type":"choice","option_count":2,"label":2,"tokens":[1,2],"cu_seqlens":[0,2],"marker_offsets":[1]}]})",
        R"({"temperature": 1.0, "items": [{"mode":"separate","question_type":"choice","option_count":1,"label":0,"tokens":[1,2],"cu_seqlens":[0,2],"marker_offsets":[1]}]})",
        R"({"temperature": 1.0, "items": [{"mode":"separate","question_type":"noul","option_count":3,"label":0,"tokens":[1,2],"cu_seqlens":[0,2],"marker_offsets":[1]}]})",
        R"({"temperature": 1.0, "items": [{"mode":"separate","question_type":"choice","option_count":2,"label":0,"tokens":[1,2],"cu_seqlens":[0,2],"marker_offsets":[2]}]})",
    };
    for (size_t i = 0U; i < bad_docs.size(); ++i) {
        const auto bad_path = tmp.path / std::format("bad_{}.json", i);
        std::ofstream out(bad_path);
        out << bad_docs[i];
        out.close();
        EXPECT_FALSE(load_classify_dataset(bad_path).ok()) << "case " << i;
    }
}

TEST(EvalCoreEceGateTest, ComputesExact15BinEceAndAuxiliaryMetricsAgainstFp64Oracle) {
    // Construct logits via T * ln(p_k) (+ large constant shift on item 0 to test stability)
    // so calibrated softmax(logits[0..K) / T) yields exact rational probabilities.
    constexpr double kTemp = 2.0;
    auto logits_for_probs = [&](std::span<const double> probs, float shift = 0.0F) {
        std::vector<float> out(probs.size(), 0.0F);
        for (size_t k = 0U; k < probs.size(); ++k) {
            out[k] = static_cast<float>(kTemp * std::log(probs[k])) + shift;
        }
        return out;
    };

    auto make_item = [](std::string id, ClassifyQuestionType qtype, uint32_t k_count,
                        uint32_t label) {
        ClassifyEvalItem it{};
        it.id = std::move(id);
        it.question_type = qtype;
        it.option_count = k_count;
        it.label = label;
        return it;
    };

    ClassifyDataset ds{};
    ds.dataset_id = "exact_oracle";
    ds.temperature = kTemp;
    ds.items = {
        make_item("c0", ClassifyQuestionType::Choice, 3U, 0U),
        make_item("c1", ClassifyQuestionType::Choice, 2U, 1U),
        make_item("s0", ClassifyQuestionType::Score, 3U, 2U),
        make_item("s1", ClassifyQuestionType::Score, 4U, 1U),
        make_item("n0", ClassifyQuestionType::Noul, 2U, 1U),
        make_item("n1", ClassifyQuestionType::Noul, 2U, 0U),
        make_item("n2", ClassifyQuestionType::Noul, 2U, 1U),
    };

    const std::vector<std::vector<double>> ref_p = {
        {0.70, 0.20, 0.10},       // c0: argmax=0 (hit=1), conf=0.70 -> bin 10
        {0.60, 0.40},             // c1: argmax=0 (hit=0), conf=0.60 -> bin 9
        {0.10, 0.20, 0.70},       // s0: argmax=2 (hit=1), conf=0.70 -> bin 10, E[Y]=1.60
        {0.10, 0.50, 0.30, 0.10}, // s1: argmax=1 (hit=1), conf=0.50 -> bin 7,  E[Y]=1.40
        {0.20, 0.80}, // n0: argmax=1 (hit=1), conf=0.80 -> bin 12, P(true)=0.80 (bin 12, y=1)
        {0.80, 0.20}, // n1: argmax=0 (hit=1), conf=0.80 -> bin 12, P(true)=0.20 (bin 3,  y=0)
        {0.40, 0.60}, // n2: argmax=1 (hit=1), conf=0.60 -> bin 9,  P(true)=0.60 (bin 9,  y=1)
    };
    const std::vector<std::vector<double>> cand_p = {
        {0.72, 0.18, 0.10},       // c0: argmax=0 (hit=1), conf=0.72 -> bin 10
        {0.62, 0.38},             // c1: argmax=0 (hit=0), conf=0.62 -> bin 9
        {0.10, 0.25, 0.65},       // s0: argmax=2 (hit=1), conf=0.65 -> bin 9,  E[Y]=1.55
        {0.15, 0.45, 0.30, 0.10}, // s1: argmax=1 (hit=1), conf=0.45 -> bin 6,  E[Y]=1.35
        {0.20, 0.80}, // n0: argmax=1 (hit=1), conf=0.80 -> bin 12, P(true)=0.80 (bin 12, y=1)
        {0.75, 0.25}, // n1: argmax=0 (hit=1), conf=0.75 -> bin 11, P(true)=0.25 (bin 3,  y=0)
        {0.45, 0.55}, // n2: argmax=1 (hit=1), conf=0.55 -> bin 8,  P(true)=0.55 (bin 8,  y=1)
    };

    std::vector<std::vector<float>> ref_logits;
    std::vector<std::vector<float>> cand_logits;
    for (size_t i = 0U; i < ds.items.size(); ++i) {
        ref_logits.push_back(logits_for_probs(ref_p[i]));
        // Add +1000 shift on item 0 to prove max-logit subtraction happens BEFORE / T.
        cand_logits.push_back(logits_for_probs(cand_p[i], (i == 0U) ? 1000.0F : 0.0F));
        // Append extra unused class logits (like 255-class readout) that must be ignored beyond K.
        ref_logits.back().push_back(50.0F);
        cand_logits.back().push_back(-50.0F);
    }

    // Hand-calculated FP64 expected values:
    // Overall ref bins (N=7):
    //   bin 7:  s1 -> |1 - 0.50| = 0.50
    //   bin 9:  c1, n2 -> |(0+1) - (0.60+0.60)| = |1 - 1.20| = 0.20
    //   bin 10: c0, s0 -> |(1+1) - (0.70+0.70)| = |2 - 1.40| = 0.60
    //   bin 12: n0, n1 -> |(1+1) - (0.80+0.80)| = |2 - 1.60| = 0.40
    //   ece_ref = (0.50 + 0.20 + 0.60 + 0.40) / 7 = 1.70 / 7
    const double expected_ece_ref = 1.70 / 7.0;

    // Overall cand bins (N=7):
    //   bin 6:  s1 -> |1 - 0.45| = 0.55
    //   bin 8:  n2 -> |1 - 0.55| = 0.45
    //   bin 9:  c1, s0 -> |(0+1) - (0.62+0.65)| = |1 - 1.27| = 0.27
    //   bin 10: c0 -> |1 - 0.72| = 0.28
    //   bin 11: n1 -> |1 - 0.75| = 0.25
    //   bin 12: n0 -> |1 - 0.80| = 0.20
    //   ece_cand = (0.55 + 0.45 + 0.27 + 0.28 + 0.25 + 0.20) / 7 = 2.00 / 7
    const double expected_ece_cand = 2.00 / 7.0;

    // Per-mode ECEs:
    // choice (N=2): ref=(|1-0.70|+|0-0.60|)/2 = 0.45; cand=(|1-0.72|+|0-0.62|)/2 = 0.45
    const double expected_choice_ece_ref = 0.45;
    const double expected_choice_ece_cand = 0.45;
    // score (N=2): ref=(|1-0.70|+|1-0.50|)/2 = 0.40; cand=(|1-0.65|+|1-0.45|)/2 = 0.45
    const double expected_score_ece_ref = 0.40;
    const double expected_score_ece_cand = 0.45;
    // noul binary (N=3):
    //   ref:  bin 3 (0.20, y=0) -> 0.20; bin 9 (0.60, y=1) -> 0.40; bin 12 (0.80, y=1) -> 0.20 => 0.80/3
    //   cand: bin 3 (0.25, y=0) -> 0.25; bin 8 (0.55, y=1) -> 0.45; bin 12 (0.80, y=1) -> 0.20 => 0.90/3
    const double expected_noul_ece_ref = 0.80 / 3.0;
    const double expected_noul_ece_cand = 0.90 / 3.0;

    // |dp| across all 18 probabilities (3+2+3+4+2+2+2=18):
    //   c0: 0.02+0.02+0 = 0.04; c1: 0.02+0.02 = 0.04; s0: 0+0.05+0.05 = 0.10;
    //   s1: 0.05+0.05+0+0 = 0.10; n0: 0+0 = 0; n1: 0.05+0.05 = 0.10; n2: 0.05+0.05 = 0.10
    //   sum = 0.48, mean = 0.48 / 18, max = 0.05
    const double expected_mean_abs_dp = 0.48 / 18.0;
    const double expected_max_abs_dp = 0.05;

    // Brier score (sum_k (p_k - y_k)^2 averaged over 7 items):
    //   ref: c0=0.14, c1=0.72, s0=0.14, s1=0.36, n0=0.08, n1=0.08, n2=0.32 => sum=1.84 => 1.84/7
    //   cand: c0=0.1208, c1=0.7688, s0=0.195, s1=0.425, n0=0.08, n1=0.125, n2=0.405 => sum=2.1196 => 2.1196/7
    const double expected_brier_ref = 1.84 / 7.0;
    const double expected_brier_cand = 2.1196 / 7.0;

    // With threshold 0.05, |2.00/7 - 1.70/7| = 0.30/7 (~0.042857) < 0.05 -> PASS.
    const EceGateMetrics m = compute_ece_gate_metrics(ds, cand_logits, ref_logits, 15U, 0.05);
    EXPECT_TRUE(m.passed) << m.error;
    EXPECT_EQ(m.total_items, 7ULL);
    EXPECT_EQ(m.choice.items, 2ULL);
    EXPECT_EQ(m.score.items, 2ULL);
    EXPECT_EQ(m.noul.items, 3ULL);
    EXPECT_NEAR(m.ece_ref, expected_ece_ref, 1e-5);
    EXPECT_NEAR(m.ece_cand, expected_ece_cand, 1e-5);
    EXPECT_NEAR(m.delta_ece, expected_ece_cand - expected_ece_ref, 1e-5);
    EXPECT_NEAR(m.abs_delta_ece, std::abs(expected_ece_cand - expected_ece_ref), 1e-5);
    EXPECT_NEAR(m.choice.ece_ref, expected_choice_ece_ref, 1e-5);
    EXPECT_NEAR(m.choice.ece_cand, expected_choice_ece_cand, 1e-5);
    EXPECT_NEAR(m.score.ece_ref, expected_score_ece_ref, 1e-5);
    EXPECT_NEAR(m.score.ece_cand, expected_score_ece_cand, 1e-5);
    EXPECT_NEAR(m.noul.ece_ref, expected_noul_ece_ref, 1e-5);
    EXPECT_NEAR(m.noul.ece_cand, expected_noul_ece_cand, 1e-5);
    EXPECT_NEAR(m.agreement.mean_abs_dp, expected_mean_abs_dp, 1e-5);
    EXPECT_NEAR(m.agreement.max_abs_dp, expected_max_abs_dp, 1e-5);
    EXPECT_EQ(m.agreement.top1_matches, 7ULL);
    EXPECT_DOUBLE_EQ(m.agreement.top1_agreement, 1.0);
    EXPECT_DOUBLE_EQ(m.choice.acc_cand, 0.5);
    EXPECT_DOUBLE_EQ(m.choice.acc_ref, 0.5);
    EXPECT_DOUBLE_EQ(m.score.acc_cand, 1.0);
    EXPECT_DOUBLE_EQ(m.score.acc_ref, 1.0);
    EXPECT_DOUBLE_EQ(m.noul.acc_cand, 1.0);
    EXPECT_DOUBLE_EQ(m.noul.acc_ref, 1.0);
    EXPECT_NEAR(m.score_mae, 0.05, 1e-5);
    EXPECT_NEAR(m.noul_margin_spearman, 1.0, 1e-12);
    EXPECT_NEAR(m.brier.ref, expected_brier_ref, 1e-5);
    EXPECT_NEAR(m.brier.cand, expected_brier_cand, 1e-5);
    EXPECT_NEAR(m.brier.delta, expected_brier_cand - expected_brier_ref, 1e-5);

    // Same metrics under default 0.015 threshold must FAIL because |delta_ece| ~= 0.042857 >= 0.015.
    const EceGateMetrics m_strict =
        compute_ece_gate_metrics(ds, cand_logits, ref_logits, 15U, 0.015);
    EXPECT_FALSE(m_strict.passed);
    EXPECT_GE(m_strict.abs_delta_ece, 0.015);
    EXPECT_NE(m_strict.error.find("ece_gate failed"), std::string::npos);

    // Formatting check (text + JSON).
    EvalRunSummary sum{};
    sum.mode = EvalMode::EceGate;
    sum.passed = m.passed;
    sum.passes_executed = 2;
    sum.ece_gate = m;
    const std::string text = eval_summary_to_text(sum);
    EXPECT_NE(text.find("ece_gate: |delta_ece|="), std::string::npos);
    EXPECT_NE(text.find("noul_margin_spearman="), std::string::npos);
    const std::string json = eval_summary_to_json(sum);
    EXPECT_NE(json.find("\"mode\": \"ece_gate\""), std::string::npos);
    EXPECT_NE(json.find("\"abs_delta_ece\""), std::string::npos);
    EXPECT_NE(json.find("\"noul_margin_spearman\""), std::string::npos);
}

TEST(EvalCoreEceGateTest, RedControlsCalibrationDriftAndNonFiniteLogits) {
    auto make_item = [](std::string id, ClassifyQuestionType qtype, uint32_t k_count,
                        uint32_t label) {
        ClassifyEvalItem it{};
        it.id = std::move(id);
        it.question_type = qtype;
        it.option_count = k_count;
        it.label = label;
        return it;
    };

    ClassifyDataset ds{};
    ds.dataset_id = "drift_red_control";
    ds.temperature = 1.3302962111834522;
    ds.items = {
        make_item("q0", ClassifyQuestionType::Choice, 3U, 0U),
        make_item("q1", ClassifyQuestionType::Score, 3U, 1U),
        make_item("q2", ClassifyQuestionType::Noul, 2U, 1U),
        make_item("q3", ClassifyQuestionType::Noul, 2U, 0U),
    };
    const std::vector<std::vector<float>> ref_logits = {
        {2.0F, 0.2F, -0.5F},
        {-0.3F, 1.8F, 0.1F},
        {-0.8F, 1.2F},
        {1.5F, -0.6F},
    };

    // Identical logits -> |delta_ece| == 0.0 -> PASS.
    {
        const EceGateMetrics ok = compute_ece_gate_metrics(ds, ref_logits, ref_logits, 15U, 0.015);
        EXPECT_TRUE(ok.passed) << ok.error;
        EXPECT_DOUBLE_EQ(ok.abs_delta_ece, 0.0);
        EXPECT_DOUBLE_EQ(ok.agreement.mean_abs_dp, 0.0);
        EXPECT_DOUBLE_EQ(ok.brier.delta, 0.0);
    }

    // Red control 1: systematic temperature/logit over-sharpening (x2.5) causes |delta_ece| >= 0.015.
    {
        std::vector<std::vector<float>> drifted = ref_logits;
        for (auto& row : drifted) {
            for (float& v : row) {
                v *= 2.5F;
            }
        }
        const EceGateMetrics fail = compute_ece_gate_metrics(ds, drifted, ref_logits, 15U, 0.015);
        EXPECT_FALSE(fail.passed);
        EXPECT_GE(fail.abs_delta_ece, 0.015);
        EXPECT_GT(fail.agreement.mean_abs_dp, 0.01);
    }

    // Red control 2: non-finite logits (NaN and +Inf) must fail deterministically.
    for (const float bad : std::array<float, 2>{std::numeric_limits<float>::quiet_NaN(),
                                                std::numeric_limits<float>::infinity()}) {
        std::vector<std::vector<float>> cand_bad = ref_logits;
        cand_bad[2][1] = bad;
        const EceGateMetrics m_cand =
            compute_ece_gate_metrics(ds, cand_bad, ref_logits, 15U, 0.015);
        EXPECT_FALSE(m_cand.passed);
        EXPECT_NE(m_cand.error.find("non-finite"), std::string::npos);

        std::vector<std::vector<float>> ref_bad = ref_logits;
        ref_bad[0][0] = bad;
        const EceGateMetrics m_ref = compute_ece_gate_metrics(ds, ref_logits, ref_bad, 15U, 0.015);
        EXPECT_FALSE(m_ref.passed);
        EXPECT_NE(m_ref.error.find("non-finite"), std::string::npos);
    }

    // Spearman negative correlation check on reversed noul margins.
    {
        std::vector<std::vector<float>> rev = ref_logits;
        rev[2] = {1.2F, -0.8F}; // reversed sign vs ref
        rev[3] = {-0.6F, 1.5F}; // reversed sign vs ref
        const EceGateMetrics m = compute_ece_gate_metrics(ds, rev, ref_logits, 15U, 1.0);
        EXPECT_NEAR(m.noul_margin_spearman, -1.0, 1e-12);
    }
}

TEST(EvalCoreEceGateTest, RunsClassifyDatasetCAbiPayloadSerializationAndZeroLeakOnError) {
    ClassifyDataset ds{};
    ds.dataset_id = "c_abi_test";
    ds.temperature = 1.3302962111834522;
    ds.items = {
        ClassifyEvalItem{
            .id = "sep_0",
            .mode = WARP_CLASSIFY_MODE_SEPARATE,
            .question_type = ClassifyQuestionType::Choice,
            .option_count = 3U,
            .label = 1U,
            .tokens = {100, 101, 102, 103},
            .seq_offsets = {0, 4},
            .seg_lengths = {},
            .markers = {3},
        },
        ClassifyEvalItem{
            .id = "iso_1",
            .mode = WARP_CLASSIFY_MODE_ISOLATED,
            .question_type = ClassifyQuestionType::Noul,
            .option_count = 2U,
            .label = 0U,
            .tokens = {200, 201, 202, 203, 204},
            .seq_offsets = {0, 2},
            .seg_lengths = {3, 2},
            .markers = {4},
        },
    };

    // 1) Success path: verify exact header fields, offsets, arrays, P0-System1, and zero leaks.
    {
        FakeCApiEngine eng;
        eng.empty_drains_before_events = 1;
        eng.classify_fn = [](int call_idx, const CapturedClassifyPayload&,
                             std::vector<float>& out_logits) {
            out_logits.assign(255U, -1.0F);
            out_logits[0] = (call_idx == 0) ? 0.25F : 2.5F;
            out_logits[1] = (call_idx == 0) ? 1.75F : -0.5F;
            out_logits[2] = (call_idx == 0) ? -0.25F : 0.0F;
            return WARP_OK;
        };

        std::vector<std::vector<float>> logits;
        const auto res =
            run_classify_dataset_c_abi(eng.ops(), eng.handle(), "candidate_model", ds, logits);
        ASSERT_TRUE(res.ok()) << res.error;
        ASSERT_EQ(logits.size(), 2U);
        ASSERT_EQ(logits[0].size(), 255U);
        EXPECT_FLOAT_EQ(logits[0][0], 0.25F);
        EXPECT_FLOAT_EQ(logits[0][1], 1.75F);
        EXPECT_FLOAT_EQ(logits[1][0], 2.5F);
        EXPECT_FLOAT_EQ(logits[1][1], -0.5F);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        EXPECT_EQ(eng.total_staging_acquires, 2ULL);
        EXPECT_EQ(eng.total_output_slabs_issued, 2ULL);

        ASSERT_EQ(eng.captured_classify.size(), 2U);
        // Verify item 0 (SEPARATE).
        const CapturedClassifyPayload& cap0 = eng.captured_classify[0];
        EXPECT_EQ(cap0.req.task_kind, static_cast<uint32_t>(WARP_TASK_CLASSIFY));
        EXPECT_EQ(cap0.req.priority, static_cast<uint32_t>(WARP_PRIORITY_P0_SYSTEM1));
        EXPECT_EQ(cap0.req.prompt_token_count, 4U);
        EXPECT_EQ(cap0.hdr.struct_size, sizeof(warp_classify_payload_header_t));
        EXPECT_EQ(cap0.hdr.magic, WARP_CLASSIFY_PAYLOAD_MAGIC);
        EXPECT_EQ(cap0.hdr.mode, static_cast<uint32_t>(WARP_CLASSIFY_MODE_SEPARATE));
        EXPECT_EQ(cap0.hdr.total_tokens, 4U);
        EXPECT_EQ(cap0.hdr.num_questions, 1U);
        EXPECT_EQ(cap0.hdr.num_seqs_or_units, 1U);
        EXPECT_EQ(cap0.hdr.num_segments, 0U);
        EXPECT_EQ(cap0.hdr.seg_lengths_byte_offset, 0U);
        EXPECT_EQ(cap0.hdr.reserved, 0U);
        EXPECT_EQ(cap0.tokens, ds.items[0].tokens);
        EXPECT_EQ(cap0.seq_offsets, ds.items[0].seq_offsets);
        EXPECT_EQ(cap0.markers, ds.items[0].markers);

        // Verify item 1 (ISOLATED).
        const CapturedClassifyPayload& cap1 = eng.captured_classify[1];
        EXPECT_EQ(cap1.hdr.mode, static_cast<uint32_t>(WARP_CLASSIFY_MODE_ISOLATED));
        EXPECT_EQ(cap1.hdr.total_tokens, 5U);
        EXPECT_EQ(cap1.hdr.num_questions, 1U);
        EXPECT_EQ(cap1.hdr.num_seqs_or_units, 1U);
        EXPECT_EQ(cap1.hdr.num_segments, 2U);
        EXPECT_GT(cap1.hdr.seg_lengths_byte_offset, 0U);
        EXPECT_EQ(cap1.tokens, ds.items[1].tokens);
        EXPECT_EQ(cap1.seq_offsets, ds.items[1].seq_offsets);
        EXPECT_EQ(cap1.seg_lengths, ds.items[1].seg_lengths);
        EXPECT_EQ(cap1.markers, ds.items[1].markers);
    }

    // 2) Mid-dataset WARP_EVENT_ERROR releases all leases and slabs cleanly (0 leaks).
    {
        FakeCApiEngine eng;
        eng.classify_fn = [](int call_idx, const CapturedClassifyPayload&,
                             std::vector<float>& out_logits) {
            if (call_idx == 1) {
                return WARP_ERR_CUDA;
            }
            out_logits.assign(4U, 0.5F);
            return WARP_OK;
        };

        std::vector<std::vector<float>> logits;
        const auto res =
            run_classify_dataset_c_abi(eng.ops(), eng.handle(), "candidate_model", ds, logits);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("iso_1"), std::string::npos) << res.error;
        EXPECT_TRUE(logits.empty());
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 3) Submit failure releases pre-acquired staging lease cleanly (0 leaks).
    {
        FakeCApiEngine eng;
        eng.force_submit_error = WARP_REFUSED_CAPACITY;

        std::vector<std::vector<float>> logits;
        const auto res =
            run_classify_dataset_c_abi(eng.ops(), eng.handle(), "candidate_model", ds, logits);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("WARP_REFUSED_CAPACITY"), std::string::npos) << res.error;
        EXPECT_EQ(eng.total_staging_acquires, 1ULL);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 4) Stalled classify hits cumulative wait deadline and cancels in-flight req_id cleanly.
    {
        FakeCApiEngine eng;
        eng.force_stall_classify = true;

        std::vector<std::vector<float>> logits;
        const auto res = run_classify_dataset_c_abi(eng.ops(), eng.handle(), "candidate_model", ds,
                                                    logits, std::chrono::milliseconds{25});
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("timed out"), std::string::npos) << res.error;
        EXPECT_EQ(eng.cancelled_req_ids, (std::vector<uint64_t>{1ULL}));
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 5) Drain error cancels in-flight req_id cleanly.
    {
        FakeCApiEngine eng;
        eng.force_stall_classify = true;
        eng.force_drain_error = WARP_ERR_INTERNAL;

        std::vector<std::vector<float>> logits;
        const auto res =
            run_classify_dataset_c_abi(eng.ops(), eng.handle(), "candidate_model", ds, logits);
        EXPECT_FALSE(res.ok());
        EXPECT_NE(res.error.find("warp_drain_events"), std::string::npos) << res.error;
        EXPECT_EQ(eng.cancelled_req_ids, (std::vector<uint64_t>{1ULL}));
        EXPECT_EQ(eng.live_staging_leases(), 0U);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }
}

TEST(EvalCoreCliTest, ParsesSpeculativeModeMoeVramBudgetAndRefChunkSize) {
    EXPECT_NE(eval_cli_usage().find("--speculative"), std::string_view::npos);
    EXPECT_NE(eval_cli_usage().find("--moe-vram-budget"), std::string_view::npos);
    EXPECT_NE(eval_cli_usage().find("--ref-chunk-size"), std::string_view::npos);

    EXPECT_EQ(speculative_mode_name(WARP_SPECULATIVE_AUTO), "auto");
    EXPECT_EQ(speculative_mode_name(WARP_SPECULATIVE_ENABLED), "enabled");
    EXPECT_EQ(speculative_mode_name(WARP_SPECULATIVE_SUFFIX_ONLY), "suffix_only");
    EXPECT_EQ(speculative_mode_name(WARP_SPECULATIVE_DISABLED), "disabled");

    // Underscore and spec aliases for --mode.
    EXPECT_EQ(parse_eval_mode("ppl_gate"), EvalMode::PplGate);
    EXPECT_EQ(parse_eval_mode("forced_score"), EvalMode::ForcedScore);
    EXPECT_EQ(parse_eval_mode("forced_score_agreement"), EvalMode::ForcedScore);
    EXPECT_EQ(parse_eval_mode("distribution_agreement"), EvalMode::DistributionAgreement);

    // Speculative modes forwarded to both SchedulerConfig and warp_model_config_t.
    const std::array<std::pair<std::string_view, warp_speculative_mode_t>, 5> kSpecCases{{
        {"auto", WARP_SPECULATIVE_AUTO},
        {"enabled", WARP_SPECULATIVE_ENABLED},
        {"suffix_only", WARP_SPECULATIVE_SUFFIX_ONLY},
        {"suffix-only", WARP_SPECULATIVE_SUFFIX_ONLY},
        {"disabled", WARP_SPECULATIVE_DISABLED},
    }};
    for (const auto& [text, expected] : kSpecCases) {
        const auto args = std::to_array<std::string_view>(
            {"--file", "m.warp", "--tokens", "2,3,4", "--speculative", text});
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << text << ": " << res.error;
        EXPECT_EQ(res.options.runtime.speculative, expected);
        EXPECT_EQ(make_scheduler_config(res.options).speculative, expected);
        EXPECT_EQ(make_model_config(res.options, "eval_model", "m.warp").speculative,
                  static_cast<uint32_t>(expected));
    }

    // Byte size parser (raw bytes and case-insensitive KiB/MiB/GiB) forwarded over C-ABI.
    const std::array<std::pair<std::string_view, uint64_t>, 5> kBudgetCases{{
        {"0", 0ULL},
        {"8589934592", 8589934592ULL},
        {"512MiB", 512ULL * 1024ULL * 1024ULL},
        {"6gib", 6ULL * 1024ULL * 1024ULL * 1024ULL},
        {"16KiB", 16ULL * 1024ULL},
    }};
    for (const auto& [text, expected_bytes] : kBudgetCases) {
        const auto args = std::to_array<std::string_view>(
            {"--file", "m.warp", "--tokens", "2,3,4", "--moe-vram-budget", text});
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << text << ": " << res.error;
        EXPECT_EQ(res.options.runtime.moe_vram_budget_bytes, expected_bytes);
        EXPECT_EQ(make_scheduler_config(res.options).moe_vram_budget_bytes, expected_bytes);
        EXPECT_EQ(make_model_config(res.options, "eval_model", "m.warp").moe_vram_budget_bytes,
                  expected_bytes);
    }

    // --ref-chunk-size and paired --chunk-sizes 1,512 allow forced-score without --golden.
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "m.warp",
            "--mode",
            "forced_score_agreement",
            "--tokens",
            "2,3,4,5",
            "--chunk-sizes",
            "1",
            "--ref-chunk-size",
            "512",
            "--moe-vram-budget",
            "4GiB",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.mode, EvalMode::ForcedScore);
        EXPECT_EQ(res.options.runtime.chunk_sizes, (std::vector<int>{1}));
        EXPECT_EQ(res.options.runtime.ref_chunk_size, 512);
        EXPECT_EQ(make_scheduler_config(res.options).max_chunk_tokens, 512);
        EXPECT_EQ(make_model_config(res.options, "eval_model", "m.warp").max_chunk_tokens, 512U);
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "m.warp",
            "--mode",
            "forced-score",
            "--tokens",
            "2,3,4,5",
            "--chunk-sizes",
            "1,512",
        });
        const EvalCliParseResult res = parse_eval_cli_args(args);
        ASSERT_TRUE(res.ok()) << res.error;
        EXPECT_EQ(res.options.runtime.chunk_sizes, (std::vector<int>{1, 512}));
    }

    // Negative controls: invalid --speculative, --moe-vram-budget, --ref-chunk-size.
    for (const std::string_view bad : std::array<std::string_view, 3>{"", "bogus", "mtp_only"}) {
        const auto args = std::to_array<std::string_view>(
            {"--file", "m.warp", "--tokens", "2,3", "--speculative", bad});
        EXPECT_FALSE(parse_eval_cli_args(args).ok()) << bad;
    }
    for (const std::string_view bad :
         std::array<std::string_view, 5>{"", "-1", "8TB", "abc", "999999999999999999999GiB"}) {
        const auto args = std::to_array<std::string_view>(
            {"--file", "m.warp", "--tokens", "2,3", "--moe-vram-budget", bad});
        EXPECT_FALSE(parse_eval_cli_args(args).ok()) << bad;
    }
    {
        const auto args = std::to_array<std::string_view>(
            {"--file", "m.warp", "--tokens", "2,3", "--ref-chunk-size", "0"});
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
    {
        const auto args = std::to_array<std::string_view>({
            "--file",
            "m.warp",
            "--mode",
            "forced-score",
            "--tokens",
            "2,3",
            "--chunk-sizes",
            "512,512",
        });
        EXPECT_FALSE(parse_eval_cli_args(args).ok());
    }
}

TEST(EvalCoreForcedScoreTest, CrossRegimeSelfReferenceAndSpeculativeMoeTelemetry) {
    // 1) Cross-regime comparison (--chunk-sizes 1 --ref-chunk-size 512) without --golden:
    //    pass when delta < 0.05 nats (even though chunk=1 vs chunk=512 is non-bit-exact),
    //    and verify speculative/MoE metrics propagate into EvalRunSummary + JSON.
    {
        FakeCApiEngine eng;
        eng.current_metrics.spec_draft_tokens_total = 40ULL;
        eng.current_metrics.spec_accepted_tokens_total = 28ULL;
        eng.current_metrics.spec_verify_steps_total = 10ULL;
        eng.current_metrics.spec_suffix_hits_total = 3ULL;
        eng.current_metrics.spec_drafter_time_us = 15000ULL;
        eng.current_metrics.moe_gpu_time_us = 70000ULL;
        eng.current_metrics.moe_cpu_time_us = 30000ULL;
        eng.current_metrics.moe_cold_experts_total = 120ULL;

        eng.score_fn = [](int, const warp_request_t& req, FakeScoreOutput& out) {
            const float shift = (req.score_chunk_size == 1U) ? -0.015F : 0.0F;
            out.target_logprobs = {-0.5F + shift, -1.0F + shift, -0.75F + shift, -1.25F + shift};
            out.argmax_ids = {3, 4, 5, 6};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.tokens_csv = "2,3,4,5,6";
        opts.repeat = 2;
        opts.runtime.chunk_sizes = {1};
        opts.runtime.ref_chunk_size = 512;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_TRUE(sum.passed) << sum.error;
        EXPECT_TRUE(sum.repeat_matched);
        EXPECT_EQ(sum.passes_executed, 2);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<uint32_t>{512U, 1U, 1U}));
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_TRUE(sum.forced_score->passed);
        EXPECT_NEAR(sum.forced_score->abs_delta_nats.mean, 0.015, 1e-5);

        EXPECT_EQ(sum.metrics.spec.draft_tokens_total, 40ULL);
        EXPECT_EQ(sum.metrics.spec.accepted_tokens_total, 28ULL);
        EXPECT_EQ(sum.metrics.spec.verify_steps_total, 10ULL);
        EXPECT_EQ(sum.metrics.spec.suffix_hits_total, 3ULL);
        EXPECT_EQ(sum.metrics.spec.drafter_time_us, 15000ULL);
        EXPECT_EQ(sum.metrics.moe.gpu_time_us, 70000ULL);
        EXPECT_EQ(sum.metrics.moe.cpu_time_us, 30000ULL);
        EXPECT_EQ(sum.metrics.moe.cold_experts_total, 120ULL);

        const std::string json = eval_summary_to_json(sum);
        EXPECT_NE(json.find("\"spec_accepted_tokens_total\": 28"), std::string::npos);
        EXPECT_NE(json.find("\"moe_cpu_time_us\": 30000"), std::string::npos);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
        EXPECT_EQ(eng.live_staging_leases(), 0U);
    }

    // 2) Paired --chunk-sizes 1,512 without --golden: red control fails when delta >= 0.05 nats.
    {
        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t& req, FakeScoreOutput& out) {
            const float shift = (req.score_chunk_size == 1U) ? -0.08F : 0.0F;
            out.target_logprobs = {-0.5F + shift, -1.0F + shift, -0.75F + shift};
            out.argmax_ids = {3, 4, 5};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.tokens_csv = "2,3,4,5";
        opts.runtime.chunk_sizes = {1, 512};
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        EXPECT_EQ(eng.seen_chunk_sizes, (std::vector<uint32_t>{512U, 1U}));
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_FALSE(sum.forced_score->passed);
        EXPECT_GE(sum.forced_score->abs_delta_nats.mean, 0.05);
        EXPECT_EQ(eng.live_output_slabs(), 0U);
    }

    // 3) Dual gate (--golden + --ref-chunk-size 512): catches divergence against golden even when
    //    chunk=1 and chunk=512 agree with each other.
    {
        ScopedTempDir tmp;
        const std::array<int32_t, 5> toks{2, 3, 4, 5, 6};
        const std::array<float, 4> ref_lp{-0.5F, -1.0F, -0.75F, -1.25F};
        write_synthetic_golden_package(
            tmp.path, {make_tensor<int32_t>("prompt_token_ids", "I32", {5ULL}, toks),
                       make_tensor<float>("ref_target_logprobs", "F32", {4ULL}, ref_lp)});

        FakeCApiEngine eng;
        eng.score_fn = [](int, const warp_request_t&, FakeScoreOutput& out) {
            // Both chunk=512 and chunk=1 drift by -0.10 nats vs golden.
            out.target_logprobs = {-0.6F, -1.1F, -0.85F, -1.35F};
            out.argmax_ids = {3, 4, 5, 6};
            return WARP_OK;
        };

        EvalCliOptions opts{};
        opts.mode = EvalMode::ForcedScore;
        opts.golden_dir = tmp.path;
        opts.runtime.chunk_sizes = {1};
        opts.runtime.ref_chunk_size = 512;
        opts.gates.max_nats = 0.05;

        const EvalRunSummary sum =
            run_eval_c_abi(opts, eng.handle(), "synthetic-test-model", eng.ops());
        EXPECT_FALSE(sum.passed);
        ASSERT_TRUE(sum.forced_score.has_value());
        EXPECT_GE(sum.forced_score->abs_delta_nats.mean, 0.05);
    }
}

} // namespace
} // namespace warp::eval
