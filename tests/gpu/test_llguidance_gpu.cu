#include "golden.hpp"
#include "warp.h"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <gtest/gtest.h>
#include <llguidance.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace warp {
namespace {

constexpr const char* kModelId = "gemma4:12b-it-qat";
constexpr uint32_t kTokEos = 1U;
constexpr uint32_t kTokToolCallStart = 48U;
constexpr uint32_t kTokToolCallEnd = 49U;
constexpr uint32_t kTokToolResponse = 50U;
constexpr uint32_t kTokRawQuote = 52U;
constexpr uint32_t kTokChannelStart = 100U;
constexpr uint32_t kTokChannelEnd = 101U;
constexpr uint32_t kTokTurnEnd = 106U;
constexpr int kPollTimeoutMs = 60000;

[[nodiscard]] std::filesystem::path mxfp8_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "gemma4:12b-it-qat-mxfp8.warp";
}

struct WarpEngineDeleter {
    void operator()(warp_engine_t* engine) const noexcept { (void)warp_engine_destroy(engine); }
};
using UniqueWarpEngine = std::unique_ptr<warp_engine_t, WarpEngineDeleter>;

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

struct LlgMatcherDeleter {
    void operator()(LlgMatcher* matcher) const noexcept { llg_free_matcher(matcher); }
};
using UniqueLlgMatcher = std::unique_ptr<LlgMatcher, LlgMatcherDeleter>;

class ScopedEnvVar {
  public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name); old != nullptr) {
            had_old_ = true;
            old_val_ = old;
        }
        if (value != nullptr) {
            (void)::setenv(name, value, 1);
        } else {
            (void)::unsetenv(name);
        }
    }

    ~ScopedEnvVar() noexcept {
        if (had_old_) {
            (void)::setenv(name_.c_str(), old_val_.c_str(), 1);
        } else {
            (void)::unsetenv(name_.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

  private:
    std::string name_;
    std::string old_val_;
    bool had_old_ = false;
};

// ---- Strict RFC 8259 JSON parser (self-contained, zero external header deps) ----

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object>;

    Storage data = nullptr;

    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data); }
    [[nodiscard]] bool is_int() const noexcept { return std::holds_alternative<int64_t>(data); }
    [[nodiscard]] bool is_string() const noexcept {
        return std::holds_alternative<std::string>(data);
    }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data); }

    [[nodiscard]] int64_t as_int() const { return std::get<int64_t>(data); }
    [[nodiscard]] const std::string& as_string() const { return std::get<std::string>(data); }
    [[nodiscard]] const Array& as_array() const { return std::get<Array>(data); }
    [[nodiscard]] const Object& as_object() const { return std::get<Object>(data); }
};

class StrictJsonParser {
  public:
    explicit StrictJsonParser(std::string_view input) noexcept : s_(input) {}

    [[nodiscard]] std::optional<JsonValue> parse() {
        skip_ws();
        auto val = parse_value();
        if (!val.has_value()) {
            return std::nullopt;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            return std::nullopt;
        }
        return val;
    }

  private:
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    [[nodiscard]] std::optional<JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) {
            return std::nullopt;
        }
        const char ch = s_[pos_];
        if (ch == '{') {
            return parse_object();
        }
        if (ch == '[') {
            return parse_array();
        }
        if (ch == '"') {
            auto str = parse_string();
            if (!str.has_value()) {
                return std::nullopt;
            }
            return JsonValue{.data = std::move(*str)};
        }
        if (ch == 't' && s_.substr(pos_, 4U) == "true") {
            pos_ += 4U;
            return JsonValue{.data = true};
        }
        if (ch == 'f' && s_.substr(pos_, 5U) == "false") {
            pos_ += 5U;
            return JsonValue{.data = false};
        }
        if (ch == 'n' && s_.substr(pos_, 4U) == "null") {
            pos_ += 4U;
            return JsonValue{.data = nullptr};
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            return parse_number();
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<std::string> parse_string() {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return std::nullopt;
        }
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            const char ch = s_[pos_++];
            if (ch == '"') {
                return out;
            }
            if (static_cast<unsigned char>(ch) < 0x20U) {
                return std::nullopt;
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos_ >= s_.size()) {
                return std::nullopt;
            }
            const char esc = s_[pos_++];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                if (pos_ + 4U > s_.size()) {
                    return std::nullopt;
                }
                uint32_t cp = 0U;
                const auto [ptr, ec] =
                    std::from_chars(s_.data() + pos_, s_.data() + pos_ + 4U, cp, 16);
                if (ec != std::errc{} || ptr != s_.data() + pos_ + 4U) {
                    return std::nullopt;
                }
                pos_ += 4U;
                if (cp < 0x80U) {
                    out.push_back(static_cast<char>(cp));
                } else {
                    out.push_back('?');
                }
                break;
            }
            default:
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<JsonValue> parse_number() {
        const size_t start = pos_;
        if (s_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= s_.size()) {
            return std::nullopt;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return std::nullopt;
        }
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                return std::nullopt;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                return std::nullopt;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        }
        const std::string_view token = s_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t ival = 0;
            const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), ival);
            if (ec != std::errc{} || ptr != token.data() + token.size()) {
                return std::nullopt;
            }
            return JsonValue{.data = ival};
        }
        const std::string buf(token);
        char* end = nullptr;
        const double dval = std::strtod(buf.c_str(), &end);
        if (end != buf.c_str() + buf.size() || !std::isfinite(dval)) {
            return std::nullopt;
        }
        return JsonValue{.data = dval};
    }

    [[nodiscard]] std::optional<JsonValue> parse_array() {
        ++pos_; // '['
        JsonValue::Array arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return JsonValue{.data = std::move(arr)};
        }
        while (true) {
            auto item = parse_value();
            if (!item.has_value()) {
                return std::nullopt;
            }
            arr.push_back(std::move(*item));
            skip_ws();
            if (pos_ >= s_.size()) {
                return std::nullopt;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return JsonValue{.data = std::move(arr)};
            }
            if (s_[pos_] != ',') {
                return std::nullopt;
            }
            ++pos_;
        }
    }

    [[nodiscard]] std::optional<JsonValue> parse_object() {
        ++pos_; // '{'
        JsonValue::Object obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return JsonValue{.data = std::move(obj)};
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key.has_value()) {
                return std::nullopt;
            }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                return std::nullopt;
            }
            ++pos_;
            auto val = parse_value();
            if (!val.has_value()) {
                return std::nullopt;
            }
            if (!obj.try_emplace(std::move(*key), std::move(*val)).second) {
                return std::nullopt; // Reject duplicate keys.
            }
            skip_ws();
            if (pos_ >= s_.size()) {
                return std::nullopt;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return JsonValue{.data = std::move(obj)};
            }
            if (s_[pos_] != ',') {
                return std::nullopt;
            }
            ++pos_;
        }
    }

    std::string_view s_;
    size_t pos_ = 0U;
};

// ---- Independent recursive-descent parser for recursive arithmetic expression test ----

class RecursiveExprValidator {
  public:
    explicit RecursiveExprValidator(std::string_view input) noexcept : s_(input) {}

    [[nodiscard]] bool validate(int& out_max_depth) noexcept {
        out_max_depth = 0;
        if (pos_ >= s_.size() || s_[pos_] != '(') {
            return false;
        }
        if (!parse_paren_expr(0, out_max_depth)) {
            return false;
        }
        return pos_ == s_.size();
    }

  private:
    [[nodiscard]] bool parse_expr(int depth, int& max_depth) noexcept {
        if (pos_ >= s_.size()) {
            return false;
        }
        if (s_[pos_] == '(') {
            return parse_paren_expr(depth, max_depth);
        }
        return parse_num();
    }

    [[nodiscard]] bool parse_paren_expr(int depth, int& max_depth) noexcept {
        if (pos_ >= s_.size() || s_[pos_] != '(') {
            return false;
        }
        ++pos_;
        max_depth = std::max(max_depth, depth + 1);
        if (!parse_expr(depth + 1, max_depth)) {
            return false;
        }
        if (pos_ + 3U > s_.size() || s_[pos_] != ' ' ||
            (s_[pos_ + 1U] != '+' && s_[pos_ + 1U] != '*') || s_[pos_ + 2U] != ' ') {
            return false;
        }
        pos_ += 3U;
        if (!parse_expr(depth + 1, max_depth)) {
            return false;
        }
        if (pos_ >= s_.size() || s_[pos_] != ')') {
            return false;
        }
        ++pos_;
        return true;
    }

    [[nodiscard]] bool parse_num() noexcept {
        if (pos_ >= s_.size() || s_[pos_] < '1' || s_[pos_] > '9') {
            return false;
        }
        size_t digits = 1U;
        ++pos_;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            ++pos_;
            ++digits;
        }
        return digits <= 3U;
    }

    std::string_view s_;
    size_t pos_ = 0U;
};

// ---- Canonical longest-match tokenize_fn over WarpVocabTable ----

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

struct CapturedEvent {
    warp_event_t ev{};
    std::vector<warp_top_logprob_t> top_logprobs;
};

struct GeneratedRun {
    std::vector<CapturedEvent> events;
    std::vector<int32_t> tokens;
    warp_status_t terminal_status = WARP_OK;
    warp_finish_reason_t finish_reason = WARP_FINISH_NONE;
};

struct LlgTestContext {
    std::filesystem::path warp_path;
    std::string tokenizer_json;
    WarpVocabTable vocab;
    std::unique_ptr<GreedyVocabTokenizer> greedy_tok;
    UniqueLlgTokenizer llg_tok;
    warp_prober_result_t probe_res{};
    uint64_t next_req_id = 1ULL;

    void init() {
        warp_path = mxfp8_warp_path();
        ASSERT_TRUE(std::filesystem::exists(warp_path)) << "missing " << warp_path;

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
        ASSERT_TRUE(tok_doc.is_object());
        if (const auto added_it = tok_doc.find("added_tokens");
            added_it != tok_doc.end() && added_it->is_array()) {
            for (const nlohmann::json& item : *added_it) {
                if (item.is_object() && item.value("special", false) && item.contains("id") &&
                    item["id"].is_number_integer()) {
                    special_ids.insert(static_cast<int32_t>(item["id"].get<int64_t>()));
                }
            }
        }
        ASSERT_FALSE(special_ids.empty());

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

        warp_prober_options_t probe_opts{};
        probe_opts.struct_size = sizeof(warp_prober_options_t);
        probe_opts.device_index = 0;
        probe_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        probe_res.struct_size = sizeof(warp_prober_result_t);
        ASSERT_EQ(warp_prober_run(&probe_opts, &probe_res), WARP_OK);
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

    [[nodiscard]] UniqueLlgMatcher make_matcher(const char* kind, const char* grammar,
                                                bool allow_error = false) const {
        LlgConstraintInit init{};
        llg_constraint_init_set_defaults(&init, llg_tok.get());
        init.log_stderr_level = 0U;
        init.log_buffer_level = 0U;
        UniqueLlgMatcher matcher(llg_new_matcher(&init, kind, grammar));
        EXPECT_NE(matcher, nullptr);
        if (!allow_error && matcher != nullptr) {
            EXPECT_FALSE(llg_matcher_is_error(matcher.get()))
                << (llg_matcher_get_error(matcher.get()) != nullptr
                        ? llg_matcher_get_error(matcher.get())
                        : "");
        }
        return matcher;
    }

    void create_loaded_engine(UniqueWarpEngine& out_engine, int& out_event_fd,
                              uint32_t max_batch = 4U) const {
        out_engine.reset();
        out_event_fd = -1;

        warp_engine_options_t opts{};
        opts.struct_size = sizeof(warp_engine_options_t);
        opts.device_index = 0;
        opts.preprobed_result = &probe_res;

        warp_engine_t* raw = nullptr;
        ASSERT_EQ(warp_engine_create(&opts, &raw), WARP_OK);
        out_engine.reset(raw);
        ASSERT_EQ(warp_engine_event_fd(out_engine.get(), WARP_PIPELINE_A, &out_event_fd), WARP_OK);

        warp_model_config_t cfg{};
        cfg.struct_size = sizeof(warp_model_config_t);
        cfg.flags = WARP_MODEL_FLAG_NONE;
        cfg.model_id = kModelId;
        cfg.model_path = warp_path.c_str();
        cfg.max_batch = max_batch;
        cfg.max_context_tokens = 4096U;
        cfg.max_chunk_tokens = 512U;
        cfg.eval_lm_head_micro_batch = 32U;
        cfg.target_residency = static_cast<uint32_t>(WARP_RESIDENCY_VRAM_ACTIVE);
        ASSERT_EQ(warp_model_load(out_engine.get(), &cfg, nullptr), WARP_OK);
    }

    [[nodiscard]] warp_engine_metrics_t query_metrics(warp_engine_t* engine) const {
        warp_engine_metrics_t m{};
        m.struct_size = sizeof(warp_engine_metrics_t);
        EXPECT_EQ(warp_engine_metrics(engine, &m), WARP_OK);
        return m;
    }

    [[nodiscard]] warp_request_t make_gen_req(const std::vector<int32_t>& prompt,
                                              uint32_t max_new_tokens,
                                              LlgMatcher* matcher = nullptr,
                                              uint32_t flags = WARP_REQ_FLAG_NONE,
                                              float temperature = 0.0F) {
        warp_request_t req{};
        req.struct_size = sizeof(warp_request_t);
        req.task_kind = static_cast<uint32_t>(WARP_TASK_GENERATE);
        req.request_id = next_req_id++;
        req.model_id = kModelId;
        req.prompt_tokens = prompt.data();
        req.prompt_token_count = static_cast<uint32_t>(prompt.size());
        req.grammar_matcher = matcher;
        req.max_new_tokens = max_new_tokens;
        req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
        req.flags = flags;
        req.temperature = temperature;
        req.top_p = 1.0F;
        return req;
    }

    struct BatchSlabGuard {
        warp_engine_t* engine = nullptr;
        const warp_event_t* events = nullptr;
        uint32_t count = 0U;
        uint32_t next = 0U;

        BatchSlabGuard(warp_engine_t* eng, const warp_event_t* evs, uint32_t n) noexcept
            : engine(eng), events(evs), count(n) {}

        ~BatchSlabGuard() noexcept {
            for (uint32_t i = next; i < count; ++i) {
                if (events[i].output_slab_handle != 0ULL) {
                    (void)warp_output_release(engine, events[i].output_slab_handle);
                }
            }
        }

        BatchSlabGuard(const BatchSlabGuard&) = delete;
        BatchSlabGuard& operator=(const BatchSlabGuard&) = delete;
    };

    template <typename IsDone, typename OnEvent>
    void drain_until(warp_engine_t* engine, int event_fd, IsDone&& is_done,
                     OnEvent&& on_event) const {
        std::array<warp_event_t, 64> batch{};
        while (!is_done()) {
            uint32_t count = 0U;
            ASSERT_EQ(warp_drain_events(engine, WARP_PIPELINE_A, batch.data(),
                                        static_cast<uint32_t>(batch.size()), &count),
                      WARP_OK);
            if (count == 0U) {
                pollfd pfd{.fd = event_fd, .events = POLLIN, .revents = 0};
                const int rc = ::poll(&pfd, 1, kPollTimeoutMs);
                if (rc < 0 && errno == EINTR) {
                    continue;
                }
                ASSERT_GT(rc, 0) << "poll(event_fd) timed out or failed (errno=" << errno << ")";
                const auto revents = static_cast<unsigned>(pfd.revents);
                const auto err_mask = static_cast<unsigned>(POLLERR) |
                                      static_cast<unsigned>(POLLHUP) |
                                      static_cast<unsigned>(POLLNVAL);
                ASSERT_EQ(revents & err_mask, 0U)
                    << "poll(event_fd) reported error revents=0x" << std::hex << revents;
                uint64_t val = 0ULL;
                while (true) {
                    const ssize_t n = ::read(event_fd, &val, sizeof(val));
                    if (n < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        ASSERT_TRUE(errno == EAGAIN || errno == EWOULDBLOCK)
                            << "read(event_fd) failed (errno=" << errno << ")";
                        break;
                    }
                    if (n == 0) {
                        break;
                    }
                }
                continue;
            }
            BatchSlabGuard slab_guard(engine, batch.data(), count);
            for (uint32_t i = 0U; i < count; ++i) {
                const warp_event_t& ev = batch[i];
                on_event(ev);
                slab_guard.next = i + 1U;
                if (ev.output_slab_handle != 0ULL) {
                    EXPECT_EQ(warp_output_release(engine, ev.output_slab_handle), WARP_OK);
                }
            }
        }
    }

    [[nodiscard]] GeneratedRun run_single(warp_engine_t* engine, int event_fd, warp_request_t& req,
                                          UniqueLlgMatcher& matcher) const {
        req.grammar_matcher = matcher.get();
        const warp_status_t st = warp_submit(engine, &req);
        EXPECT_EQ(st, WARP_OK);
        if (st != WARP_OK) {
            GeneratedRun err_run{};
            err_run.terminal_status = st;
            return err_run;
        }
        (void)matcher.release();

        GeneratedRun run{};
        bool done = false;
        drain_until(
            engine, event_fd, [&]() { return done; },
            [&](const warp_event_t& ev) {
                if (ev.request_id != req.request_id) {
                    return;
                }
                CapturedEvent ce{.ev = ev, .top_logprobs = {}};
                if (ev.output_slab_kind == WARP_SLAB_TOP_LOGPROBS &&
                    ev.output_slab_data != nullptr && ev.top_logprobs_count > 0U) {
                    const auto* ptr = static_cast<const warp_top_logprob_t*>(ev.output_slab_data);
                    ce.top_logprobs.assign(ptr, ptr + ev.top_logprobs_count);
                }
                if (ev.token_id >= 0) {
                    run.tokens.push_back(ev.token_id);
                }
                run.events.push_back(std::move(ce));
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    run.terminal_status = static_cast<warp_status_t>(ev.status);
                    run.finish_reason = static_cast<warp_finish_reason_t>(ev.finish_reason);
                    done = true;
                }
            });
        return run;
    }

    [[nodiscard]] std::vector<double> run_score_forced(warp_engine_t* engine, int event_fd,
                                                       const std::vector<int32_t>& tokens,
                                                       uint32_t chunk_size) {
        warp_request_t req{};
        req.struct_size = sizeof(warp_request_t);
        req.task_kind = static_cast<uint32_t>(WARP_TASK_SCORE_FORCED);
        req.request_id = next_req_id++;
        req.model_id = kModelId;
        req.prompt_tokens = tokens.data();
        req.prompt_token_count = static_cast<uint32_t>(tokens.size());
        req.priority = static_cast<uint32_t>(WARP_PRIORITY_P2);
        req.flags = WARP_REQ_FLAG_NONE;
        req.score_chunk_size = chunk_size;
        req.score_lm_head_micro_batch = 32U;

        EXPECT_EQ(warp_submit(engine, &req), WARP_OK);
        std::vector<double> logprobs(tokens.size() - 1U, 0.0);
        size_t seen = 0U;
        bool done = false;
        drain_until(
            engine, event_fd, [&]() { return done; },
            [&](const warp_event_t& ev) {
                if (ev.request_id != req.request_id) {
                    return;
                }
                EXPECT_EQ(ev.status, static_cast<uint32_t>(WARP_OK));
                if (ev.event_kind == WARP_EVENT_SCORE_CHUNK && ev.output_slab_data != nullptr &&
                    ev.top_logprobs_count > 0U) {
                    const auto* entries =
                        static_cast<const warp_score_entry_t*>(ev.output_slab_data);
                    for (uint32_t i = 0U; i < ev.top_logprobs_count; ++i) {
                        const size_t idx = static_cast<size_t>(ev.step_index) + i;
                        if (idx < logprobs.size()) {
                            logprobs[idx] = static_cast<double>(entries[i].target_logprob);
                            ++seen;
                        }
                    }
                }
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    done = true;
                }
            });
        EXPECT_EQ(seen, logprobs.size());
        return logprobs;
    }

    [[nodiscard]] std::string decode_answer_stripping_eos(const std::vector<int32_t>& ids) const {
        std::vector<int32_t> clean;
        clean.reserve(ids.size());
        for (const int32_t id : ids) {
            if (id == static_cast<int32_t>(kTokTurnEnd) || id == static_cast<int32_t>(kTokEos) ||
                id == static_cast<int32_t>(kTokToolResponse)) {
                break;
            }
            clean.push_back(id);
        }
        return vocab.decode_tokens(clean);
    }
};

[[nodiscard]] size_t utf8_codepoint_count(std::string_view s) noexcept {
    size_t count = 0U;
    for (const char ch : s) {
        if ((static_cast<unsigned char>(ch) & 0xC0U) != 0x80U) {
            ++count;
        }
    }
    return count;
}

void verify_nested_json_schema(std::string_view text) {
    StrictJsonParser parser(text);
    const std::optional<JsonValue> parsed = parser.parse();
    ASSERT_TRUE(parsed.has_value()) << "invalid JSON output: " << text;
    ASSERT_TRUE(parsed->is_object());
    const auto& root = parsed->as_object();
    ASSERT_EQ(root.size(), 4U) << "unexpected keys in JSON: " << text;

    ASSERT_TRUE(root.contains("title") && root.at("title").is_string());
    EXPECT_GE(utf8_codepoint_count(root.at("title").as_string()), 2U);
    EXPECT_LE(utf8_codepoint_count(root.at("title").as_string()), 40U);

    ASSERT_TRUE(root.contains("priority") && root.at("priority").is_string());
    const std::string& prio = root.at("priority").as_string();
    EXPECT_TRUE(prio == "low" || prio == "medium" || prio == "high") << prio;

    ASSERT_TRUE(root.contains("metrics") && root.at("metrics").is_object());
    const auto& metrics = root.at("metrics").as_object();
    ASSERT_EQ(metrics.size(), 2U);
    ASSERT_TRUE(metrics.contains("score") && metrics.at("score").is_int());
    EXPECT_GE(metrics.at("score").as_int(), 0);
    EXPECT_LE(metrics.at("score").as_int(), 100);
    ASSERT_TRUE(metrics.contains("verified") && metrics.at("verified").is_bool());

    ASSERT_TRUE(root.contains("items") && root.at("items").is_array());
    const auto& items = root.at("items").as_array();
    EXPECT_GE(items.size(), 2U);
    EXPECT_LE(items.size(), 3U);
    for (const JsonValue& item : items) {
        ASSERT_TRUE(item.is_object());
        const auto& obj = item.as_object();
        ASSERT_EQ(obj.size(), 2U);
        ASSERT_TRUE(obj.contains("id") && obj.at("id").is_int());
        EXPECT_GE(obj.at("id").as_int(), 1);
        EXPECT_LE(obj.at("id").as_int(), 999);
        ASSERT_TRUE(obj.contains("label") && obj.at("label").is_string());
        EXPECT_GE(utf8_codepoint_count(obj.at("label").as_string()), 2U) << "json=" << text;
        EXPECT_LE(utf8_codepoint_count(obj.at("label").as_string()), 24U)
            << "label='" << obj.at("label").as_string() << "' json=" << text;
    }
}

void verify_weather_tool_tokens(const WarpVocabTable& vocab, const std::vector<int32_t>& tokens) {
    ASSERT_FALSE(tokens.empty());
    EXPECT_EQ(tokens.front(), static_cast<int32_t>(kTokToolCallStart));

    const auto end_it = std::ranges::find(tokens, static_cast<int32_t>(kTokToolCallEnd));
    ASSERT_NE(end_it, tokens.end()) << "missing <tool_call|> (49)";
    const auto quote_count =
        std::ranges::count(tokens.begin(), end_it, static_cast<int32_t>(kTokRawQuote));
    EXPECT_EQ(quote_count, 4) << "expected 4 <|\"|> (52) raw-quote delimiters for 2 string args";

    const std::string decoded = vocab.decode_tokens(tokens);
    EXPECT_NE(decoded.find("<|tool_call>call:get_weather{city:<|\"|>"), std::string::npos)
        << decoded;
    EXPECT_NE(decoded.find("<|\"|>,unit:<|\"|>"), std::string::npos) << decoded;
    EXPECT_TRUE(decoded.find("<|\"|>celsius<|\"|>}<tool_call|>") != std::string::npos ||
                decoded.find("<|\"|>fahrenheit<|\"|>}<tool_call|>") != std::string::npos)
        << decoded;
}

TEST(LlguidanceGpuMatrixTest, FullPhase08Sm120VerificationMatrix) {
    LlgTestContext ctx;
    ASSERT_NO_FATAL_FAILURE(ctx.init());

    // =========================================================================
    // 1. Tokenizer V2 special-token recognition & canonical ff_tokens check
    // =========================================================================
    {
        struct SpecialExpect {
            uint32_t id;
            std::string_view name;
        };
        constexpr auto kSpecials = std::to_array<SpecialExpect>({
            {.id = kTokToolCallStart, .name = "<|tool_call>"},
            {.id = kTokToolCallEnd, .name = "<tool_call|>"},
            {.id = kTokToolResponse, .name = "<|tool_response>"},
            {.id = kTokRawQuote, .name = "<|\"|>"},
            {.id = kTokChannelStart, .name = "<|channel>"},
            {.id = kTokChannelEnd, .name = "<channel|>"},
        });
        for (const SpecialExpect& sp : kSpecials) {
            std::string marked;
            marked.push_back(static_cast<char>(0xFFU));
            marked.append(sp.name);
            const std::vector<int32_t> toks = ctx.encode(marked);
            ASSERT_EQ(toks.size(), 1U) << "special token failed to encode cleanly: " << sp.name;
            EXPECT_EQ(toks[0], static_cast<int32_t>(sp.id)) << sp.name;

            std::array<char, 64> dec_buf{};
            const size_t dec_len = llg_decode_tokens(ctx.llg_tok.get(), &sp.id, 1U, dec_buf.data(),
                                                     dec_buf.size(), LLG_DECODE_INCLUDE_SPECIAL);
            ASSERT_GT(dec_len, 0U);
            EXPECT_EQ(std::string_view(dec_buf.data()), sp.name);
        }

        const UniqueLlgMatcher probe_m = ctx.make_matcher(
            "lark", "start: \"{\\\"deterministic_key\\\":\\\"\" /[a-z]+/ \"\\\"}\"");
        std::array<uint32_t, 32> ff_buf{};
        const int32_t n_ff =
            llg_matcher_compute_ff_tokens(probe_m.get(), ff_buf.data(), ff_buf.size());
        EXPECT_GT(n_ff, 0) << "tokenize_is_canonical() must be true for ff_tokens";
    }

    // Create default engine (GraphOverlappedMask + MultiRowDecodeGraph) for Scenarios 2a, 3, 4, 5, 7.
    UniqueWarpEngine engine;
    int event_fd = -1;
    ASSERT_NO_FATAL_FAILURE(ctx.create_loaded_engine(engine, event_fd, 4U));

    // =========================================================================
    // 2a. Nested JSON Schema (objects/arrays/enums/ints) + ff_tokens + SCORE_FORCED
    // =========================================================================
    constexpr const char* kNestedSchema =
        R"({"type":"object","properties":{)"
        R"("title":{"type":"string","minLength":2,"maxLength":40},)"
        R"("priority":{"type":"string","enum":["low","medium","high"]},)"
        R"("metrics":{"type":"object","properties":{"score":{"type":"integer","minimum":0,"maximum":100},"verified":{"type":"boolean"}},"required":["score","verified"],"additionalProperties":false},)"
        R"("items":{"type":"array","minItems":2,"maxItems":3,"items":{"type":"object","properties":{"id":{"type":"integer","minimum":1,"maximum":999},"label":{"type":"string","minLength":2,"maxLength":24}},"required":["id","label"],"additionalProperties":false}})"
        R"(},"required":["title","priority","metrics","items"],"additionalProperties":false})";

    const std::vector<int32_t> json_prompt = ctx.encode(
        "\xFF<bos>\xFF<|turn>user\n"
        "Return a JSON release checklist with title, priority (high), metrics (score 95, verified "
        "true), and 2 items.\xFF<turn|>\n"
        "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    GeneratedRun json_multi_run{};
    {
        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const warp_engine_metrics_t before = ctx.query_metrics(engine.get());
        UniqueLlgMatcher matcher = ctx.make_matcher("json_schema", kNestedSchema);
        warp_request_t req = ctx.make_gen_req(json_prompt, 192U);
        json_multi_run = ctx.run_single(engine.get(), event_fd, req, matcher);
        const warp_engine_metrics_t after = ctx.query_metrics(engine.get());

        EXPECT_EQ(json_multi_run.terminal_status, WARP_OK);
        EXPECT_GT(after.llg_ff_tokens_total, before.llg_ff_tokens_total)
            << "expected multi-token ff_tokens on nested JSON schema";
        EXPECT_GT(after.llg_mask_count, before.llg_mask_count);

        bool saw_forced = false;
        bool saw_mutated = false;
        for (const CapturedEvent& ce : json_multi_run.events) {
            EXPECT_TRUE(std::isfinite(ce.ev.logprob));
            if ((ce.ev.flags & WARP_EVENT_FLAG_FORCED) != 0U) {
                saw_forced = true;
            }
            if ((ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED) != 0U) {
                saw_mutated = true;
            }
        }
        EXPECT_TRUE(saw_forced);
        EXPECT_TRUE(saw_mutated);

        const std::string json_text = ctx.decode_answer_stripping_eos(json_multi_run.tokens);
        ASSERT_NO_FATAL_FAILURE(verify_nested_json_schema(json_text));

        // KV consistency via WARP_TASK_SCORE_FORCED (multi-row W4A16 C=16 vs C=1 on full sequence,
        // plus W4A8 C=512 vs C=1 on generated answer suffix).
        std::vector<int32_t> full_seq = json_prompt;
        full_seq.insert(full_seq.end(), json_multi_run.tokens.begin(), json_multi_run.tokens.end());
        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const std::vector<double> lp_c16 =
            ctx.run_score_forced(engine.get(), event_fd, full_seq, 16U);
        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const std::vector<double> lp_step1 =
            ctx.run_score_forced(engine.get(), event_fd, full_seq, 1U);
        const ForcedScoreReport score_c16_rep = forced_score_agreement(lp_step1, lp_c16, 0.05);
        EXPECT_TRUE(score_c16_rep.passed)
            << "SCORE_FORCED C=16 vs C=1 failed: " << score_c16_rep.error
            << " mean_abs=" << score_c16_rep.abs_delta_nats.mean;

        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const std::vector<double> lp_c512 =
            ctx.run_score_forced(engine.get(), event_fd, full_seq, 512U);
        const size_t body_lo = json_prompt.size() - 1U;
        const size_t body_len = lp_step1.size() - body_lo;
        const ForcedScoreReport score_body_rep = forced_score_agreement(
            std::span<const double>(lp_step1.data() + body_lo, body_len),
            std::span<const double>(lp_c512.data() + body_lo, body_len), 0.05);
        EXPECT_TRUE(score_body_rep.passed)
            << "SCORE_FORCED generated body C=512 vs C=1 failed: " << score_body_rep.error
            << " mean_abs=" << score_body_rep.abs_delta_nats.mean;
    }

    // =========================================================================
    // 3. Recursive Grammar (Lark): balanced nested arithmetic AST
    // =========================================================================
    {
        constexpr const char* kRecursiveLark = "start: \"(\" expr \" \" OP \" \" expr \")\"\n"
                                               "expr: \"(\" expr \" \" OP \" \" expr \")\" | NUM\n"
                                               "OP: \"+\" | \"*\"\n"
                                               "NUM: /[1-9][0-9]{0,2}/\n";

        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const std::vector<int32_t> prompt = ctx.encode(
            "\xFF<bos>\xFF<|turn>user\n"
            "Write the nested parenthesized arithmetic expression ((2 + 3) * (4 + 5)) and nothing "
            "else.\xFF<turn|>\n"
            "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

        UniqueLlgMatcher matcher = ctx.make_matcher("lark", kRecursiveLark);
        warp_request_t req = ctx.make_gen_req(prompt, 64U);
        const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);
        EXPECT_EQ(run.terminal_status, WARP_OK);
        EXPECT_TRUE(run.finish_reason == WARP_FINISH_GRAMMAR_STOP ||
                    run.finish_reason == WARP_FINISH_STOP);

        const std::string expr_text = ctx.decode_answer_stripping_eos(run.tokens);
        RecursiveExprValidator validator(expr_text);
        int max_depth = 0;
        EXPECT_TRUE(validator.validate(max_depth)) << "invalid recursive expression: " << expr_text;
        EXPECT_GE(max_depth, 2) << expr_text;
    }

    // =========================================================================
    // 4. Native Gemma 4 Tool Call Grammar + Lazy Auto Trigger
    // =========================================================================
    {
        constexpr const char* kToolLark =
            "start: tool_call+\n"
            "tool_call: weather_call | time_call | note_call\n"
            "weather_call: <[48]> \"call:get_weather{city:\" raw_str \",unit:\" unit_str \"}\" "
            "<[49]>\n"
            "time_call: <[48]> \"call:get_time{timezone:\" raw_str \"}\" <[49]>\n"
            "note_call: <[48]> \"call:log_note{text:\" raw_str \"}\" <[49]>\n"
            "raw_str: <[52]> RAW_TEXT <[52]>\n"
            "unit_str: <[52]> UNIT_VAL <[52]>\n"
            "UNIT_VAL: \"celsius\" | \"fahrenheit\"\n"
            "RAW_TEXT: /(.|\\n){1,128}/\n";

        constexpr std::string_view kToolSystemHeader =
            "\xFF<bos>\xFF<|turn>system\n"
            "\xFF<|tool>declaration:get_weather{description:\xFF<|\"|>Get current weather for a "
            "city\xFF<|\"|>,parameters:{properties:{city:{description:\xFF<|\"|>City "
            "name\xFF<|\"|>,"
            "type:\xFF<|\"|>STRING\xFF<|\"|>},unit:{description:\xFF<|\"|>Temperature "
            "unit\xFF<|\"|>,"
            "enum:[\xFF<|\"|>celsius\xFF<|\"|>,\xFF<|\"|>fahrenheit\xFF<|\"|>],type:\xFF<|\"|>"
            "STRING"
            "\xFF<|\"|>}},required:[\xFF<|\"|>city\xFF<|\"|>,\xFF<|\"|>unit\xFF<|\"|>],type:"
            "\xFF<|\"|>OBJECT\xFF<|\"|>}}\xFF<tool|>"
            "\xFF<|tool>declaration:get_time{description:\xFF<|\"|>Get current time\xFF<|\"|>,"
            "parameters:{properties:{timezone:{description:\xFF<|\"|>IANA timezone\xFF<|\"|>,type:"
            "\xFF<|\"|>STRING\xFF<|\"|>}},required:[\xFF<|\"|>timezone\xFF<|\"|>],type:"
            "\xFF<|\"|>OBJECT\xFF<|\"|>}}\xFF<tool|>"
            "\xFF<|tool>declaration:log_note{description:\xFF<|\"|>Log a multiline text "
            "note\xFF<|\"|>,parameters:{properties:{text:{description:\xFF<|\"|>Raw multiline text "
            "with quotes\xFF<|\"|>,type:\xFF<|\"|>STRING\xFF<|\"|>}},required:[\xFF<|\"|>text"
            "\xFF<|\"|>],type:\xFF<|\"|>OBJECT\xFF<|\"|>}}\xFF<tool|>\xFF<turn|>\n";

        // 4a. Direct native Gemma 4 tool call grammar (verifies dictsort keys, token 52, stop 50/106).
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::string prompt_str =
                std::string(kToolSystemHeader) +
                "\xFF<|turn>user\nWhat is the current weather in Madrid in celsius?\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";
            const std::vector<int32_t> prompt = ctx.encode(prompt_str);

            UniqueLlgMatcher matcher = ctx.make_matcher("lark", kToolLark);
            warp_request_t req = ctx.make_gen_req(prompt, 96U);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);

            EXPECT_EQ(run.terminal_status, WARP_OK);
            EXPECT_TRUE(run.finish_reason == WARP_FINISH_GRAMMAR_STOP ||
                        run.finish_reason == WARP_FINISH_STOP);
            ASSERT_NO_FATAL_FAILURE(verify_weather_tool_tokens(ctx.vocab, run.tokens));
            ASSERT_FALSE(run.tokens.empty());
            const int32_t last_tok = run.tokens.back();
            EXPECT_TRUE(last_tok == static_cast<int32_t>(kTokToolResponse) ||
                        last_tok == static_cast<int32_t>(kTokTurnEnd) ||
                        last_tok == static_cast<int32_t>(kTokEos) ||
                        last_tok == static_cast<int32_t>(kTokToolCallEnd))
                << "unexpected tool terminal token: " << last_tok;
        }

        // 4b. WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER on normal non-tool prompt -> 0 grammar mutations.
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::string prompt_str =
                std::string(kToolSystemHeader) +
                "\xFF<|turn>user\nReply with a short greeting without calling any "
                "tools.\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";
            const std::vector<int32_t> prompt = ctx.encode(prompt_str);

            UniqueLlgMatcher matcher = ctx.make_matcher("lark", kToolLark);
            warp_request_t req =
                ctx.make_gen_req(prompt, 48U, nullptr, WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);

            EXPECT_EQ(run.terminal_status, WARP_OK);
            EXPECT_FALSE(run.tokens.empty());
            for (const CapturedEvent& ce : run.events) {
                EXPECT_NE(ce.ev.token_id, static_cast<int32_t>(kTokToolCallStart));
                EXPECT_EQ(ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED, 0U)
                    << "lazy tool grammar must remain dormant on non-tool answer";
            }
        }

        // 4c. WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER on tool-eliciting prompt -> engages on token 48.
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::string prompt_str =
                std::string(kToolSystemHeader) +
                "\xFF<|turn>user\nCall get_weather for Madrid in celsius right now.\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";
            const std::vector<int32_t> prompt = ctx.encode(prompt_str);

            UniqueLlgMatcher matcher = ctx.make_matcher("lark", kToolLark);
            warp_request_t req =
                ctx.make_gen_req(prompt, 96U, nullptr, WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);

            EXPECT_EQ(run.terminal_status, WARP_OK);
            ASSERT_NO_FATAL_FAILURE(verify_weather_tool_tokens(ctx.vocab, run.tokens));
            bool saw_mutated = false;
            for (const CapturedEvent& ce : run.events) {
                if ((ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED) != 0U) {
                    saw_mutated = true;
                }
            }
            EXPECT_TRUE(saw_mutated) << "lazy tool grammar did not activate after <|tool_call>";
        }

        // 4d. Parallel Gemma 4 tool calls + raw ASCII '"' and '\n' inside <|"|> (52) delimiters.
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::string prompt_str =
                std::string(kToolSystemHeader) +
                "\xFF<|turn>user\nEmit two tool calls in parallel right now:\n"
                "1) get_weather with city Madrid and unit celsius\n"
                "2) log_note with text set to this exact two-line Python snippet (keep the double "
                "quotes and newline verbatim):\n"
                "print(\"hi\")\n"
                "print(\"bye\")\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>";
            const std::vector<int32_t> prompt = ctx.encode(prompt_str);

            UniqueLlgMatcher matcher = ctx.make_matcher("lark", kToolLark);
            warp_request_t req = ctx.make_gen_req(prompt, 160U);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);

            EXPECT_EQ(run.terminal_status, WARP_OK);
            EXPECT_TRUE(run.finish_reason == WARP_FINISH_GRAMMAR_STOP ||
                        run.finish_reason == WARP_FINISH_STOP);
            ASSERT_FALSE(run.tokens.empty());

            const auto call_starts =
                std::ranges::count(run.tokens, static_cast<int32_t>(kTokToolCallStart));
            const auto call_ends =
                std::ranges::count(run.tokens, static_cast<int32_t>(kTokToolCallEnd));
            const std::string decoded = ctx.vocab.decode_tokens(run.tokens);
            EXPECT_GE(call_starts, 2) << decoded;
            EXPECT_EQ(call_starts, call_ends) << decoded;
            EXPECT_NE(decoded.find("<tool_call|><|tool_call>"), std::string::npos) << decoded;

            bool saw_raw_ascii_quote = false;
            bool saw_raw_newline = false;
            bool inside_raw_str = false;
            std::vector<int32_t> raw_span;
            for (const int32_t tok : run.tokens) {
                if (tok == static_cast<int32_t>(kTokRawQuote)) {
                    if (inside_raw_str) {
                        const std::string payload = ctx.vocab.decode_tokens(raw_span);
                        if (payload.find('"') != std::string::npos) {
                            saw_raw_ascii_quote = true;
                        }
                        if (payload.find('\n') != std::string::npos) {
                            saw_raw_newline = true;
                        }
                        raw_span.clear();
                    }
                    inside_raw_str = !inside_raw_str;
                } else if (inside_raw_str) {
                    raw_span.push_back(tok);
                }
            }
            EXPECT_FALSE(inside_raw_str) << "unbalanced <|\"> (52) delimiters: " << decoded;
            EXPECT_TRUE(saw_raw_ascii_quote)
                << "expected raw ASCII '\"' inside <|\"|>...<|\"|>: " << decoded;
            EXPECT_TRUE(saw_raw_newline)
                << "expected raw '\\n' inside <|\"|>...<|\"|>: " << decoded;

            const int32_t last_tok = run.tokens.back();
            EXPECT_TRUE(last_tok == static_cast<int32_t>(kTokToolResponse) ||
                        last_tok == static_cast<int32_t>(kTokTurnEnd))
                << "expected clean termination by token 50 or 106, got " << last_tok << ": "
                << decoded;
        }
    }

    // =========================================================================
    // 5. External Phase-Gating across <|channel>thought...<channel|>,
    //    warp_answer_now mid-thought, and Idle -> Answer bypass
    // =========================================================================
    {
        constexpr const char* kPhaseSchema =
            R"({"type":"object","properties":{"answer":{"type":"integer"},"summary":{"type":"string","minLength":2,"maxLength":80}},"required":["answer","summary"],"additionalProperties":false})";

        auto verify_phase_json = [](std::string_view text) {
            StrictJsonParser parser(text);
            const std::optional<JsonValue> parsed = parser.parse();
            ASSERT_TRUE(parsed.has_value()) << "invalid answer JSON: " << text;
            ASSERT_TRUE(parsed->is_object());
            const auto& obj = parsed->as_object();
            ASSERT_EQ(obj.size(), 2U) << text;
            ASSERT_TRUE(obj.contains("answer") && obj.at("answer").is_int());
            ASSERT_TRUE(obj.contains("summary") && obj.at("summary").is_string());
            EXPECT_GE(utf8_codepoint_count(obj.at("summary").as_string()), 2U);
            EXPECT_LE(utf8_codepoint_count(obj.at("summary").as_string()), 80U);
        };

        // 5a. Thought -> Answer with 0 grammar mutation during thought.
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::vector<int32_t> prompt = ctx.encode(
                "\xFF<bos>\xFF<|turn>system\n\xFF<|think|>\n\xFF<turn|>\n"
                "\xFF<|turn>user\nWhat is 2 + 2? Keep your thought to one brief sentence, then "
                "return JSON {\"answer\": integer, \"summary\": string}.\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\n");

            UniqueLlgMatcher matcher = ctx.make_matcher("json_schema", kPhaseSchema);
            warp_request_t req = ctx.make_gen_req(prompt, 384U, nullptr,
                                                  WARP_REQ_FLAG_ENABLE_THINKING |
                                                      WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT |
                                                      WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);
            EXPECT_EQ(run.terminal_status, WARP_OK);

            int thought_count = 0;
            bool saw_channel_end = false;
            std::vector<int32_t> answer_tokens;
            for (const CapturedEvent& ce : run.events) {
                if (ce.ev.reasoning_phase == WARP_PHASE_THOUGHT) {
                    ++thought_count;
                    EXPECT_EQ(ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED, 0U)
                        << "grammar must be bypassed during Thought";
                }
                if (saw_channel_end && ce.ev.token_id >= 0) {
                    answer_tokens.push_back(ce.ev.token_id);
                }
                if (ce.ev.token_id == static_cast<int32_t>(kTokChannelEnd)) {
                    saw_channel_end = true;
                }
            }
            EXPECT_GT(thought_count, 0);
            ASSERT_TRUE(saw_channel_end) << "model did not close thought channel";
            const std::string answer_json = ctx.decode_answer_stripping_eos(answer_tokens);
            ASSERT_NO_FATAL_FAILURE(verify_phase_json(answer_json));
        }

        // 5b. Live warp_answer_now fired mid-thought inside an open ```python fence + JSON Schema.
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::vector<int32_t> prompt = ctx.encode(
                "\xFF<bos>\xFF<|turn>system\n\xFF<|think|>\n\xFF<turn|>\n"
                "\xFF<|turn>user\nSketch a Python script in a ```python block to compute the first "
                "20 prime numbers, then output JSON {\"answer\": 71, \"summary\": \"20th prime\"}."
                "\xFF<turn|>\n"
                "\xFF<|turn>model\n\xFF<|channel>thought\nHere is the Python script:\n");

            UniqueLlgMatcher matcher = ctx.make_matcher("json_schema", kPhaseSchema);
            warp_request_t req = ctx.make_gen_req(prompt, 320U, nullptr,
                                                  WARP_REQ_FLAG_ENABLE_THINKING |
                                                      WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT |
                                                      WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT);
            req.grammar_matcher = matcher.get();
            ASSERT_EQ(warp_submit(engine.get(), &req), WARP_OK);
            (void)matcher.release();

            auto count_fences = [](std::string_view text) noexcept {
                size_t cnt = 0U;
                for (size_t pos = 0U; (pos = text.find("```", pos)) != std::string::npos;
                     pos += 3U) {
                    ++cnt;
                }
                return cnt;
            };

            bool done = false;
            bool triggered_answer_now = false;
            bool saw_forced_closure = false;
            int thought_count = 0;
            int open_fence_step = -1;
            bool saw_channel_end = false;
            std::vector<int32_t> thought_tokens;
            std::vector<int32_t> answer_tokens;
            warp_status_t term_status = WARP_OK;

            ctx.drain_until(
                engine.get(), event_fd, [&]() { return done; },
                [&](const warp_event_t& ev) {
                    if (ev.request_id != req.request_id) {
                        return;
                    }
                    if (ev.reasoning_phase == WARP_PHASE_THOUGHT) {
                        ++thought_count;
                        EXPECT_EQ(ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED, 0U);
                    }
                    if (!saw_channel_end && (ev.flags & WARP_EVENT_FLAG_FORCED) != 0U) {
                        saw_forced_closure = true;
                    }
                    if (ev.token_id >= 0) {
                        if (!saw_channel_end) {
                            if (ev.token_id == static_cast<int32_t>(kTokChannelEnd)) {
                                saw_channel_end = true;
                            } else {
                                thought_tokens.push_back(ev.token_id);
                                if (!triggered_answer_now &&
                                    ev.reasoning_phase == WARP_PHASE_THOUGHT) {
                                    const std::string so_far =
                                        ctx.vocab.decode_tokens(thought_tokens);
                                    if (open_fence_step < 0 && (count_fences(so_far) % 2U) == 1U) {
                                        open_fence_step = thought_count;
                                    }
                                    if ((open_fence_step >= 0 &&
                                         thought_count >= open_fence_step + 4) ||
                                        thought_count >= 120) {
                                        triggered_answer_now = true;
                                        EXPECT_EQ(warp_answer_now(engine.get(), req.request_id),
                                                  WARP_OK);
                                    }
                                }
                            }
                        } else {
                            answer_tokens.push_back(ev.token_id);
                        }
                    }
                    if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                        term_status = static_cast<warp_status_t>(ev.status);
                        done = true;
                    }
                });

            EXPECT_EQ(term_status, WARP_OK);
            EXPECT_TRUE(triggered_answer_now);
            EXPECT_TRUE(saw_forced_closure);
            ASSERT_TRUE(saw_channel_end);

            // Verify CodeTracker balanced the open ``` code fence before <channel|>.
            const std::string thought_text = ctx.vocab.decode_tokens(thought_tokens);
            const size_t fence_count = count_fences(thought_text);
            EXPECT_GE(fence_count, 2U)
                << "expected model to open ```python block before warp_answer_now: "
                << thought_text;
            EXPECT_EQ(fence_count % 2U, 0U)
                << "unclosed markdown code fence after warp_answer_now: " << thought_text;

            const std::string answer_json = ctx.decode_answer_stripping_eos(answer_tokens);
            ASSERT_NO_FATAL_FAILURE(verify_phase_json(answer_json));
        }

        // 5c. Idle -> Answer bypass (no PROMPT_OPENS_THOUGHT; step 0 validates JSON without
        //     corrupt <|channel>{...} hybrid output).
        {
            ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
            const std::vector<int32_t> prompt = ctx.encode(
                "\xFF<bos>\xFF<|turn>user\nReturn JSON {\"answer\": 42, \"summary\": \"ok\"}."
                "\xFF<turn|>\n"
                "\xFF<|turn>model\n");

            const warp_logit_bias_t suppress_thought_start{
                .token_id = static_cast<int32_t>(kTokChannelStart),
                .bias = -100.0F,
            };
            UniqueLlgMatcher matcher = ctx.make_matcher("json_schema", kPhaseSchema);
            warp_request_t req = ctx.make_gen_req(prompt, 96U, nullptr,
                                                  WARP_REQ_FLAG_ENABLE_THINKING |
                                                      WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT);
            req.logit_biases = &suppress_thought_start;
            req.logit_bias_count = 1U;

            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, matcher);
            EXPECT_EQ(run.terminal_status, WARP_OK);
            ASSERT_FALSE(run.events.empty());
            EXPECT_NE(run.events.front().ev.token_id, static_cast<int32_t>(kTokChannelStart));
            EXPECT_EQ(run.events.front().ev.reasoning_phase, WARP_PHASE_ANSWER);
            for (const CapturedEvent& ce : run.events) {
                EXPECT_NE(ce.ev.reasoning_phase, WARP_PHASE_THOUGHT);
                EXPECT_NE(ce.ev.token_id, static_cast<int32_t>(kTokChannelStart));
                EXPECT_NE(ce.ev.token_id, static_cast<int32_t>(kTokChannelEnd));
            }
            const std::string answer_json = ctx.decode_answer_stripping_eos(run.tokens);
            ASSERT_NO_FATAL_FAILURE(verify_phase_json(answer_json));
        }
    }

    // =========================================================================
    // 7. RED CONTROL: Unsatisfiable grammar / all-zero token mask ->
    //    deterministic WARP_ERR_GRAMMAR, 0 infinite loops, 0 NaNs, 0 leaks
    // =========================================================================
    {
        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const std::vector<int32_t> prompt =
            ctx.encode("\xFF<bos>\xFF<|turn>user\nSay hello.\xFF<turn|>\n"
                       "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

        // 7a. Valid empty-language Lark grammar (compiles cleanly; runtime all-zero-mask guard).
        {
            UniqueLlgMatcher unsat = ctx.make_matcher("lark", "start: /[^\\s\\S]/\n");
            ASSERT_NE(unsat, nullptr);
            ASSERT_FALSE(llg_matcher_is_error(unsat.get()))
                << "7a must exercise runtime all-zero-mask guard, not compile-time error";
            warp_request_t req = ctx.make_gen_req(prompt, 32U);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, unsat);
            EXPECT_EQ(run.terminal_status, WARP_ERR_GRAMMAR);
            EXPECT_EQ(run.finish_reason, WARP_FINISH_ERROR);
            ASSERT_FALSE(run.events.empty());
            EXPECT_EQ(run.events.back().ev.event_kind, WARP_EVENT_ERROR);
            for (const CapturedEvent& ce : run.events) {
                EXPECT_FALSE(std::isnan(ce.ev.logprob));
            }
        }

        // 7b. Errored matcher (malformed JSON schema).
        {
            UniqueLlgMatcher bad =
                ctx.make_matcher("json_schema", "{not valid json", /*allow_error=*/true);
            ASSERT_TRUE(llg_matcher_is_error(bad.get()));
            warp_request_t req = ctx.make_gen_req(prompt, 32U);
            const GeneratedRun run = ctx.run_single(engine.get(), event_fd, req, bad);
            EXPECT_EQ(run.terminal_status, WARP_ERR_GRAMMAR);
            EXPECT_EQ(run.finish_reason, WARP_FINISH_ERROR);
            ASSERT_FALSE(run.events.empty());
            EXPECT_EQ(run.events.back().ev.event_kind, WARP_EVENT_ERROR);
            for (const CapturedEvent& ce : run.events) {
                EXPECT_FALSE(std::isnan(ce.ev.logprob));
            }
        }

        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const warp_engine_metrics_t after_red = ctx.query_metrics(engine.get());
        EXPECT_EQ(after_red.staging_leases_live, 0ULL);
        EXPECT_EQ(after_red.output_slabs_live, 0ULL);
        EXPECT_EQ(after_red.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(after_red.kv_global_live_blocks, 0ULL);

        // Confirm engine stays healthy immediately after red-control failures.
        UniqueLlgMatcher none;
        warp_request_t ok_req = ctx.make_gen_req(prompt, 8U);
        const GeneratedRun ok_run = ctx.run_single(engine.get(), event_fd, ok_req, none);
        EXPECT_EQ(ok_run.terminal_status, WARP_OK);
        EXPECT_FALSE(ok_run.tokens.empty());
    }

    // Capture single-transform GraphOverlappedMask oracle for Scenario 6 before tearing down the
    // default engine (applies softcap=30.0 + logit_bias strictly once upfront with bitmask).
    constexpr const char* kStrictCodeSchema =
        R"({"type":"object","properties":{"code":{"type":"integer","minimum":100,"maximum":999},"tag":{"type":"string","enum":["ALPHA","BETA"]}},"required":["code","tag"],"additionalProperties":false})";
    const std::vector<int32_t> prose_prompt =
        ctx.encode("\xFF<bos>\xFF<|turn>user\nWrite a cheerful poem about sunshine and "
                   "oceans.\xFF<turn|>\n"
                   "\xFF<|turn>model\n\xFF<|channel>thought\n\xFF<channel|>");

    const auto tok_lbrace = ctx.vocab.find_token_id("{");
    const auto tok_digit1 = ctx.vocab.find_token_id("1");
    const std::vector<int32_t> alpha_toks = ctx.encode("ALPHA");
    ASSERT_TRUE(tok_lbrace.has_value());
    ASSERT_TRUE(tok_digit1.has_value());
    ASSERT_FALSE(alpha_toks.empty());
    const std::array<warp_logit_bias_t, 3> allowed_biases = {{
        {.token_id = *tok_lbrace, .bias = 3.0F},
        {.token_id = *tok_digit1, .bias = 3.0F},
        {.token_id = alpha_toks.front(), .bias = 3.0F},
    }};
    const std::unordered_set<int32_t> biased_allowed_ids = {
        *tok_lbrace,
        *tok_digit1,
        alpha_toks.front(),
    };

    auto run_mixed_batch_s6 = [&](warp_engine_t* eng, int efd, GeneratedRun& out_greedy,
                                  GeneratedRun& out_stoch) {
        ASSERT_EQ(warp_cache_clear(eng, nullptr), WARP_OK);
        UniqueLlgMatcher m_greedy = ctx.make_matcher("json_schema", kStrictCodeSchema);
        UniqueLlgMatcher m_stoch = ctx.make_matcher("json_schema", kStrictCodeSchema);

        warp_request_t req_greedy =
            ctx.make_gen_req(prose_prompt, 64U, m_greedy.get(), WARP_REQ_FLAG_NONE, 0.0F);
        req_greedy.top_logprobs = 10U;

        warp_request_t req_stoch =
            ctx.make_gen_req(prose_prompt, 64U, m_stoch.get(), WARP_REQ_FLAG_NONE, 0.8F);
        req_stoch.top_k = 64;
        req_stoch.top_p = 0.95F;
        req_stoch.seed = 424242ULL;
        req_stoch.top_logprobs = WARP_MAX_TOP_LOGPROBS;
        req_stoch.logit_biases = allowed_biases.data();
        req_stoch.logit_bias_count = static_cast<uint32_t>(allowed_biases.size());

        ASSERT_EQ(warp_submit(eng, &req_greedy), WARP_OK);
        (void)m_greedy.release();
        ASSERT_EQ(warp_submit(eng, &req_stoch), WARP_OK);
        (void)m_stoch.release();

        std::unordered_map<uint64_t, GeneratedRun> runs;
        int finished_reqs = 0;
        ctx.drain_until(
            eng, efd, [&]() { return finished_reqs >= 2; },
            [&](const warp_event_t& ev) {
                GeneratedRun& dst = runs[ev.request_id];
                CapturedEvent ce{.ev = ev, .top_logprobs = {}};
                if (ev.output_slab_kind == WARP_SLAB_TOP_LOGPROBS &&
                    ev.output_slab_data != nullptr && ev.top_logprobs_count > 0U) {
                    const auto* ptr = static_cast<const warp_top_logprob_t*>(ev.output_slab_data);
                    ce.top_logprobs.assign(ptr, ptr + ev.top_logprobs_count);
                }
                if (ev.token_id >= 0) {
                    dst.tokens.push_back(ev.token_id);
                }
                dst.events.push_back(std::move(ce));
                if ((ev.flags & WARP_EVENT_FLAG_FINISHED) != 0U) {
                    dst.terminal_status = static_cast<warp_status_t>(ev.status);
                    dst.finish_reason = static_cast<warp_finish_reason_t>(ev.finish_reason);
                    ++finished_reqs;
                }
            });
        ASSERT_TRUE(runs.contains(req_greedy.request_id));
        ASSERT_TRUE(runs.contains(req_stoch.request_id));
        out_greedy = std::move(runs.at(req_greedy.request_id));
        out_stoch = std::move(runs.at(req_stoch.request_id));
    };

    GeneratedRun oracle_s6_greedy{};
    GeneratedRun oracle_s6_stoch{};
    ASSERT_NO_FATAL_FAILURE(
        run_mixed_batch_s6(engine.get(), event_fd, oracle_s6_greedy, oracle_s6_stoch));
    EXPECT_EQ(oracle_s6_greedy.terminal_status, WARP_OK);
    EXPECT_EQ(oracle_s6_stoch.terminal_status, WARP_OK);

    // Release default engine before instantiating Gate B (step) and Gate A (optimistic) engines
    // so peak VRAM stays bounded to a single loaded 12B model.
    engine.reset();
    event_fd = -1;

    // =========================================================================
    // 2b. Gate B KV-Consistency: MultiRowDecodeGraph vs StepByStepForced (WARP_GATE_B_MODE=step)
    // =========================================================================
    {
        const ScopedEnvVar gate_b_step("WARP_GATE_B_MODE", "step");
        ASSERT_NO_FATAL_FAILURE(ctx.create_loaded_engine(engine, event_fd, 2U));

        UniqueLlgMatcher matcher = ctx.make_matcher("json_schema", kNestedSchema);
        warp_request_t req = ctx.make_gen_req(json_prompt, 192U);
        const GeneratedRun json_step_run = ctx.run_single(engine.get(), event_fd, req, matcher);

        EXPECT_EQ(json_step_run.terminal_status, WARP_OK);
        const std::string step_text = ctx.decode_answer_stripping_eos(json_step_run.tokens);
        ASSERT_NO_FATAL_FAILURE(verify_nested_json_schema(step_text));
        EXPECT_EQ(json_multi_run.tokens, json_step_run.tokens)
            << "MultiRowDecodeGraph diverged from StepByStepForced under greedy T=0";

        ASSERT_EQ(json_multi_run.events.size(), json_step_run.events.size());
        for (size_t i = 0U; i < json_multi_run.events.size(); ++i) {
            const warp_event_t& a = json_multi_run.events[i].ev;
            const warp_event_t& b = json_step_run.events[i].ev;
            if ((a.flags & WARP_EVENT_FLAG_FORCED) == 0U &&
                (b.flags & WARP_EVENT_FLAG_FORCED) == 0U) {
                EXPECT_NEAR(a.logprob, b.logprob, 0.05F)
                    << "non-forced logprob drift at step " << i;
            }
        }

        engine.reset();
        event_fd = -1;
    }

    // =========================================================================
    // 6. Mixed-batch T == 0 + T > 0 optimistic rejection resampling
    //    (WARP_GATE_A_MODE=optimistic, top_logprobs=20, logit_bias on allowed tokens,
    //     compared directly against single-transform GraphOverlappedMask oracle)
    // =========================================================================
    {
        const ScopedEnvVar gate_a_opt("WARP_GATE_A_MODE", "optimistic");
        ASSERT_NO_FATAL_FAILURE(ctx.create_loaded_engine(engine, event_fd, 2U));

        const warp_engine_metrics_t before = ctx.query_metrics(engine.get());
        GeneratedRun opt_greedy{};
        GeneratedRun opt_stoch{};
        ASSERT_NO_FATAL_FAILURE(run_mixed_batch_s6(engine.get(), event_fd, opt_greedy, opt_stoch));

        const warp_engine_metrics_t after = ctx.query_metrics(engine.get());
        EXPECT_GT(after.llg_validate_count, before.llg_validate_count);
        EXPECT_GT(after.llg_validate_p50_ns, 0ULL);
        EXPECT_GT(after.llg_reject_count, before.llg_reject_count)
            << "expected optimistic rejections on prose prompt with strict JSON schema";
        EXPECT_EQ(after.output_slabs_live, 0ULL);

        auto count_non_forced_rejects = [](const GeneratedRun& run) noexcept {
            size_t cnt = 0U;
            for (const CapturedEvent& ce : run.events) {
                if ((ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED) != 0U &&
                    (ce.ev.flags & WARP_EVENT_FLAG_FORCED) == 0U) {
                    ++cnt;
                }
            }
            return cnt;
        };
        EXPECT_GT(count_non_forced_rejects(opt_greedy), 0U)
            << "expected at least one optimistic rejection on greedy row";
        EXPECT_GT(count_non_forced_rejects(opt_stoch), 0U)
            << "expected at least one optimistic rejection on stochastic row";

        // Verify logit-safe resampling (no double softcap or double logit_bias) against the
        // single-transform GraphOverlappedMask oracle on rejected stochastic steps while prefixes
        // match identically.
        size_t verified_rejected_steps = 0U;
        bool saw_biased_allowed_in_rejected_top_lp = false;
        const size_t min_events = std::min(opt_stoch.events.size(), oracle_s6_stoch.events.size());
        for (size_t i = 0U; i < min_events; ++i) {
            const CapturedEvent& opt_ce = opt_stoch.events[i];
            const CapturedEvent& ora_ce = oracle_s6_stoch.events[i];
            const bool is_rejected = (opt_ce.ev.flags & WARP_EVENT_FLAG_GRAMMAR_MUTATED) != 0U &&
                                     (opt_ce.ev.flags & WARP_EVENT_FLAG_FORCED) == 0U;
            if (is_rejected) {
                ++verified_rejected_steps;
                EXPECT_EQ(opt_ce.ev.token_id, ora_ce.ev.token_id)
                    << "rejected stochastic token diverged from single-transform oracle at step "
                    << i;
                EXPECT_NEAR(opt_ce.ev.logprob, ora_ce.ev.logprob, 1e-4F)
                    << "rejected stochastic logprob diverged (double softcap/bias?) at step " << i;
                ASSERT_EQ(opt_ce.top_logprobs.size(), ora_ce.top_logprobs.size()) << "step " << i;
                for (size_t k = 0U; k < opt_ce.top_logprobs.size(); ++k) {
                    EXPECT_EQ(opt_ce.top_logprobs[k].token_id, ora_ce.top_logprobs[k].token_id)
                        << "top_logprobs[" << k << "] token_id mismatch at step " << i;
                    EXPECT_NEAR(opt_ce.top_logprobs[k].logprob, ora_ce.top_logprobs[k].logprob,
                                1e-4F)
                        << "top_logprobs[" << k << "] logprob mismatch at step " << i;
                    if (biased_allowed_ids.contains(opt_ce.top_logprobs[k].token_id)) {
                        saw_biased_allowed_in_rejected_top_lp = true;
                    }
                }
            }
            if (opt_ce.ev.token_id != ora_ce.ev.token_id) {
                break; // Unmasked-accepted stochastic step legitimately drew from unmasked CDF.
            }
        }
        EXPECT_GT(verified_rejected_steps, 0U)
            << "expected >= 1 rejected stochastic step matched against single-transform oracle";
        EXPECT_TRUE(saw_biased_allowed_in_rejected_top_lp)
            << "expected a +3.0F biased schema-allowed token inside rejected step top_logprobs";

        for (const GeneratedRun* run_ptr : {&opt_greedy, &opt_stoch}) {
            const GeneratedRun& run = *run_ptr;
            EXPECT_EQ(run.terminal_status, WARP_OK);
            EXPECT_FALSE(run.tokens.empty());

            bool saw_top_lp = false;
            for (const CapturedEvent& ce : run.events) {
                EXPECT_TRUE(std::isfinite(ce.ev.logprob));
                EXPECT_LE(ce.ev.logprob, 1e-3F);
                if (!ce.top_logprobs.empty()) {
                    saw_top_lp = true;
                    for (const warp_top_logprob_t& entry : ce.top_logprobs) {
                        EXPECT_GE(entry.token_id, 0);
                        EXPECT_TRUE(std::isfinite(entry.logprob));
                        EXPECT_LE(entry.logprob, 1e-3F);
                    }
                }
            }
            EXPECT_TRUE(saw_top_lp);

            const std::string text = ctx.decode_answer_stripping_eos(run.tokens);
            StrictJsonParser parser(text);
            const std::optional<JsonValue> parsed = parser.parse();
            ASSERT_TRUE(parsed.has_value()) << "invalid JSON output: " << text;
            ASSERT_TRUE(parsed->is_object());
            const auto& obj = parsed->as_object();
            ASSERT_EQ(obj.size(), 2U) << text;
            ASSERT_TRUE(obj.contains("code") && obj.at("code").is_int());
            EXPECT_GE(obj.at("code").as_int(), 100);
            EXPECT_LE(obj.at("code").as_int(), 999);
            ASSERT_TRUE(obj.contains("tag") && obj.at("tag").is_string());
            const std::string& tag = obj.at("tag").as_string();
            EXPECT_TRUE(tag == "ALPHA" || tag == "BETA") << tag;
        }

        ASSERT_EQ(warp_cache_clear(engine.get(), nullptr), WARP_OK);
        const warp_engine_metrics_t final_m = ctx.query_metrics(engine.get());
        EXPECT_EQ(final_m.staging_leases_live, 0ULL);
        EXPECT_EQ(final_m.output_slabs_live, 0ULL);
        EXPECT_EQ(final_m.kv_swa_live_blocks, 0ULL);
        EXPECT_EQ(final_m.kv_global_live_blocks, 0ULL);
    }
}

} // namespace
} // namespace warp
