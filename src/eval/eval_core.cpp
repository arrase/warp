#include "eval_core.hpp"

#include "warp/warp_format.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::eval {
namespace {

constexpr double kDefaultMaxPplRatio = 1.05;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

[[nodiscard]] std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1U);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1U);
    }
    return sv;
}

template <typename IntT>
[[nodiscard]] bool parse_integer(std::string_view text, IntT& out) noexcept {
    if (text.empty()) {
        return false;
    }
    IntT value = 0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = value;
    return true;
}

[[nodiscard]] bool parse_finite_double(std::string_view text, double& out) noexcept {
    if (text.empty()) {
        return false;
    }
    double value = 0.0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

[[nodiscard]] bool parse_finite_float(std::string_view text, float& out) noexcept {
    double value = 0.0;
    if (!parse_finite_double(text, value)) {
        return false;
    }
    const auto fval = static_cast<float>(value);
    if (!std::isfinite(fval)) {
        return false;
    }
    out = fval;
    return true;
}

[[nodiscard]] Result<std::vector<int>> parse_chunk_sizes_csv(std::string_view csv) {
    const std::string_view trimmed_all = trim_ascii(csv);
    if (trimmed_all.empty()) {
        return Result<std::vector<int>>::failure("--chunk-sizes requires at least one integer");
    }
    std::vector<int> out;
    size_t pos = 0U;
    while (pos <= trimmed_all.size()) {
        const size_t comma = trimmed_all.find(',', pos);
        const std::string_view item =
            trim_ascii(comma == std::string_view::npos ? trimmed_all.substr(pos)
                                                       : trimmed_all.substr(pos, comma - pos));
        int val = 0;
        if (!parse_integer(item, val) || val <= 0) {
            return Result<std::vector<int>>::failure(
                std::format("invalid positive chunk size '{}'", item));
        }
        out.push_back(val);
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }
    return Result<std::vector<int>>::success(std::move(out));
}

[[nodiscard]] bool next_value(std::span<const std::string_view> args, size_t& index,
                              std::string_view flag, std::string_view& value,
                              EvalCliParseResult& res) {
    if (index >= args.size() || args[index].empty()) {
        res.error = std::format("{} requires a value", flag);
        return false;
    }
    value = args[index];
    ++index;
    return true;
}

[[nodiscard]] bool apply_bool_flag(std::string_view arg, EvalCliOptions& opts) noexcept {
    if (arg == "--tied-bf16-lm-head") {
        opts.runtime.tied_bf16_lm_head = true;
        return true;
    }
    if (arg == "--prefix-cache") {
        opts.runtime.prefix_cache_override = true;
        return true;
    }
    if (arg == "--no-prefix-cache") {
        opts.runtime.prefix_cache_override = false;
        return true;
    }
    if (arg == "--no-cuda-graphs") {
        opts.runtime.no_cuda_graphs = true;
        return true;
    }
    if (arg == "--enable-thinking") {
        opts.reasoning.enable_thinking = true;
        return true;
    }
    if (arg == "--no-thinking") {
        opts.reasoning.enable_thinking = false;
        return true;
    }
    if (arg == "--prompt-opens-thought") {
        opts.reasoning.prompt_opens_thought = true;
        return true;
    }
    if (arg == "--json") {
        opts.json_output = true;
        return true;
    }
    return false;
}

[[nodiscard]] bool parse_core_value_flag(std::string_view arg,
                                         std::span<const std::string_view> args, size_t& index,
                                         EvalCliParseResult& res, bool& matched) {
    matched = true;
    std::string_view val;
    if (arg == "--file") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        res.options.warp_path = std::filesystem::path(val);
        return true;
    }
    if (arg == "--mode") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        const auto parsed = parse_eval_mode(val);
        if (!parsed.has_value()) {
            res.error = std::format("invalid --mode '{}'", val);
            res.show_usage = true;
            return false;
        }
        res.options.mode = *parsed;
        return true;
    }
    if (arg == "--golden") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        res.options.golden_dir = std::filesystem::path(val);
        return true;
    }
    if (arg == "--tokens") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        res.options.tokens_csv = std::string(val);
        return true;
    }
    if (arg == "--tokens-json") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        res.options.tokens_json_path = std::filesystem::path(val);
        return true;
    }
    if (arg == "--chunk-sizes") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        auto chunks = parse_chunk_sizes_csv(val);
        if (!chunks.ok()) {
            res.error = std::move(chunks.error);
            return false;
        }
        res.options.runtime.chunk_sizes = std::move(*chunks.value);
        return true;
    }
    matched = false;
    return true;
}

[[nodiscard]] bool parse_runtime_int_flag(std::string_view arg,
                                          std::span<const std::string_view> args, size_t& index,
                                          EvalCliParseResult& res, bool& matched) {
    matched = true;
    std::string_view val;
    if (arg == "--repeat") {
        int n = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, n) || n < 1) {
            res.error = "--repeat must be an integer >= 1";
            return false;
        }
        res.options.repeat = n;
        return true;
    }
    if (arg == "--lm-head-micro-batch") {
        int m = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, m) || m <= 0) {
            res.error = "--lm-head-micro-batch must be an integer > 0";
            return false;
        }
        res.options.runtime.lm_head_micro_batch = m;
        return true;
    }
    if (arg == "--max-tokens") {
        int32_t n = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, n) || n < 0) {
            res.error = "--max-tokens must be an integer >= 0";
            return false;
        }
        res.options.max_tokens = n;
        return true;
    }
    if (arg == "--max-context") {
        int n = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, n) || n <= 0) {
            res.error = "--max-context must be an integer > 0";
            return false;
        }
        res.options.runtime.max_context = n;
        return true;
    }
    if (arg == "--device") {
        int d = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, d) || d < 0) {
            res.error = "--device must be an integer >= 0";
            return false;
        }
        res.options.runtime.device_index = d;
        return true;
    }
    matched = false;
    return true;
}

[[nodiscard]] bool parse_gate_flag(std::string_view arg, std::span<const std::string_view> args,
                                   size_t& index, EvalCliParseResult& res, bool& matched) {
    matched = true;
    std::string_view val;
    if (arg == "--max-nats") {
        double v = 0.0;
        if (!next_value(args, index, arg, val, res) || !parse_finite_double(val, v) || v <= 0.0) {
            res.error = "--max-nats must be a finite number > 0";
            return false;
        }
        res.options.gates.max_nats = v;
        return true;
    }
    if (arg == "--max-ppl") {
        double v = 0.0;
        if (!next_value(args, index, arg, val, res) || !parse_finite_double(val, v) || v <= 0.0) {
            res.error = "--max-ppl must be a finite number > 0";
            return false;
        }
        res.options.gates.max_ppl = v;
        return true;
    }
    if (arg == "--max-ppl-ratio") {
        double v = 0.0;
        if (!next_value(args, index, arg, val, res) || !parse_finite_double(val, v) || v <= 0.0) {
            res.error = "--max-ppl-ratio must be a finite number > 0";
            return false;
        }
        res.options.gates.max_ppl_ratio = v;
        return true;
    }
    if (arg == "--near-tie-tol") {
        double v = 0.0;
        if (!next_value(args, index, arg, val, res) || !parse_finite_double(val, v) || v < 0.0) {
            res.error = "--near-tie-tol must be a finite number >= 0";
            return false;
        }
        res.options.gates.near_tie_tol = v;
        return true;
    }
    matched = false;
    return true;
}

[[nodiscard]] bool parse_sampling_flag(std::string_view arg, std::span<const std::string_view> args,
                                       size_t& index, EvalCliParseResult& res, bool& matched) {
    matched = true;
    std::string_view val;
    if (arg == "--temperature") {
        float v = 0.0F;
        if (!next_value(args, index, arg, val, res) || !parse_finite_float(val, v) || v < 0.0F) {
            res.error = "--temperature must be a finite number >= 0";
            return false;
        }
        res.options.sampling.temperature = v;
        return true;
    }
    if (arg == "--top-k") {
        int32_t v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--top-k must be an integer >= 0";
            return false;
        }
        res.options.sampling.top_k = v;
        return true;
    }
    if (arg == "--top-p") {
        float v = 0.0F;
        if (!next_value(args, index, arg, val, res) || !parse_finite_float(val, v) || v <= 0.0F ||
            v > 1.0F) {
            res.error = "--top-p must be in (0, 1]";
            return false;
        }
        res.options.sampling.top_p = v;
        return true;
    }
    if (arg == "--min-p") {
        float v = 0.0F;
        if (!next_value(args, index, arg, val, res) || !parse_finite_float(val, v) || v < 0.0F ||
            v > 1.0F) {
            res.error = "--min-p must be in [0, 1]";
            return false;
        }
        res.options.sampling.min_p = v;
        return true;
    }
    if (arg == "--seed") {
        uint64_t v = 0ULL;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v)) {
            res.error = "--seed must be an unsigned integer";
            return false;
        }
        res.options.sampling.seed = v;
        return true;
    }
    if (arg == "--top-logprobs") {
        uint32_t v = 0U;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) ||
            v > warp::sampling::kMaxTopLogprobs) {
            res.error =
                std::format("--top-logprobs must be in [0, {}]", warp::sampling::kMaxTopLogprobs);
            return false;
        }
        res.options.sampling.top_logprobs = v;
        return true;
    }
    matched = false;
    return true;
}

[[nodiscard]] bool parse_reasoning_flag(std::string_view arg,
                                        std::span<const std::string_view> args, size_t& index,
                                        EvalCliParseResult& res, bool& matched) {
    matched = true;
    std::string_view val;
    if (arg == "--reasoning-effort") {
        if (!next_value(args, index, arg, val, res)) {
            return false;
        }
        const auto effort = parse_reasoning_effort(val);
        if (!effort.has_value()) {
            res.error = std::format("invalid --reasoning-effort '{}'", val);
            return false;
        }
        res.options.reasoning.reasoning_effort = *effort;
        return true;
    }
    if (arg == "--reasoning-budget") {
        int32_t v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--reasoning-budget must be an integer >= 0";
            return false;
        }
        res.options.reasoning.reasoning_budget_tokens = v;
        return true;
    }
    if (arg == "--answer-room") {
        int32_t v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--answer-room must be an integer >= 0";
            return false;
        }
        res.options.reasoning.answer_room = v;
        return true;
    }
    if (arg == "--soft-stop") {
        int32_t v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--soft-stop must be an integer >= 0";
            return false;
        }
        res.options.reasoning.soft_stop_tokens = v;
        return true;
    }
    if (arg == "--thinking-loop-tokens") {
        int32_t v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--thinking-loop-tokens must be an integer >= 0";
            return false;
        }
        res.options.reasoning.thinking_loop_tokens = v;
        return true;
    }
    if (arg == "--answer-now-at") {
        int v = 0;
        if (!next_value(args, index, arg, val, res) || !parse_integer(val, v) || v < 0) {
            res.error = "--answer-now-at must be an integer >= 0";
            return false;
        }
        res.options.answer_now_at = v;
        return true;
    }
    matched = false;
    return true;
}

[[nodiscard]] bool parse_value_flag(std::string_view arg, std::span<const std::string_view> args,
                                    size_t& index, EvalCliParseResult& res) {
    using ValueFlagParser = bool (*)(std::string_view, std::span<const std::string_view>, size_t&,
                                     EvalCliParseResult&, bool&);
    constexpr std::array kParsers{
        &parse_core_value_flag, &parse_runtime_int_flag, &parse_gate_flag,
        &parse_sampling_flag,   &parse_reasoning_flag,
    };
    for (const ValueFlagParser parser : kParsers) {
        bool matched = false;
        if (!parser(arg, args, index, res, matched)) {
            return false;
        }
        if (matched) {
            return true;
        }
    }
    res.error = std::format("unknown argument '{}'", arg);
    res.show_usage = true;
    return false;
}

void validate_eval_cli_options(EvalCliParseResult& res) {
    if (res.options.warp_path.empty()) {
        res.error = "--file <path.warp> is required";
        res.show_usage = true;
        return;
    }
    if ((res.options.mode == EvalMode::ForcedScore ||
         res.options.mode == EvalMode::DistributionAgreement) &&
        res.options.golden_dir.empty()) {
        res.error = std::format("--golden <dir> is required for --mode {}",
                                eval_mode_name(res.options.mode));
        res.show_usage = true;
        return;
    }
    if (res.options.tokens_csv.empty() && res.options.tokens_json_path.empty() &&
        res.options.golden_dir.empty()) {
        res.error = "one of --tokens, --tokens-json, or --golden is required";
        res.show_usage = true;
        return;
    }
    if (res.options.gates.max_ppl_ratio.has_value() && res.options.golden_dir.empty()) {
        res.error = "--max-ppl-ratio requires --golden <dir>";
    }
}

[[nodiscard]] Result<std::vector<int32_t>> parse_json_token_array(const nlohmann::json& arr) {
    if (!arr.is_array() || arr.empty()) {
        return Result<std::vector<int32_t>>::failure("token JSON must contain a non-empty array");
    }
    std::vector<int32_t> tokens;
    tokens.reserve(arr.size());
    for (size_t i = 0U; i < arr.size(); ++i) {
        const nlohmann::json& item = arr[i];
        if (item.is_boolean() || !item.is_number_integer()) {
            return Result<std::vector<int32_t>>::failure(
                std::format("token JSON entry at index {} is not an integer", i));
        }
        const auto raw = item.get<int64_t>();
        if (raw < 0 || raw > std::numeric_limits<int32_t>::max()) {
            return Result<std::vector<int32_t>>::failure(
                std::format("token JSON entry {} at index {} is out of int32 range", raw, i));
        }
        tokens.push_back(static_cast<int32_t>(raw));
    }
    return Result<std::vector<int32_t>>::success(std::move(tokens));
}

[[nodiscard]] Result<std::vector<int32_t>> load_tokens_with_pkg(const EvalCliOptions& opts,
                                                                const GoldenPackage* opened_pkg) {
    Result<std::vector<int32_t>> tok_res =
        Result<std::vector<int32_t>>::failure("no input tokens provided");
    if (!opts.tokens_csv.empty()) {
        tok_res = parse_tokens_csv(opts.tokens_csv);
    } else if (!opts.tokens_json_path.empty()) {
        tok_res = load_tokens_json(opts.tokens_json_path);
    } else if (opened_pkg != nullptr) {
        tok_res = opened_pkg->read_i32("prompt_token_ids");
    } else if (!opts.golden_dir.empty()) {
        auto pkg = GoldenPackage::open(opts.golden_dir);
        if (!pkg.ok()) {
            return Result<std::vector<int32_t>>::failure(std::move(pkg.error));
        }
        tok_res = pkg.value->read_i32("prompt_token_ids");
    }

    if (!tok_res.ok()) {
        return tok_res;
    }
    if (tok_res.value->empty()) {
        return Result<std::vector<int32_t>>::failure("input token sequence must be non-empty");
    }
    for (size_t i = 0U; i < tok_res.value->size(); ++i) {
        if ((*tok_res.value)[i] < 0) {
            return Result<std::vector<int32_t>>::failure(
                std::format("negative token ID {} at index {}", (*tok_res.value)[i], i));
        }
    }
    if (opts.mode != EvalMode::Generate && tok_res.value->size() < 2U) {
        return Result<std::vector<int32_t>>::failure(
            "scoring modes require at least 2 input tokens");
    }
    return tok_res;
}

[[nodiscard]] Result<bool> check_i32_equal(std::span<const int32_t> a, std::span<const int32_t> b,
                                           std::string_view label, int pass_idx) {
    if (a.size() != b.size()) {
        return Result<bool>::failure(std::format("repeat pass {} {} size mismatch: {} vs {}",
                                                 pass_idx, label, a.size(), b.size()));
    }
    for (size_t i = 0U; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return Result<bool>::failure(
                std::format("repeat pass {} {} mismatch at index {}: pass0={} vs pass{}={}",
                            pass_idx, label, i, a[i], pass_idx, b[i]));
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> check_f32_bit_equal(std::span<const float> a, std::span<const float> b,
                                               std::string_view label, int pass_idx) {
    if (a.size() != b.size()) {
        return Result<bool>::failure(std::format("repeat pass {} {} size mismatch: {} vs {}",
                                                 pass_idx, label, a.size(), b.size()));
    }
    for (size_t i = 0U; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return Result<bool>::failure(
                std::format("repeat pass {} {} contains NaN at index {}", pass_idx, label, i));
        }
        const auto a_bits = std::bit_cast<uint32_t>(a[i]);
        const auto b_bits = std::bit_cast<uint32_t>(b[i]);
        if (a_bits != b_bits) {
            return Result<bool>::failure(std::format(
                "repeat pass {} {} bit mismatch at index {}: pass0={:.9g} (0x{:08x}) vs "
                "pass{}={:.9g} (0x{:08x})",
                pass_idx, label, i, a[i], a_bits, pass_idx, b[i], b_bits));
        }
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Result<bool> check_f64_bit_equal(std::span<const double> a, std::span<const double> b,
                                               std::string_view label, int pass_idx) {
    if (a.size() != b.size()) {
        return Result<bool>::failure(std::format("repeat pass {} {} size mismatch: {} vs {}",
                                                 pass_idx, label, a.size(), b.size()));
    }
    for (size_t i = 0U; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return Result<bool>::failure(
                std::format("repeat pass {} {} contains NaN at index {}", pass_idx, label, i));
        }
        const auto a_bits = std::bit_cast<uint64_t>(a[i]);
        const auto b_bits = std::bit_cast<uint64_t>(b[i]);
        if (a_bits != b_bits) {
            return Result<bool>::failure(std::format(
                "repeat pass {} {} bit mismatch at index {}: pass0={:.17g} (0x{:016x}) vs "
                "pass{}={:.17g} (0x{:016x})",
                pass_idx, label, i, a[i], a_bits, pass_idx, b[i], b_bits));
        }
    }
    return Result<bool>::success(true);
}

void populate_telemetry(EvalRunSummary& summary, const warp::scheduler::PipeAEngineFacade& engine) {
    summary.metrics = engine.metrics();
    summary.vram_weights_bytes = (summary.metrics.vram_weights_bytes > 0ULL)
                                     ? summary.metrics.vram_weights_bytes
                                     : engine.model_info().vram_weights_bytes;
    summary.graph_hits_pct = (summary.metrics.decode_steps > 0ULL)
                                 ? (100.0 * static_cast<double>(summary.metrics.graph_launches) /
                                    static_cast<double>(summary.metrics.decode_steps))
                                 : 0.0;
}

struct GeneratePassOutput {
    std::vector<int32_t> tokens;
    std::vector<float> logprobs;
    std::vector<warp::sampling::ReasoningPhase> phases;
    size_t forced_count = 0U;
    bool answer_now_triggered = false;
};

void record_generate_event(const warp::scheduler::StepEvent& ev, GeneratePassOutput& out,
                           std::string& event_err) {
    if (!event_err.empty()) {
        return;
    }
    if (ev.status != WARP_OK) {
        event_err =
            std::format("generation step event failed with status {}", static_cast<int>(ev.status));
        return;
    }
    if (!std::isfinite(ev.logprob)) {
        event_err = std::format("non-finite logprob emitted at token index {}", out.tokens.size());
        return;
    }
    out.tokens.push_back(ev.token_id);
    out.logprobs.push_back(ev.logprob);
    out.phases.push_back(ev.phase);
    if (ev.is_forced) {
        ++out.forced_count;
    }
}

[[nodiscard]] std::string maybe_trigger_answer_now(uint64_t req_id, int answer_now_at,
                                                   bool finished,
                                                   warp::scheduler::PipeAEngineFacade& engine,
                                                   GeneratePassOutput& out) {
    if (out.answer_now_triggered || finished || !std::cmp_equal(out.tokens.size(), answer_now_at)) {
        return {};
    }
    if (const warp_status_t st = engine.answer_now(req_id); st != WARP_OK) {
        return std::format("engine.answer_now failed with status {}", static_cast<int>(st));
    }
    out.answer_now_triggered = true;
    return {};
}

[[nodiscard]] std::string step_generate_until_answer_now(uint64_t req_id, int answer_now_at,
                                                         size_t prompt_len,
                                                         warp::scheduler::PipeAEngineFacade& engine,
                                                         GeneratePassOutput& out) {
    std::string event_err;
    bool finished = false;
    size_t silent_steps = 0U;
    while (!finished) {
        bool got_any = false;
        auto on_step = [&got_any, &finished, &out,
                        &event_err](const warp::scheduler::StepEvent& ev) {
            got_any = true;
            finished = finished || ev.is_finished;
            record_generate_event(ev, out, event_err);
        };
        if (const warp_status_t st = engine.step(on_step); st != WARP_OK) {
            return std::format("engine.step failed with status {}", static_cast<int>(st));
        }
        if (!event_err.empty()) {
            return event_err;
        }
        if (std::string err =
                maybe_trigger_answer_now(req_id, answer_now_at, finished, engine, out);
            !err.empty()) {
            return err;
        }
        if (got_any) {
            silent_steps = 0U;
        } else {
            ++silent_steps;
            finished = !out.tokens.empty() || silent_steps > prompt_len;
        }
    }
    return {};
}

[[nodiscard]] Result<GeneratePassOutput>
execute_generate_pass(const EvalCliOptions& opts, const std::vector<int32_t>& prompt,
                      uint64_t req_id, warp::scheduler::PipeAEngineFacade& engine) {
    warp::scheduler::GenerationRequest req{};
    req.request_id = req_id;
    req.prompt_tokens = prompt;
    req.max_new_tokens = opts.max_tokens;
    req.sampling = opts.sampling;
    req.reasoning = opts.reasoning;

    if (const warp_status_t st = engine.submit(req); st != WARP_OK) {
        return Result<GeneratePassOutput>::failure(
            std::format("engine.submit failed with status {}", static_cast<int>(st)));
    }

    GeneratePassOutput out;
    if (opts.max_tokens != 0 && opts.answer_now_at > 0) {
        if (std::string err = step_generate_until_answer_now(req_id, opts.answer_now_at,
                                                             prompt.size(), engine, out);
            !err.empty()) {
            return Result<GeneratePassOutput>::failure(std::move(err));
        }
        return Result<GeneratePassOutput>::success(std::move(out));
    }

    if (opts.max_tokens != 0 && opts.answer_now_at == 0) {
        if (const warp_status_t st = engine.answer_now(req_id); st != WARP_OK) {
            return Result<GeneratePassOutput>::failure(
                std::format("engine.answer_now failed with status {}", static_cast<int>(st)));
        }
        out.answer_now_triggered = true;
    }

    std::string event_err;
    auto handle_event = [&out, &event_err](const warp::scheduler::StepEvent& ev) {
        record_generate_event(ev, out, event_err);
    };
    if (const warp_status_t st = engine.run_until_idle(handle_event); st != WARP_OK) {
        return Result<GeneratePassOutput>::failure(
            std::format("engine.run_until_idle failed with status {}", static_cast<int>(st)));
    }
    if (!event_err.empty()) {
        return Result<GeneratePassOutput>::failure(std::move(event_err));
    }
    return Result<GeneratePassOutput>::success(std::move(out));
}

[[nodiscard]] std::string
validate_scoring_pass_result(const warp::scheduler::ForcedScoreResult& res, size_t token_count,
                             bool use_prefix_cache, int pass) {
    if (res.target_logprobs.empty() || res.argmax_ids.size() != res.target_logprobs.size()) {
        return std::format(
            "score_forced pass {} returned invalid target_logprobs/argmax_ids sizes ({}/{})", pass,
            res.target_logprobs.size(), res.argmax_ids.size());
    }
    if ((!use_prefix_cache || res.prefix_hit_tokens == 0ULL) &&
        res.target_logprobs.size() != (token_count - 1U)) {
        return std::format("score_forced pass {} target_logprobs count {} != expected {}", pass,
                           res.target_logprobs.size(), token_count - 1U);
    }
    return {};
}

[[nodiscard]] std::string
verify_scoring_repeat_match(const warp::scheduler::ForcedScoreResult& first_res,
                            const warp::scheduler::ForcedScoreResult& res, bool capture_full_logits,
                            int pass) {
    if (auto lp_eq = check_f64_bit_equal(first_res.target_logprobs, res.target_logprobs,
                                         "target_logprobs", pass);
        !lp_eq.ok()) {
        return std::move(lp_eq.error);
    }
    if (auto am_eq = check_i32_equal(first_res.argmax_ids, res.argmax_ids, "argmax_ids", pass);
        !am_eq.ok()) {
        return std::move(am_eq.error);
    }
    if (!capture_full_logits) {
        return {};
    }
    if (auto fl_eq =
            check_f32_bit_equal(first_res.full_logits, res.full_logits, "full_logits", pass);
        !fl_eq.ok()) {
        return std::move(fl_eq.error);
    }
    return {};
}

[[nodiscard]] bool
execute_scoring_passes(const EvalCliOptions& opts, const std::vector<int32_t>& tokens,
                       bool capture_full_logits, warp::scheduler::PipeAEngineFacade& engine,
                       EvalRunSummary& summary, warp::scheduler::ForcedScoreResult& first_res) {
    if (opts.repeat < 1 || opts.runtime.chunk_sizes.empty() ||
        opts.runtime.lm_head_micro_batch <= 0) {
        summary.error = "invalid repeat, chunk_sizes, or lm_head_micro_batch configuration";
        return false;
    }

    const bool use_prefix_cache = opts.effective_prefix_cache();
    for (int pass = 0; pass < opts.repeat; ++pass) {
        if (pass > 0) {
            if (const warp_status_t st = engine.clear_cache(); st != WARP_OK) {
                summary.error =
                    std::format("engine.clear_cache failed with status {}", static_cast<int>(st));
                return false;
            }
        }

        const int chunk_size =
            opts.runtime.chunk_sizes[static_cast<size_t>(pass) % opts.runtime.chunk_sizes.size()];
        if (chunk_size <= 0) {
            summary.error = std::format("invalid chunk_size {} for pass {}", chunk_size, pass);
            return false;
        }

        warp::scheduler::ForcedScoreRequest req{};
        req.token_ids = tokens;
        req.chunk_size = chunk_size;
        req.lm_head_micro_batch = opts.runtime.lm_head_micro_batch;
        req.capture_full_logits = capture_full_logits;
        req.use_prefix_cache = use_prefix_cache;

        warp::scheduler::ForcedScoreResult res{};
        if (const warp_status_t st = engine.score_forced(req, res); st != WARP_OK) {
            summary.error = std::format("engine.score_forced failed on pass {} with status {}",
                                        pass, static_cast<int>(st));
            return false;
        }

        if (std::string err =
                validate_scoring_pass_result(res, tokens.size(), use_prefix_cache, pass);
            !err.empty()) {
            summary.error = std::move(err);
            return false;
        }

        summary.passes_executed = pass + 1;
        if (pass == 0) {
            first_res = std::move(res);
        } else if (std::string err =
                       verify_scoring_repeat_match(first_res, res, capture_full_logits, pass);
                   !err.empty()) {
            summary.repeat_matched = false;
            summary.error = std::move(err);
            return false;
        }
    }
    return true;
}

[[nodiscard]] EvalRunSummary run_generate_eval(const EvalCliOptions& opts,
                                               warp::scheduler::PipeAEngineFacade& engine,
                                               const WarpVocabTable* vocab) {
    EvalRunSummary summary{};
    summary.mode = EvalMode::Generate;

    if (opts.repeat < 1 || opts.max_tokens < 0) {
        summary.error = "invalid repeat or max_tokens configuration";
        populate_telemetry(summary, engine);
        return summary;
    }

    auto tok_res = load_tokens_with_pkg(opts, nullptr);
    if (!tok_res.ok()) {
        summary.error = std::move(tok_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    const std::vector<int32_t>& prompt = *tok_res.value;
    summary.prompt_token_count = prompt.size();

    for (int pass = 0; pass < opts.repeat; ++pass) {
        if (pass > 0) {
            if (const warp_status_t st = engine.clear_cache(); st != WARP_OK) {
                summary.error =
                    std::format("engine.clear_cache failed with status {}", static_cast<int>(st));
                populate_telemetry(summary, engine);
                return summary;
            }
        }

        auto pass_res =
            execute_generate_pass(opts, prompt, static_cast<uint64_t>(pass) + 1ULL, engine);
        if (!pass_res.ok()) {
            summary.error = std::move(pass_res.error);
            populate_telemetry(summary, engine);
            return summary;
        }
        summary.passes_executed = pass + 1;

        if (pass == 0) {
            summary.generated_tokens = std::move(pass_res.value->tokens);
            summary.generated_logprobs = std::move(pass_res.value->logprobs);
            summary.generated_phases = std::move(pass_res.value->phases);
            summary.forced_token_count = pass_res.value->forced_count;
            summary.answer_now_triggered = pass_res.value->answer_now_triggered;
            continue;
        }

        if (auto tok_eq = check_i32_equal(summary.generated_tokens, pass_res.value->tokens,
                                          "generated_tokens", pass);
            !tok_eq.ok()) {
            summary.repeat_matched = false;
            summary.error = std::move(tok_eq.error);
            populate_telemetry(summary, engine);
            return summary;
        }
        if (auto lp_eq = check_f32_bit_equal(summary.generated_logprobs, pass_res.value->logprobs,
                                             "generated_logprobs", pass);
            !lp_eq.ok()) {
            summary.repeat_matched = false;
            summary.error = std::move(lp_eq.error);
            populate_telemetry(summary, engine);
            return summary;
        }
    }

    if (vocab != nullptr) {
        summary.decoded_text = vocab->decode_tokens(summary.generated_tokens);
    }
    summary.passed = true;
    populate_telemetry(summary, engine);
    return summary;
}

[[nodiscard]] Result<std::optional<double>> load_optional_ref_ppl(const GoldenPackage& pkg) {
    if (pkg.find_tensor("ref_metrics") != nullptr) {
        auto rm = pkg.read_f64("ref_metrics");
        if (!rm.ok()) {
            return Result<std::optional<double>>::failure(std::move(rm.error));
        }
        if (rm.value->size() < 2U || !std::isfinite((*rm.value)[1]) || (*rm.value)[1] <= 0.0) {
            return Result<std::optional<double>>::failure(
                "golden ref_metrics[1] (ref_ppl) is missing or non-positive");
        }
        return Result<std::optional<double>>::success((*rm.value)[1]);
    }
    if (pkg.find_tensor("ref_target_logprobs") != nullptr) {
        auto lp = pkg.read_f64("ref_target_logprobs");
        if (!lp.ok()) {
            return Result<std::optional<double>>::failure(std::move(lp.error));
        }
        auto ppl = ppl_from_logprobs(*lp.value);
        if (!ppl.ok()) {
            return Result<std::optional<double>>::failure(std::move(ppl.error));
        }
        return Result<std::optional<double>>::success(ppl.value);
    }
    return Result<std::optional<double>>::success(std::nullopt);
}

[[nodiscard]] EvalRunSummary run_ppl_gate_eval(const EvalCliOptions& opts,
                                               warp::scheduler::PipeAEngineFacade& engine) {
    EvalRunSummary summary{};
    summary.mode = EvalMode::PplGate;

    std::optional<GoldenPackage> pkg;
    std::optional<double> ref_ppl;
    if (!opts.golden_dir.empty()) {
        auto pkg_res = GoldenPackage::open(opts.golden_dir);
        if (!pkg_res.ok()) {
            summary.error = std::move(pkg_res.error);
            populate_telemetry(summary, engine);
            return summary;
        }
        pkg = std::move(*pkg_res.value);
        auto rp = load_optional_ref_ppl(*pkg);
        if (!rp.ok()) {
            summary.error = std::move(rp.error);
            populate_telemetry(summary, engine);
            return summary;
        }
        ref_ppl = *rp.value;
    }

    if (opts.gates.max_ppl_ratio.has_value() && !ref_ppl.has_value()) {
        summary.error = "--max-ppl-ratio requires --golden with ref_metrics or ref_target_logprobs";
        populate_telemetry(summary, engine);
        return summary;
    }

    auto tok_res = load_tokens_with_pkg(opts, pkg.has_value() ? &(*pkg) : nullptr);
    if (!tok_res.ok()) {
        summary.error = std::move(tok_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    summary.prompt_token_count = tok_res.value->size();
    summary.ref_ppl = ref_ppl;

    if (ref_ppl.has_value() && !opts.runtime.prefix_cache_override.value_or(false)) {
        if (const warp_status_t st = engine.clear_cache(); st != WARP_OK) {
            summary.error =
                std::format("engine.clear_cache failed with status {}", static_cast<int>(st));
            populate_telemetry(summary, engine);
            return summary;
        }
    }

    warp::scheduler::ForcedScoreResult first_res{};
    if (!execute_scoring_passes(opts, *tok_res.value, /*capture_full_logits=*/false, engine,
                                summary, first_res)) {
        populate_telemetry(summary, engine);
        return summary;
    }

    if (ref_ppl.has_value() && first_res.prefix_hit_tokens > 0ULL) {
        summary.error = "ppl-gate against golden ref_ppl requires full-sequence cold scoring "
                        "(prefix cache hit)";
        populate_telemetry(summary, engine);
        return summary;
    }

    const Result<double> got_ppl = ppl_from_logprobs(first_res.target_logprobs);
    if (!got_ppl.ok()) {
        summary.error = got_ppl.error;
        populate_telemetry(summary, engine);
        return summary;
    }
    summary.got_ppl = got_ppl.value;

    if (opts.gates.max_ppl.has_value() && *summary.got_ppl > *opts.gates.max_ppl) {
        summary.error = std::format("ppl-gate failed: got_ppl {:.6f} > max_ppl {:.6f}",
                                    *summary.got_ppl, *opts.gates.max_ppl);
        populate_telemetry(summary, engine);
        return summary;
    }

    if (ref_ppl.has_value()) {
        const double ratio_limit = opts.gates.max_ppl_ratio.value_or(kDefaultMaxPplRatio);
        const double ratio = *summary.got_ppl / *ref_ppl;
        if (!std::isfinite(ratio) || ratio > ratio_limit) {
            summary.error = std::format(
                "ppl-gate failed: got_ppl/ref_ppl {:.6f} ({:.6f}/{:.6f}) > max_ppl_ratio {:.6f}",
                ratio, *summary.got_ppl, *ref_ppl, ratio_limit);
            populate_telemetry(summary, engine);
            return summary;
        }
    }

    summary.passed = summary.repeat_matched;
    populate_telemetry(summary, engine);
    return summary;
}

[[nodiscard]] EvalRunSummary run_forced_score_eval(const EvalCliOptions& opts,
                                                   warp::scheduler::PipeAEngineFacade& engine) {
    EvalRunSummary summary{};
    summary.mode = EvalMode::ForcedScore;

    if (opts.golden_dir.empty()) {
        summary.error = "forced-score mode requires --golden <dir>";
        populate_telemetry(summary, engine);
        return summary;
    }

    auto pkg_res = GoldenPackage::open(opts.golden_dir);
    if (!pkg_res.ok()) {
        summary.error = std::move(pkg_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    const GoldenPackage& pkg = *pkg_res.value;

    auto ref_lp_res = pkg.read_f64("ref_target_logprobs");
    if (!ref_lp_res.ok()) {
        summary.error = std::move(ref_lp_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    const std::vector<double>& ref_lp = *ref_lp_res.value;

    auto tok_res = load_tokens_with_pkg(opts, &pkg);
    if (!tok_res.ok()) {
        summary.error = std::move(tok_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    const std::vector<int32_t>& tokens = *tok_res.value;
    summary.prompt_token_count = tokens.size();

    if (ref_lp.size() != (tokens.size() - 1U)) {
        summary.error =
            std::format("ref_target_logprobs length {} does not match token_count - 1 ({})",
                        ref_lp.size(), tokens.size() - 1U);
        populate_telemetry(summary, engine);
        return summary;
    }

    warp::scheduler::ForcedScoreResult first_res{};
    if (!execute_scoring_passes(opts, tokens, /*capture_full_logits=*/false, engine, summary,
                                first_res)) {
        populate_telemetry(summary, engine);
        return summary;
    }

    std::span<const double> ref_span(ref_lp);
    if (first_res.prefix_hit_tokens > 0ULL &&
        (first_res.prefix_hit_tokens + first_res.target_logprobs.size()) == ref_lp.size()) {
        ref_span = ref_span.subspan(static_cast<size_t>(first_res.prefix_hit_tokens));
    }

    const ForcedScoreReport report =
        forced_score_agreement(ref_span, first_res.target_logprobs, opts.gates.max_nats);
    summary.forced_score = report;
    summary.ref_ppl = report.ref_ppl;
    summary.got_ppl = report.got_ppl;
    summary.passed = report.passed && summary.repeat_matched;
    if (!summary.passed && summary.error.empty()) {
        summary.error = report.error;
    }
    populate_telemetry(summary, engine);
    return summary;
}

struct DistributionGoldenInputs {
    std::vector<int32_t> tokens;
    std::vector<float> ref_logits;
    uint64_t rows = 0ULL;
    uint64_t vocab = 0ULL;
};

[[nodiscard]] Result<DistributionGoldenInputs>
load_distribution_golden_inputs(const EvalCliOptions& opts, int32_t model_vocab) {
    if (opts.golden_dir.empty()) {
        return Result<DistributionGoldenInputs>::failure(
            "distribution-agreement mode requires --golden <dir>");
    }

    auto pkg_res = GoldenPackage::open(opts.golden_dir);
    if (!pkg_res.ok()) {
        return Result<DistributionGoldenInputs>::failure(std::move(pkg_res.error));
    }
    const GoldenPackage& pkg = *pkg_res.value;

    const GoldenTensorEntry* entry = pkg.find_tensor("lm_head_logits");
    if (entry == nullptr) {
        return Result<DistributionGoldenInputs>::failure(
            "golden package missing required tensor 'lm_head_logits'");
    }
    if (entry->shape.size() != 2U || entry->shape[0] == 0ULL || entry->shape[1] == 0ULL) {
        return Result<DistributionGoldenInputs>::failure(
            "golden 'lm_head_logits' must have 2D shape [R, V] with R > 0 and V > 0");
    }

    DistributionGoldenInputs out;
    out.rows = entry->shape[0];
    out.vocab = entry->shape[1];
    if (model_vocab > 0 && std::cmp_not_equal(model_vocab, out.vocab)) {
        return Result<DistributionGoldenInputs>::failure(
            std::format("vocab size mismatch: golden lm_head_logits V={} vs model V={}", out.vocab,
                        model_vocab));
    }

    auto ref_logits_res = pkg.read_f32("lm_head_logits");
    if (!ref_logits_res.ok()) {
        return Result<DistributionGoldenInputs>::failure(std::move(ref_logits_res.error));
    }
    out.ref_logits = std::move(*ref_logits_res.value);

    auto tok_res = load_tokens_with_pkg(opts, &pkg);
    if (!tok_res.ok()) {
        return Result<DistributionGoldenInputs>::failure(std::move(tok_res.error));
    }
    out.tokens = std::move(*tok_res.value);
    return Result<DistributionGoldenInputs>::success(std::move(out));
}

[[nodiscard]] EvalRunSummary
run_distribution_agreement_eval(const EvalCliOptions& opts,
                                warp::scheduler::PipeAEngineFacade& engine) {
    EvalRunSummary summary{};
    summary.mode = EvalMode::DistributionAgreement;

    auto inputs_res = load_distribution_golden_inputs(opts, engine.model_info().vocab_size);
    if (!inputs_res.ok()) {
        summary.error = std::move(inputs_res.error);
        populate_telemetry(summary, engine);
        return summary;
    }
    const DistributionGoldenInputs& inputs = *inputs_res.value;
    summary.prompt_token_count = inputs.tokens.size();

    if (inputs.tokens.size() < inputs.rows) {
        summary.error = std::format("prompt token count {} < golden lm_head_logits rows {}",
                                    inputs.tokens.size(), inputs.rows);
        populate_telemetry(summary, engine);
        return summary;
    }

    warp::scheduler::ForcedScoreResult first_res{};
    if (!execute_scoring_passes(opts, inputs.tokens, /*capture_full_logits=*/true, engine, summary,
                                first_res)) {
        populate_telemetry(summary, engine);
        return summary;
    }

    const auto vocab = static_cast<size_t>(inputs.vocab);
    if ((first_res.full_logits.size() % vocab) != 0U) {
        summary.error = std::format("full_logits size {} is not a multiple of vocab {}",
                                    first_res.full_logits.size(), inputs.vocab);
        populate_telemetry(summary, engine);
        return summary;
    }
    const size_t got_rows = first_res.full_logits.size() / vocab;
    if (got_rows < inputs.rows) {
        summary.error = std::format("captured full_logits rows {} < golden lm_head_logits rows {}",
                                    got_rows, inputs.rows);
        populate_telemetry(summary, engine);
        return summary;
    }

    if (const Result<double> got_ppl = ppl_from_logprobs(first_res.target_logprobs); got_ppl.ok()) {
        summary.got_ppl = got_ppl.value;
    } else {
        summary.error = got_ppl.error;
        populate_telemetry(summary, engine);
        return summary;
    }

    // Golden packages may record only the trailing R rows of a longer prompt; align to the tail.
    const size_t tail_off = (got_rows - static_cast<size_t>(inputs.rows)) * vocab;
    const std::span<const float> got_tail(first_res.full_logits.data() + tail_off,
                                          static_cast<size_t>(inputs.rows) * vocab);

    const DistributionAgreementReport dist = distribution_agreement(
        inputs.ref_logits, got_tail, static_cast<int64_t>(inputs.rows),
        static_cast<int64_t>(inputs.vocab), opts.gates.max_nats, opts.gates.near_tie_tol);
    summary.distribution = dist;
    summary.passed = dist.passed && summary.repeat_matched;
    if (!summary.passed && summary.error.empty()) {
        summary.error = dist.error;
    }
    populate_telemetry(summary, engine);
    return summary;
}

} // namespace

std::string_view eval_mode_name(EvalMode mode) noexcept {
    using enum EvalMode;
    switch (mode) {
    case Generate:
        return "generate";
    case PplGate:
        return "ppl-gate";
    case ForcedScore:
        return "forced-score";
    case DistributionAgreement:
        return "distribution-agreement";
    }
    return "unknown";
}

std::optional<EvalMode> parse_eval_mode(std::string_view text) noexcept {
    using enum EvalMode;
    if (text == "generate") {
        return Generate;
    }
    if (text == "ppl-gate") {
        return PplGate;
    }
    if (text == "forced-score") {
        return ForcedScore;
    }
    if (text == "distribution-agreement") {
        return DistributionAgreement;
    }
    return std::nullopt;
}

std::string_view reasoning_effort_name(warp::sampling::ReasoningEffort effort) noexcept {
    using enum warp::sampling::ReasoningEffort;
    switch (effort) {
    case Default:
        return "default";
    case Low:
        return "low";
    case Medium:
        return "medium";
    case High:
        return "high";
    }
    return "default";
}

std::optional<warp::sampling::ReasoningEffort>
parse_reasoning_effort(std::string_view text) noexcept {
    using enum warp::sampling::ReasoningEffort;
    if (text == "default") {
        return Default;
    }
    if (text == "low") {
        return Low;
    }
    if (text == "medium") {
        return Medium;
    }
    if (text == "high") {
        return High;
    }
    return std::nullopt;
}

std::string_view eval_cli_usage() noexcept {
    return "Usage:\n"
           "  warp-eval --file <model.warp> [options]\n"
           "\n"
           "Core Options:\n"
           "  --file <path.warp>             Path to .warp model container (required)\n"
           "  --mode <mode>                  generate | ppl-gate | forced-score |\n"
           "                                 distribution-agreement (default: generate)\n"
           "  --golden <dir>                 Golden package directory (required for\n"
           "                                 forced-score & distribution-agreement)\n"
           "  --tokens <csv>                 Comma-separated input token IDs\n"
           "  --tokens-json <path.json>      JSON array or {\"token_ids\": [...]} file\n"
           "  --repeat <N>                   Passes to run with bit-exact check (default: 1)\n"
           "  --chunk-sizes <csv>            Per-pass prefill chunk sizes (default: 512)\n"
           "  --lm-head-micro-batch <M>      Scoring lm_head micro-batch rows (default: 64)\n"
           "  --max-tokens <N>               Max new tokens for generate (default: 128)\n"
           "  --max-context <N>              Max sequence context length (default: 32768)\n"
           "  --device <idx>                 CUDA device index (default: 0)\n"
           "  --tied-bf16-lm-head            Force tied BF16 lm_head over MXFP8\n"
           "  --prefix-cache                 Enable hybrid prefix cache\n"
           "  --no-prefix-cache              Disable hybrid prefix cache\n"
           "  --no-cuda-graphs               Disable decode CUDA Graph capture\n"
           "  --json                         Emit structured JSON summary to stdout\n"
           "  --help, -h                     Show this help message (driverless)\n"
           "\n"
           "Quality Gate Options:\n"
           "  --max-nats <float>             Strict < nats ceiling (default: 0.05)\n"
           "  --max-ppl <float>              Absolute PPL ceiling for ppl-gate\n"
           "  --max-ppl-ratio <float>        Max got/ref PPL ratio (default: 1.05 w/ --golden)\n"
           "  --near-tie-tol <float>         Near-tie logit margin for top-1 (default: 1e-3)\n"
           "\n"
           "Sampling & Reasoning Options (generate mode):\n"
           "  --temperature <float>          Sampling temperature (default: 0.0)\n"
           "  --top-k <N>                    Top-k filter (default: 0)\n"
           "  --top-p <float>                Top-p nucleus filter (default: 1.0)\n"
           "  --min-p <float>                Min-p filter (default: 0.0)\n"
           "  --seed <u64>                   PRNG seed (default: 0)\n"
           "  --top-logprobs <N>             Top logprobs per step, 0..20 (default: 0)\n"
           "  --enable-thinking              Enable reasoning channel control (default)\n"
           "  --no-thinking                  Disable reasoning channel\n"
           "  --reasoning-effort <level>     default | low | medium | high\n"
           "  --reasoning-budget <N>         Explicit reasoning token budget (default: 0)\n"
           "  --answer-room <N>              Reserved tokens for final answer (default: 0)\n"
           "  --soft-stop <N>                Soft-stop window tokens (default: 0)\n"
           "  --thinking-loop-tokens <N>     Repetition loop guard window (default: 0)\n"
           "  --answer-now-at <step>         Trigger answer_now() at decode step k\n"
           "  --prompt-opens-thought         Prompt already ends inside thought block\n";
}

EvalCliParseResult parse_eval_cli_args(std::span<const std::string_view> args) {
    EvalCliParseResult res;
    size_t index = 0U;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            res.options.show_help = true;
            res.error.clear();
            return res;
        }
        if (!apply_bool_flag(arg, res.options) && !parse_value_flag(arg, args, index, res)) {
            return res;
        }
    }

    validate_eval_cli_options(res);
    return res;
}

warp::scheduler::SchedulerConfig make_scheduler_config(const EvalCliOptions& opts) noexcept {
    warp::scheduler::SchedulerConfig cfg{};
    cfg.max_batch = 1;
    cfg.max_context_tokens = opts.runtime.max_context;
    const int max_chunk = opts.runtime.chunk_sizes.empty()
                              ? 512
                              : *std::ranges::max_element(opts.runtime.chunk_sizes);
    cfg.max_chunk_tokens = std::max(1, max_chunk);
    cfg.eval_lm_head_micro_batch = std::max(1, opts.runtime.lm_head_micro_batch);
    cfg.enable_prefix_cache = opts.effective_prefix_cache();
    cfg.enable_cuda_graphs = !opts.runtime.no_cuda_graphs;
    return cfg;
}

Result<std::vector<int32_t>> parse_tokens_csv(std::string_view csv) {
    const std::string_view trimmed_all = trim_ascii(csv);
    if (trimmed_all.empty()) {
        return Result<std::vector<int32_t>>::failure("tokens CSV must be non-empty");
    }
    std::vector<int32_t> tokens;
    size_t pos = 0U;
    while (pos <= trimmed_all.size()) {
        const size_t comma = trimmed_all.find(',', pos);
        const std::string_view item =
            trim_ascii(comma == std::string_view::npos ? trimmed_all.substr(pos)
                                                       : trimmed_all.substr(pos, comma - pos));
        int32_t id = 0;
        if (!parse_integer(item, id) || id < 0) {
            return Result<std::vector<int32_t>>::failure(
                std::format("invalid non-negative int32 token ID '{}'", item));
        }
        tokens.push_back(id);
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }
    return Result<std::vector<int32_t>>::success(std::move(tokens));
}

Result<std::vector<int32_t>> load_tokens_json(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return Result<std::vector<int32_t>>::failure(
            std::format("failed to open tokens JSON file '{}'", path.string()));
    }
    const nlohmann::json doc = nlohmann::json::parse(in, nullptr, false);
    if (doc.is_discarded()) {
        return Result<std::vector<int32_t>>::failure(
            std::format("malformed JSON in '{}'", path.string()));
    }
    if (doc.is_array()) {
        return parse_json_token_array(doc);
    }
    if (doc.is_object()) {
        const auto it = doc.find("token_ids");
        if (it == doc.end()) {
            return Result<std::vector<int32_t>>::failure(
                std::format("tokens JSON object '{}' missing 'token_ids' array", path.string()));
        }
        return parse_json_token_array(*it);
    }
    return Result<std::vector<int32_t>>::failure(std::format(
        "tokens JSON '{}' must be an array or {{\"token_ids\": [...]}}", path.string()));
}

Result<std::vector<int32_t>> load_eval_tokens(const EvalCliOptions& opts) {
    return load_tokens_with_pkg(opts, nullptr);
}

EvalRunSummary run_eval(const EvalCliOptions& opts, warp::scheduler::PipeAEngineFacade& engine,
                        const WarpVocabTable* vocab) {
    using enum EvalMode;
    switch (opts.mode) {
    case Generate:
        return run_generate_eval(opts, engine, vocab);
    case PplGate:
        return run_ppl_gate_eval(opts, engine);
    case ForcedScore:
        return run_forced_score_eval(opts, engine);
    case DistributionAgreement:
        return run_distribution_agreement_eval(opts, engine);
    }
    EvalRunSummary summary{};
    summary.mode = opts.mode;
    summary.error = "unsupported evaluation mode";
    populate_telemetry(summary, engine);
    return summary;
}

std::string eval_summary_to_json(const EvalRunSummary& summary) {
    nlohmann::json root = nlohmann::json::object();
    root["mode"] = eval_mode_name(summary.mode);
    root["passed"] = summary.passed;
    root["error"] = summary.error;
    root["passes_executed"] = summary.passes_executed;
    root["repeat_matched"] = summary.repeat_matched;
    root["prompt_token_count"] = summary.prompt_token_count;

    if (summary.ref_ppl.has_value()) {
        root["ref_ppl"] = *summary.ref_ppl;
    }
    if (summary.got_ppl.has_value()) {
        root["got_ppl"] = *summary.got_ppl;
    }

    if (summary.forced_score.has_value()) {
        const ForcedScoreReport& fs = *summary.forced_score;
        root["forced_score"] = {
            {"mean_abs_nats", fs.abs_delta_nats.mean},
            {"p95_abs_nats", fs.abs_delta_nats.p95},
            {"p99_abs_nats", fs.abs_delta_nats.p99},
            {"max_abs_nats", fs.abs_delta_nats.max},
            {"mean_signed_nats", fs.mean_signed_delta_nats},
            {"ref_ppl", fs.ref_ppl},
            {"got_ppl", fs.got_ppl},
            {"max_allowed_nats", fs.max_allowed_nats},
            {"passed", fs.passed},
            {"error", fs.error},
        };
    }

    if (summary.distribution.has_value()) {
        const DistributionAgreementReport& dist = *summary.distribution;
        root["distribution"] = {
            {"mean_kld_nats", dist.kld_nats.mean},
            {"p95_kld_nats", dist.kld_nats.p95},
            {"p99_kld_nats", dist.kld_nats.p99},
            {"max_kld_nats", dist.kld_nats.max},
            {"top1_match_rate", dist.top1_match_rate},
            {"top1_matches", dist.top1_matches},
            {"total_rows", dist.total_rows},
            {"max_allowed_kld", dist.max_allowed_kld},
            {"passed", dist.passed},
            {"error", dist.error},
        };
    }

    if (summary.mode == EvalMode::Generate) {
        root["generated_tokens"] = summary.generated_tokens;
        root["generated_logprobs"] = summary.generated_logprobs;
        root["decoded_text"] = summary.decoded_text;
        root["forced_token_count"] = summary.forced_token_count;
        root["answer_now_triggered"] = summary.answer_now_triggered;
    }

    root["graph_hits_pct"] = summary.graph_hits_pct;
    root["vram_weights_bytes"] = summary.vram_weights_bytes;
    root["metrics"] = {
        {"decode_steps", summary.metrics.decode_steps},
        {"graph_launches", summary.metrics.graph_launches},
        {"eager_decode_launches", summary.metrics.eager_decode_launches},
        {"prefix_cache_hits", summary.metrics.prefix_cache_hits},
        {"prefix_cache_hit_tokens", summary.metrics.prefix_cache_hit_tokens},
        {"prefix_cache_misses", summary.metrics.prefix_cache_misses},
        {"captured_graph_count", summary.metrics.captured_graph_count},
        {"kv_swa_live_blocks", summary.metrics.kv_swa_live_blocks},
        {"kv_global_live_blocks", summary.metrics.kv_global_live_blocks},
        {"vram_weights_bytes", summary.metrics.vram_weights_bytes},
        {"vram_kv_bytes", summary.metrics.vram_kv_bytes},
    };
    return root.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string eval_summary_to_text(const EvalRunSummary& summary) {
    std::string out = std::format(
        "warp-eval [mode={}] status={} passes={} repeat_exact={} prompt_tokens={}\n",
        eval_mode_name(summary.mode), summary.passed ? "PASS" : "FAIL", summary.passes_executed,
        summary.repeat_matched ? "yes" : "no", summary.prompt_token_count);

    if (summary.mode == EvalMode::Generate) {
        out += std::format("  generated_tokens={} forced_tokens={} answer_now={}\n",
                           summary.generated_tokens.size(), summary.forced_token_count,
                           summary.answer_now_triggered ? "yes" : "no");
        if (!summary.decoded_text.empty()) {
            out += std::format("  text: {}\n", sanitize_log_text(summary.decoded_text));
        }
    }

    if (summary.got_ppl.has_value()) {
        if (summary.ref_ppl.has_value() && *summary.ref_ppl > 0.0) {
            out += std::format("  ppl: got={:.6f} ref={:.6f} ratio={:.6f}\n", *summary.got_ppl,
                               *summary.ref_ppl, *summary.got_ppl / *summary.ref_ppl);
        } else {
            out += std::format("  ppl: got={:.6f}\n", *summary.got_ppl);
        }
    }

    if (summary.forced_score.has_value()) {
        const ForcedScoreReport& fs = *summary.forced_score;
        out += std::format(
            "  forced_score: mean={:.6f} p95={:.6f} p99={:.6f} max={:.6f} (limit < {:.6f}) "
            "signed_mean={:.6f}\n",
            fs.abs_delta_nats.mean, fs.abs_delta_nats.p95, fs.abs_delta_nats.p99,
            fs.abs_delta_nats.max, fs.max_allowed_nats, fs.mean_signed_delta_nats);
    }

    if (summary.distribution.has_value()) {
        const DistributionAgreementReport& dist = *summary.distribution;
        out += std::format(
            "  distribution: kld_mean={:.6f} p95={:.6f} p99={:.6f} max={:.6f} (limit < {:.6f}) "
            "top1={}/{} ({:.2f}%)\n",
            dist.kld_nats.mean, dist.kld_nats.p95, dist.kld_nats.p99, dist.kld_nats.max,
            dist.max_allowed_kld, dist.top1_matches, dist.total_rows, dist.top1_match_rate * 100.0);
    }

    out += std::format(
        "  telemetry: decode_steps={} graph_hits={:.2f}% vram_weights={:.2f} MiB vram_kv={:.2f} "
        "MiB\n",
        summary.metrics.decode_steps, summary.graph_hits_pct,
        static_cast<double>(summary.vram_weights_bytes) / kBytesPerMiB,
        static_cast<double>(summary.metrics.vram_kv_bytes) / kBytesPerMiB);

    if (!summary.error.empty()) {
        out += std::format("  error: {}\n", sanitize_log_text(summary.error));
    }
    return out;
}

} // namespace warp::eval
