#include "warp/warp_convert.hpp"

#include "format_internal.hpp"
#include "warp_convert_internal.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <utility>
#include <vector>

namespace warp::detail {

namespace {

template <typename Buffer> Result<Buffer> read_regular_file(const std::filesystem::path& path) {
    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        if (errno == ENOENT || errno == ENOTDIR) {
            return Result<Buffer>::failure(
                std::format("required file not found: '{}'", path.string()));
        }
        return Result<Buffer>::failure(std::format("failed to open '{}'", path.string()));
    }
    const ScopedFd fd(raw_fd);
    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        return Result<Buffer>::failure(
            std::format("failed to stat '{}': {}", path.string(),
                        std::error_code(errno, std::generic_category()).message()));
    }
    if (!S_ISREG(st.st_mode)) {
        return Result<Buffer>::failure(std::format("required file not found: '{}'", path.string()));
    }
    if (st.st_size < 0) {
        return Result<Buffer>::failure(std::format("failed to stat '{}'", path.string()));
    }
    const auto size = static_cast<uint64_t>(st.st_size);
    Buffer data;
    data.resize(static_cast<size_t>(size));
    if (int read_err = 0;
        size > 0ULL && !read_exact_pread(fd.get(), std::as_writable_bytes(std::span(data)).data(),
                                         size, 0ULL, read_err)) {
        const std::string err_detail =
            (read_err != 0) ? std::error_code(read_err, std::generic_category()).message()
                            : "unexpected EOF";
        return Result<Buffer>::failure(
            std::format("failed to read '{}': {}", path.string(), err_detail));
    }
    return Result<Buffer>::success(std::move(data));
}

Result<std::string> read_file_text(const std::filesystem::path& path) {
    return read_regular_file<std::string>(path);
}

} // namespace

Result<std::vector<std::byte>> read_file_bytes(const std::filesystem::path& path) {
    return read_regular_file<std::vector<std::byte>>(path);
}

Result<nlohmann::json> read_json_file(const std::filesystem::path& path) {
    auto text = read_file_text(path);
    if (!text.ok()) {
        return Result<nlohmann::json>::failure(std::move(text.error));
    }
    nlohmann::json parsed = nlohmann::json::parse(*text.value, nullptr, false);
    if (parsed.is_discarded()) {
        return Result<nlohmann::json>::failure("malformed JSON in '" + path.string() + "'");
    }
    return Result<nlohmann::json>::success(std::move(parsed));
}

Result<nlohmann::json> read_optional_json_file(const std::filesystem::path& path) {
    std::error_code ec;
    const bool present = std::filesystem::exists(path, ec);
    if (ec) {
        return Result<nlohmann::json>::failure("failed to inspect '" + path.string() +
                                               "': " + ec.message());
    }
    if (!present) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    return read_json_file(path);
}

Result<nlohmann::json> read_optional_text_file(const std::filesystem::path& path) {
    std::error_code ec;
    const bool present = std::filesystem::exists(path, ec);
    if (ec) {
        return Result<nlohmann::json>::failure("failed to inspect '" + path.string() +
                                               "': " + ec.message());
    }
    if (!present) {
        return Result<nlohmann::json>::success(nlohmann::json(nullptr));
    }
    auto text = read_file_text(path);
    if (!text.ok()) {
        return Result<nlohmann::json>::failure(std::move(text.error));
    }
    return Result<nlohmann::json>::success(nlohmann::json(std::move(*text.value)));
}

void detect_hf_cache_provenance(const std::filesystem::path& input_dir, std::string& out_repo,
                                std::string& out_revision) {
    std::error_code ec;
    std::filesystem::path clean = std::filesystem::weakly_canonical(input_dir, ec);
    if (ec || clean.empty()) {
        clean = input_dir.lexically_normal();
    }
    while (clean.filename().empty() && clean.has_parent_path() && clean != clean.parent_path()) {
        clean = clean.parent_path();
    }
    const std::filesystem::path parent = clean.parent_path();
    if (parent.filename() != "snapshots") {
        return;
    }
    if (std::string rev = clean.filename().string(); !rev.empty()) {
        out_revision = std::move(rev);
    }

    const std::string model_dir = parent.parent_path().filename().string();
    constexpr std::string_view kModelsPrefix = "models--";
    if (!model_dir.starts_with(kModelsPrefix)) {
        return;
    }
    const std::string_view rest = std::string_view(model_dir).substr(kModelsPrefix.size());
    const size_t sep = rest.find("--");
    if (sep == std::string_view::npos || sep == 0U || sep + 2U >= rest.size()) {
        return;
    }
    out_repo = std::string(rest.substr(0, sep)) + "/" + std::string(rest.substr(sep + 2U));
}

} // namespace warp::detail

namespace warp {

namespace {

constexpr std::string_view kDefaultGemma4ModelId = "gemma4:12b-it-qat";

bool parse_convert_flag(std::string_view arg, std::span<const std::string_view> args, size_t& index,
                        ConvertCliParseResult& result) {
    auto require_non_empty = [args, &index, &result](std::string_view flag, std::string& target) {
        if (index >= args.size() || args[index].empty()) {
            result.error = std::format("{} requires a non-empty value", flag);
            result.show_usage = true;
            return false;
        }
        target = std::string(args[index]);
        ++index;
        return true;
    };

    if (arg == "--input") {
        std::string val;
        if (!require_non_empty(arg, val)) {
            return false;
        }
        result.options.convert.input_dir = std::move(val);
        return true;
    }
    if (arg == "--output") {
        std::string val;
        if (!require_non_empty(arg, val)) {
            return false;
        }
        result.options.convert.output_path = std::move(val);
        return true;
    }
    if (arg == "--model-id") {
        return require_non_empty(arg, result.options.convert.model_id);
    }
    if (arg == "--upstream-repo") {
        return require_non_empty(arg, result.options.convert.upstream_repo);
    }
    if (arg == "--upstream-revision") {
        return require_non_empty(arg, result.options.convert.upstream_revision);
    }
    if (arg == "--threads") {
        if (index >= args.size() ||
            !detail::parse_cli_size(args[index], result.options.convert.num_threads)) {
            result.error = "--threads requires a non-negative integer value";
            result.show_usage = true;
            return false;
        }
        ++index;
        return true;
    }
    if (arg == "--mxfp8-lm-head") {
        result.options.convert.mxfp8_lm_head = true;
        return true;
    }

    result.error = std::format("unknown argument '{}'", arg);
    result.show_usage = true;
    return false;
}

} // namespace

std::string_view convert_cli_usage() noexcept {
    return "Usage: warp-convert --input <hf_dir> --output <path.warp> [options]\n"
           "\n"
           "Options:\n"
           "  --input <hf_dir>           Local Hugging Face Safetensors checkpoint directory\n"
           "  --output <path.warp>       Destination .warp v1 file path\n"
           "  --model-id <id>            Model identifier recorded in meta section\n"
           "  --threads <T>              Worker thread count (default: 0 = auto)\n"
           "  --upstream-repo <repo>     Upstream Hugging Face repo id override\n"
           "  --upstream-revision <rev>  Upstream Hugging Face revision override\n"
           "  --mxfp8-lm-head            Emit untied MXFP8 (VEC32_UE8M0) lm_head in dense\n"
           "  --help, -h                 Show this help message\n";
}

ConvertCliParseResult parse_convert_cli_args(std::span<const std::string_view> args) {
    ConvertCliParseResult result;
    size_t index = 0;
    while (index < args.size()) {
        const std::string_view arg = args[index];
        ++index;
        if (arg == "--help" || arg == "-h") {
            result.options.show_help = true;
            return result;
        }
        if (!parse_convert_flag(arg, args, index, result)) {
            return result;
        }
    }

    if (result.options.convert.input_dir.empty()) {
        result.error = "missing required --input <hf_dir>";
        result.show_usage = true;
        return result;
    }
    if (result.options.convert.output_path.empty()) {
        result.error = "missing required --output <path.warp>";
        result.show_usage = true;
        return result;
    }
    return result;
}

Result<ConvertSummary> convert_hf_to_warp(const ConvertOptions& options) {
    if (std::error_code ec;
        options.input_dir.empty() || !std::filesystem::is_directory(options.input_dir, ec)) {
        return Result<ConvertSummary>::failure("input_dir does not exist or is not a directory: '" +
                                               options.input_dir.string() + "'");
    }
    if (options.output_path.empty()) {
        return Result<ConvertSummary>::failure("output_path must not be empty");
    }

    auto inputs_res = detail::load_gemma4_inputs(options.input_dir);
    if (!inputs_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(inputs_res.error));
    }
    detail::Gemma4MetaInputs& meta_inputs = *inputs_res.value;
    const WarpArchId arch_id = meta_inputs.parsed_config.arch_id;

    auto ckpt_res = SafetensorsCheckpoint::open(options.input_dir);
    if (!ckpt_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(ckpt_res.error));
    }
    const SafetensorsCheckpoint& ckpt = *ckpt_res.value;
    ckpt.advise_sequential();

    auto layout_res =
        detail::plan_gemma4_layout(ckpt, meta_inputs.parsed_config, options.mxfp8_lm_head);
    if (!layout_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(layout_res.error));
    }
    const detail::LayoutPlan& layout = *layout_res.value;

    WarpTensorIndex tensor_index;
    tensor_index.schema_version = 1U;
    tensor_index.tensors.reserve(1U + layout.dense_plan.size());
    tensor_index.tensors.push_back(layout.embed_plan.desc);
    for (const detail::PlannedTensor& pt : layout.dense_plan) {
        tensor_index.tensors.push_back(pt.desc);
    }
    const std::string tensor_index_text = serialize_tensor_index(tensor_index);

    const std::string model_id =
        options.model_id.empty() ? std::string(kDefaultGemma4ModelId) : options.model_id;
    meta_inputs.tensor_index_size = static_cast<uint64_t>(tensor_index_text.size());
    meta_inputs.embeddings_size = layout.embeddings_size;
    meta_inputs.dense_size = layout.dense_size;
    auto meta_text_res = detail::build_gemma4_meta_json(options, arch_id, model_id, meta_inputs);
    if (!meta_text_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(meta_text_res.error));
    }

    auto summary_res =
        detail::stream_warp_sections(options, arch_id, ckpt, *meta_text_res.value,
                                     meta_inputs.tokenizer_bytes, tensor_index_text, layout);
    if (!summary_res.ok()) {
        return Result<ConvertSummary>::failure(std::move(summary_res.error));
    }

    ConvertSummary out;
    out.output_path = options.output_path;
    out.model_id = model_id;
    out.arch_id = arch_id;
    out.file_size = summary_res.value->file_size;
    out.header_crc32c = summary_res.value->header_crc32c;
    out.header_sha256_hex =
        bytes_to_hex(std::as_bytes(std::span<const uint8_t, 32>(summary_res.value->header_sha256)));
    out.section_count = static_cast<uint32_t>(summary_res.value->sections.size());
    out.tensor_count = tensor_index.tensors.size();
    out.quantized_tensors = layout.quantized_tensors;
    return Result<ConvertSummary>::success(std::move(out));
}

} // namespace warp
