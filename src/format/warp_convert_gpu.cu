#include "warp/warp_convert_gpu.hpp"

#include "warp/checked_math.hpp"
#include "warp/safetensors.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::convert_gpu {

struct AmaxResult {
    float amax = 0.0F;
    bool has_nonfinite = false;
};

[[nodiscard]] Result<AmaxResult> launch_convert_and_amax(const void* d_src, DType src_dtype,
                                                         float* d_dst_f32, uint64_t total_elems,
                                                         uint32_t* d_flags, cudaStream_t stream);

[[nodiscard]] Result<float> launch_fp8_mse_scale(const float* d_w_f32, const float* d_act_absmean,
                                                 uint64_t total_elems, uint64_t cols, float amax,
                                                 double* d_partial_err, cudaStream_t stream);

[[nodiscard]] Result<bool> launch_fp8_quant_codes(const float* d_w_f32, uint8_t* d_codes,
                                                  uint64_t total_elems, float global_scale,
                                                  cudaStream_t stream);

[[nodiscard]] Result<bool> launch_nvfp4_blockwise(const float* d_w_f32, const float* d_act_absmean,
                                                  uint8_t* d_codes, uint8_t* d_scales,
                                                  uint64_t rows, uint64_t cols,
                                                  uint64_t scale_bytes, float global_scale,
                                                  int mode, cudaStream_t stream);

[[nodiscard]] Result<double>
launch_compute_gptq_hinv_f64(const float* d_h_f32, const int32_t* d_perm, double mean_diag,
                             uint64_t k_dim, double* d_mat_f64, double* d_strip_f64, float* d_u_f32,
                             float* d_u_inv_diag, uint32_t* d_flags, cudaStream_t stream);

[[nodiscard]] Result<bool> launch_gptq_quantize(const float* d_w_src_f32, float* d_w_work,
                                                const float* d_u_f32, const float* d_u_inv_diag,
                                                const int32_t* d_perm, uint8_t* d_static_scales,
                                                uint8_t* d_q_nibs, uint8_t* d_codes,
                                                uint8_t* d_scales, float* d_err, uint64_t rows,
                                                uint64_t cols, uint64_t scale_bytes,
                                                float global_scale, int mode, cudaStream_t stream);

} // namespace warp::convert_gpu

namespace warp {

namespace {

inline constexpr uint32_t kFp8MseCandidates = 21U;
inline constexpr uint32_t kFp8MseMaxGridX = 256U;
inline constexpr uint64_t kGptqBlockCols = 128ULL;
inline constexpr float kMinPositiveGlobalScale = std::numeric_limits<float>::min();

[[nodiscard]] float compute_absmax_global_scale(WarpCodec codec, float amax) noexcept {
    const float denom =
        (codec == WarpCodec::FP8) ? kWarpFp8MaxVal : (kWarpNvfp4ScaleMaxFloat * kWarpNvfp4MaxVal);
    return std::max(amax / denom, kMinPositiveGlobalScale);
}

template <typename T> class DeviceBuffer {
  public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), cap_(std::exchange(other.cap_, 0U)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            cap_ = std::exchange(other.cap_, 0U);
        }
        return *this;
    }

    [[nodiscard]] Result<bool> ensure(size_t count) {
        if (count <= cap_) {
            return Result<bool>::success(true);
        }
        release();
        if (count == 0U) {
            return Result<bool>::success(true);
        }
        uint64_t bytes = 0ULL;
        if (!checked_mul(static_cast<uint64_t>(count), static_cast<uint64_t>(sizeof(T)), bytes)) {
            return Result<bool>::failure("device buffer byte size overflow");
        }
        void* raw = nullptr;
        const cudaError_t err = cudaMalloc(&raw, static_cast<size_t>(bytes));
        if (err != cudaSuccess) {
            return Result<bool>::failure(
                std::format("cudaMalloc({} B) failed: {}", bytes, cudaGetErrorString(err)));
        }
        ptr_ = static_cast<T*>(raw);
        cap_ = count;
        return Result<bool>::success(true);
    }

    void release() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0U;
        }
    }

    [[nodiscard]] T* get() const noexcept { return ptr_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }

  private:
    T* ptr_ = nullptr;
    size_t cap_ = 0U;
};

[[nodiscard]] Result<bool> check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        return Result<bool>::failure(std::format("{}: {}", context, cudaGetErrorString(err)));
    }
    return Result<bool>::success(true);
}

[[nodiscard]] Nvfp4QuantMethod resolve_nvfp4_method(Nvfp4QuantMethod method,
                                                    bool has_calibration_dir) noexcept {
    if (method == Nvfp4QuantMethod::Auto) {
        return has_calibration_dir ? Nvfp4QuantMethod::GptqStatic : Nvfp4QuantMethod::FourOverSix;
    }
    return method;
}

[[nodiscard]] Fp8QuantMethod resolve_fp8_method(Fp8QuantMethod method,
                                                bool has_calibration_dir) noexcept {
    if (method == Fp8QuantMethod::Auto) {
        return has_calibration_dir ? Fp8QuantMethod::Gptq : Fp8QuantMethod::Absmax;
    }
    return method;
}

[[nodiscard]] bool requires_calibration(WarpCodec codec, Nvfp4QuantMethod nvfp4_method,
                                        Fp8QuantMethod fp8_method) noexcept {
    if (codec == WarpCodec::NVFP4_PLANES) {
        return nvfp4_method == Nvfp4QuantMethod::Gptq ||
               nvfp4_method == Nvfp4QuantMethod::GptqStatic ||
               nvfp4_method == Nvfp4QuantMethod::AwqLite46;
    }
    if (codec == WarpCodec::FP8) {
        return fp8_method == Fp8QuantMethod::Gptq;
    }
    return false;
}

// Generic suffix-based calibration slot lookup matching calibration.py shard schema.
[[nodiscard]] std::string_view calibration_slot_for_tensor(std::string_view tensor_name) noexcept {
    if (tensor_name.ends_with(".weight")) {
        tensor_name.remove_suffix(7U);
    }
    const size_t dot = tensor_name.rfind('.');
    const std::string_view proj =
        (dot == std::string_view::npos) ? tensor_name : tensor_name.substr(dot + 1U);
    const bool is_expert = (tensor_name.find(".experts.") != std::string_view::npos) ||
                           tensor_name.starts_with("experts.");

    if (proj == "gate_proj" || proj == "up_proj" || proj == "gate_up_proj") {
        return is_expert ? "expert_in" : "mlp_in";
    }
    if (proj == "down_proj") {
        return is_expert ? "expert_down_in" : "down_in";
    }
    if (proj == "in_proj_qkv" || proj == "in_proj_z" || proj == "q_proj" || proj == "k_proj" ||
        proj == "v_proj" || proj == "qkv_proj" || proj == "qk_proj" || proj == "index_qk_proj") {
        return "attn_in";
    }
    if (proj == "out_proj" || proj == "o_proj") {
        return "o_in";
    }
    if (proj == "input_mix_weight_down") {
        if (tensor_name.find(".attn_hyper_connection.") != std::string_view::npos) {
            return "attn_hc_in";
        }
        if (tensor_name.find(".mlp_hyper_connection.") != std::string_view::npos) {
            return "mlp_hc_in";
        }
        return "hc_mixer_in";
    }
    if (proj == "input_mix_weight_up") {
        if (tensor_name.find(".attn_hyper_connection.") != std::string_view::npos) {
            return "attn_hc_up_in";
        }
        if (tensor_name.find(".mlp_hyper_connection.") != std::string_view::npos) {
            return "mlp_hc_up_in";
        }
        return "hc_mixer_up_in";
    }
    if ((proj == "key_proj" || proj == "value_proj") &&
        tensor_name.find(".ple.") != std::string_view::npos) {
        return "ple_in";
    }
    return {};
}

[[nodiscard]] Result<bool> validate_request_basics(const ConvertQuantRequest& req) {
    if (req.codec != WarpCodec::FP8 && req.codec != WarpCodec::NVFP4_PLANES) {
        return Result<bool>::failure(
            std::format("unsupported GPU quantizer codec '{}'", warp_codec_name(req.codec)));
    }
    if (req.src_dtype != DType::BF16 && req.src_dtype != DType::F16 &&
        req.src_dtype != DType::F32) {
        return Result<bool>::failure(
            std::format("unsupported source dtype '{}' for '{}' (expected BF16/F16/F32)",
                        dtype_name(req.src_dtype), req.tensor_name));
    }
    if (req.rows == 0ULL || req.cols == 0ULL) {
        return Result<bool>::failure(
            std::format("tensor '{}' must have positive dimensions", req.tensor_name));
    }
    if (req.codec == WarpCodec::FP8 && (req.cols % kWarpFp8MinK) != 0ULL) {
        return Result<bool>::failure(std::format("FP8 tensor '{}' requires cols % 16 == 0 (got {})",
                                                 req.tensor_name, req.cols));
    }
    if (req.codec == WarpCodec::NVFP4_PLANES && (req.cols % kWarpNvfp4GroupSize) != 0ULL) {
        return Result<bool>::failure(
            std::format("NVFP4_PLANES tensor '{}' requires cols % 16 == 0 (got {})",
                        req.tensor_name, req.cols));
    }
    uint64_t total_elems = 0ULL;
    uint64_t expected_bytes = 0ULL;
    if (!checked_mul(req.rows, req.cols, total_elems) ||
        !checked_mul(total_elems, static_cast<uint64_t>(dtype_size(req.src_dtype)),
                     expected_bytes) ||
        req.src_bytes.size() != expected_bytes) {
        return Result<bool>::failure(
            std::format("source byte size mismatch for '{}'", req.tensor_name));
    }
    return Result<bool>::success(true);
}

struct CachedActAbsmean {
    uint64_t dim = 0ULL;
    bool all_zero = false;
    DeviceBuffer<float> d_values;
};

struct CachedHinv {
    uint64_t dim = 0ULL;
    bool permuted = false;
    double used_damp = 0.0;
    DeviceBuffer<float> d_u_f32;
    DeviceBuffer<float> d_u_inv_diag;
    DeviceBuffer<int32_t> d_perm;
};

} // namespace

struct GpuQuantizerSession::Impl {
    int device_index = 0;
    std::filesystem::path calibration_dir;
    bool cuda_initialized = false;
    cudaStream_t stream = nullptr;

    // Active layer shard & per-slot GPU cache (cleared deterministically on end_layer).
    int32_t shard_layer_index = -1;
    std::optional<SafetensorsFile> layer_shard;
    StringMap<CachedActAbsmean> act_cache;
    StringMap<CachedHinv> hinv_cache;

    // Reusable device scratch buffers (freed on destructor).
    DeviceBuffer<std::byte> d_src_raw;
    DeviceBuffer<float> d_w_f32;
    DeviceBuffer<float> d_w_work;
    DeviceBuffer<float> d_err;
    DeviceBuffer<uint8_t> d_codes;
    DeviceBuffer<uint8_t> d_scales;
    DeviceBuffer<uint8_t> d_q_nibs;
    DeviceBuffer<uint8_t> d_static_scales;
    DeviceBuffer<double> d_mse_partials;
    DeviceBuffer<uint32_t> d_flags;

    Impl(int dev, std::filesystem::path cal_dir) noexcept
        : device_index(dev), calibration_dir(std::move(cal_dir)) {}

    ~Impl() {
        clear_layer_cache();
        if (cuda_initialized) {
            (void)cudaSetDevice(device_index);
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
            d_src_raw.release();
            d_w_f32.release();
            d_w_work.release();
            d_err.release();
            d_codes.release();
            d_scales.release();
            d_q_nibs.release();
            d_static_scales.release();
            d_mse_partials.release();
            d_flags.release();
            if (stream != nullptr) {
                (void)cudaStreamDestroy(stream);
                stream = nullptr;
            }
            cuda_initialized = false;
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void clear_layer_cache() noexcept {
        if (cuda_initialized) {
            (void)cudaSetDevice(device_index);
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
        }
        act_cache.clear();
        hinv_cache.clear();
        layer_shard.reset();
        shard_layer_index = -1;
    }

    [[nodiscard]] Result<bool> ensure_cuda() {
        if (cuda_initialized) {
            return check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
        }
        if (device_index < 0) {
            return Result<bool>::failure(std::format("invalid CUDA device index {}", device_index));
        }
        if (auto r = check_cuda(cudaSetDevice(device_index), "cudaSetDevice"); !r.ok()) {
            return r;
        }
        if (auto r = check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                                "cudaStreamCreateWithFlags");
            !r.ok()) {
            return r;
        }
        if (auto r = d_flags.ensure(2U); !r.ok()) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
            return r;
        }
        cuda_initialized = true;
        return Result<bool>::success(true);
    }

    [[nodiscard]] Result<const SafetensorsFile*> ensure_layer_shard(int32_t layer_index) {
        if (layer_index < 0) {
            return Result<const SafetensorsFile*>::failure(
                "calibration shard lookup requires non-negative layer_index");
        }
        if (calibration_dir.empty()) {
            return Result<const SafetensorsFile*>::failure(
                "calibration_dir is required for calibration-backed quantization");
        }
        if (shard_layer_index == layer_index && layer_shard.has_value()) {
            return Result<const SafetensorsFile*>::success(&*layer_shard);
        }
        clear_layer_cache();
        const std::filesystem::path shard_path =
            calibration_dir / std::format("layer_{:02d}.safetensors", layer_index);
        auto st_res = SafetensorsFile::open(shard_path);
        if (!st_res.ok()) {
            return Result<const SafetensorsFile*>::failure(std::format(
                "failed to open calibration shard '{}': {}", shard_path.string(), st_res.error));
        }
        layer_shard.emplace(std::move(*st_res.value));
        shard_layer_index = layer_index;
        return Result<const SafetensorsFile*>::success(&*layer_shard);
    }

    [[nodiscard]] Result<const float*> load_act_absmean_device(int32_t layer_index,
                                                               std::string_view tensor_name,
                                                               uint64_t cols, bool required) {
        if (calibration_dir.empty() || layer_index < 0) {
            if (required) {
                return Result<const float*>::failure(std::format(
                    "calibration_dir and valid layer_index are required for '{}'", tensor_name));
            }
            return Result<const float*>::success(nullptr);
        }
        const std::string_view slot = calibration_slot_for_tensor(tensor_name);
        if (slot.empty()) {
            if (required) {
                return Result<const float*>::failure(std::format(
                    "cannot map tensor '{}' to a calibration projection slot", tensor_name));
            }
            return Result<const float*>::success(nullptr);
        }

        auto shard_res = ensure_layer_shard(layer_index);
        if (!shard_res.ok()) {
            return Result<const float*>::failure(std::move(shard_res.error));
        }
        const SafetensorsFile& shard = **shard_res.value;

        const std::string key = std::format("layers.{}.{}.act_absmean", layer_index, slot);
        if (const auto it = act_cache.find(key); it != act_cache.end()) {
            if (it->second.dim != cols) {
                return Result<const float*>::failure(
                    std::format("calibration '{}' dim {} does not match tensor cols {}", key,
                                it->second.dim, cols));
            }
            return Result<const float*>::success(it->second.all_zero ? nullptr
                                                                     : it->second.d_values.get());
        }

        const TensorInfo* info = shard.find(key);
        if (info == nullptr) {
            return Result<const float*>::failure(std::format(
                "missing calibration tensor '{}' in layer {:02d} shard", key, layer_index));
        }
        if (info->dtype != DType::F32 || info->shape.size() != 1U || info->shape[0] != cols) {
            return Result<const float*>::failure(
                std::format("calibration tensor '{}' must be F32[{}]", key, cols));
        }
        auto bytes_res = shard.tensor_bytes(key);
        if (!bytes_res.ok()) {
            return Result<const float*>::failure(std::move(bytes_res.error));
        }
        const std::span<const std::byte> raw = *bytes_res.value;
        float max_act = 0.0F;
        for (uint64_t i = 0; i < cols; ++i) {
            float v = 0.0F;
            std::memcpy(&v, raw.data() + (static_cast<size_t>(i) * sizeof(float)), sizeof(v));
            if (!std::isfinite(v) || v < 0.0F) {
                shard.advise_dontneed_tensor(key);
                return Result<const float*>::failure(std::format(
                    "calibration tensor '{}' contains invalid value {} at index {}", key, v, i));
            }
            max_act = std::max(max_act, v);
        }

        CachedActAbsmean entry;
        entry.dim = cols;
        entry.all_zero = !(max_act > 0.0F);
        if (!entry.all_zero) {
            if (auto r = entry.d_values.ensure(static_cast<size_t>(cols)); !r.ok()) {
                shard.advise_dontneed_tensor(key);
                return Result<const float*>::failure(std::move(r.error));
            }
            if (auto r = check_cuda(cudaMemcpyAsync(entry.d_values.get(), raw.data(), raw.size(),
                                                    cudaMemcpyHostToDevice, stream),
                                    "cudaMemcpyAsync(act_absmean)");
                !r.ok()) {
                shard.advise_dontneed_tensor(key);
                return Result<const float*>::failure(std::move(r.error));
            }
            if (auto r =
                    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(act_absmean)");
                !r.ok()) {
                shard.advise_dontneed_tensor(key);
                return Result<const float*>::failure(std::move(r.error));
            }
        }
        shard.advise_dontneed_tensor(key);
        const float* ptr = entry.all_zero ? nullptr : entry.d_values.get();
        act_cache.emplace(key, std::move(entry));
        return Result<const float*>::success(ptr);
    }

    [[nodiscard]] Result<const CachedHinv*> load_gptq_hinv(int32_t layer_index,
                                                           std::string_view tensor_name,
                                                           uint64_t cols, bool permuted) {
        const std::string_view slot = calibration_slot_for_tensor(tensor_name);
        if (slot.empty()) {
            return Result<const CachedHinv*>::failure(std::format(
                "cannot map tensor '{}' to a calibration projection slot", tensor_name));
        }

        auto shard_res = ensure_layer_shard(layer_index);
        if (!shard_res.ok()) {
            return Result<const CachedHinv*>::failure(std::move(shard_res.error));
        }
        const SafetensorsFile& shard = **shard_res.value;

        const std::string cache_key =
            std::format("layers.{}.{}.H.{}", layer_index, slot, permuted ? "perm" : "orig");
        if (const auto it = hinv_cache.find(cache_key); it != hinv_cache.end()) {
            if (it->second.dim != cols) {
                return Result<const CachedHinv*>::failure(
                    std::format("cached Hessian '{}' dim {} does not match tensor cols {}",
                                cache_key, it->second.dim, cols));
            }
            return Result<const CachedHinv*>::success(&it->second);
        }

        const std::string h_key = std::format("layers.{}.{}.H", layer_index, slot);
        const TensorInfo* info = shard.find(h_key);
        if (info == nullptr) {
            return Result<const CachedHinv*>::failure(std::format(
                "missing calibration Hessian '{}' in layer {:02d} shard", h_key, layer_index));
        }
        if (info->dtype != DType::F32 || info->shape.size() != 2U || info->shape[0] != cols ||
            info->shape[1] != cols) {
            return Result<const CachedHinv*>::failure(
                std::format("calibration Hessian '{}' must be F32[{}, {}]", h_key, cols, cols));
        }

        auto bytes_res = shard.tensor_bytes(h_key);
        if (!bytes_res.ok()) {
            return Result<const CachedHinv*>::failure(std::move(bytes_res.error));
        }
        const std::span<const std::byte> h_raw = *bytes_res.value;

        // Read diagonal on host for mean(diag(H)) and descending-diagonal actorder permutation.
        std::vector<double> diag_vals(static_cast<size_t>(cols));
        double diag_sum = 0.0;
        for (uint64_t i = 0; i < cols; ++i) {
            float d = 0.0F;
            const size_t off = static_cast<size_t>(((i * cols) + i) * sizeof(float));
            std::memcpy(&d, h_raw.data() + off, sizeof(d));
            if (!std::isfinite(d)) {
                shard.advise_dontneed_tensor(h_key);
                return Result<const CachedHinv*>::failure(std::format(
                    "calibration Hessian '{}' has non-finite diagonal at {}", h_key, i));
            }
            diag_vals[static_cast<size_t>(i)] = static_cast<double>(d);
            diag_sum += static_cast<double>(d);
        }
        const double mean_diag = diag_sum / static_cast<double>(cols);

        uint64_t h_elems = 0ULL;
        if (!checked_mul(cols, cols, h_elems)) {
            shard.advise_dontneed_tensor(h_key);
            return Result<const CachedHinv*>::failure("Hessian element count overflow");
        }

        CachedHinv entry;
        entry.dim = cols;
        entry.permuted = permuted;
        std::vector<int32_t> perm_host;
        if (permuted) {
            perm_host.resize(static_cast<size_t>(cols));
            std::iota(perm_host.begin(), perm_host.end(), 0);
            std::stable_sort(
                perm_host.begin(), perm_host.end(), [&diag_vals](int32_t a, int32_t b) {
                    return diag_vals[static_cast<size_t>(a)] > diag_vals[static_cast<size_t>(b)];
                });
            if (auto r = entry.d_perm.ensure(static_cast<size_t>(cols)); !r.ok()) {
                shard.advise_dontneed_tensor(h_key);
                return Result<const CachedHinv*>::failure(std::move(r.error));
            }
        }

        // Transient GPU workspaces for H upload and FP64 Cholesky/tri-inverse (freed immediately
        // after extracting U_f32 so peak VRAM stays minimal).
        DeviceBuffer<float> d_h_f32;
        DeviceBuffer<double> d_mat_f64;
        DeviceBuffer<double> d_strip_f64;
        if (auto r = d_h_f32.ensure(static_cast<size_t>(h_elems)); !r.ok()) {
            shard.advise_dontneed_tensor(h_key);
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        if (permuted) {
            if (auto r = check_cuda(cudaMemcpyAsync(entry.d_perm.get(), perm_host.data(),
                                                    perm_host.size() * sizeof(int32_t),
                                                    cudaMemcpyHostToDevice, stream),
                                    "cudaMemcpyAsync(perm)");
                !r.ok()) {
                shard.advise_dontneed_tensor(h_key);
                return Result<const CachedHinv*>::failure(std::move(r.error));
            }
        }
        if (auto r = check_cuda(cudaMemcpyAsync(d_h_f32.get(), h_raw.data(), h_raw.size(),
                                                cudaMemcpyHostToDevice, stream),
                                "cudaMemcpyAsync(H)");
            !r.ok()) {
            if (permuted) {
                (void)cudaStreamSynchronize(stream);
            }
            shard.advise_dontneed_tensor(h_key);
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(H_upload)");
            !r.ok()) {
            shard.advise_dontneed_tensor(h_key);
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        shard.advise_dontneed_tensor(h_key);

        if (auto r = d_mat_f64.ensure(static_cast<size_t>(h_elems)); !r.ok()) {
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        if (auto r = d_strip_f64.ensure(static_cast<size_t>(32ULL * cols)); !r.ok()) {
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        if (auto r = entry.d_u_f32.ensure(static_cast<size_t>(h_elems)); !r.ok()) {
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }
        if (auto r = entry.d_u_inv_diag.ensure(static_cast<size_t>(cols)); !r.ok()) {
            return Result<const CachedHinv*>::failure(std::move(r.error));
        }

        auto damp_res = convert_gpu::launch_compute_gptq_hinv_f64(
            d_h_f32.get(), permuted ? entry.d_perm.get() : nullptr, mean_diag, cols,
            d_mat_f64.get(), d_strip_f64.get(), entry.d_u_f32.get(), entry.d_u_inv_diag.get(),
            d_flags.get(), stream);
        if (!damp_res.ok()) {
            return Result<const CachedHinv*>::failure(std::format(
                "failed to factor calibration Hessian '{}': {}", h_key, damp_res.error));
        }
        entry.used_damp = *damp_res.value;
        auto [it, inserted] = hinv_cache.emplace(cache_key, std::move(entry));
        return Result<const CachedHinv*>::success(&it->second);
    }

    [[nodiscard]] Result<float> upload_and_amax(const ConvertQuantRequest& req, bool keep_f32) {
        const uint64_t total_elems = req.rows * req.cols;
        if (auto r = d_src_raw.ensure(req.src_bytes.size()); !r.ok()) {
            return Result<float>::failure(std::move(r.error));
        }
        if (keep_f32) {
            if (auto r = d_w_f32.ensure(static_cast<size_t>(total_elems)); !r.ok()) {
                return Result<float>::failure(std::move(r.error));
            }
        }
        if (auto r =
                check_cuda(cudaMemcpyAsync(d_src_raw.get(), req.src_bytes.data(),
                                           req.src_bytes.size(), cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync(src_weights)");
            !r.ok()) {
            return Result<float>::failure(std::move(r.error));
        }
        auto amax_res = convert_gpu::launch_convert_and_amax(d_src_raw.get(), req.src_dtype,
                                                             keep_f32 ? d_w_f32.get() : nullptr,
                                                             total_elems, d_flags.get(), stream);
        if (!amax_res.ok()) {
            return Result<float>::failure(std::move(amax_res.error));
        }
        if (amax_res.value->has_nonfinite) {
            return Result<float>::failure(
                std::format("tensor '{}' contains non-finite weight values", req.tensor_name));
        }
        return Result<float>::success(amax_res.value->amax);
    }

    [[nodiscard]] Result<float> calibrate_global_scale(const ConvertQuantRequest& req) {
        if (auto v = validate_request_basics(req); !v.ok()) {
            return Result<float>::failure(std::move(v.error));
        }
        const Nvfp4QuantMethod nvfp4_m =
            resolve_nvfp4_method(req.nvfp4_method, !calibration_dir.empty());
        const Fp8QuantMethod fp8_m =
            resolve_fp8_method(req.fp8_method, !calibration_dir.empty() && req.layer_index >= 0);
        if (requires_calibration(req.codec, nvfp4_m, fp8_m)) {
            if (calibration_dir.empty()) {
                const std::string_view m_name = (req.codec == WarpCodec::NVFP4_PLANES)
                                                    ? nvfp4_quant_method_name(nvfp4_m)
                                                    : fp8_quant_method_name(fp8_m);
                return Result<float>::failure(
                    std::format("calibration_dir is required for quantization method '{}' on '{}' "
                                "(zero silent fallback to RTN)",
                                m_name, req.tensor_name));
            }
            if (req.layer_index < 0) {
                return Result<float>::failure(std::format(
                    "calibration-backed quantization for '{}' requires non-negative layer_index",
                    req.tensor_name));
            }
        }
        if (auto r = ensure_cuda(); !r.ok()) {
            return Result<float>::failure(std::move(r.error));
        }

        const bool is_fp8_mse = (req.codec == WarpCodec::FP8 && fp8_m == Fp8QuantMethod::Mse);
        auto amax_res = upload_and_amax(req, is_fp8_mse);
        if (!amax_res.ok()) {
            return Result<float>::failure(std::move(amax_res.error));
        }
        const float amax = *amax_res.value;
        if (amax == 0.0F) {
            return Result<float>::success(1.0F);
        }

        if (is_fp8_mse) {
            auto act_res =
                load_act_absmean_device(req.layer_index, req.tensor_name, req.cols, false);
            if (!act_res.ok()) {
                return Result<float>::failure(std::move(act_res.error));
            }
            if (auto r = d_mse_partials.ensure(static_cast<size_t>(kFp8MseCandidates) *
                                               static_cast<size_t>(kFp8MseMaxGridX));
                !r.ok()) {
                return Result<float>::failure(std::move(r.error));
            }
            return convert_gpu::launch_fp8_mse_scale(d_w_f32.get(), *act_res.value,
                                                     req.rows * req.cols, req.cols, amax,
                                                     d_mse_partials.get(), stream);
        }

        return Result<float>::success(compute_absmax_global_scale(req.codec, amax));
    }

    [[nodiscard]] Result<bool> quantize_tensor(const ConvertQuantRequest& req,
                                               ConvertQuantOutput& out) {
        if (auto v = validate_request_basics(req); !v.ok()) {
            return v;
        }
        const Nvfp4QuantMethod nvfp4_m =
            resolve_nvfp4_method(req.nvfp4_method, !calibration_dir.empty());
        const Fp8QuantMethod fp8_m =
            resolve_fp8_method(req.fp8_method, !calibration_dir.empty() && req.layer_index >= 0);
        if (requires_calibration(req.codec, nvfp4_m, fp8_m) && calibration_dir.empty()) {
            const std::string_view m_name = (req.codec == WarpCodec::NVFP4_PLANES)
                                                ? nvfp4_quant_method_name(nvfp4_m)
                                                : fp8_quant_method_name(fp8_m);
            return Result<bool>::failure(
                std::format("calibration_dir is required for quantization method '{}' on '{}' "
                            "(zero silent fallback to RTN)",
                            m_name, req.tensor_name));
        }

        const uint64_t total_elems = req.rows * req.cols;
        uint64_t expected_codes = 0ULL;
        uint64_t expected_scales = 0ULL;
        if (req.codec == WarpCodec::FP8) {
            expected_codes = total_elems;
            expected_scales = 0ULL;
        } else {
            expected_codes = warp_nvfp4_codes_bytes(req.rows, req.cols);
            expected_scales = warp_nvfp4_scale_bytes(req.rows, req.cols);
        }
        if (expected_codes == 0ULL || out.codes_out.size() != expected_codes ||
            out.scales_out.size() != expected_scales) {
            return Result<bool>::failure(
                std::format("output buffer size mismatch for '{}'", req.tensor_name));
        }
        if (req.global_scale < 0.0F || !std::isfinite(req.global_scale)) {
            return Result<bool>::failure(
                std::format("invalid global_scale {} for '{}'", req.global_scale, req.tensor_name));
        }

        if (auto r = ensure_cuda(); !r.ok()) {
            return r;
        }

        auto amax_res = upload_and_amax(req, true);
        if (!amax_res.ok()) {
            return Result<bool>::failure(std::move(amax_res.error));
        }
        const float amax = *amax_res.value;

        float global_scale = req.global_scale;
        if (global_scale == 0.0F) {
            if (amax == 0.0F) {
                global_scale = 1.0F;
            } else if (req.codec == WarpCodec::FP8 && fp8_m == Fp8QuantMethod::Mse) {
                auto act_res =
                    load_act_absmean_device(req.layer_index, req.tensor_name, req.cols, false);
                if (!act_res.ok()) {
                    return Result<bool>::failure(std::move(act_res.error));
                }
                if (auto r = d_mse_partials.ensure(static_cast<size_t>(kFp8MseCandidates) *
                                                   static_cast<size_t>(kFp8MseMaxGridX));
                    !r.ok()) {
                    return r;
                }
                auto s_res =
                    convert_gpu::launch_fp8_mse_scale(d_w_f32.get(), *act_res.value, total_elems,
                                                      req.cols, amax, d_mse_partials.get(), stream);
                if (!s_res.ok()) {
                    return Result<bool>::failure(std::move(s_res.error));
                }
                global_scale = *s_res.value;
            } else {
                global_scale = compute_absmax_global_scale(req.codec, amax);
            }
        }

        if (auto r = d_codes.ensure(static_cast<size_t>(expected_codes)); !r.ok()) {
            return r;
        }
        if (expected_scales > 0ULL) {
            if (auto r = d_scales.ensure(static_cast<size_t>(expected_scales)); !r.ok()) {
                return r;
            }
        }

        if (req.codec == WarpCodec::FP8) {
            if (fp8_m == Fp8QuantMethod::Gptq) {
                auto h_res = load_gptq_hinv(req.layer_index, req.tensor_name, req.cols, false);
                if (!h_res.ok()) {
                    return Result<bool>::failure(std::move(h_res.error));
                }
                const CachedHinv& hinv = **h_res.value;
                if (auto r = d_err.ensure(static_cast<size_t>(req.rows * kGptqBlockCols));
                    !r.ok()) {
                    return r;
                }
                if (auto r = convert_gpu::launch_gptq_quantize(
                        d_w_f32.get(), d_w_f32.get(), hinv.d_u_f32.get(), hinv.d_u_inv_diag.get(),
                        nullptr, nullptr, nullptr, d_codes.get(), nullptr, d_err.get(), req.rows,
                        req.cols, 0ULL, global_scale, 0, stream);
                    !r.ok()) {
                    return r;
                }
            } else {
                if (auto r = convert_gpu::launch_fp8_quant_codes(d_w_f32.get(), d_codes.get(),
                                                                 total_elems, global_scale, stream);
                    !r.ok()) {
                    return r;
                }
            }
        } else {
            if (nvfp4_m == Nvfp4QuantMethod::Rtn || nvfp4_m == Nvfp4QuantMethod::FourOverSix ||
                nvfp4_m == Nvfp4QuantMethod::AwqLite46) {
                const float* d_act = nullptr;
                int mode = 0;
                if (nvfp4_m == Nvfp4QuantMethod::FourOverSix) {
                    mode = 1;
                } else if (nvfp4_m == Nvfp4QuantMethod::AwqLite46) {
                    mode = 2;
                    auto act_res =
                        load_act_absmean_device(req.layer_index, req.tensor_name, req.cols, true);
                    if (!act_res.ok()) {
                        return Result<bool>::failure(std::move(act_res.error));
                    }
                    d_act = *act_res.value;
                }
                if (auto r = convert_gpu::launch_nvfp4_blockwise(
                        d_w_f32.get(), d_act, d_codes.get(), d_scales.get(), req.rows, req.cols,
                        expected_scales, global_scale, mode, stream);
                    !r.ok()) {
                    return r;
                }
            } else {
                const bool is_static = (nvfp4_m == Nvfp4QuantMethod::GptqStatic);
                auto h_res = load_gptq_hinv(req.layer_index, req.tensor_name, req.cols, is_static);
                if (!h_res.ok()) {
                    return Result<bool>::failure(std::move(h_res.error));
                }
                const CachedHinv& hinv = **h_res.value;
                if (auto r = d_err.ensure(static_cast<size_t>(req.rows * kGptqBlockCols));
                    !r.ok()) {
                    return r;
                }
                float* w_work_ptr = d_w_f32.get();
                if (is_static) {
                    const uint64_t k_groups = req.cols / kWarpNvfp4GroupSize;
                    if (auto r = d_w_work.ensure(static_cast<size_t>(total_elems)); !r.ok()) {
                        return r;
                    }
                    if (auto r = d_static_scales.ensure(static_cast<size_t>(req.rows * k_groups));
                        !r.ok()) {
                        return r;
                    }
                    if (auto r = d_q_nibs.ensure(static_cast<size_t>(total_elems)); !r.ok()) {
                        return r;
                    }
                    w_work_ptr = d_w_work.get();
                }
                if (auto r = convert_gpu::launch_gptq_quantize(
                        d_w_f32.get(), w_work_ptr, hinv.d_u_f32.get(), hinv.d_u_inv_diag.get(),
                        is_static ? hinv.d_perm.get() : nullptr,
                        is_static ? d_static_scales.get() : nullptr,
                        is_static ? d_q_nibs.get() : nullptr, d_codes.get(), d_scales.get(),
                        d_err.get(), req.rows, req.cols, expected_scales, global_scale,
                        is_static ? 2 : 1, stream);
                    !r.ok()) {
                    return r;
                }
            }
        }

        if (auto r =
                check_cuda(cudaMemcpyAsync(out.codes_out.data(), d_codes.get(),
                                           out.codes_out.size(), cudaMemcpyDeviceToHost, stream),
                           "cudaMemcpyAsync(codes_d2h)");
            !r.ok()) {
            return r;
        }
        if (expected_scales > 0ULL) {
            if (auto r = check_cuda(cudaMemcpyAsync(out.scales_out.data(), d_scales.get(),
                                                    out.scales_out.size(), cudaMemcpyDeviceToHost,
                                                    stream),
                                    "cudaMemcpyAsync(scales_d2h)");
                !r.ok()) {
                (void)cudaStreamSynchronize(stream);
                return r;
            }
        }
        if (auto r = check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(quantize)");
            !r.ok()) {
            return r;
        }

        if (req.codec == WarpCodec::NVFP4_PLANES) {
            for (size_t i = 0; i < out.scales_out.size(); ++i) {
                if (const auto b = std::to_integer<uint8_t>(out.scales_out[i]);
                    b > kWarpNvfp4ScaleMax) {
                    return Result<bool>::failure(std::format(
                        "NVFP4_PLANES GPU quantizer emitted illegal UE4M3 scale byte 0x{:02X} "
                        "(> 0x7E) for '{}' at scales offset {}",
                        b, req.tensor_name, i));
                }
            }
        }

        out.global_scale_out = global_scale;
        return Result<bool>::success(true);
    }
};

GpuQuantizerSession::GpuQuantizerSession(int device_index,
                                         std::filesystem::path calibration_dir) noexcept
    : device_index_(device_index), calibration_dir_(std::move(calibration_dir)) {}

GpuQuantizerSession::~GpuQuantizerSession() = default;

ConvertQuantBackend GpuQuantizerSession::backend() noexcept {
    const auto calibrate_cb = [](void* raw_ctx, const ConvertQuantRequest& req) -> Result<float> {
        auto* self = static_cast<GpuQuantizerSession*>(raw_ctx);
        if (!self->impl_) {
            self->impl_ = std::make_unique<Impl>(self->device_index_, self->calibration_dir_);
        }
        return self->impl_->calibrate_global_scale(req);
    };

    // begin_layer and end_layer never initialize CUDA so CPU-only conversions never touch GPU.
    const auto begin_layer_cb = [](void* raw_ctx, int32_t layer_index) -> Result<bool> {
        auto* self = static_cast<GpuQuantizerSession*>(raw_ctx);
        if (self->impl_ && self->impl_->shard_layer_index != layer_index) {
            self->impl_->clear_layer_cache();
        }
        return Result<bool>::success(true);
    };

    const auto end_layer_cb = [](void* raw_ctx, int32_t /*layer_index*/) noexcept {
        auto* self = static_cast<GpuQuantizerSession*>(raw_ctx);
        if (self->impl_) {
            self->impl_->clear_layer_cache();
        }
    };

    const auto quantize_cb = [](void* raw_ctx, const ConvertQuantRequest& req,
                                ConvertQuantOutput& out) -> Result<bool> {
        auto* self = static_cast<GpuQuantizerSession*>(raw_ctx);
        if (!self->impl_) {
            self->impl_ = std::make_unique<Impl>(self->device_index_, self->calibration_dir_);
        }
        return self->impl_->quantize_tensor(req, out);
    };

    return ConvertQuantBackend{
        .ctx = this,
        .calibrate_global_scale = +calibrate_cb,
        .begin_layer = +begin_layer_cb,
        .end_layer = +end_layer_cb,
        .quantize_tensor = +quantize_cb,
    };
}

} // namespace warp
