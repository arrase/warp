#include "bench_gpu_common.cuh"
#include "warpinfer/bench.hpp"
#include "warpinfer/cublaslt.hpp"
#include "warpinfer/l2_flush.hpp"
#include "warpinfer/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

using bench_detail::BenchSampleWindow;
using bench_detail::CaseTelemetry;
using bench_detail::cuda_check;
using bench_detail::finalize_result_telemetry;
using bench_detail::GpuBenchContext;
using bench_detail::ScopedCudaEvent;

constexpr size_t kWorkspaceBytes = 64ULL * 1024ULL * 1024ULL;
constexpr int kMaxHeuristicAlgos = 16;
constexpr int kAutotuneIters = 5;
constexpr uint64_t kL2FlushTokenThreshold = 64ULL;
constexpr std::array<uint64_t, 9> kDefaultMValues{
    1ULL, 2ULL, 4ULL, 8ULL, 16ULL, 32ULL, 64ULL, 512ULL, 4096ULL,
};
constexpr std::array<GemmRefPrecision, 4> kPrecisions{
    GemmRefPrecision::BF16,
    GemmRefPrecision::FP8,
    GemmRefPrecision::MXFP8,
    GemmRefPrecision::NVFP4,
};

void cublas_check(cublasStatus_t status, const char* context) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(context) + " failed with cublasStatus_t=" +
                                 std::to_string(static_cast<int>(status)));
    }
}

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

struct ScopedDeviceMem {
    void* ptr = nullptr;
    size_t bytes = 0;

    ScopedDeviceMem() = default;

    explicit ScopedDeviceMem(size_t alloc_bytes) : bytes(alloc_bytes) {
        if (bytes > 0U) {
            cuda_check(cudaMalloc(&ptr, bytes), "cudaMalloc");
        }
    }

    ~ScopedDeviceMem() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    ScopedDeviceMem(const ScopedDeviceMem&) = delete;
    ScopedDeviceMem& operator=(const ScopedDeviceMem&) = delete;
};

struct ScopedCublasLtHandle {
    const CublasLtSession& lt;
    cublasLtHandle_t handle = nullptr;

    explicit ScopedCublasLtHandle(const CublasLtSession& session) : lt(session) {
        cublas_check(lt.create(&handle), "cublasLtCreate");
    }

    ~ScopedCublasLtHandle() {
        if (handle != nullptr) {
            (void)lt.destroy(handle);
        }
    }

    ScopedCublasLtHandle(const ScopedCublasLtHandle&) = delete;
    ScopedCublasLtHandle& operator=(const ScopedCublasLtHandle&) = delete;
};

struct ScopedMatmulDesc {
    const CublasLtSession& lt;
    cublasLtMatmulDesc_t desc = nullptr;

    ScopedMatmulDesc(const CublasLtSession& session, cublasComputeType_t compute_type,
                     cudaDataType_t scale_type)
        : lt(session) {
        cublas_check(lt.matmul_desc_create(&desc, compute_type, scale_type),
                     "cublasLtMatmulDescCreate");
    }

    ~ScopedMatmulDesc() {
        if (desc != nullptr) {
            (void)lt.matmul_desc_destroy(desc);
        }
    }

    ScopedMatmulDesc(const ScopedMatmulDesc&) = delete;
    ScopedMatmulDesc& operator=(const ScopedMatmulDesc&) = delete;
};

struct ScopedMatrixLayout {
    const CublasLtSession& lt;
    cublasLtMatrixLayout_t layout = nullptr;

    ScopedMatrixLayout(const CublasLtSession& session, cudaDataType_t type, uint64_t rows,
                       uint64_t cols, int64_t ld)
        : lt(session) {
        cublas_check(lt.matrix_layout_create(&layout, type, rows, cols, ld),
                     "cublasLtMatrixLayoutCreate");
    }

    ~ScopedMatrixLayout() {
        if (layout != nullptr) {
            (void)lt.matrix_layout_destroy(layout);
        }
    }

    ScopedMatrixLayout(const ScopedMatrixLayout&) = delete;
    ScopedMatrixLayout& operator=(const ScopedMatrixLayout&) = delete;
};

struct ScopedMatmulPreference {
    const CublasLtSession& lt;
    cublasLtMatmulPreference_t pref = nullptr;

    explicit ScopedMatmulPreference(const CublasLtSession& session) : lt(session) {
        cublas_check(lt.matmul_preference_create(&pref), "cublasLtMatmulPreferenceCreate");
    }

    ~ScopedMatmulPreference() {
        if (pref != nullptr) {
            (void)lt.matmul_preference_destroy(pref);
        }
    }

    ScopedMatmulPreference(const ScopedMatmulPreference&) = delete;
    ScopedMatmulPreference& operator=(const ScopedMatmulPreference&) = delete;
};

cudaDataType_t ab_data_type(GemmRefPrecision precision) noexcept {
    switch (precision) {
    case GemmRefPrecision::BF16:
        return CUDA_R_16BF;
    case GemmRefPrecision::FP8:
    case GemmRefPrecision::MXFP8:
        return CUDA_R_8F_E4M3;
    case GemmRefPrecision::NVFP4:
        return CUDA_R_4F_E2M1;
    }
    return CUDA_R_16BF;
}

bool shape_supported_for_precision(GemmRefPrecision precision, GemmShape shape) noexcept {
    const auto max_dim = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (shape.n == 0ULL || shape.k == 0ULL || shape.n > max_dim || shape.k > max_dim) {
        return false;
    }
    if (precision == GemmRefPrecision::MXFP8 || precision == GemmRefPrecision::NVFP4) {
        return (shape.k % 32ULL) == 0ULL;
    }
    return true;
}

size_t matrix_buffer_bytes(GemmRefPrecision precision, uint64_t rows, uint64_t k) noexcept {
    switch (precision) {
    case GemmRefPrecision::BF16:
        return static_cast<size_t>(rows * k * 2ULL);
    case GemmRefPrecision::FP8:
    case GemmRefPrecision::MXFP8:
        return static_cast<size_t>(rows * k);
    case GemmRefPrecision::NVFP4:
        return static_cast<size_t>((rows * k) / 2ULL);
    }
    return 0U;
}

size_t scale_buffer_bytes(GemmRefPrecision precision, uint64_t rows, uint64_t k) noexcept {
    switch (precision) {
    case GemmRefPrecision::BF16:
        return 0U;
    case GemmRefPrecision::FP8:
        return sizeof(float);
    case GemmRefPrecision::MXFP8:
        return static_cast<size_t>(round_up_u64(rows, 128ULL) * round_up_u64(k / 32ULL, 4ULL));
    case GemmRefPrecision::NVFP4:
        return static_cast<size_t>(round_up_u64(rows, 128ULL) * round_up_u64(k / 16ULL, 4ULL));
    }
    return 0U;
}

void init_data_buffer(const ScopedDeviceMem& buf, GemmRefPrecision precision, cudaStream_t stream) {
    const int fill = (precision == GemmRefPrecision::BF16) ? 0x3C : 0x22;
    cuda_check(cudaMemsetAsync(buf.ptr, fill, buf.bytes, stream), "cudaMemsetAsync(data)");
}

void init_scale_buffer(const ScopedDeviceMem& buf, GemmRefPrecision precision,
                       cudaStream_t stream) {
    if (buf.bytes == 0U) {
        return;
    }
    if (precision == GemmRefPrecision::FP8) {
        static constexpr float kOne = 1.0F;
        cuda_check(cudaMemcpyAsync(buf.ptr, &kOne, sizeof(kOne), cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyAsync(fp8 scale)");
        return;
    }
    const int fill = (precision == GemmRefPrecision::NVFP4) ? 0x38 : 0x7F;
    cuda_check(cudaMemsetAsync(buf.ptr, fill, buf.bytes, stream), "cudaMemsetAsync(scale)");
}

void configure_matmul_desc(const CublasLtSession& lt, cublasLtMatmulDesc_t desc,
                           GemmRefPrecision precision, const void* scale_a, const void* scale_b) {
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    cublas_check(lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, trans_a),
                 "cublasLtMatmulDescSetAttribute(TRANSA)");
    cublas_check(lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, trans_b),
                 "cublasLtMatmulDescSetAttribute(TRANSB)");

    if (precision == GemmRefPrecision::BF16) {
        return;
    }
    if (precision == GemmRefPrecision::MXFP8 || precision == GemmRefPrecision::NVFP4) {
        const cublasLtMatmulMatrixScale_t scale_mode =
            (precision == GemmRefPrecision::NVFP4) ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublas_check(
            lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, scale_mode),
            "cublasLtMatmulDescSetAttribute(A_SCALE_MODE)");
        cublas_check(
            lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, scale_mode),
            "cublasLtMatmulDescSetAttribute(B_SCALE_MODE)");
    }
    cublas_check(lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale_a),
                 "cublasLtMatmulDescSetAttribute(A_SCALE_POINTER)");
    cublas_check(lt.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, scale_b),
                 "cublasLtMatmulDescSetAttribute(B_SCALE_POINTER)");
}

struct GemmExecEnv {
    const GpuBenchContext& ctx;
    const CublasLtSession& lt;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    void* workspace = nullptr;
    L2Flush& l2_flush;
    cudaStream_t stream = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    int warmup = 10;
    int iters = 50;
};

struct GemmMatmulCall {
    cublasLtMatmulDesc_t op = nullptr;
    const void* weight = nullptr;
    cublasLtMatrixLayout_t weight_layout = nullptr;
    const void* activation = nullptr;
    cublasLtMatrixLayout_t activation_layout = nullptr;
    void* output = nullptr;
    cublasLtMatrixLayout_t output_layout = nullptr;
};

CublasLtMatmulArgs make_matmul_args(const GemmExecEnv& env, const GemmMatmulCall& op,
                                    const float& alpha, const float& beta,
                                    const cublasLtMatmulAlgo_t& algo) noexcept {
    return CublasLtMatmulArgs{
        .handle = env.handle,
        .compute_desc = op.op,
        .alpha = std::as_bytes(std::span<const float, 1>(&alpha, 1U)).data(),
        .a = static_cast<const std::byte*>(op.weight),
        .a_desc = op.weight_layout,
        .b = static_cast<const std::byte*>(op.activation),
        .b_desc = op.activation_layout,
        .beta = std::as_bytes(std::span<const float, 1>(&beta, 1U)).data(),
        .c = static_cast<const std::byte*>(op.output),
        .c_desc = op.output_layout,
        .d = static_cast<std::byte*>(op.output),
        .d_desc = op.output_layout,
        .algo = &algo,
        .workspace = static_cast<std::byte*>(env.workspace),
        .workspace_size_in_bytes = kWorkspaceBytes,
        .stream = env.stream,
    };
}

std::optional<cublasLtMatmulAlgo_t> autotune_algo(const GemmExecEnv& env, const GemmMatmulCall& op,
                                                  bool need_l2_flush) {
    std::array<cublasLtMatmulHeuristicResult_t, kMaxHeuristicAlgos> heuristics{};
    int found = 0;
    const CublasLtHeuristicRequest heur_req{
        .handle = env.handle,
        .op_desc = op.op,
        .a_desc = op.weight_layout,
        .b_desc = op.activation_layout,
        .c_desc = op.output_layout,
        .d_desc = op.output_layout,
        .pref = env.pref,
    };
    const cublasStatus_t heur_status =
        env.lt.matmul_algo_get_heuristic(heur_req, heuristics, found);
    if (heur_status != CUBLAS_STATUS_SUCCESS || found <= 0) {
        return std::nullopt;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    std::optional<cublasLtMatmulAlgo_t> best_algo;
    double best_ms = std::numeric_limits<double>::infinity();

    const int count = std::min(found, kMaxHeuristicAlgos);
    for (int idx = 0; idx < count; ++idx) {
        const auto& cand = heuristics[static_cast<size_t>(idx)];
        if (cand.state != CUBLAS_STATUS_SUCCESS || cand.workspaceSize > kWorkspaceBytes) {
            continue;
        }
        const CublasLtMatmulArgs args = make_matmul_args(env, op, alpha, beta, cand.algo);
        if (env.lt.matmul(args) != CUBLAS_STATUS_SUCCESS) {
            (void)cudaGetLastError();
            continue;
        }
        if (cudaStreamSynchronize(env.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }

        std::array<double, kAutotuneIters> trial_ms{};
        bool trial_ok = true;
        for (int iter = 0; iter < kAutotuneIters; ++iter) {
            if (need_l2_flush && env.l2_flush.flush(env.stream) != cudaSuccess) {
                trial_ok = false;
                break;
            }
            if (cudaEventRecord(env.start_event, env.stream) != cudaSuccess) {
                trial_ok = false;
                break;
            }
            if (env.lt.matmul(args) != CUBLAS_STATUS_SUCCESS) {
                trial_ok = false;
                break;
            }
            if (cudaEventRecord(env.stop_event, env.stream) != cudaSuccess ||
                cudaEventSynchronize(env.stop_event) != cudaSuccess) {
                trial_ok = false;
                break;
            }
            float elapsed_ms = 0.0f;
            if (cudaEventElapsedTime(&elapsed_ms, env.start_event, env.stop_event) != cudaSuccess) {
                trial_ok = false;
                break;
            }
            trial_ms[static_cast<size_t>(iter)] = static_cast<double>(elapsed_ms);
        }
        if (!trial_ok) {
            (void)cudaGetLastError();
            continue;
        }
        std::ranges::sort(trial_ms);
        const double median_ms = trial_ms[kAutotuneIters / 2];
        if (median_ms < best_ms) {
            best_ms = median_ms;
            best_algo = cand.algo;
        }
    }
    return best_algo;
}

std::optional<BenchCase>
benchmark_gemm_case(const GemmExecEnv& env, GemmRefPrecision precision, GemmShape shape, uint64_t m,
                    const ScopedDeviceMem& weight_buf, const ScopedDeviceMem& scale_a_buf,
                    cublasLtMatrixLayout_t weight_layout, const ProberRoofline& roofline) {
    const cudaDataType_t ab_type = ab_data_type(precision);
    const ScopedDeviceMem act_buf(matrix_buffer_bytes(precision, m, shape.k));
    const ScopedDeviceMem out_buf(static_cast<size_t>(shape.n * m * 2ULL));
    const ScopedDeviceMem scale_b_buf(scale_buffer_bytes(precision, m, shape.k));
    init_data_buffer(act_buf, precision, env.stream);
    cuda_check(cudaMemsetAsync(out_buf.ptr, 0, out_buf.bytes, env.stream),
               "cudaMemsetAsync(output)");
    init_scale_buffer(scale_b_buf, precision, env.stream);

    const ScopedMatmulDesc op_desc(env.lt, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    configure_matmul_desc(env.lt, op_desc.desc, precision, scale_a_buf.ptr, scale_b_buf.ptr);

    const ScopedMatrixLayout act_layout(env.lt, ab_type, shape.k, m, static_cast<int64_t>(shape.k));
    const ScopedMatrixLayout out_layout(env.lt, CUDA_R_16BF, shape.n, m,
                                        static_cast<int64_t>(shape.n));

    const GemmMatmulCall call{
        .op = op_desc.desc,
        .weight = weight_buf.ptr,
        .weight_layout = weight_layout,
        .activation = act_buf.ptr,
        .activation_layout = act_layout.layout,
        .output = out_buf.ptr,
        .output_layout = out_layout.layout,
    };

    const bool need_l2_flush = (weight_buf.bytes <= 2ULL * env.ctx.probe_res.l2_cache_bytes) ||
                               (m <= kL2FlushTokenThreshold);
    const auto best_algo = autotune_algo(env, call, need_l2_flush);
    if (!best_algo.has_value()) {
        return std::nullopt;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const CublasLtMatmulArgs matmul_args = make_matmul_args(env, call, alpha, beta, *best_algo);
    BenchSampleWindow window(env.ctx);

    for (int i = 0; i < env.warmup; ++i) {
        cublas_check(env.lt.matmul(matmul_args), "cublasLtMatmul(warmup)");
    }
    cuda_check(cudaStreamSynchronize(env.stream), "cudaStreamSynchronize(warmup)");

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(env.iters));
    for (int i = 0; i < env.iters; ++i) {
        if (need_l2_flush) {
            cuda_check(env.l2_flush.flush(env.stream), "L2Flush::flush");
        }
        cuda_check(cudaEventRecord(env.start_event, env.stream), "cudaEventRecord(start)");
        cublas_check(env.lt.matmul(matmul_args), "cublasLtMatmul");
        cuda_check(cudaEventRecord(env.stop_event, env.stream), "cudaEventRecord(stop)");
        cuda_check(cudaEventSynchronize(env.stop_event), "cudaEventSynchronize");

        float elapsed_ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&elapsed_ms, env.start_event, env.stop_event),
                   "cudaEventElapsedTime");
        samples.push_back(static_cast<double>(elapsed_ms));
        if (i == 0 || (i + 1) == env.iters) {
            window.sample_peak();
        }
    }

    const CaseTelemetry telemetry = window.finish();
    const BenchStats stats = compute_stats(samples);
    const GemmRefMetrics metrics =
        compute_gemm_ref_metrics(precision, shape.n, shape.k, m, stats.p50, roofline);

    BenchCase bench_case;
    bench_case.id = "gemm_ref_" + std::string(gemm_ref_precision_name(precision)) + "_n" +
                    std::to_string(shape.n) + "_k" + std::to_string(shape.k) + "_m" +
                    std::to_string(m);
    bench_case.level = "L1";
    bench_case.suite = "gemm_ref";
    bench_case.metric = "gemm_latency";
    bench_case.unit = "ms";
    bench_case.direction = "lower_is_better";
    bench_case.stats = stats;
    bench_case.vram_peak_mib = telemetry.vram_peak_mib;
    bench_case.pinned_ram_peak_mib = 0.0;
    bench_case.rss_peak_mib = telemetry.rss_peak_mib;
    bench_case.mbu_pct = metrics.mbu_pct;
    bench_case.mfu_pct = metrics.mfu_pct;
    bench_case.telemetry = telemetry.telemetry;
    return bench_case;
}

} // namespace

BenchResult run_gemm_ref_bench(const GemmRefBenchOptions& options) {
    if (options.device_index < 0) {
        throw std::invalid_argument("device_index must be >= 0");
    }
    if (options.warmup < kMinWarmupIters) {
        throw std::invalid_argument("warmup must be >= 1");
    }
    if (options.iters < kMinL1Iters) {
        throw std::invalid_argument("L1 benchmarks require iters >= 30");
    }
    if (options.file_path.empty()) {
        throw std::invalid_argument("file_path must not be empty");
    }

    const std::span<const uint64_t> m_values = options.m_values.empty()
                                                   ? std::span<const uint64_t>(kDefaultMValues)
                                                   : std::span<const uint64_t>(options.m_values);
    const auto max_m = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    for (uint64_t m : m_values) {
        if (m == 0ULL || m > max_m) {
            throw std::invalid_argument("m_values entries must be in [1, INT32_MAX]");
        }
    }

    auto opened = WarpFile::open(std::filesystem::path(options.file_path));
    if (!opened.ok()) {
        throw std::runtime_error("failed to open .warp file '" + options.file_path +
                                 "': " + opened.error);
    }
    const WarpFile& file = *opened.value;

    std::optional<std::string> model_id;
    if (file.find_section("meta") != nullptr) {
        auto meta_text = file.read_section_text("meta");
        if (meta_text.ok()) {
            model_id = extract_meta_model_id(*meta_text.value);
        }
    }

    auto index_res = file.load_tensor_index();
    if (!index_res.ok()) {
        throw std::runtime_error("failed to load tensors.index: " + index_res.error);
    }
    const std::vector<GemmShape> shapes = extract_gemm_ref_shapes(*index_res.value);
    if (shapes.empty()) {
        throw std::runtime_error("no 2D dense or embeddings tensors found in .warp index");
    }

    const CublasLtSession& lt = CublasLtSession::shared();
    if (!lt.available()) {
        throw std::runtime_error("libcublasLt.so.13 is unavailable via dlopen");
    }

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    result.model_id = std::move(model_id);
    result.model_sha256 = file.header_sha256_hex();

    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});
    const ScopedCublasLtHandle lt_handle(lt);
    const ScopedMatmulPreference pref(lt);
    cublas_check(lt.matmul_preference_set_attribute(
                     pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, kWorkspaceBytes),
                 "cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES)");

    const ScopedCudaStream stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;

    const ScopedDeviceMem workspace(kWorkspaceBytes);
    cuda_check(cudaMemsetAsync(workspace.ptr, 0, workspace.bytes, stream.stream),
               "cudaMemsetAsync(workspace)");

    L2Flush l2_flush(ctx.probe_res.l2_cache_bytes);

    const GemmExecEnv env{
        .ctx = ctx,
        .lt = lt,
        .handle = lt_handle.handle,
        .pref = pref.pref,
        .workspace = workspace.ptr,
        .l2_flush = l2_flush,
        .stream = stream.stream,
        .start_event = start_event.event,
        .stop_event = stop_event.event,
        .warmup = options.warmup,
        .iters = options.iters,
    };

    result.cases.reserve(shapes.size() * kPrecisions.size() * m_values.size());
    for (const GemmRefPrecision precision : kPrecisions) {
        const cudaDataType_t ab_type = ab_data_type(precision);
        for (const GemmShape shape : shapes) {
            if (!shape_supported_for_precision(precision, shape)) {
                continue;
            }
            const ScopedDeviceMem weight_buf(matrix_buffer_bytes(precision, shape.n, shape.k));
            const ScopedDeviceMem scale_a_buf(scale_buffer_bytes(precision, shape.n, shape.k));
            init_data_buffer(weight_buf, precision, stream.stream);
            init_scale_buffer(scale_a_buf, precision, stream.stream);

            const ScopedMatrixLayout weight_layout(lt, ab_type, shape.k, shape.n,
                                                   static_cast<int64_t>(shape.k));
            for (const uint64_t m : m_values) {
                if (auto bench_case =
                        benchmark_gemm_case(env, precision, shape, m, weight_buf, scale_a_buf,
                                            weight_layout.layout, roofline);
                    bench_case.has_value()) {
                    result.cases.push_back(std::move(*bench_case));
                }
            }
        }
    }

    if (result.cases.empty()) {
        throw std::runtime_error("gemm_ref produced zero valid benchmark cases");
    }

    finalize_result_telemetry(result);
    return result;
}

} // namespace warpinfer
