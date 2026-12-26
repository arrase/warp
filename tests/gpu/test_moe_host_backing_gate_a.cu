// Empirical A/B Gate A silicon & host-RAM probe (Phase 14):
// Benchmarks cold-expert host backing policies on real GPU + Host RAM using Warp's
// `warp_prober_run` and `PinnedHostMemory` (`HostMlocked` vs `CudaPinned`):
//   - Workload 1: Single-expert background promotion (3,346,432 B) overlapped with GPU compute
//                 (A1: HostMlocked DirectMemcpy on dedicated background thread vs A2: CudaPinned).
//   - Workload 2: Per-layer prefill streaming of 32 cold experts (~102 MiB) overlapped with GPU
//                 compute (A1: HostMlocked + 16 MiB CudaPinned double-buffered ring vs
//                 A1b: HostMlocked DirectMemcpy worker vs A2: full CudaPinned).
//   - Workload 3: 8-thread CPU streaming read bandwidth over random 3,346,432 B expert blobs
//                 (A1: HostMlocked vs A2: CudaPinned).

#include "warp.h"
#include "warp/host_memory.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/prober_core.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace warp {
namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr uint64_t kExpertBlobBytes = 3346432ULL; // 817 * 4096 B
constexpr uint64_t kPool12gTotalBytes = 3840ULL * kExpertBlobBytes;
constexpr uint64_t kPool17gTotalBytes = 10240ULL * 1769472ULL;
constexpr size_t kNativePoolExperts = 256U;
constexpr size_t kSanitizerPoolExperts = 32U;
constexpr size_t kNativeStreamExperts = 32U;
constexpr size_t kSanitizerStreamExperts = 8U;
constexpr size_t kRingSlots = 2U;
constexpr size_t kRingExpertsPerSlot = 2U;
constexpr size_t kRingSlotBytes = 8ULL * static_cast<size_t>(kMiB);
constexpr size_t kRingTotalBytes = kRingSlots * kRingSlotBytes; // 16 MiB
constexpr size_t kCpuReadThreads = 8U;
constexpr uint8_t kVramSentinel = 0xA5U;
constexpr uint8_t kHostSentinel = 0xBBU;
constexpr uint32_t kComputeBlockThreads = 256U;

static_assert(kRingExpertsPerSlot * kExpertBlobBytes <= kRingSlotBytes);
static_assert(kExpertBlobBytes % sizeof(uint64_t) == 0ULL);

[[nodiscard]] bool is_under_compute_sanitizer() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find("compute-sanitizer") != std::string::npos ||
            line.find("libsanitizer") != std::string::npos) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

[[nodiscard]] double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

[[nodiscard]] double mib_of(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(kMiB);
}

[[nodiscard]] double gib_of(uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(kGiB);
}

class ScopedCudaStream {
  public:
    ScopedCudaStream() = default;
    ~ScopedCudaStream() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    [[nodiscard]] cudaError_t create_non_blocking() noexcept {
        return cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

  private:
    cudaStream_t stream_ = nullptr;
};

class ScopedCudaEvent {
  public:
    ScopedCudaEvent() = default;
    ~ScopedCudaEvent() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent(ScopedCudaEvent&&) = delete;
    ScopedCudaEvent& operator=(ScopedCudaEvent&&) = delete;

    [[nodiscard]] cudaError_t create(unsigned int flags = cudaEventDefault) noexcept {
        return cudaEventCreateWithFlags(&event_, flags);
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

  private:
    cudaEvent_t event_ = nullptr;
};

class EpochBarrier {
  public:
    explicit EpochBarrier(size_t count) noexcept : threshold_(count), waiting_(count) {}

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mu_);
        const uint64_t gen = generation_;
        if (--waiting_ == 0U) {
            ++generation_;
            waiting_ = threshold_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&]() { return generation_ != gen; });
        }
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    size_t threshold_ = 0U;
    size_t waiting_ = 0U;
    uint64_t generation_ = 0ULL;
};

class BackgroundCopyWorker {
  public:
    explicit BackgroundCopyWorker(int device_index)
        : thread_([this, device_index]() { run_loop(device_index); }) {}

    ~BackgroundCopyWorker() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_work_.notify_one();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    BackgroundCopyWorker(const BackgroundCopyWorker&) = delete;
    BackgroundCopyWorker& operator=(const BackgroundCopyWorker&) = delete;
    BackgroundCopyWorker(BackgroundCopyWorker&&) = delete;
    BackgroundCopyWorker& operator=(BackgroundCopyWorker&&) = delete;

    void submit(std::function<void()> task) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            task_ = std::move(task);
            busy_ = true;
        }
        cv_work_.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&]() { return !busy_; });
    }

  private:
    void run_loop(int device_index) {
        (void)cudaSetDevice(device_index);
        while (true) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [&]() { return stop_ || busy_; });
                if (stop_ && !busy_) {
                    return;
                }
                fn = std::move(task_);
            }
            fn();
            {
                const std::lock_guard<std::mutex> lock(mu_);
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void()> task_;
    bool busy_ = false;
    bool stop_ = false;
    std::thread thread_;
};

// Bounded contractive FMA loop saturating SMs without GDDR7 bandwidth contention.
__global__ void synthetic_compute_kernel(float* out, uint32_t iters) {
    const uint32_t gid = (blockIdx.x * blockDim.x) + threadIdx.x;
    const float k = 0.50F + (static_cast<float>(gid & 15U) * 1e-4F);
    float a = 0.25F + (static_cast<float>(gid & 255U) * 1e-3F);
    float b = 0.50F;
    float c = 0.75F;
    float d = 0.35F;
#pragma unroll 1
    for (uint32_t i = 0U; i < iters; ++i) {
        a = fmaf(a, k, 0.375F);
        b = fmaf(b, k, a * 0.45F);
        c = fmaf(c, k, b * 0.45F);
        d = fmaf(d, k, c * 0.45F);
    }
    out[gid] = a + b + c + d;
}

void fill_expert_pools_parallel(std::byte* mlocked_base, std::byte* pinned_base,
                                size_t num_experts) {
    constexpr size_t kWordsPerExpert = static_cast<size_t>(kExpertBlobBytes / sizeof(uint64_t));
    constexpr uint64_t kSentinelWord = 0xA5A5A5A5A5A5A5A5ULL;
    const size_t workers = std::min<size_t>(kCpuReadThreads, std::max<size_t>(1U, num_experts));

    std::vector<std::thread> threads;
    threads.reserve(workers);
    for (size_t t = 0U; t < workers; ++t) {
        threads.emplace_back([=]() {
            for (size_t e = t; e < num_experts; e += workers) {
                const size_t byte_off = e * static_cast<size_t>(kExpertBlobBytes);
                auto* const dst_m = reinterpret_cast<uint64_t*>(mlocked_base + byte_off);
                auto* const dst_p = reinterpret_cast<uint64_t*>(pinned_base + byte_off);
                const uint64_t exp_seed = (static_cast<uint64_t>(e) + 1ULL) * 0x9E3779B97F4A7C15ULL;
                for (size_t w = 0U; w < kWordsPerExpert; ++w) {
                    uint64_t v =
                        exp_seed ^ ((static_cast<uint64_t>(w) + 1ULL) * 0xBF58476D1CE4E5B9ULL);
                    v |= 0x0101010101010101ULL;
                    if (v == kSentinelWord) {
                        v ^= 0x3C3C3C3C3C3C3C3CULL;
                    }
                    dst_m[w] = v;
                    dst_p[w] = v;
                }
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
}

[[nodiscard]] uint64_t read_blob_checksum(const std::byte* blob_ptr) noexcept {
    constexpr size_t kWordsPerExpert = static_cast<size_t>(kExpertBlobBytes / sizeof(uint64_t));
    const auto* const words = reinterpret_cast<const uint64_t*>(blob_ptr);
    uint64_t a0 = 0ULL;
    uint64_t a1 = 0ULL;
    uint64_t a2 = 0ULL;
    uint64_t a3 = 0ULL;
    size_t i = 0U;
    for (; i + 4U <= kWordsPerExpert; i += 4U) {
        a0 += words[i];
        a1 ^= words[i + 1U];
        a2 += words[i + 2U];
        a3 ^= words[i + 3U];
    }
    for (; i < kWordsPerExpert; ++i) {
        a0 += words[i];
    }
    return a0 ^ a1 ^ a2 ^ a3;
}

class MoeHostBackingGateATest : public ::testing::Test {
  protected:
    struct SharedState {
        bool under_sanitizer = false;
        warp_prober_result_t prober{};
        size_t pool_experts = 0U;
        size_t stream_experts = 0U;
        uint32_t warmup_iters = 0U;
        uint32_t bench_iters = 0U;
        uint32_t comp_grid = 0U;
        uint32_t w1_compute_iters = 0U;
        uint32_t w2_compute_iters = 0U;

        std::unique_ptr<PinnedHostMemory> host_mgr;
        PinnedHostMemory::HostMlocked mlocked_pool;
        PinnedHostMemory::CudaPinned pinned_pool;
        PinnedHostMemory::CudaPinned staging_ring;

        CudaDeviceArena vram_promo_dst;
        CudaDeviceArena vram_stream_dst;
        CudaDeviceArena vram_comp_out;

        ScopedCudaStream compute_stream;
        ScopedCudaStream copy_stream;
        std::unique_ptr<BackgroundCopyWorker> copy_worker;
    };

    static void SetUpTestSuite() {
        auto st = std::make_unique<SharedState>();
        st->under_sanitizer = is_under_compute_sanitizer();
        st->pool_experts = st->under_sanitizer ? kSanitizerPoolExperts : kNativePoolExperts;
        st->stream_experts = st->under_sanitizer ? kSanitizerStreamExperts : kNativeStreamExperts;
        st->warmup_iters = st->under_sanitizer ? 0U : 5U;
        st->bench_iters = st->under_sanitizer ? 1U : 30U;

        st->prober.struct_size = static_cast<uint32_t>(sizeof(warp_prober_result_t));
        warp_prober_options_t probe_opts{};
        probe_opts.struct_size = static_cast<uint32_t>(sizeof(warp_prober_options_t));
        probe_opts.device_index = 0;
        probe_opts.flags =
            st->under_sanitizer ? WARP_PROBER_FLAG_SKIP_BENCHMARKS : WARP_PROBER_FLAG_NONE;
        ASSERT_EQ(warp_prober_run(&probe_opts, &st->prober), WARP_OK);

        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        ASSERT_EQ(st->compute_stream.create_non_blocking(), cudaSuccess);
        ASSERT_EQ(st->copy_stream.create_non_blocking(), cudaSuccess);

        const uint64_t pool_bytes = static_cast<uint64_t>(st->pool_experts) * kExpertBlobBytes;
        const uint64_t pool_driver_ram = pinned_driver_ram_overhead_bytes(pool_bytes);
        const uint64_t pool_mmu_vram = pinned_mmu_vram_overhead_bytes(pool_bytes);
        const uint64_t ring_driver_ram = pinned_driver_ram_overhead_bytes(kRingTotalBytes);
        const uint64_t ring_mmu_vram = pinned_mmu_vram_overhead_bytes(kRingTotalBytes);
        const uint64_t required_host_ram = (2ULL * pool_bytes) + pool_driver_ram + kRingTotalBytes +
                                           ring_driver_ram + (64ULL * kMiB);

        if (st->prober.effective_host_avail_bytes < required_host_ram) {
            skip_reason_ = "insufficient host RAM for Gate A dual cold-expert pool";
            return;
        }

        st->host_mgr = std::make_unique<PinnedHostMemory>(required_host_ram,
                                                          pool_mmu_vram + ring_mmu_vram + kMiB);

        auto mlock_out = st->host_mgr->reserve_mlocked(static_cast<size_t>(pool_bytes));
        ASSERT_TRUE(mlock_out.ok()) << mlock_out.error;
        st->mlocked_pool = std::move(*mlock_out.block);

        auto pinned_out = st->host_mgr->reserve_unregistered(static_cast<size_t>(pool_bytes));
        ASSERT_TRUE(pinned_out.ok()) << pinned_out.error;
        st->pinned_pool = std::move(*pinned_out.block);

        auto ring_out = st->host_mgr->reserve_unregistered(kRingTotalBytes);
        ASSERT_TRUE(ring_out.ok()) << ring_out.error;
        st->staging_ring = std::move(*ring_out.block);

        fill_expert_pools_parallel(st->mlocked_pool.data(), st->pinned_pool.data(),
                                   st->pool_experts);
        std::memset(st->staging_ring.data(), 0x33, st->staging_ring.mapped_size());

        const auto pin_pool_res = st->pinned_pool.pin_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(pin_pool_res.ok()) << pin_pool_res.error;
        const auto pin_ring_res = st->staging_ring.pin_with_cuda(HostRegisterMode::Portable);
        ASSERT_TRUE(pin_ring_res.ok()) << pin_ring_res.error;

        auto promo_vram = CudaDeviceArena::allocate(static_cast<size_t>(kExpertBlobBytes));
        ASSERT_TRUE(promo_vram.ok()) << promo_vram.error;
        st->vram_promo_dst = std::move(*promo_vram.value);

        const size_t stream_vram_bytes = st->stream_experts * static_cast<size_t>(kExpertBlobBytes);
        auto stream_vram = CudaDeviceArena::allocate(stream_vram_bytes);
        ASSERT_TRUE(stream_vram.ok()) << stream_vram.error;
        st->vram_stream_dst = std::move(*stream_vram.value);

        st->comp_grid = std::max<uint32_t>(1U, st->prober.sm_count * 4U);
        const size_t comp_out_bytes =
            static_cast<size_t>(st->comp_grid) * kComputeBlockThreads * sizeof(float);
        auto comp_vram = CudaDeviceArena::allocate(comp_out_bytes);
        ASSERT_TRUE(comp_vram.ok()) << comp_vram.error;
        st->vram_comp_out = std::move(*comp_vram.value);

        // Calibrate synthetic compute kernel to ~1.0 ms (Workload 1) and ~4.0 ms (Workload 2).
        if (st->under_sanitizer) {
            st->w1_compute_iters = 64U;
            st->w2_compute_iters = 128U;
        } else {
            constexpr uint32_t kProbeIters = 16384U;
            ScopedCudaEvent e0;
            ScopedCudaEvent e1;
            ASSERT_EQ(e0.create(), cudaSuccess);
            ASSERT_EQ(e1.create(), cudaSuccess);
            auto* const comp_ptr = static_cast<float*>(st->vram_comp_out.data());
            synthetic_compute_kernel<<<st->comp_grid, kComputeBlockThreads, 0,
                                       st->compute_stream.get()>>>(comp_ptr, kProbeIters);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(st->compute_stream.get()), cudaSuccess);

            ASSERT_EQ(cudaEventRecord(e0.get(), st->compute_stream.get()), cudaSuccess);
            synthetic_compute_kernel<<<st->comp_grid, kComputeBlockThreads, 0,
                                       st->compute_stream.get()>>>(comp_ptr, kProbeIters);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            ASSERT_EQ(cudaEventRecord(e1.get(), st->compute_stream.get()), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(st->compute_stream.get()), cudaSuccess);

            float probe_ms = 0.0F;
            ASSERT_EQ(cudaEventElapsedTime(&probe_ms, e0.get(), e1.get()), cudaSuccess);
            ASSERT_GT(probe_ms, 0.0F);
            const double iters_per_ms = static_cast<double>(kProbeIters) / probe_ms;
            st->w1_compute_iters = static_cast<uint32_t>(
                std::clamp(std::llround(iters_per_ms * 1.0), 256LL, 4000000LL));
            st->w2_compute_iters = static_cast<uint32_t>(
                std::clamp(std::llround(iters_per_ms * 4.0), 512LL, 16000000LL));
        }

        st->copy_worker = std::make_unique<BackgroundCopyWorker>(0);

        std::printf("[GATE_A] hw gpu=\"%s\" sms=%u pcie_gen=%u pcie_w=%u prober_h2d_gbs=%.2f "
                    "prober_ddr_gbs=%.2f host_avail_gib=%.2f pool_experts=%zu pool_mib=%.2f "
                    "mlocked=%u mlock_warn=\"%s\"\n",
                    st->prober.gpu_name, st->prober.sm_count, st->prober.pcie_curr_gen,
                    st->prober.pcie_curr_width, st->prober.pcie_h2d_gbs, st->prober.ddr_bw_gbs,
                    gib_of(st->prober.effective_host_avail_bytes), st->pool_experts,
                    mib_of(pool_bytes), st->mlocked_pool.is_mlocked() ? 1U : 0U,
                    mlock_out.warning.c_str());

        std::printf(
            "[GATE_A] tax_extrapolation pool_12g_gib=%.2f pinned36_ram_mib=%.2f "
            "pinned512_vram_mib=%.2f | pool_17g_gib=%.2f pinned36_ram_mib=%.2f "
            "pinned512_vram_mib=%.2f | ring16m_ram_mib=%.2f ring16m_vram_kib=%.1f\n",
            gib_of(kPool12gTotalBytes),
            mib_of(pinned_driver_ram_overhead_bytes(kPool12gTotalBytes)),
            mib_of(pinned_mmu_vram_overhead_bytes(kPool12gTotalBytes)), gib_of(kPool17gTotalBytes),
            mib_of(pinned_driver_ram_overhead_bytes(kPool17gTotalBytes)),
            mib_of(pinned_mmu_vram_overhead_bytes(kPool17gTotalBytes)), mib_of(ring_driver_ram),
            static_cast<double>(ring_mmu_vram) / static_cast<double>(kKiB));
        std::fflush(stdout);

        state_ = std::move(st);
    }

    static void TearDownTestSuite() { state_.reset(); }

    void SetUp() override {
        if (!skip_reason_.empty()) {
            GTEST_SKIP() << skip_reason_;
        }
        ASSERT_NE(state_, nullptr);
    }

    static std::unique_ptr<SharedState> state_;
    static std::string skip_reason_;
};

std::unique_ptr<MoeHostBackingGateATest::SharedState> MoeHostBackingGateATest::state_;
std::string MoeHostBackingGateATest::skip_reason_;

void verify_vram_matches_host(const void* vram_ptr, const std::byte* expected_host, size_t bytes,
                              cudaStream_t stream) {
    std::vector<std::byte> readback(bytes, static_cast<std::byte>(kHostSentinel));
    ASSERT_EQ(cudaMemcpyAsync(readback.data(), vram_ptr, bytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(std::memcmp(readback.data(), expected_host, bytes), 0);
}

void verify_compute_out_valid(const void* vram_comp_out, size_t count, cudaStream_t stream) {
    std::vector<float> host_out(count, -1.0F);
    ASSERT_EQ(cudaMemcpyAsync(host_out.data(), vram_comp_out, count * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < count; ++i) {
        ASSERT_TRUE(std::isfinite(host_out[i])) << "non-finite compute output idx=" << i;
        ASSERT_GT(host_out[i], 0.5F) << "unexpected sentinel/zero compute output idx=" << i;
    }
}

TEST_F(MoeHostBackingGateATest, Workload1BackgroundPromotion) {
    SharedState& st = *state_;
    auto* const comp_ptr = static_cast<float*>(st.vram_comp_out.data());
    const size_t comp_elems = static_cast<size_t>(st.comp_grid) * kComputeBlockThreads;

    ScopedCudaEvent comp_start;
    ScopedCudaEvent comp_end;
    ScopedCudaEvent copy_start;
    ScopedCudaEvent copy_end;
    ASSERT_EQ(comp_start.create(), cudaSuccess);
    ASSERT_EQ(comp_end.create(), cudaSuccess);
    ASSERT_EQ(copy_start.create(), cudaSuccess);
    ASSERT_EQ(copy_end.create(), cudaSuccess);

    // Baseline standalone compute duration on compute_stream.
    for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w1_compute_iters);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);

    double baseline_gpu_us = 0.0;
    double baseline_wall_us = 0.0;
    for (uint32_t it = 0U; it < st.bench_iters; ++it) {
        const auto t0 = SteadyClock::now();
        ASSERT_EQ(cudaEventRecord(comp_start.get(), st.compute_stream.get()), cudaSuccess);
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w1_compute_iters);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(comp_end.get(), st.compute_stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
        const auto t1 = SteadyClock::now();
        float gpu_ms = 0.0F;
        ASSERT_EQ(cudaEventElapsedTime(&gpu_ms, comp_start.get(), comp_end.get()), cudaSuccess);
        baseline_gpu_us += static_cast<double>(gpu_ms) * 1000.0;
        baseline_wall_us += elapsed_us(t0, t1);
    }
    baseline_gpu_us /= static_cast<double>(st.bench_iters);
    baseline_wall_us /= static_cast<double>(st.bench_iters);

    // (A1) HostMlocked DirectMemcpy on dedicated background worker thread.
    const auto run_a1_once = [&](size_t expert_idx, double& comp_gpu_us, double& comp_wall_us,
                                 double& submit_us, double& promo_us, double& wall_promo_us) {
        const std::byte* const src =
            st.mlocked_pool.data() + (expert_idx * static_cast<size_t>(kExpertBlobBytes));
        cudaError_t copy_err = cudaSuccess;
        SteadyClock::time_point t_copy_done{};

        const auto t0 = SteadyClock::now();
        ASSERT_EQ(cudaEventRecord(copy_start.get(), st.copy_stream.get()), cudaSuccess);
        st.copy_worker->submit([&]() {
            copy_err = cudaMemcpyAsync(st.vram_promo_dst.data(), src,
                                       static_cast<size_t>(kExpertBlobBytes),
                                       cudaMemcpyHostToDevice, st.copy_stream.get());
            if (copy_err == cudaSuccess) {
                copy_err = cudaEventRecord(copy_end.get(), st.copy_stream.get());
            }
            if (copy_err == cudaSuccess) {
                copy_err = cudaStreamSynchronize(st.copy_stream.get());
            }
            t_copy_done = SteadyClock::now();
        });

        const cudaError_t e_start = cudaEventRecord(comp_start.get(), st.compute_stream.get());
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w1_compute_iters);
        const cudaError_t e_launch = cudaGetLastError();
        const cudaError_t e_end = cudaEventRecord(comp_end.get(), st.compute_stream.get());
        const auto t_submit = SteadyClock::now();
        const cudaError_t e_sync = cudaStreamSynchronize(st.compute_stream.get());
        const auto t_comp_done = SteadyClock::now();

        st.copy_worker->wait();
        ASSERT_EQ(e_start, cudaSuccess);
        ASSERT_EQ(e_launch, cudaSuccess);
        ASSERT_EQ(e_end, cudaSuccess);
        ASSERT_EQ(e_sync, cudaSuccess);
        ASSERT_EQ(copy_err, cudaSuccess);

        float comp_ms = 0.0F;
        float copy_ms = 0.0F;
        ASSERT_EQ(cudaEventElapsedTime(&comp_ms, comp_start.get(), comp_end.get()), cudaSuccess);
        ASSERT_EQ(cudaEventElapsedTime(&copy_ms, copy_start.get(), copy_end.get()), cudaSuccess);
        comp_gpu_us = static_cast<double>(comp_ms) * 1000.0;
        comp_wall_us = elapsed_us(t0, t_comp_done);
        submit_us = elapsed_us(t0, t_submit);
        promo_us = static_cast<double>(copy_ms) * 1000.0;
        wall_promo_us = elapsed_us(t0, t_copy_done);
    };

    // Correctness verification with 0xA5 sentinel pre-fill for A1.
    ASSERT_EQ(cudaMemsetAsync(st.vram_promo_dst.data(), kVramSentinel,
                              static_cast<size_t>(kExpertBlobBytes), st.copy_stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(st.vram_comp_out.data(), kVramSentinel, st.vram_comp_out.size(),
                              st.compute_stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
    {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        double wpr = 0.0;
        const size_t verify_idx = 3U % st.pool_experts;
        ASSERT_NO_FATAL_FAILURE(run_a1_once(verify_idx, cg, cw, sub, pr, wpr));
        ASSERT_NO_FATAL_FAILURE(verify_vram_matches_host(
            st.vram_promo_dst.data(),
            st.mlocked_pool.data() + (verify_idx * static_cast<size_t>(kExpertBlobBytes)),
            static_cast<size_t>(kExpertBlobBytes), st.copy_stream.get()));
        ASSERT_NO_FATAL_FAILURE(
            verify_compute_out_valid(st.vram_comp_out.data(), comp_elems, st.compute_stream.get()));
    }

    for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        double wpr = 0.0;
        ASSERT_NO_FATAL_FAILURE(run_a1_once(w % st.pool_experts, cg, cw, sub, pr, wpr));
    }

    double a1_comp_gpu_us = 0.0;
    double a1_comp_wall_us = 0.0;
    double a1_submit_us = 0.0;
    double a1_promo_us = 0.0;
    double a1_wall_promo_us = 0.0;
    for (uint32_t it = 0U; it < st.bench_iters; ++it) {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        double wpr = 0.0;
        ASSERT_NO_FATAL_FAILURE(run_a1_once((it * 5U) % st.pool_experts, cg, cw, sub, pr, wpr));
        a1_comp_gpu_us += cg;
        a1_comp_wall_us += cw;
        a1_submit_us += sub;
        a1_promo_us += pr;
        a1_wall_promo_us += wpr;
    }
    a1_comp_gpu_us /= static_cast<double>(st.bench_iters);
    a1_comp_wall_us /= static_cast<double>(st.bench_iters);
    a1_submit_us /= static_cast<double>(st.bench_iters);
    a1_promo_us /= static_cast<double>(st.bench_iters);
    a1_wall_promo_us /= static_cast<double>(st.bench_iters);

    // (A2) CudaPinned direct async cudaMemcpyAsync on copy_stream.
    const auto run_a2_once = [&](size_t expert_idx, double& comp_gpu_us, double& comp_wall_us,
                                 double& submit_us, double& promo_us) {
        const std::byte* const src =
            st.pinned_pool.data() + (expert_idx * static_cast<size_t>(kExpertBlobBytes));

        const auto t0 = SteadyClock::now();
        ASSERT_EQ(cudaEventRecord(copy_start.get(), st.copy_stream.get()), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(st.vram_promo_dst.data(), src,
                                  static_cast<size_t>(kExpertBlobBytes), cudaMemcpyHostToDevice,
                                  st.copy_stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaEventRecord(copy_end.get(), st.copy_stream.get()), cudaSuccess);

        ASSERT_EQ(cudaEventRecord(comp_start.get(), st.compute_stream.get()), cudaSuccess);
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w1_compute_iters);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(comp_end.get(), st.compute_stream.get()), cudaSuccess);
        const auto t_submit = SteadyClock::now();

        ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
        const auto t_comp_done = SteadyClock::now();
        ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);

        float comp_ms = 0.0F;
        float copy_ms = 0.0F;
        ASSERT_EQ(cudaEventElapsedTime(&comp_ms, comp_start.get(), comp_end.get()), cudaSuccess);
        ASSERT_EQ(cudaEventElapsedTime(&copy_ms, copy_start.get(), copy_end.get()), cudaSuccess);
        comp_gpu_us = static_cast<double>(comp_ms) * 1000.0;
        comp_wall_us = elapsed_us(t0, t_comp_done);
        submit_us = elapsed_us(t0, t_submit);
        promo_us = static_cast<double>(copy_ms) * 1000.0;
    };

    // Correctness verification with 0xA5 sentinel pre-fill for A2.
    ASSERT_EQ(cudaMemsetAsync(st.vram_promo_dst.data(), kVramSentinel,
                              static_cast<size_t>(kExpertBlobBytes), st.copy_stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(st.vram_comp_out.data(), kVramSentinel, st.vram_comp_out.size(),
                              st.compute_stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
    {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        const size_t verify_idx = 7U % st.pool_experts;
        ASSERT_NO_FATAL_FAILURE(run_a2_once(verify_idx, cg, cw, sub, pr));
        ASSERT_NO_FATAL_FAILURE(verify_vram_matches_host(
            st.vram_promo_dst.data(),
            st.pinned_pool.data() + (verify_idx * static_cast<size_t>(kExpertBlobBytes)),
            static_cast<size_t>(kExpertBlobBytes), st.copy_stream.get()));
        ASSERT_NO_FATAL_FAILURE(
            verify_compute_out_valid(st.vram_comp_out.data(), comp_elems, st.compute_stream.get()));
    }

    for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        ASSERT_NO_FATAL_FAILURE(run_a2_once(w % st.pool_experts, cg, cw, sub, pr));
    }

    double a2_comp_gpu_us = 0.0;
    double a2_comp_wall_us = 0.0;
    double a2_submit_us = 0.0;
    double a2_promo_us = 0.0;
    for (uint32_t it = 0U; it < st.bench_iters; ++it) {
        double cg = 0.0;
        double cw = 0.0;
        double sub = 0.0;
        double pr = 0.0;
        ASSERT_NO_FATAL_FAILURE(run_a2_once((it * 5U) % st.pool_experts, cg, cw, sub, pr));
        a2_comp_gpu_us += cg;
        a2_comp_wall_us += cw;
        a2_submit_us += sub;
        a2_promo_us += pr;
    }
    a2_comp_gpu_us /= static_cast<double>(st.bench_iters);
    a2_comp_wall_us /= static_cast<double>(st.bench_iters);
    a2_submit_us /= static_cast<double>(st.bench_iters);
    a2_promo_us /= static_cast<double>(st.bench_iters);

    const double a1_gpu_stall_us = std::max(0.0, a1_comp_gpu_us - baseline_gpu_us);
    const double a1_wall_stall_us = std::max(0.0, a1_comp_wall_us - baseline_wall_us);
    const double a1_h2d_gbs = (static_cast<double>(kExpertBlobBytes) / (a1_promo_us * 1e-6)) / 1e9;

    const double a2_gpu_stall_us = std::max(0.0, a2_comp_gpu_us - baseline_gpu_us);
    const double a2_wall_stall_us = std::max(0.0, a2_comp_wall_us - baseline_wall_us);
    const double a2_h2d_gbs = (static_cast<double>(kExpertBlobBytes) / (a2_promo_us * 1e-6)) / 1e9;

    std::printf("[GATE_A] workload=w1_bg_promote variant=A1_mlocked_worker baseline_comp_us=%.1f "
                "comp_gpu_stall_us=%.1f comp_wall_stall_us=%.1f submit_us=%.1f promo_us=%.1f "
                "wall_promo_us=%.1f h2d_gbs=%.2f\n",
                baseline_gpu_us, a1_gpu_stall_us, a1_wall_stall_us, a1_submit_us, a1_promo_us,
                a1_wall_promo_us, a1_h2d_gbs);
    std::printf("[GATE_A] workload=w1_bg_promote variant=A2_pinned_async baseline_comp_us=%.1f "
                "comp_gpu_stall_us=%.1f comp_wall_stall_us=%.1f submit_us=%.1f promo_us=%.1f "
                "h2d_gbs=%.2f\n",
                baseline_gpu_us, a2_gpu_stall_us, a2_wall_stall_us, a2_submit_us, a2_promo_us,
                a2_h2d_gbs);
    std::fflush(stdout);
}

TEST_F(MoeHostBackingGateATest, Workload2PrefillStreamingOverlap) {
    SharedState& st = *state_;
    auto* const comp_ptr = static_cast<float*>(st.vram_comp_out.data());
    const size_t comp_elems = static_cast<size_t>(st.comp_grid) * kComputeBlockThreads;
    const size_t n_exp = st.stream_experts;
    ASSERT_EQ(n_exp % kRingExpertsPerSlot, 0U);
    const uint64_t total_stream_bytes = static_cast<uint64_t>(n_exp) * kExpertBlobBytes;

    std::vector<size_t> stream_ids(n_exp);
    for (size_t i = 0U; i < n_exp; ++i) {
        stream_ids[i] = ((i * 7U) + 3U) % st.pool_experts;
    }

    ScopedCudaEvent comp_start;
    ScopedCudaEvent comp_end;
    ASSERT_EQ(comp_start.create(), cudaSuccess);
    ASSERT_EQ(comp_end.create(), cudaSuccess);

    std::array<ScopedCudaEvent, kRingSlots> slot_done;
    for (ScopedCudaEvent& ev : slot_done) {
        ASSERT_EQ(ev.create(cudaEventDisableTiming), cudaSuccess);
    }

    // Baseline standalone compute time for Workload 2.
    for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w2_compute_iters);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);

    double solo_comp_ms = 0.0;
    for (uint32_t it = 0U; it < st.bench_iters; ++it) {
        ASSERT_EQ(cudaEventRecord(comp_start.get(), st.compute_stream.get()), cudaSuccess);
        synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                   st.compute_stream.get()>>>(comp_ptr, st.w2_compute_iters);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(comp_end.get(), st.compute_stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
        float gpu_ms = 0.0F;
        ASSERT_EQ(cudaEventElapsedTime(&gpu_ms, comp_start.get(), comp_end.get()), cudaSuccess);
        solo_comp_ms += static_cast<double>(gpu_ms);
    }
    solo_comp_ms /= static_cast<double>(st.bench_iters);

    const auto run_a1_ring = [&](bool with_compute) {
        if (with_compute) {
            synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                       st.compute_stream.get()>>>(comp_ptr, st.w2_compute_iters);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        }
        auto* const dst_base = static_cast<std::byte*>(st.vram_stream_dst.data());
        const size_t num_chunks = n_exp / kRingExpertsPerSlot;
        const size_t chunk_bytes = kRingExpertsPerSlot * static_cast<size_t>(kExpertBlobBytes);
        for (size_t c = 0U; c < num_chunks; ++c) {
            const size_t slot = c & 1U;
            if (c >= kRingSlots) {
                ASSERT_EQ(cudaEventSynchronize(slot_done[slot].get()), cudaSuccess);
            }
            std::byte* const ring_slot = st.staging_ring.data() + (slot * kRingSlotBytes);
            for (size_t j = 0U; j < kRingExpertsPerSlot; ++j) {
                const size_t exp_id = stream_ids[(c * kRingExpertsPerSlot) + j];
                std::memcpy(ring_slot + (j * static_cast<size_t>(kExpertBlobBytes)),
                            st.mlocked_pool.data() +
                                (exp_id * static_cast<size_t>(kExpertBlobBytes)),
                            static_cast<size_t>(kExpertBlobBytes));
            }
            ASSERT_EQ(cudaMemcpyAsync(dst_base + (c * chunk_bytes), ring_slot, chunk_bytes,
                                      cudaMemcpyHostToDevice, st.copy_stream.get()),
                      cudaSuccess);
            ASSERT_EQ(cudaEventRecord(slot_done[slot].get(), st.copy_stream.get()), cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
        if (with_compute) {
            ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
        }
    };

    const auto run_a1b_worker = [&](bool with_compute) {
        cudaError_t worker_err = cudaSuccess;
        auto* const dst_base = static_cast<std::byte*>(st.vram_stream_dst.data());
        st.copy_worker->submit([&]() {
            for (size_t i = 0U; i < n_exp; ++i) {
                const size_t exp_id = stream_ids[i];
                worker_err = cudaMemcpyAsync(dst_base + (i * static_cast<size_t>(kExpertBlobBytes)),
                                             st.mlocked_pool.data() +
                                                 (exp_id * static_cast<size_t>(kExpertBlobBytes)),
                                             static_cast<size_t>(kExpertBlobBytes),
                                             cudaMemcpyHostToDevice, st.copy_stream.get());
                if (worker_err != cudaSuccess) {
                    return;
                }
            }
            worker_err = cudaStreamSynchronize(st.copy_stream.get());
        });
        cudaError_t comp_launch_err = cudaSuccess;
        cudaError_t comp_sync_err = cudaSuccess;
        if (with_compute) {
            synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                       st.compute_stream.get()>>>(comp_ptr, st.w2_compute_iters);
            comp_launch_err = cudaGetLastError();
            comp_sync_err = cudaStreamSynchronize(st.compute_stream.get());
        }
        st.copy_worker->wait();
        ASSERT_EQ(comp_launch_err, cudaSuccess);
        ASSERT_EQ(comp_sync_err, cudaSuccess);
        ASSERT_EQ(worker_err, cudaSuccess);
    };

    const auto run_a2_pinned = [&](bool with_compute) {
        if (with_compute) {
            synthetic_compute_kernel<<<st.comp_grid, kComputeBlockThreads, 0,
                                       st.compute_stream.get()>>>(comp_ptr, st.w2_compute_iters);
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        }
        auto* const dst_base = static_cast<std::byte*>(st.vram_stream_dst.data());
        for (size_t i = 0U; i < n_exp; ++i) {
            const size_t exp_id = stream_ids[i];
            ASSERT_EQ(cudaMemcpyAsync(dst_base + (i * static_cast<size_t>(kExpertBlobBytes)),
                                      st.pinned_pool.data() +
                                          (exp_id * static_cast<size_t>(kExpertBlobBytes)),
                                      static_cast<size_t>(kExpertBlobBytes), cudaMemcpyHostToDevice,
                                      st.copy_stream.get()),
                      cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
        if (with_compute) {
            ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);
        }
    };

    const auto verify_and_bench = [&](const char* label, const std::byte* ref_pool, auto&& fn) {
        SCOPED_TRACE(label);
        ASSERT_EQ(cudaMemsetAsync(st.vram_stream_dst.data(), kVramSentinel,
                                  static_cast<size_t>(total_stream_bytes), st.copy_stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(st.vram_comp_out.data(), kVramSentinel, st.vram_comp_out.size(),
                                  st.compute_stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.compute_stream.get()), cudaSuccess);

        ASSERT_NO_FATAL_FAILURE(fn(true));

        std::vector<std::byte> readback(static_cast<size_t>(total_stream_bytes),
                                        static_cast<std::byte>(kHostSentinel));
        ASSERT_EQ(cudaMemcpyAsync(readback.data(), st.vram_stream_dst.data(), readback.size(),
                                  cudaMemcpyDeviceToHost, st.copy_stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st.copy_stream.get()), cudaSuccess);
        for (size_t i = 0U; i < n_exp; ++i) {
            const size_t dst_off = i * static_cast<size_t>(kExpertBlobBytes);
            const size_t src_off = stream_ids[i] * static_cast<size_t>(kExpertBlobBytes);
            ASSERT_EQ(std::memcmp(readback.data() + dst_off, ref_pool + src_off,
                                  static_cast<size_t>(kExpertBlobBytes)),
                      0)
                << "streamed expert mismatch slot=" << i;
        }
        ASSERT_NO_FATAL_FAILURE(
            verify_compute_out_valid(st.vram_comp_out.data(), comp_elems, st.compute_stream.get()));

        // Solo H2D timing.
        for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
            ASSERT_NO_FATAL_FAILURE(fn(false));
        }
        const auto t_solo_0 = SteadyClock::now();
        for (uint32_t it = 0U; it < st.bench_iters; ++it) {
            ASSERT_NO_FATAL_FAILURE(fn(false));
        }
        const auto t_solo_1 = SteadyClock::now();
        const double solo_h2d_ms =
            elapsed_ms(t_solo_0, t_solo_1) / static_cast<double>(st.bench_iters);

        // Overlapped H2D + compute timing.
        for (uint32_t w = 0U; w < st.warmup_iters; ++w) {
            ASSERT_NO_FATAL_FAILURE(fn(true));
        }
        const auto t_ovl_0 = SteadyClock::now();
        for (uint32_t it = 0U; it < st.bench_iters; ++it) {
            ASSERT_NO_FATAL_FAILURE(fn(true));
        }
        const auto t_ovl_1 = SteadyClock::now();
        const double wall_ms = elapsed_ms(t_ovl_0, t_ovl_1) / static_cast<double>(st.bench_iters);

        const double solo_h2d_gbs =
            (static_cast<double>(total_stream_bytes) / (solo_h2d_ms * 1e-3)) / 1e9;
        const double eff_h2d_gbs =
            (static_cast<double>(total_stream_bytes) / (wall_ms * 1e-3)) / 1e9;
        const double overlap_denom = std::min(solo_comp_ms, solo_h2d_ms);
        const double overlap_eff_pct =
            (overlap_denom > 0.0) ? (100.0 * (solo_comp_ms + solo_h2d_ms - wall_ms) / overlap_denom)
                                  : 0.0;

        std::printf("[GATE_A] workload=w2_prefill_stream variant=%s experts=%zu solo_comp_ms=%.3f "
                    "solo_h2d_ms=%.3f wall_ms=%.3f solo_h2d_gbs=%.2f eff_h2d_gbs=%.2f "
                    "overlap_eff_pct=%.1f\n",
                    label, n_exp, solo_comp_ms, solo_h2d_ms, wall_ms, solo_h2d_gbs, eff_h2d_gbs,
                    overlap_eff_pct);
        std::fflush(stdout);
    };

    ASSERT_NO_FATAL_FAILURE(
        verify_and_bench("A1_mlocked_ring16m", st.mlocked_pool.data(), run_a1_ring));
    ASSERT_NO_FATAL_FAILURE(
        verify_and_bench("A1b_mlocked_direct_worker", st.mlocked_pool.data(), run_a1b_worker));
    ASSERT_NO_FATAL_FAILURE(
        verify_and_bench("A2_pinned_direct", st.pinned_pool.data(), run_a2_pinned));
}

TEST_F(MoeHostBackingGateATest, Workload3CpuStreamingRead) {
    SharedState& st = *state_;
    const size_t blobs_per_iter = st.under_sanitizer ? 8U : 64U;
    const uint32_t warmup = st.under_sanitizer ? 0U : 3U;
    const uint32_t iters = st.bench_iters;

    std::vector<size_t> schedule(blobs_per_iter);
    for (size_t i = 0U; i < blobs_per_iter; ++i) {
        schedule[i] = ((i * 37U) + 13U) % st.pool_experts;
    }

    const auto bench_cpu_read = [&](const char* backing_label, const std::byte* base_ptr,
                                    uint64_t& out_checksum, double& out_gb_s) {
        EpochBarrier start_bar(kCpuReadThreads + 1U);
        EpochBarrier end_bar(kCpuReadThreads + 1U);
        std::array<uint64_t, kCpuReadThreads> thread_sums{};
        const uint32_t total_runs = warmup + iters;

        std::vector<std::thread> workers;
        workers.reserve(kCpuReadThreads);
        for (size_t t = 0U; t < kCpuReadThreads; ++t) {
            workers.emplace_back([&, t]() {
                uint64_t last_sum = 0ULL;
                for (uint32_t r = 0U; r < total_runs; ++r) {
                    start_bar.arrive_and_wait();
                    uint64_t acc = 0ULL;
                    for (size_t i = t; i < blobs_per_iter; i += kCpuReadThreads) {
                        const std::byte* const blob =
                            base_ptr + (schedule[i] * static_cast<size_t>(kExpertBlobBytes));
                        acc ^= read_blob_checksum(blob);
                    }
                    last_sum = acc;
                    end_bar.arrive_and_wait();
                }
                thread_sums[t] = last_sum;
            });
        }

        double total_ms = 0.0;
        for (uint32_t r = 0U; r < total_runs; ++r) {
            const auto t0 = SteadyClock::now();
            start_bar.arrive_and_wait();
            end_bar.arrive_and_wait();
            const auto t1 = SteadyClock::now();
            if (r >= warmup) {
                total_ms += elapsed_ms(t0, t1);
            }
        }
        for (std::thread& th : workers) {
            th.join();
        }

        uint64_t combined = 0ULL;
        for (uint64_t s : thread_sums) {
            combined ^= s;
        }
        ASSERT_NE(combined, 0ULL);
        out_checksum = combined;

        const double avg_ms = total_ms / static_cast<double>(iters);
        const double total_bytes =
            static_cast<double>(blobs_per_iter) * static_cast<double>(kExpertBlobBytes);
        out_gb_s = (total_bytes / (avg_ms * 1e-3)) / 1e9;

        std::printf("[GATE_A] workload=w3_cpu_read backing=%s threads=%zu blobs=%zu avg_ms=%.3f "
                    "gb_s=%.2f\n",
                    backing_label, kCpuReadThreads, blobs_per_iter, avg_ms, out_gb_s);
        std::fflush(stdout);
    };

    uint64_t checksum_mlocked = 0ULL;
    uint64_t checksum_pinned = 0ULL;
    double mlocked_gbs = 0.0;
    double pinned_gbs = 0.0;
    ASSERT_NO_FATAL_FAILURE(
        bench_cpu_read("A1_HostMlocked", st.mlocked_pool.data(), checksum_mlocked, mlocked_gbs));
    ASSERT_NO_FATAL_FAILURE(
        bench_cpu_read("A2_CudaPinned", st.pinned_pool.data(), checksum_pinned, pinned_gbs));

    ASSERT_EQ(checksum_mlocked, checksum_pinned);
    const double ratio_pct = (pinned_gbs > 0.0) ? ((mlocked_gbs / pinned_gbs) * 100.0) : 0.0;
    std::printf("[GATE_A] workload=w3_cpu_read summary mlocked_vs_pinned_pct=%.1f\n", ratio_pct);
    std::fflush(stdout);
}

} // namespace
} // namespace warp
