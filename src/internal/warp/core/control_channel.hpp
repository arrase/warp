#pragma once

#include "warp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace warp::core {

enum class SchedulerWaitPolicy : uint8_t {
    Blocking = 0,
    ShortPauseSpin = 1,
};

enum class ControlCommandKind : uint8_t {
    Cancel = 0,
    AnswerNow = 1,
    CacheClear = 2,
    ModelLoad = 3,
    SetResidency = 4,
    Shutdown = 5,
};

struct ControlCommand {
    ControlCommandKind kind = ControlCommandKind::Cancel;
    uint64_t request_id = 0ULL;
    std::string model_id;
    std::string model_path;
    warp_residency_t target_residency = WARP_RESIDENCY_UNLOADED;
    std::shared_ptr<void> payload;
    std::shared_ptr<std::promise<warp_status_t>> completion;

    [[nodiscard]] static ControlCommand make_cancel(uint64_t req_id) {
        ControlCommand cmd;
        cmd.kind = ControlCommandKind::Cancel;
        cmd.request_id = req_id;
        return cmd;
    }

    [[nodiscard]] static ControlCommand make_answer_now(uint64_t req_id) {
        ControlCommand cmd;
        cmd.kind = ControlCommandKind::AnswerNow;
        cmd.request_id = req_id;
        return cmd;
    }

    [[nodiscard]] static ControlCommand
    make_cache_clear(std::string model = {},
                     std::shared_ptr<std::promise<warp_status_t>> done = nullptr) {
        ControlCommand cmd;
        cmd.kind = ControlCommandKind::CacheClear;
        cmd.model_id = std::move(model);
        cmd.completion = std::move(done);
        return cmd;
    }

    [[nodiscard]] static ControlCommand make_shutdown() {
        ControlCommand cmd;
        cmd.kind = ControlCommandKind::Shutdown;
        return cmd;
    }
};

struct ControlWaitResult {
    bool has_control = false;
    bool has_submit = false;
    bool space_available = false;
    bool shutdown_requested = false;

    [[nodiscard]] bool any() const noexcept {
        return has_control || has_submit || space_available || shutdown_requested;
    }
};

template <typename SubmitItem> class ControlChannel {
  public:
    static constexpr uint32_t kDefaultSpinBudgetUs = 35U;

    explicit ControlChannel(SchedulerWaitPolicy wait_policy = SchedulerWaitPolicy::Blocking,
                            uint32_t spin_budget_us = kDefaultSpinBudgetUs) noexcept
        : spin_budget_us_(spin_budget_us), wait_policy_(wait_policy) {}

    ~ControlChannel() = default;

    ControlChannel(const ControlChannel&) = delete;
    ControlChannel& operator=(const ControlChannel&) = delete;
    ControlChannel(ControlChannel&&) = delete;
    ControlChannel& operator=(ControlChannel&&) = delete;

    [[nodiscard]] SchedulerWaitPolicy wait_policy() const noexcept { return wait_policy_; }
    [[nodiscard]] uint32_t spin_budget_us() const noexcept { return spin_budget_us_; }

    // High-priority decoupled control path: always wakes the scheduler immediately even during
    // outbound SPSC backpressure.
    void push_control(ControlCommand cmd) {
        const bool is_shutdown = (cmd.kind == ControlCommandKind::Shutdown);
        {
            const std::scoped_lock lock(mu_);
            if (is_shutdown) {
                shutdown_requested_.store(true, std::memory_order_release);
            }
            control_queue_.push_back(std::move(cmd));
            control_pending_.store(true, std::memory_order_release);
        }
        if (is_shutdown) {
            cv_.notify_all();
        } else {
            cv_.notify_one();
        }
    }

    void request_shutdown() {
        ControlCommand cmd;
        cmd.kind = ControlCommandKind::Shutdown;
        push_control(std::move(cmd));
    }

    // Inbound request submission path: returns false without consuming `item` once shutdown has
    // been requested.
    [[nodiscard]] bool push_submit(SubmitItem&& item) {
        {
            const std::scoped_lock lock(mu_);
            if (shutdown_requested_.load(std::memory_order_relaxed)) {
                return false;
            }
            submit_queue_.push_back(std::move(item));
            submit_pending_.store(true, std::memory_order_release);
        }
        cv_.notify_one();
        return true;
    }

    [[nodiscard]] bool push_submit(const SubmitItem& item) {
        {
            const std::scoped_lock lock(mu_);
            if (shutdown_requested_.load(std::memory_order_relaxed)) {
                return false;
            }
            submit_queue_.push_back(item);
            submit_pending_.store(true, std::memory_order_release);
        }
        cv_.notify_one();
        return true;
    }

    // Consumer-side hint invoked when outbound SPSC events are drained or output slabs are
    // released so a backpressured scheduler wakes immediately with zero mutex cost when active.
    void notify_space_available() {
        space_wake_.space_pending.store(true, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (space_wake_.sleeping.load(std::memory_order_relaxed) != 0U) {
            const std::scoped_lock lock(mu_);
            cv_.notify_one();
        }
    }

    // Scheduler-side: clear space signal before probing outbound ring/slab free space so any
    // concurrent consumer drain sets space_pending before wait_for_work_or_space sleeps.
    void clear_space_pending() noexcept {
        space_wake_.space_pending.store(false, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    size_t drain_controls(std::vector<ControlCommand>& out) {
        const std::scoped_lock lock(mu_);
        const size_t n = control_queue_.size();
        if (n == 0U) {
            return 0U;
        }
        out.reserve(out.size() + n);
        while (!control_queue_.empty()) {
            out.push_back(std::move(control_queue_.front()));
            control_queue_.pop_front();
        }
        control_pending_.store(false, std::memory_order_release);
        return n;
    }

    size_t drain_submits(std::vector<SubmitItem>& out,
                         size_t max_items = std::numeric_limits<size_t>::max()) {
        if (max_items == 0U) {
            return 0U;
        }
        const std::scoped_lock lock(mu_);
        const size_t n = std::min(submit_queue_.size(), max_items);
        if (n == 0U) {
            return 0U;
        }
        out.reserve(out.size() + n);
        for (size_t i = 0U; i < n; ++i) {
            out.push_back(std::move(submit_queue_.front()));
            submit_queue_.pop_front();
        }
        submit_pending_.store(!submit_queue_.empty(), std::memory_order_release);
        return n;
    }

    // Scheduler-side wait supporting both pure blocking and bounded short pause-spin before
    // blocking. Set wake_on_submit=false while backpressured so only control commands, shutdown,
    // or outbound space availability wake the scheduler.
    [[nodiscard]] ControlWaitResult wait_for_work_or_space(std::chrono::microseconds timeout,
                                                           bool wake_on_submit = true) {
        if (const ControlWaitResult immediate = poll_ready(wake_on_submit); immediate.any()) {
            return immediate;
        }
        if (timeout <= std::chrono::microseconds::zero()) {
            return {};
        }

        const auto deadline = std::chrono::steady_clock::now() + timeout;

        if (wait_policy_ == SchedulerWaitPolicy::ShortPauseSpin && spin_budget_us_ > 0U) {
            const auto spin_limit =
                std::min(timeout, std::chrono::microseconds{static_cast<int64_t>(spin_budget_us_)});
            const auto spin_until = std::chrono::steady_clock::now() + spin_limit;
            uint32_t iter = 0U;
            while (true) {
                if (const ControlWaitResult ready = poll_ready(wake_on_submit); ready.any()) {
                    return ready;
                }
                _mm_pause();
                ++iter;
                if ((iter & 63U) == 0U && std::chrono::steady_clock::now() >= spin_until) {
                    break;
                }
            }
            if (const ControlWaitResult ready = poll_ready(wake_on_submit); ready.any()) {
                return ready;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                return {};
            }
        }

        std::unique_lock lock(mu_);
        space_wake_.sleeping.store(1U, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        const auto predicate = [&]() noexcept {
            return !control_queue_.empty() || shutdown_requested_.load(std::memory_order_acquire) ||
                   space_wake_.space_pending.load(std::memory_order_acquire) ||
                   (wake_on_submit && !submit_queue_.empty());
        };
        (void)cv_.wait_until(lock, deadline, predicate);
        space_wake_.sleeping.store(0U, std::memory_order_relaxed);

        return ControlWaitResult{
            .has_control = !control_queue_.empty(),
            .has_submit = wake_on_submit && !submit_queue_.empty(),
            .space_available = space_wake_.space_pending.exchange(false, std::memory_order_acq_rel),
            .shutdown_requested = shutdown_requested_.load(std::memory_order_acquire),
        };
    }

    [[nodiscard]] bool is_shutdown_requested() const noexcept {
        return shutdown_requested_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool has_pending_control() const noexcept {
        return control_pending_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool has_pending_submit() const noexcept {
        return submit_pending_.load(std::memory_order_acquire);
    }
    [[nodiscard]] size_t pending_control_count() const {
        const std::scoped_lock lock(mu_);
        return control_queue_.size();
    }
    [[nodiscard]] size_t pending_submit_count() const {
        const std::scoped_lock lock(mu_);
        return submit_queue_.size();
    }

  private:
    static constexpr size_t kCacheLineBytes = 64U;

    struct alignas(kCacheLineBytes) SpaceWakeState {
        std::atomic<uint32_t> sleeping{0U};
        std::atomic<bool> space_pending{false};
    };

    [[nodiscard]] ControlWaitResult poll_ready(bool wake_on_submit) noexcept {
        const bool has_control = control_pending_.load(std::memory_order_acquire);
        const bool has_submit = wake_on_submit && submit_pending_.load(std::memory_order_acquire);
        const bool shutdown = shutdown_requested_.load(std::memory_order_acquire);
        const bool space = space_wake_.space_pending.load(std::memory_order_acquire);
        if (!has_control && !has_submit && !shutdown && !space) {
            return {};
        }
        return ControlWaitResult{
            .has_control = has_control,
            .has_submit = has_submit,
            .space_available =
                space && space_wake_.space_pending.exchange(false, std::memory_order_acq_rel),
            .shutdown_requested = shutdown,
        };
    }

    SpaceWakeState space_wake_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<ControlCommand> control_queue_;
    std::deque<SubmitItem> submit_queue_;
    uint32_t spin_budget_us_ = kDefaultSpinBudgetUs;
    SchedulerWaitPolicy wait_policy_ = SchedulerWaitPolicy::Blocking;
    std::atomic<bool> control_pending_{false};
    std::atomic<bool> submit_pending_{false};
    std::atomic<bool> shutdown_requested_{false};
};

} // namespace warp::core
