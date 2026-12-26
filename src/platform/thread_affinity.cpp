#include "warp/platform/thread_affinity.hpp"

#include <cstddef>
#include <cstdint>
#include <pthread.h>
#include <sched.h>

namespace warp {

namespace {

constexpr uint32_t kMaxPinCpuId = 4096U;

} // namespace

void pin_current_thread(uint32_t cpu_id) noexcept {
    if (cpu_id >= kMaxPinCpuId) {
        return;
    }
    if (cpu_id < static_cast<uint32_t>(CPU_SETSIZE)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        return;
    }

    const size_t num_cpus = static_cast<size_t>(cpu_id) + 1U;
    cpu_set_t* set = CPU_ALLOC(num_cpus);
    if (set == nullptr) {
        return;
    }
    const size_t set_bytes = CPU_ALLOC_SIZE(num_cpus);
    CPU_ZERO_S(set_bytes, set);
    CPU_SET_S(cpu_id, set_bytes, set);
    (void)::pthread_setaffinity_np(::pthread_self(), set_bytes, set);
    CPU_FREE(set);
}

} // namespace warp
