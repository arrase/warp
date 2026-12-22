#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>

namespace {

constexpr int kRaceIterations = 256;

[[gnu::noinline]] void unsync_writer(uint64_t* shared, std::barrier<>& sync) noexcept {
    for (int i = 0; i < kRaceIterations; ++i) {
        sync.arrive_and_wait();
        *shared = static_cast<uint64_t>(i) + 1ULL;
    }
}

[[gnu::noinline]] uint64_t unsync_reader(uint64_t* shared, std::barrier<>& sync) noexcept {
    uint64_t sum = 0ULL;
    for (int i = 0; i < kRaceIterations; ++i) {
        sync.arrive_and_wait();
        sum += *shared;
        *shared = sum;
    }
    return sum;
}

int run_intentional_race() {
    uint64_t shared = 0ULL;
    std::barrier sync(2);
    uint64_t observed = 0ULL;

    std::thread writer([&]() noexcept { unsync_writer(&shared, sync); });
    std::thread reader([&]() noexcept { observed = unsync_reader(&shared, sync); });
    writer.join();
    reader.join();

    return (shared == 0xFFFFFFFFFFFFFFFFULL && observed == 0xFFFFFFFFFFFFFFFFULL) ? 1 : 0;
}

int run_clean_sync() {
    std::atomic<uint64_t> shared{0ULL};
    std::barrier sync(2);

    auto worker = [&]() noexcept {
        for (int i = 0; i < kRaceIterations; ++i) {
            sync.arrive_and_wait();
            shared.fetch_add(1ULL, std::memory_order_acq_rel);
        }
    };

    std::thread t1(worker);
    std::thread t2(worker);
    t1.join();
    t2.join();

    const uint64_t expected = static_cast<uint64_t>(kRaceIterations) * 2ULL;
    return (shared.load(std::memory_order_acquire) == expected) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        return run_intentional_race();
    }
    if (argc == 2 && std::strcmp(argv[1], "--clean") == 0) {
        return run_clean_sync();
    }
    std::cerr << "usage: tsan_red_control [--clean]\n";
    return 2;
}
