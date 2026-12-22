#pragma once

#include "warp/warp_convert.hpp"

#include <filesystem>
#include <memory>

namespace warp {

class GpuQuantizerSession {
  public:
    explicit GpuQuantizerSession(int device_index = 0,
                                 std::filesystem::path calibration_dir = {}) noexcept;
    ~GpuQuantizerSession();

    GpuQuantizerSession(const GpuQuantizerSession&) = delete;
    GpuQuantizerSession& operator=(const GpuQuantizerSession&) = delete;

    [[nodiscard]] ConvertQuantBackend backend() noexcept;

  private:
    struct Impl;
    int device_index_ = 0;
    std::filesystem::path calibration_dir_;
    std::unique_ptr<Impl> impl_;
};

} // namespace warp
