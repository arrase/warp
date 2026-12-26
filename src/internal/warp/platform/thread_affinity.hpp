#pragma once

#include <cstdint>

namespace warp {

void pin_current_thread(uint32_t cpu_id) noexcept;

} // namespace warp
