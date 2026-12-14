#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>

namespace warpinfer::detail {

inline bool parse_u64(const nlohmann::json& j, uint64_t& out) {
    if (j.is_boolean()) {
        return false;
    }
    if (j.is_number_unsigned()) {
        out = j.get<uint64_t>();
        return true;
    }
    if (j.is_number_integer()) {
        const auto v = j.get<int64_t>();
        if (v < 0) {
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    }
    return false;
}

} // namespace warpinfer::detail
