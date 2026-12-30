#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string_view>
#include <vector>

namespace warp::json_helpers {

[[nodiscard]] inline bool read_i32(const nlohmann::json& obj, std::string_view key, int32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    const int64_t val = it->get<int64_t>();
    if (val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

[[nodiscard]] inline bool read_pos_i32(const nlohmann::json& obj, std::string_view key,
                                       int32_t& out) {
    int32_t val = 0;
    if (!read_i32(obj, key, val) || val <= 0) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] inline bool read_non_neg_i32(const nlohmann::json& obj, std::string_view key,
                                           int32_t& out) {
    int32_t val = 0;
    if (!read_i32(obj, key, val) || val < 0) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] inline bool read_u64(const nlohmann::json& obj, std::string_view key, uint64_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number_integer()) {
        return false;
    }
    if (it->is_number_unsigned()) {
        out = it->get<uint64_t>();
        return true;
    }
    const int64_t val = it->get<int64_t>();
    if (val < 0LL) {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

[[nodiscard]] inline bool read_pos_u64(const nlohmann::json& obj, std::string_view key,
                                       uint64_t& out) {
    uint64_t val = 0ULL;
    if (!read_u64(obj, key, val) || val == 0ULL) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] inline bool read_pos_u32(const nlohmann::json& obj, std::string_view key,
                                       uint32_t& out) {
    uint64_t val = 0ULL;
    if (!read_pos_u64(obj, key, val) || val > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

[[nodiscard]] inline bool read_f64(const nlohmann::json& obj, std::string_view key, double& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_boolean() || !it->is_number()) {
        return false;
    }
    const double val = it->get<double>();
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

[[nodiscard]] inline bool read_bool(const nlohmann::json& obj, std::string_view key, bool& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

[[nodiscard]] inline bool read_u64_array(const nlohmann::json& obj, std::string_view key,
                                         size_t expected_len, std::vector<uint64_t>& out) {
    out.clear();
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_array() || it->size() != expected_len) {
        return false;
    }
    out.reserve(expected_len);
    for (const nlohmann::json& item : *it) {
        if (item.is_boolean() || !item.is_number_integer()) {
            return false;
        }
        if (item.is_number_unsigned()) {
            out.push_back(item.get<uint64_t>());
            continue;
        }
        const int64_t v = item.get<int64_t>();
        if (v < 0LL) {
            return false;
        }
        out.push_back(static_cast<uint64_t>(v));
    }
    return true;
}

[[nodiscard]] inline bool integer_sqrt_exact(uint64_t n, uint64_t& root) noexcept {
    if (n == 0ULL) {
        root = 0ULL;
        return true;
    }
    uint64_t lo = 1ULL;
    uint64_t hi = std::min<uint64_t>(n, 4294967295ULL);
    while (lo <= hi) {
        const uint64_t mid = std::midpoint(lo, hi);
        const uint64_t sq = mid * mid;
        if (sq == n) {
            root = mid;
            return true;
        }
        if (sq < n) {
            lo = mid + 1ULL;
        } else {
            hi = mid - 1ULL;
        }
    }
    return false;
}

[[nodiscard]] inline bool is_positive_perfect_square(uint64_t n) noexcept {
    uint64_t root = 0ULL;
    return n > 0ULL && integer_sqrt_exact(n, root);
}

} // namespace warp::json_helpers
