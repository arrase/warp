#pragma once

#include <optional>
#include <string>
#include <utility>

namespace warpinfer {

template <typename T> struct Result {
    std::optional<T> value;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return value.has_value(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    static Result<T> success(T val) { return Result<T>{std::move(val), {}}; }

    static Result<T> failure(std::string msg) { return Result<T>{std::nullopt, std::move(msg)}; }
};

} // namespace warpinfer
