#pragma once

#include "warpinfer/safetensors.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace warpinfer {

// Portable software slicing-by-8 Castagnoli CRC32C (reflected polynomial 0x82F63B78).
// Compiled under -march=x86-64 with zero SSE4.2/VEX/EVEX instructions.
[[nodiscard]] uint32_t crc32c(std::span<const std::byte> data, uint32_t init = 0U) noexcept;

// Lowercase hex formatting/validation helpers.
[[nodiscard]] std::string bytes_to_hex(std::span<const std::byte> data);
[[nodiscard]] bool is_valid_sha256_hex(std::string_view hex) noexcept;

// Streaming SHA-256 hasher backed by OpenSSL EVP.
class Sha256Hasher {
  public:
    Sha256Hasher() noexcept;
    ~Sha256Hasher();

    Sha256Hasher(const Sha256Hasher&) = delete;
    Sha256Hasher& operator=(const Sha256Hasher&) = delete;
    Sha256Hasher(Sha256Hasher&&) noexcept;
    Sha256Hasher& operator=(Sha256Hasher&&) noexcept;

    [[nodiscard]] static Result<Sha256Hasher> create();
    [[nodiscard]] Result<bool> update(std::span<const std::byte> data);
    [[nodiscard]] Result<std::array<uint8_t, 32>> finalize();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One-shot SHA-256 helpers implemented with OpenSSL EVP.
[[nodiscard]] Result<std::array<uint8_t, 32>> sha256_bytes(std::span<const std::byte> data);
[[nodiscard]] Result<std::string> sha256_hex(std::span<const std::byte> data);
[[nodiscard]] Result<std::string> sha256_file(const std::filesystem::path& path);

} // namespace warpinfer
