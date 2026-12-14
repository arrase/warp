#include "warpinfer/hash.hpp"

#include "format_internal.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <unistd.h>

namespace warpinfer {

namespace {

constexpr uint32_t kCrc32cPolyReflected = 0x82F63B78U;

constexpr auto kCrc32cTables = []() constexpr noexcept {
    std::array<std::array<uint32_t, 256>, 8> tables{};
    for (uint32_t i = 0; i < 256U; ++i) {
        uint32_t crc = i;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1U) ^ ((crc & 1U) != 0U ? kCrc32cPolyReflected : 0U);
        }
        tables[0][i] = crc;
    }
    for (size_t slice = 1; slice < 8U; ++slice) {
        for (uint32_t i = 0; i < 256U; ++i) {
            const uint32_t prev = tables[slice - 1][i];
            tables[slice][i] = tables[0][prev & 0xFFU] ^ (prev >> 8U);
        }
    }
    return tables;
}();

} // namespace

uint32_t crc32c(std::span<const std::byte> data, uint32_t init) noexcept {
    uint32_t crc = ~init;
    const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
    size_t len = data.size();

    while (len >= 8U) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        std::memcpy(&lo, ptr, sizeof(lo));
        std::memcpy(&hi, ptr + 4, sizeof(hi));
        crc ^= lo;
        crc = kCrc32cTables[7][crc & 0xFFU] ^ kCrc32cTables[6][(crc >> 8U) & 0xFFU] ^
              kCrc32cTables[5][(crc >> 16U) & 0xFFU] ^ kCrc32cTables[4][crc >> 24U] ^
              kCrc32cTables[3][hi & 0xFFU] ^ kCrc32cTables[2][(hi >> 8U) & 0xFFU] ^
              kCrc32cTables[1][(hi >> 16U) & 0xFFU] ^ kCrc32cTables[0][hi >> 24U];
        ptr += 8;
        len -= 8U;
    }

    while (len > 0U) {
        crc = kCrc32cTables[0][(crc ^ *ptr) & 0xFFU] ^ (crc >> 8U);
        ++ptr;
        --len;
    }

    return ~crc;
}

std::string bytes_to_hex(std::span<const std::byte> data) {
    static constexpr std::string_view kHex = "0123456789abcdef";
    std::string out;
    out.reserve(data.size() * 2U);
    for (const std::byte byte : data) {
        const auto hi = std::to_integer<size_t>(byte >> 4U);
        const auto lo = std::to_integer<size_t>(byte & std::byte{0x0FU});
        out.push_back(kHex[hi]);
        out.push_back(kHex[lo]);
    }
    return out;
}

bool is_valid_sha256_hex(std::string_view hex) noexcept {
    return hex.size() == 64U && std::ranges::all_of(hex, [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

struct Sha256Hasher::Impl {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{nullptr, &EVP_MD_CTX_free};
    bool finalized = false;
};

Sha256Hasher::Sha256Hasher() noexcept = default;
Sha256Hasher::~Sha256Hasher() = default;
Sha256Hasher::Sha256Hasher(Sha256Hasher&&) noexcept = default;
Sha256Hasher& Sha256Hasher::operator=(Sha256Hasher&&) noexcept = default;

Result<Sha256Hasher> Sha256Hasher::create() {
    Sha256Hasher hasher;
    hasher.impl_ = std::make_unique<Impl>();
    hasher.impl_->ctx.reset(EVP_MD_CTX_new());
    if (!hasher.impl_->ctx) {
        return Result<Sha256Hasher>::failure("OpenSSL EVP_MD_CTX_new failed");
    }
    if (EVP_DigestInit_ex(hasher.impl_->ctx.get(), EVP_sha256(), nullptr) != 1) {
        return Result<Sha256Hasher>::failure("OpenSSL EVP_DigestInit_ex(SHA-256) failed");
    }
    return Result<Sha256Hasher>::success(std::move(hasher));
}

Result<bool> Sha256Hasher::update(std::span<const std::byte> data) {
    if (!impl_ || !impl_->ctx) {
        return Result<bool>::failure("Sha256Hasher is not initialized");
    }
    if (impl_->finalized) {
        return Result<bool>::failure("Sha256Hasher is already finalized");
    }
    if (!data.empty() && EVP_DigestUpdate(impl_->ctx.get(), data.data(), data.size()) != 1) {
        return Result<bool>::failure("OpenSSL EVP_DigestUpdate failed");
    }
    return Result<bool>::success(true);
}

Result<std::array<uint8_t, 32>> Sha256Hasher::finalize() {
    if (!impl_ || !impl_->ctx) {
        return Result<std::array<uint8_t, 32>>::failure("Sha256Hasher is not initialized");
    }
    if (impl_->finalized) {
        return Result<std::array<uint8_t, 32>>::failure("Sha256Hasher is already finalized");
    }
    impl_->finalized = true;
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;
    if (EVP_DigestFinal_ex(impl_->ctx.get(), digest.data(), &digest_len) != 1 ||
        digest_len != 32U) {
        return Result<std::array<uint8_t, 32>>::failure("OpenSSL EVP_DigestFinal_ex failed");
    }
    std::array<uint8_t, 32> out{};
    std::memcpy(out.data(), digest.data(), out.size());
    return Result<std::array<uint8_t, 32>>::success(out);
}

Result<std::array<uint8_t, 32>> sha256_bytes(std::span<const std::byte> data) {
    auto hasher = Sha256Hasher::create();
    if (!hasher.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(hasher.error));
    }
    auto upd = hasher.value->update(data);
    if (!upd.ok()) {
        return Result<std::array<uint8_t, 32>>::failure(std::move(upd.error));
    }
    return hasher.value->finalize();
}

Result<std::string> sha256_hex(std::span<const std::byte> data) {
    auto digest = sha256_bytes(data);
    if (!digest.ok()) {
        return Result<std::string>::failure(std::move(digest.error));
    }
    return Result<std::string>::success(
        bytes_to_hex(std::as_bytes(std::span<const uint8_t>(*digest.value))));
}

Result<std::string> sha256_file(const std::filesystem::path& path) {
    int raw_fd = -1;
    do {
        raw_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    } while (raw_fd < 0 && errno == EINTR);
    if (raw_fd < 0) {
        const int err = errno;
        return Result<std::string>::failure("failed to open file for SHA-256: '" + path.string() +
                                            "': " + std::strerror(err));
    }
    const detail::ScopedFd fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.get(), &st) != 0) {
        const int err = errno;
        return Result<std::string>::failure("failed to stat file for SHA-256: '" + path.string() +
                                            "': " + std::strerror(err));
    }
    if (!S_ISREG(st.st_mode)) {
        return Result<std::string>::failure("not a regular file: '" + path.string() + "'");
    }

    auto hasher = Sha256Hasher::create();
    if (!hasher.ok()) {
        return Result<std::string>::failure(std::move(hasher.error));
    }

    std::array<std::byte, 65536> buffer{};
    for (;;) {
        const ssize_t got = ::read(fd.get(), buffer.data(), buffer.size());
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Result<std::string>::failure("I/O error while hashing file: '" + path.string() +
                                                "': " + std::strerror(errno));
        }
        if (got == 0) {
            break;
        }
        auto upd = hasher.value->update(
            std::span<const std::byte>(buffer.data(), static_cast<size_t>(got)));
        if (!upd.ok()) {
            return Result<std::string>::failure(std::move(upd.error));
        }
    }

    auto digest = hasher.value->finalize();
    if (!digest.ok()) {
        return Result<std::string>::failure(std::move(digest.error));
    }
    return Result<std::string>::success(
        bytes_to_hex(std::as_bytes(std::span<const uint8_t>(*digest.value))));
}

} // namespace warpinfer
