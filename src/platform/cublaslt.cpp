#include "warp/cublaslt.hpp"
#include "warp/pdl_state.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>

namespace warp {
namespace {

constexpr const char* kDefaultCublasLtLibrary = "libcublasLt.so.13";
constexpr size_t kInitialExeBufSize = 256U;
constexpr size_t kMaxExeBufSize = 65536U;

struct CublasLtDlHandle;

template <typename Fn>
bool load_symbol(CublasLtDlHandle* handle, const char* name, Fn& out) noexcept {
    const auto* sym = ::dlsym(handle, name);
    if (sym == nullptr) {
        out = nullptr;
        return false;
    }
    static_assert(sizeof(out) == sizeof(sym));
    // ISO C++20/POSIX dlsym object-to-function pointer transfer without -Wpedantic UB.
    // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
    std::memcpy(static_cast<void*>(&out), static_cast<const void*>(&sym), sizeof(out));
    return true;
}

[[nodiscard]] std::string read_self_exe_path() {
    std::string buf(kInitialExeBufSize, '\0');
    for (;;) {
        const ssize_t len = ::readlink("/proc/self/exe", buf.data(), buf.size());
        if (len < 0) {
            return {};
        }
        const auto ulen = static_cast<size_t>(len);
        if (ulen < buf.size()) {
            buf.resize(ulen);
            return buf;
        }
        if (buf.size() >= kMaxExeBufSize) {
            return {};
        }
        buf.resize(buf.size() * 2U);
    }
}

[[nodiscard]] CublasLtDlHandle* open_cublaslt_library(const char* library_path, int dl_flags) {
    if (library_path == nullptr || library_path[0] == '\0') {
        return nullptr;
    }
    if (std::strchr(library_path, '/') == nullptr) {
        const std::string candidate =
            resolve_cublaslt_origin_lib_path(library_path, read_self_exe_path());
        if (!candidate.empty()) {
            if (auto* const handle =
                    static_cast<CublasLtDlHandle*>(::dlopen(candidate.c_str(), dl_flags));
                handle != nullptr) {
                return handle;
            }
        }
    }
    return static_cast<CublasLtDlHandle*>(::dlopen(library_path, dl_flags));
}

} // namespace

warp_status_t cublas_status_to_warp_status(cublasStatus_t status) noexcept {
    switch (status) {
    case CUBLAS_STATUS_SUCCESS:
        return WARP_OK;
    case CUBLAS_STATUS_ALLOC_FAILED:
        return WARP_ERR_OUT_OF_MEMORY;
    case CUBLAS_STATUS_INVALID_VALUE:
        return WARP_ERR_INVALID_ARG;
    case CUBLAS_STATUS_ARCH_MISMATCH:
    case CUBLAS_STATUS_NOT_SUPPORTED:
        return WARP_ERR_UNSUPPORTED_GPU;
    default:
        return WARP_ERR_CUDA;
    }
}

std::string resolve_cublaslt_origin_lib_path(std::string_view library_name,
                                             std::string_view exe_path) {
    if (library_name.empty() || library_name.find('/') != std::string_view::npos) {
        return {};
    }
    const size_t slash_pos = exe_path.rfind('/');
    if (slash_pos == std::string_view::npos) {
        return {};
    }
    constexpr std::string_view kLibSegment = "/lib/";
    std::string path;
    path.reserve(slash_pos + kLibSegment.size() + library_name.size());
    path.append(exe_path.substr(0U, slash_pos));
    path.append(kLibSegment);
    path.append(library_name);
    return path;
}

class CublasLtSession::Backend {
  public:
    using CreateFn = cublasStatus_t (*)(cublasLtHandle_t*);
    using DestroyFn = cublasStatus_t (*)(cublasLtHandle_t);
    using MatmulDescCreateFn = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t,
                                                  cudaDataType_t);
    using MatmulDescDestroyFn = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using MatmulDescSetAttrFn = cublasStatus_t (*)(cublasLtMatmulDesc_t,
                                                   cublasLtMatmulDescAttributes_t, const void*,
                                                   size_t);
    using MatrixLayoutCreateFn = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t,
                                                    uint64_t, uint64_t, int64_t);
    using MatrixLayoutDestroyFn = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using MatrixLayoutSetAttrFn = cublasStatus_t (*)(cublasLtMatrixLayout_t,
                                                     cublasLtMatrixLayoutAttribute_t, const void*,
                                                     size_t);
    using MatmulPrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using MatmulPrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using MatmulPrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t,
                                                   cublasLtMatmulPreferenceAttributes_t,
                                                   const void*, size_t);
    using MatmulAlgoGetHeuristicFn =
        cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                           cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                           cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using MatmulAlgoCheckFn = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t,
                                                 cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                 cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                 const cublasLtMatmulAlgo_t*,
                                                 cublasLtMatmulHeuristicResult_t*);
    using MatmulAlgoConfigGetAttrFn = cublasStatus_t (*)(const cublasLtMatmulAlgo_t*,
                                                         cublasLtMatmulAlgoConfigAttributes_t,
                                                         void*, size_t, size_t*);
    using MatmulFn = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                        const void*, cublasLtMatrixLayout_t, const void*,
                                        cublasLtMatrixLayout_t, const void*, const void*,
                                        cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                        const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    struct Symbols {
        CreateFn create = nullptr;
        DestroyFn destroy = nullptr;
        MatmulDescCreateFn matmul_desc_create = nullptr;
        MatmulDescDestroyFn matmul_desc_destroy = nullptr;
        MatmulDescSetAttrFn matmul_desc_set_attribute = nullptr;
        MatrixLayoutCreateFn matrix_layout_create = nullptr;
        MatrixLayoutDestroyFn matrix_layout_destroy = nullptr;
        MatrixLayoutSetAttrFn matrix_layout_set_attribute = nullptr;
        MatmulPrefCreateFn matmul_preference_create = nullptr;
        MatmulPrefDestroyFn matmul_preference_destroy = nullptr;
        MatmulPrefSetAttrFn matmul_preference_set_attribute = nullptr;
        MatmulAlgoGetHeuristicFn matmul_algo_get_heuristic = nullptr;
        MatmulAlgoCheckFn matmul_algo_check = nullptr;
        MatmulAlgoConfigGetAttrFn matmul_algo_config_get_attribute = nullptr;
        MatmulFn matmul = nullptr;
    };

    Backend(CublasLtDlHandle* dl_handle, bool is_immortal) noexcept
        : handle_(dl_handle), immortal_(is_immortal) {
        ready_ = load_symbol(handle_, "cublasLtCreate", syms_.create) &&
                 load_symbol(handle_, "cublasLtDestroy", syms_.destroy) &&
                 load_symbol(handle_, "cublasLtMatmulDescCreate", syms_.matmul_desc_create) &&
                 load_symbol(handle_, "cublasLtMatmulDescDestroy", syms_.matmul_desc_destroy) &&
                 load_symbol(handle_, "cublasLtMatmulDescSetAttribute",
                             syms_.matmul_desc_set_attribute) &&
                 load_symbol(handle_, "cublasLtMatrixLayoutCreate", syms_.matrix_layout_create) &&
                 load_symbol(handle_, "cublasLtMatrixLayoutDestroy", syms_.matrix_layout_destroy) &&
                 load_symbol(handle_, "cublasLtMatrixLayoutSetAttribute",
                             syms_.matrix_layout_set_attribute) &&
                 load_symbol(handle_, "cublasLtMatmulPreferenceCreate",
                             syms_.matmul_preference_create) &&
                 load_symbol(handle_, "cublasLtMatmulPreferenceDestroy",
                             syms_.matmul_preference_destroy) &&
                 load_symbol(handle_, "cublasLtMatmulPreferenceSetAttribute",
                             syms_.matmul_preference_set_attribute) &&
                 load_symbol(handle_, "cublasLtMatmulAlgoGetHeuristic",
                             syms_.matmul_algo_get_heuristic) &&
                 load_symbol(handle_, "cublasLtMatmulAlgoCheck", syms_.matmul_algo_check) &&
                 load_symbol(handle_, "cublasLtMatmulAlgoConfigGetAttribute",
                             syms_.matmul_algo_config_get_attribute) &&
                 load_symbol(handle_, "cublasLtMatmul", syms_.matmul);
    }

    ~Backend() noexcept {
        if (immortal_) {
            return;
        }
        if (handle_ != nullptr) {
            (void)::dlclose(handle_);
        }
    }

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    Backend(Backend&&) = delete;
    Backend& operator=(Backend&&) = delete;

    [[nodiscard]] bool ready() const noexcept { return ready_; }
    [[nodiscard]] const Symbols& syms() const noexcept { return syms_; }

    [[nodiscard]] static std::shared_ptr<const Backend> create(const char* library_path,
                                                               bool is_immortal) noexcept {
        if (library_path == nullptr) {
            return {};
        }
        const int dl_flags =
            is_immortal ? (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE) : (RTLD_NOW | RTLD_LOCAL);
        CublasLtDlHandle* dl_handle = nullptr;
        try {
            dl_handle = open_cublaslt_library(library_path, dl_flags);
            if (dl_handle == nullptr) {
                return {};
            }
            auto backend = std::make_shared<Backend>(dl_handle, is_immortal);
            dl_handle = nullptr;
            if (!backend->ready_) {
                return {};
            }
            return backend;
        } catch (...) {
            if (dl_handle != nullptr && !is_immortal) {
                (void)::dlclose(dl_handle);
            }
            return {};
        }
    }

    [[nodiscard]] static std::shared_ptr<const Backend> shared() noexcept {
        // Immortal static storage avoids dlclose before CUDA teardown and stays LSan-reachable.
        alignas(std::shared_ptr<const Backend>) static std::array<
            std::byte, sizeof(std::shared_ptr<const Backend>)>
            storage{};
        static const auto* const kShared = ::new (static_cast<void*>(storage.data()))
            std::shared_ptr<const Backend>(create(kDefaultCublasLtLibrary, true));
        return *kShared;
    }

  private:
    CublasLtDlHandle* handle_ = nullptr;
    bool immortal_ = false;
    bool ready_ = false;
    Symbols syms_{};
};

CublasLtSession::CublasLtSession(const char* library_path) noexcept {
    if (library_path == nullptr) {
        return;
    }
    if (std::strcmp(library_path, kDefaultCublasLtLibrary) == 0) {
        backend_ = Backend::shared();
        return;
    }
    backend_ = Backend::create(library_path, false);
}

CublasLtSession::~CublasLtSession() noexcept = default;

const CublasLtSession& CublasLtSession::shared() noexcept {
    // Immortal static storage avoids dlclose before CUDA teardown, heap failures, and std::abort().
    alignas(CublasLtSession) static std::array<std::byte, sizeof(CublasLtSession)> storage{};
    static const CublasLtSession* const kInstance =
        ::new (static_cast<void*>(storage.data())) CublasLtSession();
    return *kInstance;
}

bool CublasLtSession::available() const noexcept {
    return backend_ != nullptr && backend_->ready();
}

cublasStatus_t CublasLtSession::create(cublasLtHandle_t* handle) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().create(handle);
}

cublasStatus_t CublasLtSession::destroy(cublasLtHandle_t handle) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().destroy(handle);
}

cublasStatus_t CublasLtSession::matmul_desc_create(cublasLtMatmulDesc_t* desc,
                                                   cublasComputeType_t compute_type,
                                                   cudaDataType_t scale_type) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_desc_create(desc, compute_type, scale_type);
}

cublasStatus_t CublasLtSession::matmul_desc_destroy(cublasLtMatmulDesc_t desc) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_desc_destroy(desc);
}

cublasStatus_t
CublasLtSession::set_matmul_desc_attr_bytes(cublasLtMatmulDesc_t desc,
                                            cublasLtMatmulDescAttributes_t attr,
                                            std::span<const std::byte> data) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_desc_set_attribute(desc, attr, data.data(), data.size());
}

cublasStatus_t CublasLtSession::matrix_layout_create(cublasLtMatrixLayout_t* layout,
                                                     cudaDataType_t type, uint64_t rows,
                                                     uint64_t cols, int64_t ld) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matrix_layout_create(layout, type, rows, cols, ld);
}

cublasStatus_t
CublasLtSession::matrix_layout_destroy(cublasLtMatrixLayout_t layout) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matrix_layout_destroy(layout);
}

cublasStatus_t
CublasLtSession::set_matrix_layout_attr_bytes(cublasLtMatrixLayout_t layout,
                                              cublasLtMatrixLayoutAttribute_t attr,
                                              std::span<const std::byte> data) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matrix_layout_set_attribute(layout, attr, data.data(), data.size());
}

cublasStatus_t
CublasLtSession::matmul_preference_create(cublasLtMatmulPreference_t* pref) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_preference_create(pref);
}

cublasStatus_t
CublasLtSession::matmul_preference_destroy(cublasLtMatmulPreference_t pref) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_preference_destroy(pref);
}

cublasStatus_t
CublasLtSession::set_matmul_preference_attr_bytes(cublasLtMatmulPreference_t pref,
                                                  cublasLtMatmulPreferenceAttributes_t attr,
                                                  std::span<const std::byte> data) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_preference_set_attribute(pref, attr, data.data(), data.size());
}

cublasStatus_t
CublasLtSession::matmul_algo_get_heuristic(const CublasLtHeuristicRequest& req,
                                           std::span<cublasLtMatmulHeuristicResult_t> results,
                                           int& return_algo_count) const noexcept {
    return_algo_count = 0;
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (results.empty() || results.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return backend_->syms().matmul_algo_get_heuristic(
        req.handle, req.op_desc, req.a_desc, req.b_desc, req.c_desc, req.d_desc, req.pref,
        static_cast<int>(results.size()), results.data(), &return_algo_count);
}

cublasStatus_t
CublasLtSession::matmul_algo_check(const CublasLtAlgoCheckRequest& req,
                                   const cublasLtMatmulAlgo_t* algo,
                                   cublasLtMatmulHeuristicResult_t* result) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_algo_check(req.handle, req.op_desc, req.a_desc, req.b_desc,
                                              req.c_desc, req.d_desc, algo, result);
}

cublasStatus_t CublasLtSession::get_matmul_algo_config_attr_bytes(
    const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr,
    std::span<std::byte> data, size_t* size_written) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul_algo_config_get_attribute(algo, attr, data.data(), data.size(),
                                                             size_written);
}

cublasStatus_t CublasLtSession::matmul(const CublasLtMatmulArgs& args) const noexcept {
    pdl_mark_plain_boundary();
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    const cublasStatus_t status = backend_->syms().matmul(
        args.handle, args.compute_desc, args.alpha, args.a, args.a_desc, args.b, args.b_desc,
        args.beta, args.c, args.c_desc, args.d, args.d_desc, args.algo, args.workspace,
        args.workspace_size_in_bytes, args.stream);
    pdl_mark_plain_boundary();
    return status;
}

} // namespace warp
