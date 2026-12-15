#include "warpinfer/cublaslt.hpp"

#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace warpinfer {
namespace {

constexpr const char* kDefaultCublasLtLibrary = "libcublasLt.so.13";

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

} // namespace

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
    using MatmulPrefCreateFn = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using MatmulPrefDestroyFn = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using MatmulPrefSetAttrFn = cublasStatus_t (*)(cublasLtMatmulPreference_t,
                                                   cublasLtMatmulPreferenceAttributes_t,
                                                   const void*, size_t);
    using MatmulAlgoGetHeuristicFn =
        cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                           cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                           cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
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
        MatmulPrefCreateFn matmul_preference_create = nullptr;
        MatmulPrefDestroyFn matmul_preference_destroy = nullptr;
        MatmulPrefSetAttrFn matmul_preference_set_attribute = nullptr;
        MatmulAlgoGetHeuristicFn matmul_algo_get_heuristic = nullptr;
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
                 load_symbol(handle_, "cublasLtMatmulPreferenceCreate",
                             syms_.matmul_preference_create) &&
                 load_symbol(handle_, "cublasLtMatmulPreferenceDestroy",
                             syms_.matmul_preference_destroy) &&
                 load_symbol(handle_, "cublasLtMatmulPreferenceSetAttribute",
                             syms_.matmul_preference_set_attribute) &&
                 load_symbol(handle_, "cublasLtMatmulAlgoGetHeuristic",
                             syms_.matmul_algo_get_heuristic) &&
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
            is_immortal ? (RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE) : (RTLD_LAZY | RTLD_LOCAL);
        auto* const dl_handle = static_cast<CublasLtDlHandle*>(::dlopen(library_path, dl_flags));
        if (dl_handle == nullptr) {
            return {};
        }
        std::shared_ptr<Backend> backend;
        try {
            backend = std::make_shared<Backend>(dl_handle, is_immortal);
        } catch (...) {
            if (!is_immortal) {
                (void)::dlclose(dl_handle);
            }
            return {};
        }
        if (!backend->ready_) {
            return {};
        }
        return backend;
    }

    [[nodiscard]] static std::shared_ptr<const Backend> shared() noexcept {
        // Immortal heap root avoids static destruction order issues while staying LSan-reachable.
        static const auto* const kShared = new (std::nothrow)
            std::shared_ptr<const Backend>(create(kDefaultCublasLtLibrary, true));
        return kShared != nullptr ? *kShared : std::shared_ptr<const Backend>{};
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
    // Immortal heap root avoids static destruction order issues while staying LSan-reachable.
    static const auto* const kInstance = new (std::nothrow) CublasLtSession();
    if (kInstance == nullptr) {
        std::abort();
    }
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

cublasStatus_t CublasLtSession::matmul(const CublasLtMatmulArgs& args) const noexcept {
    if (!available()) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    return backend_->syms().matmul(args.handle, args.compute_desc, args.alpha, args.a, args.a_desc,
                                   args.b, args.b_desc, args.beta, args.c, args.c_desc, args.d,
                                   args.d_desc, args.algo, args.workspace,
                                   args.workspace_size_in_bytes, args.stream);
}

} // namespace warpinfer
