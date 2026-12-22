#include "warp/cublaslt.hpp"
#include "warp/pdl_state.hpp"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace warp {
namespace {

class FakeCublasLtControl {
  public:
    FakeCublasLtControl() : handle_(::dlopen(WARP_FAKE_CUBLASLT_PATH, RTLD_NOW | RTLD_LOCAL)) {
        if (handle_ == nullptr) {
            const char* const dl_err = ::dlerror();
            throw std::runtime_error(std::string("dlopen(fake_cublaslt) failed: ") +
                                     (dl_err != nullptr ? dl_err : "unknown error"));
        }
        try {
            reset = load_fn<void (*)()>("fake_cublaslt_reset");
            set_desc_set_attr_status =
                load_fn<void (*)(cublasStatus_t)>("fake_cublaslt_set_desc_set_attr_status");
            set_layout_set_attr_status =
                load_fn<void (*)(cublasStatus_t)>("fake_cublaslt_set_layout_set_attr_status");
            set_algo_check_status =
                load_fn<void (*)(cublasStatus_t)>("fake_cublaslt_set_algo_check_status");
            set_algo_check_workspace =
                load_fn<void (*)(size_t)>("fake_cublaslt_set_algo_check_workspace");
            set_algo_config_status =
                load_fn<void (*)(cublasStatus_t)>("fake_cublaslt_set_algo_config_status");
            set_algo_config_values =
                load_fn<void (*)(int32_t, uint32_t)>("fake_cublaslt_set_algo_config_values");
            get_total_calls = load_fn<unsigned int (*)()>("fake_cublaslt_get_total_calls");
            get_layout_set_attr_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_layout_set_attr_calls");
            get_algo_check_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_algo_check_calls");
            get_algo_config_get_attr_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_algo_config_get_attr_calls");
            get_last_layout_attr = load_fn<int (*)()>("fake_cublaslt_get_last_layout_attr");
            get_last_layout_attr_value =
                load_fn<uint64_t (*)()>("fake_cublaslt_get_last_layout_attr_value");
            get_pointer_mode_device_calls =
                load_fn<unsigned int (*)()>("fake_cublaslt_get_pointer_mode_device_calls");
            get_seen_scale_modes_mask =
                load_fn<uint32_t (*)()>("fake_cublaslt_get_seen_scale_modes_mask");
            get_seen_layout_types_mask =
                load_fn<uint64_t (*)()>("fake_cublaslt_get_seen_layout_types_mask");
            get_last_matmul_alpha =
                load_fn<const void* (*)()>("fake_cublaslt_get_last_matmul_alpha");
            get_last_matmul_beta = load_fn<const void* (*)()>("fake_cublaslt_get_last_matmul_beta");
        } catch (...) {
            (void)::dlclose(handle_);
            handle_ = nullptr;
            throw;
        }
        reset();
    }

    ~FakeCublasLtControl() noexcept {
        if (reset != nullptr) {
            reset();
        }
        if (handle_ != nullptr) {
            (void)::dlclose(handle_);
        }
    }

    FakeCublasLtControl(const FakeCublasLtControl&) = delete;
    FakeCublasLtControl& operator=(const FakeCublasLtControl&) = delete;
    FakeCublasLtControl(FakeCublasLtControl&&) = delete;
    FakeCublasLtControl& operator=(FakeCublasLtControl&&) = delete;

    void (*reset)() = nullptr;
    void (*set_desc_set_attr_status)(cublasStatus_t) = nullptr;
    void (*set_layout_set_attr_status)(cublasStatus_t) = nullptr;
    void (*set_algo_check_status)(cublasStatus_t) = nullptr;
    void (*set_algo_check_workspace)(size_t) = nullptr;
    void (*set_algo_config_status)(cublasStatus_t) = nullptr;
    void (*set_algo_config_values)(int32_t, uint32_t) = nullptr;
    unsigned int (*get_total_calls)() = nullptr;
    unsigned int (*get_layout_set_attr_calls)() = nullptr;
    unsigned int (*get_algo_check_calls)() = nullptr;
    unsigned int (*get_algo_config_get_attr_calls)() = nullptr;
    int (*get_last_layout_attr)() = nullptr;
    uint64_t (*get_last_layout_attr_value)() = nullptr;
    unsigned int (*get_pointer_mode_device_calls)() = nullptr;
    uint32_t (*get_seen_scale_modes_mask)() = nullptr;
    uint64_t (*get_seen_layout_types_mask)() = nullptr;
    const void* (*get_last_matmul_alpha)() = nullptr;
    const void* (*get_last_matmul_beta)() = nullptr;

  private:
    template <typename Fn> [[nodiscard]] Fn load_fn(const char* name) const {
        void* const sym = ::dlsym(handle_, name);
        if (sym == nullptr) {
            throw std::runtime_error(std::string("missing fake_cublaslt symbol: ") + name);
        }
        Fn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(sym));
        // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
        std::memcpy(static_cast<void*>(&fn), static_cast<const void*>(&sym), sizeof(fn));
        return fn;
    }

    void* handle_ = nullptr;
};

class ScopedOriginLibLink {
  public:
    ScopedOriginLibLink(const std::filesystem::path& exe_dir, std::string_view bare_name,
                        const std::filesystem::path& target)
        : lib_dir_(exe_dir / "lib"), link_path_(lib_dir_ / bare_name) {
        std::error_code ec;
        created_dir_ = std::filesystem::create_directories(lib_dir_, ec);
        std::filesystem::remove(link_path_, ec);
        std::filesystem::create_symlink(target, link_path_);
    }

    ~ScopedOriginLibLink() noexcept {
        std::error_code ec;
        std::filesystem::remove(link_path_, ec);
        if (created_dir_ && std::filesystem::is_empty(lib_dir_, ec)) {
            std::filesystem::remove(lib_dir_, ec);
        }
    }

    ScopedOriginLibLink(const ScopedOriginLibLink&) = delete;
    ScopedOriginLibLink& operator=(const ScopedOriginLibLink&) = delete;
    ScopedOriginLibLink(ScopedOriginLibLink&&) = delete;
    ScopedOriginLibLink& operator=(ScopedOriginLibLink&&) = delete;

  private:
    std::filesystem::path lib_dir_;
    std::filesystem::path link_path_;
    bool created_dir_ = false;
};

TEST(CublasStatusMappingTest, MapsEveryCublasStatusToWarpStatus) {
    struct StatusCase {
        cublasStatus_t cublas;
        warp_status_t expected;
    };
    const std::array<StatusCase, 11> cases{
        {
            {.cublas = CUBLAS_STATUS_SUCCESS, .expected = WARP_OK},
            {.cublas = CUBLAS_STATUS_ALLOC_FAILED, .expected = WARP_ERR_OUT_OF_MEMORY},
            {.cublas = CUBLAS_STATUS_INVALID_VALUE, .expected = WARP_ERR_INVALID_ARG},
            {.cublas = CUBLAS_STATUS_ARCH_MISMATCH, .expected = WARP_ERR_UNSUPPORTED_GPU},
            {.cublas = CUBLAS_STATUS_NOT_SUPPORTED, .expected = WARP_ERR_UNSUPPORTED_GPU},
            {.cublas = CUBLAS_STATUS_NOT_INITIALIZED, .expected = WARP_ERR_CUDA},
            {.cublas = CUBLAS_STATUS_MAPPING_ERROR, .expected = WARP_ERR_CUDA},
            {.cublas = CUBLAS_STATUS_EXECUTION_FAILED, .expected = WARP_ERR_CUDA},
            {.cublas = CUBLAS_STATUS_INTERNAL_ERROR, .expected = WARP_ERR_CUDA},
            {.cublas = CUBLAS_STATUS_LICENSE_ERROR, .expected = WARP_ERR_CUDA},
            // Value 2 is inside the UBSan-valid 5-bit range [0, 31] of cublasStatus_t, exercising
            // the default fallback branch without enum-range UB.
            // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
            {.cublas = static_cast<cublasStatus_t>(2), .expected = WARP_ERR_CUDA},
        },
    };

    for (const StatusCase& tc : cases) {
        EXPECT_EQ(cublas_status_to_warp_status(tc.cublas), tc.expected)
            << "cublasStatus_t=" << static_cast<int>(tc.cublas);
    }
}

TEST(CublasLtOriginPathTest, ResolvesBareNamesAndSkipsExplicitPaths) {
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("libcublasLt.so.13", "/opt/warp/bin/warp-bench"),
              "/opt/warp/bin/lib/libcublasLt.so.13");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("libcublasLt.so.13", "/warp"),
              "/lib/libcublasLt.so.13");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("/usr/lib/libcublasLt.so.13", "/opt/warp/bin/warp"),
              "");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("./libcublasLt.so.13", "/opt/warp/bin/warp"), "");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("lib/libcublasLt.so.13", "/opt/warp/bin/warp"), "");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("", "/opt/warp/bin/warp"), "");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("libcublasLt.so.13", ""), "");
    EXPECT_EQ(resolve_cublaslt_origin_lib_path("libcublasLt.so.13", "warp-bench"), "");
}

TEST(CublasLtOriginPathTest, ProbesOriginLibBeforeBareFallback) {
    FakeCublasLtControl ctrl;
    const std::filesystem::path exe_dir =
        std::filesystem::read_symlink("/proc/self/exe").parent_path();
    const std::string pid_str = std::to_string(::getpid());

    // Bare name staged under <exe_dir>/lib loads cleanly via $ORIGIN/lib probe.
    {
        const std::string bare_name = "libwarp_origin_fake_cublaslt_" + pid_str + ".so";
        const ScopedOriginLibLink link(exe_dir, bare_name, WARP_FAKE_CUBLASLT_PATH);

        const CublasLtSession session(bare_name.c_str());
        ASSERT_TRUE(session.available());
        cublasLtHandle_t handle = nullptr;
        ASSERT_EQ(session.create(&handle), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(ctrl.get_total_calls(), 2U);
    }

    // Negative test: bare name staged under <exe_dir>/lib with missing symbols fails cleanly.
    {
        const std::string bad_name = "libwarp_origin_bad_cublaslt_" + pid_str + ".so";
        const ScopedOriginLibLink link(exe_dir, bad_name, WARP_FAKE_NVML_PATH);

        const CublasLtSession bad_session(bad_name.c_str());
        EXPECT_FALSE(bad_session.available());
    }

    // Missing bare name falls back to bare dlopen and fails cleanly without abort.
    const CublasLtSession missing("libwarp_missing_cublaslt_probe.so.99");
    EXPECT_FALSE(missing.available());
}

TEST(CublasLtSessionExtendedTest, ExercisesNewEntryPointsAndFailureInjection) {
    FakeCublasLtControl ctrl;
    const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
    ASSERT_TRUE(session.available());

    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layout = nullptr;
    ASSERT_EQ(session.create(&handle), CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(session.matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(session.matrix_layout_create(&layout, CUDA_R_16BF, 64U, 32U, 64),
              CUBLAS_STATUS_SUCCESS);

    // 1. set_matrix_layout_attr<T> and set_matrix_layout_attr_bytes + failure injection.
    const int32_t row_order = CUBLASLT_ORDER_ROW;
    ASSERT_EQ(session.set_matrix_layout_attr(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, row_order),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ctrl.get_last_layout_attr(), static_cast<int>(CUBLASLT_MATRIX_LAYOUT_ORDER));
    EXPECT_EQ(ctrl.get_last_layout_attr_value(), static_cast<uint64_t>(row_order));

    const int64_t batch_stride = 4096;
    ASSERT_EQ(session.set_matrix_layout_attr_bytes(
                  layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                  std::as_bytes(std::span<const int64_t, 1>(&batch_stride, 1U))),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ctrl.get_last_layout_attr_value(), static_cast<uint64_t>(batch_stride));
    EXPECT_EQ(session.set_matrix_layout_attr_bytes(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, {}),
              CUBLAS_STATUS_INVALID_VALUE);

    ctrl.set_layout_set_attr_status(CUBLAS_STATUS_ALLOC_FAILED);
    const cublasStatus_t layout_oom =
        session.set_matrix_layout_attr(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, row_order);
    EXPECT_EQ(layout_oom, CUBLAS_STATUS_ALLOC_FAILED);
    EXPECT_EQ(cublas_status_to_warp_status(layout_oom), WARP_ERR_OUT_OF_MEMORY);
    ctrl.set_layout_set_attr_status(CUBLAS_STATUS_SUCCESS);

    // 2. matmul_algo_check (including algo aliasing &result.algo + failure injection).
    const CublasLtAlgoCheckRequest check_req{
        .handle = handle,
        .op_desc = desc,
        .a_desc = layout,
        .b_desc = layout,
        .c_desc = layout,
        .d_desc = layout,
    };
    cublasLtMatmulHeuristicResult_t check_res{};
    check_res.algo.data[0] = 77ULL;
    ctrl.set_algo_check_workspace(32ULL * 1024ULL * 1024ULL);
    ASSERT_EQ(session.matmul_algo_check(check_req, &check_res.algo, &check_res),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(check_res.algo.data[0], 77ULL);
    EXPECT_EQ(check_res.workspaceSize, 32ULL * 1024ULL * 1024ULL);
    EXPECT_EQ(check_res.state, CUBLAS_STATUS_SUCCESS);

    EXPECT_EQ(session.matmul_algo_check(check_req, nullptr, &check_res),
              CUBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(session.matmul_algo_check(check_req, &check_res.algo, nullptr),
              CUBLAS_STATUS_INVALID_VALUE);

    ctrl.set_algo_check_status(CUBLAS_STATUS_NOT_SUPPORTED);
    const cublasStatus_t unsup = session.matmul_algo_check(check_req, &check_res.algo, &check_res);
    EXPECT_EQ(unsup, CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(cublas_status_to_warp_status(unsup), WARP_ERR_UNSUPPORTED_GPU);
    EXPECT_EQ(check_res.state, CUBLAS_STATUS_NOT_SUPPORTED);

    ctrl.set_algo_check_status(CUBLAS_STATUS_ARCH_MISMATCH);
    EXPECT_EQ(cublas_status_to_warp_status(
                  session.matmul_algo_check(check_req, &check_res.algo, &check_res)),
              WARP_ERR_UNSUPPORTED_GPU);
    ctrl.set_algo_check_status(CUBLAS_STATUS_SUCCESS);

    // 3. get_matmul_algo_config_attr<T> and _bytes (size query, mismatch, failure injection).
    ctrl.set_algo_config_values(4, CUBLASLT_REDUCTION_SCHEME_INPLACE);
    int32_t splitk = 0;
    uint32_t red_scheme = 0U;
    ASSERT_EQ(session.get_matmul_algo_config_attr(&check_res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                  splitk),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(splitk, 4);
    ASSERT_EQ(session.get_matmul_algo_config_attr(
                  &check_res.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, red_scheme),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(red_scheme, static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_INPLACE));

    size_t required_size = 0U;
    ASSERT_EQ(session.get_matmul_algo_config_attr_bytes(
                  &check_res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, {}, &required_size),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(required_size, sizeof(int32_t));

    // Negative: wrong output type width (8 bytes vs 4-byte SPLITK_NUM) and null algo.
    uint64_t wrong_width = 0ULL;
    EXPECT_EQ(session.get_matmul_algo_config_attr(&check_res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                  wrong_width),
              CUBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(session.get_matmul_algo_config_attr(nullptr, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splitk),
              CUBLAS_STATUS_INVALID_VALUE);

    ctrl.set_algo_config_status(CUBLAS_STATUS_INTERNAL_ERROR);
    const cublasStatus_t cfg_err = session.get_matmul_algo_config_attr(
        &check_res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splitk);
    EXPECT_EQ(cfg_err, CUBLAS_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(cublas_status_to_warp_status(cfg_err), WARP_ERR_CUDA);
    ctrl.set_algo_config_status(CUBLAS_STATUS_SUCCESS);

    EXPECT_EQ(ctrl.get_layout_set_attr_calls(), 4U);
    EXPECT_EQ(ctrl.get_algo_check_calls(), 5U);
    EXPECT_EQ(ctrl.get_algo_config_get_attr_calls(), 6U);

    EXPECT_EQ(session.matrix_layout_destroy(layout), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.matmul_desc_destroy(desc), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_SUCCESS);
}

TEST(CublasLtSessionExtendedTest, DevicePointerModeNvfp4DescriptorsAndMatmulPointers) {
    FakeCublasLtControl ctrl;
    const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
    ASSERT_TRUE(session.available());

    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layout = nullptr;
    ASSERT_EQ(session.create(&handle), CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(session.matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(session.matrix_layout_create(&layout, CUDA_R_4F_E2M1, 32U, 16U, 32),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_NE(ctrl.get_seen_layout_types_mask() & (1ULL << static_cast<uint32_t>(CUDA_R_4F_E2M1)),
              0ULL);

    const auto dev_mode = static_cast<int32_t>(CUBLASLT_POINTER_MODE_DEVICE);
    const auto host_mode = static_cast<int32_t>(CUBLASLT_POINTER_MODE_HOST);
    ASSERT_EQ(session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, host_mode),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ctrl.get_pointer_mode_device_calls(), 0U);
    ASSERT_EQ(session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, dev_mode),
              CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ctrl.get_pointer_mode_device_calls(), 1U);

    const auto scalar_mode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F);
    const auto nvfp4_mode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    const auto mxfp8_mode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    ASSERT_EQ(
        session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, scalar_mode),
        CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, nvfp4_mode),
        CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, mxfp8_mode),
        CUBLAS_STATUS_SUCCESS);
    const uint32_t expected_mask =
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)) |
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)) |
        (1U << static_cast<uint32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0));
    EXPECT_EQ(ctrl.get_seen_scale_modes_mask(), expected_mask);

    ctrl.set_desc_set_attr_status(CUBLAS_STATUS_NOT_SUPPORTED);
    const cublasStatus_t desc_err =
        session.matmul_desc_set_attribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, dev_mode);
    EXPECT_EQ(desc_err, CUBLAS_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(cublas_status_to_warp_status(desc_err), WARP_ERR_UNSUPPORTED_GPU);
    ctrl.set_desc_set_attr_status(CUBLAS_STATUS_SUCCESS);

    const float alpha_slot = 0.5625F;
    const float beta_slot = 0.0F;
    const cublasLtMatmulAlgo_t algo{};
    const auto* const alpha_bytes =
        std::as_bytes(std::span<const float, 1>(&alpha_slot, 1U)).data();
    const auto* const beta_bytes = std::as_bytes(std::span<const float, 1>(&beta_slot, 1U)).data();
    const CublasLtMatmulArgs args{
        .handle = handle,
        .compute_desc = desc,
        .alpha = alpha_bytes,
        .a = nullptr,
        .a_desc = layout,
        .b = nullptr,
        .b_desc = layout,
        .beta = beta_bytes,
        .c = nullptr,
        .c_desc = layout,
        .d = nullptr,
        .d_desc = layout,
        .algo = &algo,
        .workspace = nullptr,
        .workspace_size_in_bytes = 0U,
        .stream = nullptr,
    };
    ASSERT_EQ(session.matmul(args), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(ctrl.get_last_matmul_alpha(), static_cast<const void*>(alpha_bytes));
    EXPECT_EQ(ctrl.get_last_matmul_beta(), static_cast<const void*>(beta_bytes));

    EXPECT_EQ(session.matrix_layout_destroy(layout), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.matmul_desc_destroy(desc), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_SUCCESS);
}

TEST(CublasLtSessionExtendedTest, UnavailableSessionRejectsNewMethodsAndSharedNeverAborts) {
    const std::array<const char*, 3> bad_paths{
        nullptr,
        "/nonexistent/libcublasLt.so.13",
        WARP_FAKE_NVML_PATH,
    };
    for (const char* path : bad_paths) {
        const CublasLtSession session(path);
        ASSERT_FALSE(session.available());

        const int32_t order = CUBLASLT_ORDER_ROW;
        cublasLtMatmulHeuristicResult_t res{};
        int32_t splitk = 0;
        size_t written = 99U;
        const CublasLtAlgoCheckRequest req{};

        EXPECT_EQ(session.set_matrix_layout_attr(nullptr, CUBLASLT_MATRIX_LAYOUT_ORDER, order),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.set_matrix_layout_attr_bytes(nullptr, CUBLASLT_MATRIX_LAYOUT_ORDER, {}),
                  CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.matmul_algo_check(req, &res.algo, &res), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(
            session.get_matmul_algo_config_attr(&res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, splitk),
            CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_EQ(session.get_matmul_algo_config_attr_bytes(
                      &res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, {}, &written),
                  CUBLAS_STATUS_NOT_INITIALIZED);
    }

    const CublasLtSession& first = CublasLtSession::shared();
    const CublasLtSession& second = CublasLtSession::shared();
    EXPECT_EQ(&first, &second);
}

TEST(PdlStateTest, StateMachineNestingThreadIsolationAndCublasLtBoundary) {
    // Inactive default state.
    EXPECT_FALSE(pdl_thread_state().active);
    EXPECT_TRUE(pdl_thread_state().first_plain);
    EXPECT_FALSE(pdl_consume_launch_flag());
    EXPECT_FALSE(pdl_consume_launch_flag());
    EXPECT_FALSE(pdl_thread_state().active);

    // Active scope: first launch plain, subsequent launches PDL, plain boundary resets.
    {
        const PdlScope outer;
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_FALSE(pdl_thread_state().first_plain);
        EXPECT_TRUE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());

        pdl_mark_plain_boundary();
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());

        // Nested scope starts plain and restores outer state on exit.
        {
            const PdlScope inner;
            EXPECT_TRUE(pdl_thread_state().active);
            EXPECT_TRUE(pdl_thread_state().first_plain);
            EXPECT_FALSE(pdl_consume_launch_flag());
            EXPECT_TRUE(pdl_consume_launch_flag());
        }
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_FALSE(pdl_thread_state().first_plain);
        EXPECT_TRUE(pdl_consume_launch_flag());

        // Thread-local isolation: sibling thread starts inactive and leaves this thread intact.
        bool worker_started_inactive = false;
        bool worker_second_launch_pdl = false;
        std::thread worker([&] {
            worker_started_inactive = !pdl_thread_state().active &&
                                      pdl_thread_state().first_plain && !pdl_consume_launch_flag();
            const PdlScope worker_scope;
            const bool first_flag = pdl_consume_launch_flag();
            const bool second_flag = pdl_consume_launch_flag();
            worker_second_launch_pdl = (!first_flag) && second_flag;
        });
        worker.join();
        EXPECT_TRUE(worker_started_inactive);
        EXPECT_TRUE(worker_second_launch_pdl);
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_FALSE(pdl_thread_state().first_plain);

        // CublasLtSession::matmul resets first_plain = true across cuBLASLt boundary.
        FakeCublasLtControl ctrl;
        const CublasLtSession session(WARP_FAKE_CUBLASLT_PATH);
        ASSERT_TRUE(session.available());
        cublasLtHandle_t handle = nullptr;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layout = nullptr;
        ASSERT_EQ(session.create(&handle), CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(session.matmul_desc_create(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                  CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(session.matrix_layout_create(&layout, CUDA_R_16BF, 64U, 32U, 64),
                  CUBLAS_STATUS_SUCCESS);
        const float alpha = 1.0F;
        const float beta = 0.0F;
        const cublasLtMatmulAlgo_t algo{};
        const CublasLtMatmulArgs args{
            .handle = handle,
            .compute_desc = desc,
            .alpha = std::as_bytes(std::span<const float, 1>(&alpha, 1U)).data(),
            .a = nullptr,
            .a_desc = layout,
            .b = nullptr,
            .b_desc = layout,
            .beta = std::as_bytes(std::span<const float, 1>(&beta, 1U)).data(),
            .c = nullptr,
            .c_desc = layout,
            .d = nullptr,
            .d_desc = layout,
            .algo = &algo,
            .workspace = nullptr,
            .workspace_size_in_bytes = 0U,
            .stream = nullptr,
        };
        ASSERT_EQ(session.matmul(args), CUBLAS_STATUS_SUCCESS);
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());

        // cuBLASLt boundary inside a nested PdlScope must propagate first_plain == true to outer.
        ASSERT_FALSE(pdl_thread_state().first_plain);
        {
            const PdlScope nested_cublas;
            EXPECT_FALSE(pdl_consume_launch_flag());
            EXPECT_TRUE(pdl_consume_launch_flag());
            ASSERT_EQ(session.matmul(args), CUBLAS_STATUS_SUCCESS);
            EXPECT_TRUE(pdl_thread_state().first_plain);
        }
        EXPECT_TRUE(pdl_thread_state().active);
        EXPECT_TRUE(pdl_thread_state().first_plain);
        EXPECT_FALSE(pdl_consume_launch_flag());
        EXPECT_TRUE(pdl_consume_launch_flag());

        // Even unavailable CublasLtSession::matmul marks plain boundary.
        const CublasLtSession unavailable(nullptr);
        EXPECT_EQ(unavailable.matmul(args), CUBLAS_STATUS_NOT_INITIALIZED);
        EXPECT_TRUE(pdl_thread_state().first_plain);

        EXPECT_EQ(session.matrix_layout_destroy(layout), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(session.matmul_desc_destroy(desc), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(session.destroy(handle), CUBLAS_STATUS_SUCCESS);
    }

    // Outer scope exit restores inactive state.
    EXPECT_FALSE(pdl_thread_state().active);
    EXPECT_TRUE(pdl_thread_state().first_plain);
    EXPECT_FALSE(pdl_consume_launch_flag());
}

} // namespace
} // namespace warp
