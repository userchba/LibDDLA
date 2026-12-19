#include <ddla/ddla.h>
#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include "generalized_eigen_test_common.h"
#include "lapack_impl.h"
#include "workspace_test_common.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

using namespace api_grid_test;

namespace {

template <typename T>
struct Scalar {
    using R = typename ddla::real_type<T>::type;
    static constexpr bool is_complex = !std::is_same_v<T, R>;
    static T make(double re, double im = 0.0)
    {
        if constexpr (is_complex) return T(static_cast<R>(re), static_cast<R>(im));
        else { (void)im; return static_cast<T>(re); }
    }
};

template <typename T>
bool no_growth(const workspace_test::Snapshot& s)
{
    (void)sizeof(T);
    return !s.ddla_alloc && !s.ddla_free && !s.pinned_alloc &&
           !s.raw_gpu_alloc && !s.host_new && !s.resource_setup;
}

class GuardedScratch {
    static constexpr std::size_t kGuard = 256;
    DdlaHandle_t h_;
    std::size_t backend_bytes_;
    std::size_t host_bytes_;
    ddla::vector<char> backend_;
    std::vector<char> host_;
public:
    GuardedScratch(const DdlaHandle_t& h, std::size_t backend_bytes, std::size_t host_bytes)
        : h_(h),
          backend_bytes_(backend_bytes),
          host_bytes_(host_bytes),
          backend_(h, backend_bytes + 2 * kGuard),
          host_(host_bytes + 2 * kGuard, char(0x57))
    {
        DDLA_CHECK(ddlaMemset(h, backend_.data(), 0x57, backend_.size()));
        DDLA_CHECK(ddlaSynchronize(h));
    }
    void* backend() { return backend_.data() + kGuard; }
    void* host() { return host_.data() + kGuard; }
    void verify(const char* label)
    {
        std::array<char, 2 * kGuard> d{};
        DDLA_CHECK(ddlaMemcpy(h_, d.data(), backend_.data(), kGuard));
        DDLA_CHECK(ddlaMemcpy(h_, d.data() + kGuard, backend_.data() + kGuard + backend_bytes_, kGuard));
        DDLA_CHECK(ddlaSynchronize(h_));
        bool ok = true;
        for (std::size_t i = 0; i < kGuard; ++i) {
            ok = ok && host_[i] == char(0x57) && host_[kGuard + host_bytes_ + i] == char(0x57)
                 && d[i] == char(0x57) && d[kGuard + i] == char(0x57);
        }
        require_close(h_, label, ok ? 0 : 1, 0);
    }
};

template <typename T>
struct BatchDevice {
    DdlaHandle_t h;
    std::vector<std::unique_ptr<DeviceBuffer<T>>> bufs;
    std::vector<T*> host_ptrs;
    DeviceBuffer<T*> dev_ptrs;

    BatchDevice(const DdlaHandle_t& handle, int count, std::size_t elems)
        : h(handle), host_ptrs(static_cast<std::size_t>(count)), dev_ptrs(handle, static_cast<std::size_t>(count))
    {
        bufs.reserve(static_cast<std::size_t>(count));
        for (int b = 0; b < count; ++b) {
            bufs.push_back(std::make_unique<DeviceBuffer<T>>(h, std::max<std::size_t>(1, elems)));
            host_ptrs[static_cast<std::size_t>(b)] = bufs.back()->ptr;
        }
        if (count > 0) upload(h, dev_ptrs.ptr, host_ptrs);
    }
    T* const* array() const
    {
        return h->backend == DdlaBackend::CPU ? host_ptrs.data() : dev_ptrs.ptr;
    }
};

template <DdlaBackend Backend, typename T>
void check_potrf_workspace(const DdlaHandle_t& h, char uplo, int n, int batch)
{
    const int lda = n + 2;
    BatchDevice<T> A(h, batch, static_cast<std::size_t>(lda) * n);
    DeviceBuffer<int> info(h, static_cast<std::size_t>(batch));
    std::vector<std::vector<T>> init(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        init[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(lda) * n, Scalar<T>::make(0.0));
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                init[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda] =
                    generalized_test::b<T>(i, j, n);
            }
        }
    }

    const char u = ddla::lapack_impl::potrfBatched_check<Backend>(
        h, uplo, n, reinterpret_cast<const void* const*>(A.array()), lda, info.ptr, batch, sizeof(T));
    std::size_t bb = 0;
    {
        workspace_test::Scope qs(true);
        ddla::lapack_impl::potrfBatched_workspace_size<T>(h, u, n, A.array(), lda, batch, &bb);
        const auto s = qs.finish();
        require_close(h, "potrfBatched query is allocation-free",
            no_growth<T>(s) && !s.copies && !s.launches && !s.syncs && !s.collectives ? 0 : 1, 0);
    }
    GuardedScratch work(h, bb, 0);
    for (int rep = 0; rep < 2; ++rep) {
        for (int b = 0; b < batch; ++b) upload(h, A.bufs[static_cast<std::size_t>(b)]->ptr, init[static_cast<std::size_t>(b)]);
        upload(h, info.ptr, std::vector<int>(static_cast<std::size_t>(batch), -1));
        {
            workspace_test::Scope run;
            ddla::lapack_impl::potrfBatched_run<Backend, T>(
                h, u, n, A.array(), lda, info.ptr, batch, work.backend(), bb);
            ddlaSynchronize(h);
            const auto s = run.finish();
            require_close(h, "potrfBatched run has no growth or query", no_growth<T>(s) && !s.vendor_query ? 0 : 1, 0);
        }
        const auto out_info = download(h, info.ptr, static_cast<std::size_t>(batch));
        for (int v : out_info) require_close(h, "potrfBatched info", v, 0);
        work.verify("potrfBatched guard bytes");
    }
}

template <DdlaBackend Backend>
void run_backend_workspace()
{
    DdlaHandle_t h = nullptr;
    DDLA_CHECK(ddlaInit(h, Backend));
    DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD));
    for (char uplo : {'U', 'L'}) {
        check_potrf_workspace<Backend, float>(h, uplo, 7, 5);
        check_potrf_workspace<Backend, double>(h, uplo, 7, 5);
        check_potrf_workspace<Backend, std::complex<float>>(h, uplo, 7, 5);
        check_potrf_workspace<Backend, std::complex<double>>(h, uplo, 7, 5);
    }
    DDLA_CHECK(ddlaDestroy(h));
}

void body(const DdlaHandle_t&, const Shape&)
{
    run_backend_workspace<DdlaBackend::CPU>();
#if DDLA_HAS_GPU
    run_backend_workspace<DdlaBackend::GPU>();
#endif
}

} // namespace

int main(int argc, char** argv)
{
    return run_grid_test(argc, argv, "test_workspace_batched", body);
}
