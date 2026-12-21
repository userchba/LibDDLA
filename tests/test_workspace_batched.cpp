#include <ddla/ddla.h>
#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include "generalized_eigen_test_common.h"
#include "lapack_impl.h"
#include "workspace_test_common.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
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

template <DdlaBackend Backend, typename T>
void check_heevd_workspace(const DdlaHandle_t& h, char jobz, char uplo, int n, int nev, int batch)
{
    using R = typename real_type<T>::type;
    const int lda = n + 2, ldz = n + 3;
    const bool vectors = (jobz == 'V' && nev > 0);
    BatchDevice<T> A(h, batch, static_cast<std::size_t>(lda) * n);
    BatchDevice<T> Z(h, batch, static_cast<std::size_t>(ldz) * std::max(1, nev));
    BatchDevice<R> W(h, batch, static_cast<std::size_t>(n));
    DeviceBuffer<int> info(h, static_cast<std::size_t>(batch));

    std::vector<std::vector<T>> init(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        init[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(lda) * n, Scalar<T>::make(0.0));
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                init[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda] =
                    generalized_test::standard<T>(i, j, n, false);
    }

    char jj = jobz, uu = uplo;
    ddla::lapack_impl::heevdBatched_check<Backend, T>(
        h, jj, uu, n, nev, A.array(), lda, W.array(), vectors ? Z.array() : nullptr, ldz, info.ptr, batch);
    std::size_t bb = 0, hb = 0;
    {
        workspace_test::Scope qs(true);
        ddla::lapack_impl::heevdBatched_workspace_size<T>(h, jj, uu, n, nev, lda, batch, &bb, &hb);
        const auto s = qs.finish();
        require_close(h, "heevdBatched query is allocation-free",
            no_growth<T>(s) && !s.copies && !s.launches && !s.syncs && !s.collectives ? 0 : 1, 0);
    }
    GuardedScratch work(h, bb, hb);
    for (int rep = 0; rep < 2; ++rep) {
        for (int b = 0; b < batch; ++b) upload(h, A.bufs[static_cast<std::size_t>(b)]->ptr, init[static_cast<std::size_t>(b)]);
        upload(h, info.ptr, std::vector<int>(static_cast<std::size_t>(batch), -1));
        {
            workspace_test::Scope run;
            ddla::lapack_impl::heevdBatched_run<Backend, T>(
                h, jj, uu, n, nev, A.array(), lda, W.array(),
                vectors ? Z.array() : nullptr, ldz, info.ptr, batch,
                work.backend(), bb, work.host(), hb);
            ddlaSynchronize(h);
            const auto s = run.finish();
            require_close(h, "heevdBatched run has no growth or query", no_growth<T>(s) && !s.vendor_query ? 0 : 1, 0);
        }
        const auto out_info = download(h, info.ptr, static_cast<std::size_t>(batch));
        for (int v : out_info) require_close(h, "heevdBatched info", v, 0);
        work.verify("heevdBatched guard bytes");
    }
}

template <DdlaBackend Backend, typename T>
void check_hegvd_workspace(const DdlaHandle_t& h, char jobz, char uplo, int n, int nev, int batch, bool with_failure)
{
    using R = typename real_type<T>::type;
    const int lda = n + 2, ldb = n + 1, ldz = n + 3;
    const bool vectors = (jobz == 'V' && nev > 0);
    BatchDevice<T> A(h, batch, static_cast<std::size_t>(lda) * n);
    BatchDevice<T> B(h, batch, static_cast<std::size_t>(ldb) * n);
    BatchDevice<T> Z(h, batch, static_cast<std::size_t>(ldz) * std::max(1, nev));
    BatchDevice<R> W(h, batch, static_cast<std::size_t>(n));
    DeviceBuffer<int> info(h, static_cast<std::size_t>(batch));

    std::vector<std::vector<T>> A0(static_cast<std::size_t>(batch)), B0(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        A0[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(lda) * n, Scalar<T>::make(0.0));
        B0[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(ldb) * n, Scalar<T>::make(0.0));
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                A0[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda] =
                    generalized_test::a<T>(i, j, n, false);
                B0[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldb] =
                    generalized_test::b<T>(i, j, n);
            }
        }
        if (with_failure && b == batch / 2)
            B0[static_cast<std::size_t>(b)][2 + 2 * static_cast<std::size_t>(ldb)] = Scalar<T>::make(-1.0);
    }

    char jj = jobz, uu = uplo;
    ddla::lapack_impl::hegvdBatched_check<Backend, T>(
        h, jj, uu, n, nev, A.array(), lda, B.array(), ldb,
        W.array(), vectors ? Z.array() : nullptr, ldz, info.ptr, batch);
    std::size_t bb = 0, hb = 0;
    {
        workspace_test::Scope qs(true);
        ddla::lapack_impl::hegvdBatched_workspace_size<T>(
            h, jj, uu, n, nev, lda, B.array(), ldb, batch, &bb, &hb);
        const auto s = qs.finish();
        require_close(h, "hegvdBatched query is allocation-free",
            no_growth<T>(s) && !s.copies && !s.launches && !s.syncs && !s.collectives ? 0 : 1, 0);
    }
    GuardedScratch work(h, bb, hb);
    for (int rep = 0; rep < 2; ++rep) {
        for (int b = 0; b < batch; ++b) {
            upload(h, A.bufs[static_cast<std::size_t>(b)]->ptr, A0[static_cast<std::size_t>(b)]);
            upload(h, B.bufs[static_cast<std::size_t>(b)]->ptr, B0[static_cast<std::size_t>(b)]);
        }
        upload(h, info.ptr, std::vector<int>(static_cast<std::size_t>(batch), -1));
        {
            workspace_test::Scope run;
            ddla::lapack_impl::hegvdBatched_run<Backend, T>(
                h, jj, uu, n, nev, A.array(), lda, B.array(), ldb,
                W.array(), vectors ? Z.array() : nullptr, ldz, info.ptr, batch,
                work.backend(), bb, work.host(), hb);
            ddlaSynchronize(h);
            const auto s = run.finish();
            require_close(h, "hegvdBatched run has no growth or query", no_growth<T>(s) && !s.vendor_query ? 0 : 1, 0);
        }
        const auto out_info = download(h, info.ptr, static_cast<std::size_t>(batch));
        for (int b = 0; b < batch; ++b) {
            const int want = (with_failure && b == batch / 2) ? (n + 3) : 0;
            require_close(h, "hegvdBatched info", out_info[static_cast<std::size_t>(b)], want);
        }
        work.verify("hegvdBatched guard bytes");
    }
}

#if DDLA_HAS_GPU
struct ScopedEnv {
    const char* name;
    bool had;
    std::string prev;
    ScopedEnv(const char* n, const char* val) : name(n), had(false)
    {
        if (const char* old = std::getenv(name)) {
            had = true;
            prev = old;
        }
        setenv(name, val, 1);
    }
    ~ScopedEnv()
    {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
};
#endif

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

        check_heevd_workspace<Backend, float>(h, 'V', uplo, 8, 4, 5);
        check_heevd_workspace<Backend, double>(h, 'V', uplo, 8, 4, 5);
        check_heevd_workspace<Backend, std::complex<float>>(h, 'V', uplo, 8, 4, 5);
        check_heevd_workspace<Backend, std::complex<double>>(h, 'N', uplo, 8, 0, 5);

        check_hegvd_workspace<Backend, double>(h, 'V', uplo, 7, 3, 5, false);
        check_hegvd_workspace<Backend, std::complex<double>>(h, 'V', uplo, 7, 3, 5, true);
    }
#if DDLA_HAS_GPU
    if constexpr (Backend == DdlaBackend::GPU) {
        // Cover n > 32 batched GPU paths (1stage, 2stage, loop) and mixed-batch routing fallback.
        for (const char* algo : {"1stage", "2stage", "loop"}) {
            ScopedEnv env("DDLA_EVD_ALGO", algo);
            check_heevd_workspace<Backend, double>(h, 'V', 'L', 67, 29, 3);
            check_heevd_workspace<Backend, std::complex<double>>(h, 'V', 'U', 67, 29, 3);
            check_hegvd_workspace<Backend, std::complex<double>>(h, 'V', 'L', 67, 29, 3, true);
        }
    }
#endif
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
