#include "BLAS/blas_impl.h"
#include "potrf_bottom_right_internal.h"
#include "potrf_bottom_right_transform.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <ddla/ddla.h>

#include "ddla_connector.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "lapack_impl.h"
#include "plan_util.h"
#include "require_backend.h"

// Single-process bottom-right Cholesky, split into the three components of src/lapack_impl.h:
//   potrf_bottom_right_check / _workspace_size / _run   the public potrf_bottom_right,
//   potrf_bottom_right_block_check + the two            detail::potrf_bottom_right_block (one diagonal block;
//   potrf_bottom_right_block overloads                   the overload with the ?potrf scratch supplied is its run).
// The public routine is check -> (empty return) -> workspace size -> allocate -> run: the backend scratch holds the
// reverse-packed block, its info word and the ?potrf scratch of that block.

namespace ddla
{

namespace detail
{

namespace
{

constexpr int kBlockSize = 128;

template <DdlaBackend Backend, typename T>
void map_triangle_order(const DdlaHandle_t &handle, char uplo, bool to_opposite, int n,
                        const T *src, int lds, T *dst, int ldd)
{
    if ((uplo == 'U') == to_opposite)
        reverse_upper_to_lower<Backend>(handle, n, src, lds, dst, ldd);
    else
        reverse_lower_to_upper<Backend>(handle, n, src, lds, dst, ldd);
}

template <DdlaBackend Backend, typename T>
void update_leading(const DdlaHandle_t &handle, char uplo, int leading_n, int block_n,
                    const T *panel, int lda, T *leading)
{
    const bool upper = uplo == 'U';
    // leading -= panel * panel^H (or its transpose, for the lower case).
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
    {
        blas_impl::syrk_run<Backend, T>(handle, uplo, upper ? 'N' : 'T', leading_n, block_n,
                                        T(-1), panel, lda, T(1), leading, lda);
    }
    else
    {
        using Real = typename real_type<T>::type;
        blas_impl::herk_run<Backend, T>(handle, uplo, upper ? 'N' : 'C', leading_n, block_n,
                                        Real(-1), panel, lda, Real(1), leading, lda);
    }
}

} // namespace

// Run of one diagonal block: the selected triangle is reverse-packed into work, factored by the ?potrf of the
// opposite triangle on the supplied scratch, and mapped back.  No validation, no allocation.
template <DdlaBackend Backend, typename T>
void potrf_bottom_right_block(char uplo, int n, T *A, int lda, int global_offset, T *work,
                              int *info_buffer, int &info, const DdlaHandle_t &handle,
                              void *potrf_work, std::size_t potrf_bytes)
{
    info = 0;
    if (n == 0)
        return;

    DDLA_CHECK(ddlaMemset(handle, info_buffer, 0, sizeof(int)));
    map_triangle_order<Backend>(handle, uplo, true, n, A, lda, work, n);

    // The selected triangle was reverse-packed into the opposite one of work: factor that triangle.
    const char opposite = uplo == 'U' ? 'L' : 'U';
    lapack_impl::potrf_run<Backend, T>(handle, opposite, n, work, n, info_buffer, potrf_work,
                                       potrf_bytes);

    int solver_info = 0;
    DDLA_CHECK(ddlaMemcpy(handle, &solver_info, info_buffer, sizeof(int)));
    DDLA_CHECK(ddlaSynchronize(handle));
    if (solver_info != 0)
    {
        info = global_offset + n - solver_info + 1;
        return;
    }

    map_triangle_order<Backend>(handle, uplo, false, n, work, n, A, lda);
}

// The existing signature: check, allocate the ?potrf scratch of this one block, run.
template <DdlaBackend Backend, typename T>
void potrf_bottom_right_block(char uplo, int n, T *A, int lda, int global_offset, T *work,
                              int *info_buffer, int &info, const DdlaHandle_t &handle)
{
    lapack_impl::potrf_bottom_right_block_check<Backend>(uplo, n, A, lda, global_offset, work,
                                                         info_buffer, handle);
    info = 0;
    if (n == 0)
        return;
    std::size_t potrf_bytes = 0;
    lapack_impl::potrf_workspace_size<T>(handle, uplo == 'U' ? 'L' : 'U', n, work, n, &potrf_bytes);
    vector<char> potrf_work(handle, potrf_bytes);
    potrf_bottom_right_block<Backend, T>(uplo, n, A, lda, global_offset, work, info_buffer, info,
                                         handle, potrf_work.data(), potrf_bytes);
}

#define INSTANTIATE_POTRF_BOTTOM_RIGHT_BLOCK(BACKEND, TYPE)                                        \
    template void potrf_bottom_right_block<BACKEND, TYPE>(char, int, TYPE *, int, int, TYPE *,     \
                                                          int *, int &, const DdlaHandle_t &);     \
    template void potrf_bottom_right_block<BACKEND, TYPE>(                                         \
        char, int, TYPE *, int, int, TYPE *, int *, int &, const DdlaHandle_t &, void *,           \
        std::size_t)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_POTRF_BOTTOM_RIGHT_BLOCK)

#undef INSTANTIATE_POTRF_BOTTOM_RIGHT_BLOCK

} // namespace detail

namespace lapack_impl
{

namespace
{

template <DdlaBackend Backend>
void check_bottom_right_args(const char *name, char uplo, int n, const void *A, int lda,
                             const DdlaHandle_t &handle, bool check_block_args, int global_offset,
                             const void *work, const void *info_buffer)
{
    detail::require_backend<Backend>(handle, name);
    if (uplo != 'U' && uplo != 'L')
        throw std::runtime_error(std::string(name) + ": uplo must be 'U' or 'L'");
    if (n < 0)
        throw std::runtime_error(std::string(name) + ": negative matrix size");
    if (check_block_args && global_offset < 0)
        throw std::runtime_error("potrf_bottom_right_block: negative global offset");
    if (n == 0)
        return;
    if (A == nullptr)
        throw std::runtime_error(std::string(name) + ": null A");
    if (check_block_args)
    {
        if (work == nullptr)
            throw std::runtime_error("potrf_bottom_right_block: null work");
        if (info_buffer == nullptr)
            throw std::runtime_error("potrf_bottom_right_block: null info_buffer");
    }
    if (lda < n)
        throw std::runtime_error(std::string(name) + ": lda too small");
}

template <DdlaBackend Backend, typename T>
class LocalBottomRightCholesky
{
    const DdlaHandle_t h_;
    const char uplo_;
    const int n_;
    T *const a_;
    const int lda_;
    const int nb_;
    const int last_block_start_;
    T *work_ = nullptr;
    int *info_buffer_ = nullptr;
    void *potrf_work_ = nullptr;
    std::size_t potrf_bytes_ = 0;

    void factor_diagonal_block(int block_start, int block_n, T *diag, int &info)
    {
        detail::potrf_bottom_right_block<Backend, T>(uplo_, block_n, diag, lda_, block_start,
                                                     work_, info_buffer_, info, h_, potrf_work_,
                                                     potrf_bytes_);
    }

    void solve_leading_panel(int block_start, int block_n, T *diag, T *panel)
    {
        // For real T a conjugate transpose is a plain transpose; for the
        // complex types 'C' is required.
        const char trans = (std::is_same_v<T, float> || std::is_same_v<T, double>) ? 'T' : 'C';
        if (uplo_ == 'U')
        {
            blas_impl::trsm_run<Backend, T>(h_, 'R', 'U', 'C', 'N', block_start, block_n, T(1),
                                            diag, lda_, panel, lda_);
        }
        else
        {
            blas_impl::trsm_run<Backend, T>(h_, 'L', 'L', trans, 'N', block_n, block_start, T(1),
                                            diag, lda_, panel, lda_);
        }
    }

    void update_leading_matrix(int block_start, int block_n, const T *panel)
    {
        detail::update_leading<Backend>(h_, uplo_, block_start, block_n, panel, lda_, a_);
    }

public:
    LocalBottomRightCholesky(const DdlaHandle_t &handle, char uplo, int n, T *A, int lda,
                             void *backend_work, std::size_t backend_bytes)
        : h_(handle), uplo_(uplo), n_(n), a_(A), lda_(lda), nb_(std::min(detail::kBlockSize, n)),
          last_block_start_(((n - 1) / detail::kBlockSize) * detail::kBlockSize)
    {
        char *w = static_cast<char *>(backend_work);
        work_ = detail::take<T>(w, static_cast<std::size_t>(nb_) * nb_);
        info_buffer_ = detail::take<int>(w, 1);
        const std::size_t used = static_cast<std::size_t>(w - static_cast<char *>(backend_work));
        assert(used <= backend_bytes);
        potrf_work_ = w;
        potrf_bytes_ = backend_bytes - used;
    }

    void run(int &info)
    {
        info = 0;
        for (int block_start = last_block_start_; block_start >= 0;
             block_start -= detail::kBlockSize)
        {
            const int block_n = std::min(detail::kBlockSize, n_ - block_start);
            T *const diag = a_ + block_start + static_cast<std::size_t>(block_start) * lda_;
            factor_diagonal_block(block_start, block_n, diag, info);
            if (info != 0)
                break;
            if (block_start == 0)
                continue;
            T *const panel =
                uplo_ == 'U' ? a_ + static_cast<std::size_t>(block_start) * lda_ : a_ + block_start;
            solve_leading_panel(block_start, block_n, diag, panel);
            update_leading_matrix(block_start, block_n, panel);
        }
        DDLA_CHECK(ddlaSynchronize(h_));
    }
};

} // namespace

// Component 1 of detail::potrf_bottom_right_block.  The asserts of the former body are real throws now (the family of
// require_backend): every precondition of the block routine is rejected before anything runs.
template <DdlaBackend Backend>
void potrf_bottom_right_block_check(char uplo, int n, const void *A, int lda, int global_offset,
                                    const void *work, const void *info_buffer,
                                    const DdlaHandle_t &handle)
{
    check_bottom_right_args<Backend>("potrf_bottom_right_block", uplo, n, A, lda, handle, true,
                                     global_offset, work, info_buffer);
}

// Component 1 of the public potrf_bottom_right.  The asserts of the former body are real throws now.
template <DdlaBackend Backend>
void potrf_bottom_right_check(char uplo, int n, const void *A, int lda, const DdlaHandle_t &handle)
{
    check_bottom_right_args<Backend>("potrf_bottom_right", uplo, n, A, lda, handle, false, 0,
                                     nullptr, nullptr);
}

// Component 2: [ the reverse-packed block (nb x nb, nb = min(n, kBlockSize)) | its info word | the ?potrf scratch of
// the opposite triangle for both block orders that occur, nb and n % kBlockSize ].  A is what the vendor query is made
// with.
template <typename T>
void potrf_bottom_right_workspace_size(const DdlaHandle_t &handle, char uplo, int n, T *A,
                                       std::size_t *backend_bytes)
{
    *backend_bytes = 0;
    if (n <= 0)
        return;
    const int nb = std::min(detail::kBlockSize, n);
    std::size_t potrf_bytes = 0;
    for (int order : {nb, n % detail::kBlockSize})
    { // vendor workspace need not be monotone in the order
        std::size_t bytes = 0;
        potrf_workspace_size<T>(handle, uplo == 'U' ? 'L' : 'U', order, A, std::max(1, order),
                                &bytes);
        potrf_bytes = std::max(potrf_bytes, bytes);
    }
    *backend_bytes = detail::padded_bytes<T>(static_cast<std::size_t>(nb) * nb) +
                     detail::padded_bytes<int>(1) + potrf_bytes;
}

// Component 3: the blocks from the bottom-right corner up.  Ends with a synchronize, like the public routine.
template <DdlaBackend Backend, typename T>
void potrf_bottom_right_run(const DdlaHandle_t &handle, char uplo, int n, T *A, int lda, int &info,
                            void *backend_work, std::size_t backend_bytes)
{
    info = 0;
    if (n <= 0)
        return;

    LocalBottomRightCholesky<Backend, T> solver(handle, uplo, n, A, lda, backend_work,
                                                backend_bytes);
    solver.run(info);
}

} // namespace lapack_impl

template <DdlaBackend Backend, typename T>
void potrf_bottom_right(char uplo, int n, T *A, int lda, int &info, const DdlaHandle_t &handle)
{
    // 1. parameter check.
    lapack_impl::potrf_bottom_right_check<Backend>(uplo, n, A, lda, handle);
    // No-op: nothing to factor.
    info = 0;
    if (n == 0)
        return;
    // 2. the reverse-packed block, its info word and the ?potrf scratch.
    std::size_t backend_bytes = 0;
    lapack_impl::potrf_bottom_right_workspace_size<T>(handle, uplo, n, A, &backend_bytes);
    vector<char> work(handle, backend_bytes);
    // 3. the factorization.
    lapack_impl::potrf_bottom_right_run<Backend, T>(handle, uplo, n, A, lda, info, work.data(),
                                                    backend_bytes);
}

#define INSTANTIATE_POTRF_BOTTOM_RIGHT(BACKEND, TYPE)                                              \
    template void potrf_bottom_right<BACKEND, TYPE>(char, int, TYPE *, int, int &,                 \
                                                    const DdlaHandle_t &);                         \
    template void lapack_impl::potrf_bottom_right_run<BACKEND, TYPE>(                              \
        const DdlaHandle_t &, char, int, TYPE *, int, int &, void *, std::size_t)
#define INSTANTIATE_POTRF_BOTTOM_RIGHT_SIZE(TYPE)                                                  \
    template void lapack_impl::potrf_bottom_right_workspace_size<TYPE>(const DdlaHandle_t &, char, \
                                                                       int, TYPE *, std::size_t *)

template void lapack_impl::potrf_bottom_right_check<DdlaBackend::CPU>(char, int, const void *, int,
                                                                      const DdlaHandle_t &);
template void lapack_impl::potrf_bottom_right_block_check<DdlaBackend::CPU>(
    char, int, const void *, int, int, const void *, const void *, const DdlaHandle_t &);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::CPU, float);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::CPU, double);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::CPU, std::complex<float>);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::CPU, std::complex<double>);

#if DDLA_HAS_GPU
template void lapack_impl::potrf_bottom_right_check<DdlaBackend::GPU>(char, int, const void *, int,
                                                                      const DdlaHandle_t &);
template void lapack_impl::potrf_bottom_right_block_check<DdlaBackend::GPU>(
    char, int, const void *, int, int, const void *, const void *, const DdlaHandle_t &);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::GPU, float);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::GPU, double);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::GPU, std::complex<float>);
INSTANTIATE_POTRF_BOTTOM_RIGHT(DdlaBackend::GPU, std::complex<double>);
#endif

DDLA_FOR_EACH_TYPE(INSTANTIATE_POTRF_BOTTOM_RIGHT_SIZE)

#undef INSTANTIATE_POTRF_BOTTOM_RIGHT_SIZE
#undef INSTANTIATE_POTRF_BOTTOM_RIGHT

} // namespace ddla
