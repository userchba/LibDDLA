#pragma once

#include "blas_enums.h"
#include "require_backend.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ddla::blas_impl {

template <DdlaBackend Backend>
char structured_uplo(const DdlaHandle_t& h, const char* name, char uplo, int n, int incx, int incy = 1)
{
    detail::require_backend<Backend>(h, name);
    if (n < 0 || incx == 0 || incy == 0)
        throw std::invalid_argument(std::string(name) + ": invalid order or vector increment");
    return detail::check_uplo(uplo);
}

inline void check_dense(int n, int lda)
{
    if (lda < std::max(1, n))
        throw std::invalid_argument("structured Level 2 BLAS: lda must be >= max(1, n)");
}

inline void check_band(int k, int lda)
{
    if (k < 0 || lda <= k)
        throw std::invalid_argument("structured band matrix: k must be >= 0 and lda > k");
}

template <DdlaBackend Backend>
void triangular_flags(const DdlaHandle_t& handle, const char* name, char& uplo,
                      char& trans, char& diag, int n, int incx)
{
    detail::require_backend<Backend>(handle, name);
    uplo = detail::check_uplo(uplo);
    trans = detail::check_trans(trans);
    diag = detail::check_diag(diag);
    if (n < 0 || !incx)
        throw std::invalid_argument(std::string(name) + ": invalid order or increment");
}

inline void gemv_batch_dimensions(int m, int n, int lda, int incx, int incy, int count)
{
    if (m < 0 || n < 0 || count < 0 || lda < std::max(1, m) || !incx || !incy)
        throw std::invalid_argument("batched GEMV: invalid dimensions, lda, increment or count");
}

} // namespace ddla::blas_impl
