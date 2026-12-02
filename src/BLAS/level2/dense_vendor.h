#pragma once

#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "ddla_stream.h"

namespace ddla::blas_impl {

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

template <DdlaBackend Backend, class Vendor, class T>
void dense_mv(const DdlaHandle_t& h, const char& uplo, const int& n, const T& alpha,
              const T* A, const int& lda, const T* x, const int& incx, const T& beta, T* y, const int& incy)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor::cpu(&uplo, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor::gpu(static_cast<gpublasHandle_t>(h->blasH), blas_impl::fill(uplo), n,
            vendor_ptr(&alpha), vendor_ptr(A), lda, vendor_ptr(x), incx,
            vendor_ptr(&beta), vendor_ptr(y), incy));
#endif
    }
}

template <DdlaBackend Backend, class Vendor, class T>
void dense_rank2(const DdlaHandle_t& h, const char& uplo, const int& n, const T& alpha,
                 const T* x, const int& incx, const T* y, const int& incy, T* A, const int& lda)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor::cpu(&uplo, &n, &alpha, x, &incx, y, &incy, A, &lda);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor::gpu(static_cast<gpublasHandle_t>(h->blasH), blas_impl::fill(uplo), n,
            vendor_ptr(&alpha), vendor_ptr(x), incx, vendor_ptr(y), incy, vendor_ptr(A), lda));
#endif
    }
}


} // namespace ddla::blas_impl
