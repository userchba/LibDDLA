#pragma once

#include "BLAS/blas_impl.h"

namespace ddla::blas_impl {

template <DdlaBackend Backend, typename T>
void sbmv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy, int k, int lda);

template <DdlaBackend Backend, typename T>
void sbmv_run(
    const DdlaHandle_t& h, char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x,
    int incx, const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void spmv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy);

template <DdlaBackend Backend, typename T>
void spmv_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, const T* x, int incx,
    const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void symv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy, int lda);

template <DdlaBackend Backend, typename T>
void symv_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void hbmv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy, int k, int lda);

template <DdlaBackend Backend, typename T>
void hbmv_run(
    const DdlaHandle_t& h, char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x,
    int incx, const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void hpmv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy);

template <DdlaBackend Backend, typename T>
void hpmv_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, const T* x, int incx,
    const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void spr_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx);

template <DdlaBackend Backend, typename T>
void spr_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, T* A);

template <DdlaBackend Backend, typename T>
void syr_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int lda);

template <DdlaBackend Backend, typename T>
void syr_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, T* A, int lda);

template <DdlaBackend Backend, typename T>
void her_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int lda);

template <DdlaBackend Backend, typename T>
void her_run(
    const DdlaHandle_t& h, char uplo, int n, const typename real_type<T>::type& alpha, const T* x,
    int incx, T* A, int lda);

template <DdlaBackend Backend, typename T>
void hpr_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx);

template <DdlaBackend Backend, typename T>
void hpr_run(
    const DdlaHandle_t& h, char uplo, int n, const typename real_type<T>::type& alpha, const T* x,
    int incx, T* A);

template <DdlaBackend Backend, typename T>
void spr2_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy);

template <DdlaBackend Backend, typename T>
void spr2_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A);

template <DdlaBackend Backend, typename T>
void syr2_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy, int lda);

template <DdlaBackend Backend, typename T>
void syr2_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda);

template <DdlaBackend Backend, typename T>
void hpr2_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy);

template <DdlaBackend Backend, typename T>
void hpr2_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A);

template <DdlaBackend Backend, typename T>
void tbmv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx, int k, int lda);

template <DdlaBackend Backend, typename T>
void tbmv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, int k, const T* A, int lda,
    T* x, int incx);

template <DdlaBackend Backend, typename T>
void tbsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx, int k, int lda);

template <DdlaBackend Backend, typename T>
void tbsv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, int k, const T* A, int lda,
    T* x, int incx);

template <DdlaBackend Backend, typename T>
void tpmv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx);

template <DdlaBackend Backend, typename T>
void tpmv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, const T* AP, T* x, int incx);

template <DdlaBackend Backend, typename T>
void tpsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx);

template <DdlaBackend Backend, typename T>
void tpsv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, const T* AP, T* x, int incx);

template <DdlaBackend Backend, typename T>
void trsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx, int lda);

template <DdlaBackend Backend, typename T>
void trsv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, const T* A, int lda, T* x,
    int incx);

template <DdlaBackend Backend, typename T>
void gbmv_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, int kl, int ku, int lda, int incx, int incy);

template <DdlaBackend Backend, typename T>
void gbmv_run(
    const DdlaHandle_t& handle, char trans, int m, int n, int kl, int ku, const T& alpha, const T* A,
    int lda, const T* x, int incx, const T& beta, T* y, int incy);

template <DdlaBackend Backend, typename T>
void ger_check(
    const DdlaHandle_t& handle, int m, int n, int lda, int incx, int incy);

template <DdlaBackend Backend, typename T>
void ger_run(
    const DdlaHandle_t& handle, int m, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda);

template <DdlaBackend Backend, typename T>
bool gemvBatched_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, const T& alpha, const T* const Aarray[],
    int lda, const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount);

template <DdlaBackend Backend, typename T>
void gemvBatched_run(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* const Aarray[],
    int lda, const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount);

template <DdlaBackend Backend, typename T>
bool gemvStridedBatched_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, const T& alpha, const T* A, int lda,
    long long strideA, const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount);

template <DdlaBackend Backend, typename T>
void gemvStridedBatched_run(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* A, int lda,
    long long strideA, const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount);

} // namespace ddla::blas_impl
