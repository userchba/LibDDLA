#pragma once

#include "types.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pgemv_check(const DdlaHandle_t& h, Product<T>& call);

template <DdlaBackend B, typename T>
void pgemv_run(const DdlaHandle_t& h, const Product<T>& call, T* work);

template <DdlaBackend B, typename T>
void psymv_check(const DdlaHandle_t& h, Product<T>& call);

template <DdlaBackend B, typename T>
void psymv_run(const DdlaHandle_t& h, const Product<T>& call, T* work);

template <DdlaBackend B, typename T>
void phemv_check(const DdlaHandle_t& h, Product<T>& call);

template <DdlaBackend B, typename T>
void phemv_run(const DdlaHandle_t& h, const Product<T>& call, T* work);

template <DdlaBackend B, typename T>
void ptrmv_check(const DdlaHandle_t& h, Product<T>& call);

template <DdlaBackend B, typename T>
void ptrmv_run(const DdlaHandle_t& h, const Product<T>& call, T* work);

template <DdlaBackend B, typename T>
void ptrsv_check(const DdlaHandle_t& h, Product<T>& call);

template <DdlaBackend B, typename T>
void ptrsv_run(const DdlaHandle_t& h, const Product<T>& call, T* work);

template <DdlaBackend B, typename T>
void pger_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void pger_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void pgeru_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void pgeru_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void pgerc_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void pgerc_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void psyr_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void psyr_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void pher_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void pher_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void psyr2_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void psyr2_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

template <DdlaBackend B, typename T>
void pher2_check(const DdlaHandle_t& h, Update<T>& call);

template <DdlaBackend B, typename T>
void pher2_run(const DdlaHandle_t& h, const Update<T>& call, T* work);

} // namespace ddla::pblas_level2
