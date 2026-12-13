#ifndef DDLA_TRTRM_CPU_H
#define DDLA_TRTRM_CPU_H
#include <ddla/ddla.h>

namespace ddla { namespace blas_impl {
// Both paths share the same n x min(n,256) scratch allocation.
constexpr int trtrm_panel_width = 256;
template <typename T>
bool try_trtrm_cpu_tiles(const DdlaHandle_t& h, char ua, char xa, char ub, char xb,
    int n, const T& alpha, const T* a, int lda, const T* b, int ldb,
    const T& beta, T* c, int ldc, T* work);
}} // namespace ddla::blas_impl
#endif
