#ifndef DDLA_ITERATIVE_MATRIX_H
#define DDLA_ITERATIVE_MATRIX_H

#include <ddla/ddla.h>

namespace ddla::spectral_impl {
// Validate stored components, scale by 2^(-exponent), complete the Hermitian
// matrix in place and return its scaled infinity norm. Only setup allocates.
template<DdlaBackend B, class T>
int prepare_iterative_matrix(const DdlaHandle_t& h, char uplo, int n, T* a,
                             const int* da, int& exponent, double& norm);
}
#endif
