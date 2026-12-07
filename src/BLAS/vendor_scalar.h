#ifndef DDLA_BLAS_VENDOR_SCALAR_H
#define DDLA_BLAS_VENDOR_SCALAR_H

#include "gpu/gpu.h"
#include <complex>

#if DDLA_HAS_GPU
namespace ddla::blas_impl {

// The vendor BLAS ABI uses its own complex types, including for host scalars.
template <class T> struct VendorScalar { using type = T; };
template <> struct VendorScalar<std::complex<float>> { using type = gpublasComplex; };
template <> struct VendorScalar<std::complex<double>> { using type = gpublasDoubleComplex; };
template <class T> struct VendorScalar<const T> { using type = const typename VendorScalar<T>::type; };

template <class T>
using vendor_scalar_t = typename VendorScalar<T>::type;

template <class T>
vendor_scalar_t<T>* vendor_ptr(T* p)
{
    static_assert(sizeof(T) == sizeof(vendor_scalar_t<T>));
    return reinterpret_cast<vendor_scalar_t<T>*>(p);
}

} // namespace ddla::blas_impl
#endif
#endif
