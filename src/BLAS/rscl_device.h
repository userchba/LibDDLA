#pragma once

#include "helpers.h"

#include <cfloat>
#include <cmath>
#include <type_traits>

namespace ddla::detail {

template <typename R>
__device__ R gpu_divide(R x, R a) { return x / a; }

template <typename R>
__device__ thrust::complex<R> gpu_divide(thrust::complex<R> x, R a)
{
    return {x.real() / a, x.imag() / a};
}

// Baudin/Smith division, adapted from LAPACK xLADIV (see LAPACK-LICENSE).
// No cuBLAS/hipBLAS entry provides a vector division with this range handling.
template <typename R>
__device__ R divide_component(R a, R b, R c, R d, R ratio, R inverse)
{
    if (ratio == R(0)) return (a + d * (b / c)) * inverse;
    const R product = b * ratio;
    return product != R(0) ? (a + product) * inverse
                           : a * inverse + (b * inverse) * ratio;
}

template <typename R>
__device__ thrust::complex<R> gpu_divide(thrust::complex<R> x, thrust::complex<R> a)
{
    if (a.imag() == R(0)) return gpu_divide(x, a.real());
    if (a.real() == R(0)) return {x.imag() / a.imag(), -x.real() / a.imag()};
    R ar = x.real(), ai = x.imag(), br = a.real(), bi = a.imag(), scale = R(1);
    const R numerator = fmax(fabs(ar), fabs(ai));
    const R denominator = fmax(fabs(br), fabs(bi));
    constexpr R maximum = std::is_same_v<R, float> ? FLT_MAX : DBL_MAX;
    constexpr R minimum = std::is_same_v<R, float> ? FLT_MIN : DBL_MIN;
    constexpr R epsilon = (std::is_same_v<R, float> ? FLT_EPSILON : DBL_EPSILON) / R(2);
    constexpr R boost = R(2) / (epsilon * epsilon);
    if (numerator >= maximum / R(2)) {
        ar *= R(.5); ai *= R(.5); scale *= R(2);
    }
    if (denominator >= maximum / R(2)) {
        br *= R(.5); bi *= R(.5); scale *= R(.5);
    }
    if (numerator <= minimum * R(2) / epsilon) {
        ar *= boost; ai *= boost; scale /= boost;
    }
    if (denominator <= minimum * R(2) / epsilon) {
        br *= boost; bi *= boost; scale *= boost;
    }
    const bool swapped = fabs(bi) > fabs(br);
    if (swapped) {
        const R old_ar = ar, old_br = br;
        ar = ai; ai = old_ar; br = bi; bi = old_br;
    }
    const R ratio = bi / br, inverse = R(1) / (br + bi * ratio);
    const R real = divide_component(ar, ai, br, bi, ratio, inverse);
    const R imaginary = divide_component(ai, -ar, br, bi, ratio, inverse);
    return {real * scale, (swapped ? -imaginary : imaginary) * scale};
}

} // namespace ddla::detail
