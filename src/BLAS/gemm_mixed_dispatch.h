#ifndef DDLA_GEMM_MIXED_DISPATCH_H
#define DDLA_GEMM_MIXED_DISPATCH_H

#include <limits>
#include <type_traits>

namespace ddla::detail {

// Only gfx906 has measurements for these HIP variants. Other devices keep
// the portable packed panel algorithm, including its original GEMM depth.
enum class MixedRC { packed, transpose_left, interleaved_right };

constexpr MixedRC hip_mixed_rc(bool gfx906, char ta, char tb, int m, int n, int k)
{
    if (gfx906 && ta != 'N' && tb == 'N' && m <= 256 && n >= 2048 && k >= 2048)
        return MixedRC::transpose_left;
    if (gfx906 && ta == 'N' && m >= 4096 && m%4096 == 0 && k >= 512)
        return MixedRC::interleaved_right;
    return MixedRC::packed;
}

// Zero selects the packed route. Otherwise return the maximum reduction
// depth for an interleaved real GEMM. A 4096-real pitch stalls deep FP64 NN.
template <typename R>
constexpr int hip_mixed_cr_depth(bool gfx906, char ta, char tb, int m, int n, int k,
                                 int lda, int ldc, R ai, R bi)
{
    constexpr int limit = std::numeric_limits<int>::max()/2;
    if (!gfx906 || ai != R(0) || bi != R(0) || lda > limit || ldc > limit ||
        (ta == 'N' && tb == 'N' && m >= 4096 && n >= 2048)) return 0;
    if (std::is_same_v<R,double> && tb == 'N' && (ta == 'N' ? lda : m) == 2048)
        return n < 2048 ? 512 : 1024;
    return k;
}

} // namespace ddla::detail
#endif
