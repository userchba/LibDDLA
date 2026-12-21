#ifndef DDLA_HEGVD_CPU_WORKSPACE_H
#define DDLA_HEGVD_CPU_WORKSPACE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ddla { namespace lapack_impl {

struct HegvdCpuWorkspace {
    int work, rwork, iwork;
};

// xSYGVD and xHEGVD require these minima even when a vendor query
// returns zero (observed for DSYGVD) or rounds a single-precision size down.
inline HegvdCpuWorkspace hegvd_min_workspace(int n, bool vectors, bool complex_data)
{
    if (n <= 1) return {1, complex_data ? 1 : 0, 1};
    const std::uint64_t m = n;
    auto checked = [](std::uint64_t size) {
        if (size > std::numeric_limits<int>::max())
            throw std::overflow_error("hegvd/sygvd: LAPACK workspace exceeds int range");
        return static_cast<int>(size);
    };
    if (!vectors) {
        if (complex_data) return {checked(m + 1), n, 1};
        return {checked(2*m + 1), 0, 1};
    }
    const int iwork = checked(3 + 5*m);
    if (complex_data) return {checked(m*m + 2*m), checked(1 + 5*m + 2*m*m), iwork};
    return {checked(1 + 6*m + 2*m*m), 0, iwork};
}

inline int hegvd_work_size(double query, int minimum)
{
    if (!std::isfinite(query) || query <= minimum) return minimum;
    if (query > std::numeric_limits<int>::max())
        throw std::overflow_error("hegvd/sygvd: LAPACK workspace query exceeds int range");
    return static_cast<int>(std::ceil(query));
}

} } // namespace ddla::lapack_impl

#endif
