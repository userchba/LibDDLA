#pragma once

#include "types.h"
#include "blas_enums.h"
#include "check_agree.h"
#include "require_backend.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void check(const DdlaHandle_t& h, Op op, char& uplo, char& trans, char& diag, int m, int n,
           const T& alpha, const T& beta, View a, const T* A, View x, const T* X, View y, const T* Y)
{
    const bool update = op >= Op::Geru;
    detail::agree_check(h, "PBLAS level 2", [&](detail::Agree&) {
        detail::require_backend<B>(h, "PBLAS level 2");
        if (h->communication_group_depth)
            throw std::invalid_argument("PBLAS level 2: open communication group");
        uplo = detail::check_uplo(uplo);
        trans = detail::check_trans(trans);
        diag = detail::check_diag(diag);
        check_desc(a.d, h);
        check_desc(x.d, h);
        check_desc(y.d, h);
        const bool active = m && n, product = active && alpha != T(0);
        a.check_region(h, m, n, A, product);
        const int nx = update || trans != 'N' ? m : n;
        const int ny = update || trans != 'N' ? n : m;
        x.check_vector(h, nx, X, product);
        y.check_vector(h, ny, Y, update ? product : active && (product || beta != T(1)));
    });
    int sig[41] = {int(op), int(B), int(sizeof(T)), int(std::is_arithmetic_v<T>), uplo, trans, diag,
                   m, n, alpha == T(0), beta == T(0), beta == T(1), a.i, a.j, x.i, x.j, x.inc};
    detail::descriptor_signature(sig + 17, a.d);
    detail::descriptor_signature(sig + 24, x.d);
    detail::descriptor_signature(sig + 31, y.d);
    sig[38] = y.i;
    sig[39] = y.j;
    sig[40] = y.inc;
    detail::agree_signature(h, "PBLAS level 2", sig);
}

} // namespace ddla::pblas_level2
