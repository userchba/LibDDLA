#ifndef DDLA_PHEEVD_UPLO_H
#define DDLA_PHEEVD_UPLO_H

#include "check_agree.h"
#include "ddla_desc.h"
#include "helpers.h"
#include "stored_triangle.h"

namespace ddla::detail {

// Called after collective validation of the descriptors, job and extents.
template <class T>
void pheevd_uplo_check_alias(const DdlaHandle_t& h, char job, int n, int nev,
                             const T* a, const int* da, const typename real_type<T>::type* w,
                             const T* z, const int* dz)
{
    if (!n) return;
    agree_check(h, "pheevd_uplo output overlap", [&](Agree&) {
        const auto rows = [&](const int* d) {
            return num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
        };
        const auto cols = [&](const int* d, int count) {
            return num_loc(count, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
        };
        const int ar = rows(da), ac = cols(da, n);
        if (matrix_overlaps(a, da[DDLA_LLD_], ar, ac, w, n, n, 1))
            throw std::invalid_argument("pheevd_uplo: A and w overlap");
        if (job == 'V' && nev) {
            const int zr = rows(dz), zc = cols(dz, nev);
            if (matrix_overlaps(a, da[DDLA_LLD_], ar, ac, z, dz[DDLA_LLD_], zr, zc) ||
                matrix_overlaps(w, n, n, 1, z, dz[DDLA_LLD_], zr, zc))
                throw std::invalid_argument("pheevd_uplo: Z must be disjoint from A and w");
        }
    });
}

} // namespace ddla::detail
#endif
