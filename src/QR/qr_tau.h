#pragma once

#include "ddla_connector.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "mpi_datatype.h"

#include <algorithm>

namespace ddla::qr_impl {

// QR stores host tau by process column, replicated across process rows.
template <class T>
void replicate_tau(const DdlaHandle_t& h, int k, int block, int source_col,
                   const T* local_tau, T* tau)
{
    if (k == 0) return;
    if (h->npcols_ == 1) {
        std::copy_n(local_tau, k, tau);
        return;
    }
    std::fill_n(tau, k, T(0));
    const int count = num_loc(k, block, h->mypcol_, source_col, h->npcols_);
    for (int j = 0; j < count;) {
        const int first = indxl2g(j, block, h->mypcol_, source_col, h->npcols_);
        const int length = std::min(count - j, block);
        std::copy_n(local_tau + j, length, tau + first);
        j += length;
    }
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, tau, k, detail::mpi_datatype<T>(), MPI_SUM, h->row_comm));
}

} // namespace ddla::qr_impl
