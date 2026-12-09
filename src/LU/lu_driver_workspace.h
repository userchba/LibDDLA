#ifndef DDLA_LU_DRIVER_WORKSPACE_H
#define DDLA_LU_DRIVER_WORKSPACE_H

#include <ddla/ddla_vector.h>
#include "check_agree.h"
#include <cstddef>
#include <vector>

namespace ddla::lu_impl {

// Prepare the backend and host workspace before factoring A. All ranks
// agree on preparation failures before entering the factorization.
struct LuDriverWorkspace {
    vector<char> backend;
    std::vector<char> host;

    template <typename Query>
    LuDriverWorkspace(const DdlaHandle_t& handle, const char* phase, Query&& query)
        : backend(handle)
    {
        auto prepare = [&] {
            std::size_t backend_bytes = 0, host_bytes = 0;
            query(&backend_bytes, &host_bytes);
            backend.resize(backend_bytes);
            host.resize(host_bytes);
        };
        if (handle->nprocs > 1)
            detail::agree_local(handle, phase, prepare);
        else
            prepare();
    }
};

} // namespace ddla::lu_impl

#endif
