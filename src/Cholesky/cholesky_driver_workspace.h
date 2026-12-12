#ifndef DDLA_CHOLESKY_DRIVER_WORKSPACE_H
#define DDLA_CHOLESKY_DRIVER_WORKSPACE_H

#include <ddla/ddla_vector.h>
#include "check_agree.h"
#include <cstddef>
#include <vector>

namespace ddla::cholesky_impl {

// Prepare the backend and host workspace before a distributed Cholesky call.
// All ranks agree on preparation failures before entering the computation.
struct CholeskyDriverWorkspace {
    vector<char> backend;
    std::vector<char> host;

    template <typename Query>
    CholeskyDriverWorkspace(const DdlaHandle_t& handle, const char* phase, Query&& query)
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

} // namespace ddla::cholesky_impl

#endif
