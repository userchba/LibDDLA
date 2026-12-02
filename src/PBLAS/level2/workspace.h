#pragma once

#include <ddla/ddla_vector.h>
#include "check_agree.h"
#include "ddla_stream.h"

namespace ddla::pblas_level2 {

// Only vectors are replicated. The matrix blocks stay in their input distribution.
template <typename T>
void allocate_workspace(const DdlaHandle_t& h, vector<T>& work, std::size_t elements, int longest)
{
    detail::agree_local(h, "PBLAS level 2 workspace", [&] {
        work.resize(elements);
        if (h->communication() == DdlaCommunication::HostStagedMPI)
            h->host_buffers<T>(longest, longest);
    });
}

} // namespace ddla::pblas_level2
