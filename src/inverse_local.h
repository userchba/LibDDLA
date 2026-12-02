#ifndef DDLA_INVERSE_LOCAL_H
#define DDLA_INVERSE_LOCAL_H
#include <cstddef>
#include <ddla/ddla.h>
namespace ddla::inverse_impl
{
template <class T>
void trtri_local_workspace_size(const DdlaHandle_t &, char, char, int, T *, int, std::size_t *,
                                std::size_t *);
template <DdlaBackend B, class T>
void trtri_local_run(const DdlaHandle_t &, char, char, int, T *, int, int *, void *, std::size_t,
                     void *, std::size_t);
template <class T>
void lauum_workspace_size(const DdlaHandle_t &, char, int, T *, int, std::size_t *, std::size_t *);
template <DdlaBackend B, class T>
void lauum_run(const DdlaHandle_t &, char, int, T *, int, int *, void *, std::size_t, void *,
               std::size_t);
} // namespace ddla::inverse_impl
#endif
