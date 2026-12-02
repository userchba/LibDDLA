#ifndef DDLA_PTRTRI_IMPL_H
#define DDLA_PTRTRI_IMPL_H
#include <array>
#include <cstddef>
#include <ddla/ddla.h>
namespace ddla::ptrtri_impl
{
template <DdlaBackend B, class T>
void ptrtri_check(const DdlaHandle_t &, char, char, int, T *, const int *, int &);
template <class T>
void ptrtri_workspace_size(const DdlaHandle_t &, char, char, int, T *, const int *, std::size_t *,
                           std::size_t *);
std::array<std::size_t, 2> ptrtri_staging_bytes(const DdlaHandle_t &, char, char, int, const int *,
                                                std::size_t);
template <DdlaBackend B, class T>
void ptrtri_run(const DdlaHandle_t &, char, char, int, T *, const int *, int &, void *, std::size_t,
                void *, std::size_t, bool nonsingular_checked = false);
} // namespace ddla::ptrtri_impl
#endif
