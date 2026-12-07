#pragma once

#include <ddla/ddla.h>

namespace ddla { namespace detail {
bool upper_triangle_avx2_available() noexcept;
void upper_triangle_avx2(const DdlaHandle_t& h, int n, int nb, const double* a, int ld,
                         int pr, int pc, int mr, int mc, int rows, int cols,
                         const double* vr, const double* vc, double* yr, double* yc, double* second_rows);
}}
