#pragma once

#include "ddla_desc.h"
#include "ddla_stream.h"
#include "helpers.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace ddla::pblas_level2 {

// ScaLAPACK submatrix starting indices are one-based. A vector descriptor
// uses INC=1 for a column and INC=DESC[M] for a row (including a 1-by-N row).
struct View {
    int i, j;
    const int* d;
    int inc = 0;

    bool row_vector() const { return inc == d[DDLA_M_]; }
    int stride() const { return row_vector() ? d[DDLA_LLD_] : 1; }

    void validate(const DdlaHandle_t& h) const
    {
        // The shared num_loc and indxg2l helpers use int for the block cycle.
        if (d && (static_cast<long long>(d[DDLA_MB_]) * h->nprows_ > INT_MAX ||
                  static_cast<long long>(d[DDLA_NB_]) * h->npcols_ > INT_MAX))
            throw std::overflow_error("PBLAS level 2: block cycle exceeds int capacity");
        check_desc(d, h);
    }

    void check_region(const DdlaHandle_t& h, int m, int n, const void* data, bool used) const
    {
        if (m < 0 || n < 0 || i < 1 || j < 1 || i - 1 > d[DDLA_M_] - m ||
            j - 1 > d[DDLA_N_] - n)
            throw std::invalid_argument("PBLAS level 2: submatrix exceeds descriptor");
        if (data || !used || !m || !n) return;
        const auto rows = [&](int end) {
            return num_loc(end, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
        };
        const auto cols = [&](int end) {
            return num_loc(end, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
        };
        if (rows(i - 1 + m) > rows(i - 1) && cols(j - 1 + n) > cols(j - 1))
            throw std::invalid_argument("PBLAS level 2: null local operand");
    }

    void check_vector(const DdlaHandle_t& h, int n, const void* data, bool used) const
    {
        if (inc <= 0 || (inc != 1 && !row_vector()))
            throw std::invalid_argument("PBLAS level 2: increment must be 1 or DESC[M]");
        check_region(h, row_vector() ? int(n != 0) : n, row_vector() ? n : int(n != 0), data, used);
    }

    int row_width(int k) const { return d[DDLA_MB_] - (i - 1 + k) % d[DDLA_MB_]; }
    int col_width(int k) const { return d[DDLA_NB_] - (j - 1 + k) % d[DDLA_NB_]; }
    int diag_width(int k) const { return std::min(row_width(k), col_width(k)); }

    int owner(const DdlaHandle_t& h, int r, int c) const
    {
        const int pr = indxg2p(i - 1 + r, d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_);
        const int pc = indxg2p(j - 1 + c, d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_);
        return h->rc_to_rank(pr, pc);
    }

    std::size_t offset(const DdlaHandle_t& h, int r = 0, int c = 0) const
    {
        const int lr = indxg2l(i - 1 + r, d[DDLA_MB_], h->nprows_);
        const int lc = indxg2l(j - 1 + c, d[DDLA_NB_], h->npcols_);
        return lr + std::size_t(lc) * d[DDLA_LLD_];
    }

    template <typename F>
    void vector_segments(const DdlaHandle_t& h, int n, F visit) const
    {
        const bool row = row_vector();
        for (int k = 0; k < n; ) {
            const int r = row ? 0 : k, c = row ? k : 0;
            const int width = std::min(n - k, row ? col_width(k) : row_width(k));
            if (owner(h, r, c) == h->myid) visit(k, width, offset(h, r, c));
            k += width;
        }
    }
};

enum class Op { Gemv, SelfAdjoint, Trmv, Trsv, Geru, Gerc, Rank1, Rank2 };

template <typename T>
struct Product {
    char uplo, trans, diag;
    int m, n;
    T alpha;
    const T* matrix;
    View a;
    const T* input;
    View x;
    T beta;
    T* output;
    View y;

    int input_size() const { return trans == 'N' ? n : m; }
    int output_size() const { return trans == 'N' ? m : n; }
};

template <typename T>
struct Update {
    char uplo;
    int m, n;
    T alpha;
    const T* input_x;
    View x;
    const T* input_y;
    View y;
    T* matrix;
    View a;
};

} // namespace ddla::pblas_level2
