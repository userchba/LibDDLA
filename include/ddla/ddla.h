#ifndef DDLA_H
#define DDLA_H

#include <ddla/ddla_config.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include <cstdint>
#include <complex>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace ddla{

/**
 * @brief Scale rows or columns by a diagonal vector in backend memory.
 * Compute C = diag(x)*A for side='L', or C = A*diag(x) for side='R'.
 * A and C are column-major m-by-n matrices. x has m logical entries for L
 * and n for R. For incx>=0, entry i is x[i*incx]. For incx<0 it is
 * x[(length-1-i)*abs(incx)]. incx=0 repeats x[0].
 * A, x and C reside in the handle's memory domain. The four standard scalar
 * types are supported. Complex matrices also accept a real diagonal of the
 * matching precision. No conjugation is applied. A==C is supported when
 * lda==ldc. Other matrix overlap and output/diagonal overlap are rejected.
 * Empty outputs permit null pointers. Output padding and inputs are preserved
 * except for the explicitly requested in-place matrix update.
 * Execution is ordered on the handle stream and requires no DDLA workspace.
 */
template <typename T, typename U>
void dgmm(const DdlaHandle_t& handle, char side, int m, int n,
    const T* A, int lda, const U* x, int incx, T* C, int ldc);

/**
 * @brief Distributed diagonal scaling with the full diagonal on every rank.
 * Compute the leading m-by-n part of C using dgmm's side, type and stride
 * conventions. x is replicated in backend memory on every rank. Each replica
 * contains the same logical diagonal, with length m for L or n for R.
 * A and C use identical block sizes and source coordinates on the handle's
 * grid. Larger parent descriptors and different valid leading dimensions are
 * supported. Only the leading region is updated. In-place operation follows
 * dgmm's rules. Ranks without active entries permit null matrix/vector pointers.
 * Validation is collective and global metadata must agree. The caller supplies
 * matching diagonal values. Execution uses local block strips without matrix
 * communication, DDLA allocation or workspace and follows the handle stream.
 */
template <typename T, typename U>
void pdgmm(const DdlaHandle_t& handle, char side, int m, int n,
    const T* A, const int* descA, const U* x, int incx, T* C, const int* descC);



/// Real counterpart of a scalar type: `real_type<double>::type == double`,
/// `real_type<complex<double>>::type == double`.  Used for eigenvalue arrays
/// and residual norms of Hermitian problems.
template <typename T> struct real_type            { using type = T; };
template <typename U> struct real_type<std::complex<U>> { using type = U; };

// ---------------------------------------------------------------------------
// Distributed triangular solves, LU and Cholesky factorizations/solvers and their helpers (ptrtrs ... pdam, below).
// The handle selects CPU or GPU execution and its pointers use that memory
// domain. Calls such as pgetrf(handle, ...) deduce the scalar type; an explicit
// scalar argument, pgetrf<double>(handle, ...), is also supported.
// ---------------------------------------------------------------------------


/**
 * @brief Distributed triangular solve: B := op(A)^{-1} * B    (side='L')
 *                                     B := B * op(A)^{-1}    (side='R').
 *
 * Solves a triangular system on a distributed matrix using block-cyclic
 * data distribution and MPI (CPU handles) or MPI/NCCL/RCCL (GPU handles) communication selected by the handle's
 * DdlaCommunication policy.  Corresponds to the
 * ScaLAPACK PZTRTRS / PDTRTRS routine.
 *
 * @tparam T  Scalar type (float, double, complex<float>, complex<double>).
 * @param side   'L' (left) or 'R' (right) -- which side of op(A) multiplies B.
 * @param uplo   'U' or 'L' -- which triangle of A is stored.
 * @param trans  'N' (no transpose), 'T' (transpose), 'C' (conjugate-transpose).
 * @param diag   'U' (unit diagonal) or 'N' (non-unit diagonal).
 * @param handle Handle owning the process grid and stream; every descriptor
 *               is interpreted against it.
 * @param m      Number of rows of B.
 * @param n      Number of columns of B.
 * @param A    Pointer in the selected backend to distributed triangular matrix A.
 * @param descA  ScaLAPACK int[9] descriptor for A (must be square, mb == nb).
 * @param B    Pointer in the selected backend to RHS / solution B.
 * @param descB  ScaLAPACK int[9] descriptor for B: same MB as A, and the
 *               solved dimension distributed like A's (side 'L': equal RSRC;
 *               side 'R': equal NB and CSRC).  Other layouts throw.
 *
 * The descriptors may describe matrices larger than the logical sub-matrix
 * (leading block anchored at global (0,0)); only the leading m x n block of B
 * and the corresponding leading block of A are referenced.
 */
template <typename T>
void ptrtrs(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    T* A, const int* descA,
    T* B, const int* descB
);

/**
 * @brief Distributed triangular multiply: B := alpha * op(A) * B (side='L')
 *                                      or B := alpha * B * op(A) (side='R').
 * @tparam T float, double, complex<float> or complex<double>.
 * @param handle Handle owning the process grid and execution stream.
 * @param side 'L' or 'R'.
 * @param uplo 'U' or 'L': the stored triangle of A.
 * @param trans 'N', 'T' or 'C': no transpose, transpose or conjugate transpose.
 * @param diag 'N' or 'U': stored or implicit unit diagonal.
 * @param m Number of rows of B.
 * @param n Number of columns of B.
 * @param alpha Scalar multiplier. Zero sets B to zero without reading A or B.
 * @param A Read-only triangular matrix; must not overlap B.
 * @param descA ScaLAPACK int[9] descriptor. A has square blocks.
 * @param B Matrix overwritten by the result, in the handle's backend memory.
 * @param descB ScaLAPACK int[9] descriptor. Its row block size (left) or column
 *              block size (right) must match A's block size. Source coordinates
 *              may differ; the other block size is unrestricted.
 *
 * Flags are case-insensitive. Only the leading m x n block of B and the
 * leading order x order block of A (order=m for left, n for right) participate;
 * larger descriptors and padded leading dimensions are supported. The unused
 * triangle and implicit unit diagonal do not contribute to the result.
 * Empty matrices leave B untouched. Invalid flags, dimensions or block sizes
 * throw std::invalid_argument, including in Release builds. All ranks in the
 * handle's grid must call with the same global arguments.
 */
template <typename T>
void ptrmm(
    const DdlaHandle_t& handle, char side, char uplo, char trans, char diag,
    int m, int n, const T& alpha,
    const T* A, const int* descA, T* B, const int* descB
);

/**
 * @brief Distributed Hermitian product: C := alpha*A*B + beta*C (side 'L'),
 *        or C := alpha*B*A + beta*C (side 'R'). Real types use symmetry.
 *
 * Only the selected triangle of A is read; the opposite triangle and the
 * imaginary diagonal components are never referenced. A and B are unchanged.
 * C is a full general matrix. Only the leading logical submatrices are used;
 * descriptor padding is untouched. A has order m (left) or n (right).
 *
 * A uses square blocks matching the multiplied dimension of B and C. B/C
 * block shapes must match; all three source coordinates may differ. C must
 * not overlap either referenced input. alpha == 0 reads no A/B; beta == 0
 * reads no old C. Empty output or alpha == 0, beta == 1 is a no-op and permits
 * null matrix pointers. Otherwise pointers are required where local entries
 * are referenced. Flags, dimensions and coefficient modes agree collectively.
 *
 * @tparam T float, double, complex<float> or complex<double>.
 * @param side 'L' or 'R' (case-insensitive).
 * @param uplo 'U' or 'L' (case-insensitive), the stored triangle of A.
 */
template <typename T>
void phemm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const T& alpha, const T* A, const int* descA,
    const T* B, const int* descB, const T& beta, T* C, const int* descC);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void phemm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const std::complex<R>& alpha, const R* A, const int* descA,
    const std::complex<R>* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);
template <typename R>
void phemm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const std::complex<R>& alpha, const std::complex<R>* A, const int* descA,
    const R* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);


/**
 * @brief Hermitian product updating one triangle of a general square C.
 * C(uploC) := (alpha*A*B + beta*C)(uploC) for side L, or
 * (alpha*B*A + beta*C)(uploC) for side R. uploA selects the stored
 * Hermitian triangle of A. Its complex imaginary diagonal is ignored.
 * B and C are general matrices, and complex C diagonals are unrestricted.
 * Only the leading n-by-n regions are used. All descriptors use matching
 * square blocks. Source coordinates may differ and the grid may be rectangular.
 * Opposite C triangle, padding and both inputs remain untouched. alpha=0
 * reads no A/B, beta=0 reads no old C, and n=0 or alpha=0,beta=1 is a no-op.
 * Flags are case-insensitive. Four real/complex scalar types are supported.
 * All ranks call collectively and validation precedes matrix communication.
 */
template <typename T>
void phemmt(const DdlaHandle_t& handle,char side,char uploA,char uploC,int n,
    const T& alpha,const T* A,const int* descA,const T* B,const int* descB,
    const T& beta,T* C,const int* descC);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void phemmt(const DdlaHandle_t& handle, char side, char uploA, char uploC, int n,
    const std::complex<R>& alpha, const R* A, const int* descA,
    const std::complex<R>* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);
template <typename R>
void phemmt(const DdlaHandle_t& handle, char side, char uploA, char uploC, int n,
    const std::complex<R>& alpha, const std::complex<R>* A, const int* descA,
    const R* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);


/**
 * @brief Distributed symmetric product, with the same layout and collective
 * contract as phemm. Complex symmetry uses transpose, not conjugate transpose;
 * the diagonal is complex. Only uplo of A is read; C is fully updated.
 */
template <typename T>
void psymm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const T& alpha, const T* A, const int* descA,
    const T* B, const int* descB, const T& beta, T* C, const int* descC);

/**
 * @brief Symmetric product updating only uploC of a general square C.
 * C(uploC) := (alpha*A*B + beta*C)(uploC) for side L, or
 * (alpha*B*A + beta*C)(uploC) for side R. Only uploA of symmetric A is read.
 * Complex A is reflected without conjugation and its full diagonal is used.
 * B and C are general n-by-n matrices. Opposite C entries and padding are
 * preserved. C must be disjoint from A/B when alpha is nonzero.
 * Flags, descriptors, zero coefficients and collective checks follow phemmt.
 * Only leading n-by-n regions are used. Backend and four scalar types follow
 * psymm. side accepts L/R and both triangles accept U/L, case-insensitively.
 */
template <typename T>
void psymmt(const DdlaHandle_t& handle,char side,char uploA,char uploC,int n,
    const T& alpha,const T* A,const int* descA,const T* B,const int* descB,
    const T& beta,T* C,const int* descC);

/**
 * @brief Distributed general matrix product updating one output triangle.
 *
 * Compute uplo='U' or 'L' of C := alpha*op(A)*op(B) + beta*C.
 * op(A) is n-by-k and op(B) is k-by-n. A and B are general matrices;
 * no symmetry or Hermitian structure is assumed. The opposite triangle,
 * entries outside the leading logical regions, and padding are untouched.
 *
 * All descriptors use the same square block size; source coordinates may
 * differ and the process grid may be rectangular. C must not overlap A/B.
 * All ranks call collectively with the same global arguments and descriptors
 * (except local leading dimensions). CPU/GPU pointers match the handle.
 *
 * beta=0 reads no old C; alpha=0 or k=0 reads no A/B. n=0 and
 * alpha=0,beta=1 are no-ops. Complex alpha, beta and diagonal entries are
 * unrestricted. Flags are case-insensitive; transa/transb are N/T/C.
 * Invalid arguments are rejected collectively before matrix communication.
 */
template <typename T>
void pgemmt(const DdlaHandle_t& handle, char uplo,
    char transa, char transb, int n, int k,
    const T& alpha, const T* A, const int* descA,
    const T* B, const int* descB, const T& beta, T* C, const int* descC);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void pgemmt(const DdlaHandle_t& handle, char uplo, char transa, char transb, int n, int k,
    const std::complex<R>& alpha, const R* A, const int* descA,
    const std::complex<R>* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);
template <typename R>
void pgemmt(const DdlaHandle_t& handle, char uplo, char transa, char transb, int n, int k,
    const std::complex<R>& alpha, const std::complex<R>* A, const int* descA,
    const R* B, const int* descB, const std::complex<R>& beta,
    std::complex<R>* C, const int* descC);


/**
 * @brief Distributed symmetric rank-k update of only uplo of C.
 * C := alpha*A*A^T + beta*C (N), or alpha*A^T*A + beta*C (T).
 * All descriptors use the same square block size; source coordinates may
 * differ. Leading n-by-k (N) or k-by-n (T) input and n-by-n output regions
 * are used. C must not overlap referenced inputs. Opposite triangle and
 * padding remain untouched. alpha==0 or k==0 reads no inputs; beta==0 reads
 * no old C. Flags are case-insensitive. Real types also accept C as T;
 * complex symmetric operations accept N/T only. Validation is collective.
 */
template <typename T>
void psyrk(const DdlaHandle_t& handle, char uplo, char trans, int n, int k,
    const T& alpha, const T* A, const int* descA,
    const T& beta, T* C, const int* descC);

/**
 * @brief Symmetric rank-2k update, with psyrk's layout/storage contract.
 * C := alpha*(A*B^T+B*A^T)+beta*C (N), or
 * alpha*(A^T*B+B^T*A)+beta*C (T). A and B have the same logical shape.
 */
template <typename T>
void psyr2k(const DdlaHandle_t& handle, char uplo, char trans, int n, int k,
    const T& alpha, const T* A, const int* descA, const T* B, const int* descB,
    const T& beta, T* C, const int* descC);

/**
 * @brief Hermitian rank-k update of only uplo of C (complex types).
 * C := alpha*A*A^H+beta*C (N), or alpha*A^H*A+beta*C (C).
 * Layout, non-overlap and inactive-input rules are those of psyrk. alpha
 * and beta are real; imaginary input diagonal components of C are ignored
 * and the resulting diagonal is real. The opposite triangle is untouched.
 */
template <typename T>
void pherk(const DdlaHandle_t& handle, char uplo, char trans, int n, int k,
    const typename real_type<T>::type& alpha, const T* A, const int* descA,
    const typename real_type<T>::type& beta, T* C, const int* descC);

/**
 * @brief Hermitian rank-2k update, with pherk's layout/storage contract.
 * C := alpha*A*B^H+conj(alpha)*B*A^H+beta*C (N), or
 * alpha*A^H*B+conj(alpha)*B^H*A+beta*C (C). beta is real.
 */
template <typename T>
void pher2k(const DdlaHandle_t& handle, char uplo, char trans, int n, int k,
    const T& alpha, const T* A, const int* descA, const T* B, const int* descB,
    const typename real_type<T>::type& beta, T* C, const int* descC);

/** @brief Local symmetric matrix product for real or complex scalars. */
template <typename T>
void symm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const T& alpha, const T* A, int lda, const T* B, int ldb,
    const T& beta, T* C, int ldc);

/** @brief Local symmetric rank-2k update for real or complex scalars. */
template <typename T>
void syr2k(const DdlaHandle_t& handle, char uplo, char trans, int n, int k,
    const T& alpha, const T* A, int lda, const T* B, int ldb,
    const T& beta, T* C, int ldc);


/**
 * @brief Apply a pivot permutation to a distributed matrix: swap rows or
 *        columns of A according to a column-cyclic pivot vector.
 *
 * Implements the pivoting applied after LU factorization (ScaLAPACK-style
 * PZLASWP).  For a permutation P = P(0)*...*P(m-2) where P(k) swaps row/col
 * k with row/col ipiv(k)-1, direc='F' applies pivots in ascending k order
 * (computing P^T*A for rows / A*P for columns) and direc='B' in descending
 * order (computing P*A for rows / A*P^T for columns).
 *
 * @tparam T   Scalar type.
 * @param direc   'F' -- forward pivoting order; 'B' -- backward.
 * @param rowcol  'R' -- pivot rows; 'C' -- pivot columns.
 * @param pivroc  'C' -- column-cyclic pivot distribution (only 'C').
 * @param m       Number of pivots (rows/columns of A to pivot).
 * @param n       For rowcol='R': number of columns in A; for rowcol='C':
 *                number of rows in A (the fixed segment length).
 * @param handle Handle owning the process grid and stream.
 * @param A     Pointer in the selected backend to distributed matrix A.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param ipiv    Backend array of 1-based pivot indices, indexed by local rows of descIP.
 *                Host memory for CPU handles, device memory for GPU handles.
 * @param descIP  ScaLAPACK int[9] descriptor for the pivot vector
 *                (same row distribution as A).
 * @param iwork   Workspace (unused, pass nullptr).
 *
 * The descriptor may describe a matrix larger than the logical sub-matrix
 * (leading block anchored at global (0,0)); only the leading m rows (rowcol
 * 'R') / m columns (rowcol 'C') and the leading n-column / n-row segment are
 * pivoted.
 */
template <typename T>
void plapiv(
    const DdlaHandle_t& handle,
    char direc, char rowcol, char pivroc,
    int m, int n,
    T* A, const int* descA,
    const int* ipiv, const int* descIP,
    int* iwork
);

/**
 * @brief Swap two rows or two columns between distributed matrices.
 *
 * Exchanges the segment of length N starting at (ia,ja) in A with the
 * segment starting at (ib,jb) in B. The increment equal to the descriptor
 * global row count selects a row (also when that count is one); otherwise an
 * increment of one selects a column. Independent source/destination blocks,
 * source coordinates, orientations and origins are supported by redistribution.
 * Selected outputs must be disjoint; an identical logical view is a no-op.
 *
 * @tparam T        Scalar type.
 * @param handle Handle owning the process grid and stream.
 * @param N     Length of the segment to swap.
 * @param A     Pointer in the selected backend to distributed matrix A.
 * @param ia    Starting global row index in A (1-based).
 * @param ja    Starting global column index in A (1-based).
 * @param descA ScaLAPACK int[9] descriptor for A.
 * @param inca  m_A (row, taking priority) or 1 (column).
 * @param B     Pointer in the selected backend to distributed matrix B.
 * @param ib    Starting global row index in B (1-based).
 * @param jb    Starting global column index in B (1-based).
 * @param descB ScaLAPACK int[9] descriptor for B.
 * @param incb  m_B (row, taking priority) or 1 (column).
 */
template <typename T>
void pswap(
    const DdlaHandle_t& handle,
    int N,
    T* A, int ia, int ja, const int* descA, int inca,
    T* B, int ib, int jb, const int* descB, int incb
);

/**
 * @brief Gather a distributed submatrix into a column-major buffer on one rank.
 *
 * Copies A(ia:ia+m-1,ja:ja+n-1), with one-based global ia/ja, to dst(0:m,0:n).
 * All ranks of the handle communicator call with consistent geometry and root.
 * root is a rank of that communicator, independent of process-grid ordering.
 * A and dst are device pointers for GPU handles and host pointers for CPU handles.
 * Only root uses dst/lddst; lddst >= m for a nonempty region. Ranks owning no
 * selected entries may pass null A. Non-root ranks may pass null dst.
 * Empty regions access no data. Source entries and destination padding are preserved.
 * GPU work is ordered on the handle stream; synchronize before host access.
 * Temporary packing storage is managed internally. Partial overlap is unsupported;
 * an exact local-view alias is allowed when root owns the complete selected region.
 */
template <typename T>
void gather(const DdlaHandle_t& handle, int m, int n,
            const T* A, int ia, int ja, const int* descA,
            int root, T* dst, int lddst);

/**
 * @brief Scatter a root column-major buffer into a distributed submatrix.
 *
 * Copies src(0:m,0:n) to A(ia:ia+m-1,ja:ja+n-1), with one-based global ia/ja.
 * Participation, backend memory, root numbering and alias rules follow gather.
 * Only root uses src/ldsrc; ldsrc >= m for a nonempty region. Other ranks may pass
 * null src. Only selected A entries are modified; padding and src are preserved.
 * Empty regions access no data. GPU work is ordered on the handle stream.
 */
template <typename T>
void scatter(const DdlaHandle_t& handle, int m, int n,
             T* A, int ia, int ja, const int* descA,
             int root, const T* src, int ldsrc);

/**
 * @brief Redistribute a rectangular submatrix between layouts on one grid.
 *
 * Copies A(ia:ia+m-1,ja:ja+n-1) to B(ib:ib+m-1,jb:jb+n-1), using one-based
 * global indices. This overload uses handle for execution and both grids;
 * block sizes, sources, matrix extents and local leading dimensions may differ.
 * Data is copied exactly, without arithmetic. Entries outside the destination
 * region, its padding and the source are preserved, except where A and B alias.
 * A local packed source snapshot permits overlapping source/destination storage.
 * Empty regions access no matrix data but still validate collective metadata.
 * Descriptor block/grid products and owner-index arithmetic must fit int;
 * unsupported layouts throw collectively before index calculations.
 *
 * @param handle Execution handle; every rank of its communicator participates.
 * @param m Number of rows copied, nonnegative.
 * @param n Number of columns copied, nonnegative.
 * @param A Distributed source in backend memory, read-only except for aliasing.
 * @param ia First source row, one-based.
 * @param ja First source column, one-based.
 * @param descA Source ScaLAPACK int[9] descriptor; CTXT is ignored.
 * @param B Distributed destination in backend memory.
 * @param ib First destination row, one-based.
 * @param jb First destination column, one-based.
 * @param descB Destination ScaLAPACK int[9] descriptor; CTXT is ignored.
 */
template <typename T>
void pgemr2d(const DdlaHandle_t& handle, int m, int n,
             const T* A, int ia, int ja, const int* descA,
             T* B, int ib, int jb, const int* descB);

/**
 * @brief Redistribute a submatrix between independent process grids.
 *
 * The execution handle selects the backend, communication policy and union
 * communicator. All its ranks call, including ranks in neither matrix grid.
 * The source and destination communicators must be subgroups of this union;
 * they may overlap, be disjoint, use different rank ordering or different
 * rectangular process grids. source_handle/destination_handle are null on
 * nonmembers; the corresponding matrix pointer and descriptor are ignored
 * there and may be null. On members, grid handles must use the execution
 * backend and the same local GPU device. Distinct GPU queues are synchronized.
 * Grid membership, global descriptors and operation metadata are validated
 * collectively before transfer; descriptor CTXT fields do not identify grids.
 *
 * Both regions use one-based indices and the exact-copy, alias and preservation
 * rules of the one-grid overload. Local data may be null when no selected
 * entries belong to the rank. The routine completes the required transfers
 * before returning. Additional storage is O(local selected source + local
 * selected destination), plus local transfer metadata and O(P) rank maps.
 * The algorithm uses no extra
 * global-matrix gather or replication; the requested layouts can inherently
 * make ownership uneven. Each rank's total selected source and destination
 * payload must fit an int MPI count/displacement (INT_MAX elements each);
 * exceeding this capacity throws collectively before transfer.
 *
 * @param handle Execution handle on the union communicator, nonnull on all ranks.
 * @param source_handle Source-grid handle, or null outside that grid.
 * @param destination_handle Destination-grid handle, or null outside that grid.
 */
template <typename T>
void pgemr2d(const DdlaHandle_t& handle, int m, int n,
             const T* A, int ia, int ja, const int* descA,
             T* B, int ib, int jb, const int* descB,
             const DdlaHandle_t& source_handle, const DdlaHandle_t& destination_handle);

/**
 * @brief Distributed LU factorization with partial (row) pivoting:
 *        A = P * L * U.
 *
 * Factors a distributed m-by-n matrix panel by panel:
 *   1. Factor the active panel.
 *   2. Broadcast L and U factors along process rows / columns.
 *   3. Solve for the U panel (trsm).
 *   4. Update the trailing submatrix (gemm: C -= L*U).
 *
 * Each block-column panel uses inner subpanels and BLAS-3 updates.
 * DDLA_LU_PANEL=inplace (default) factors each inner subpanel in the distributed
 * matrix; gather uses local getrf on its diagonal owner. Communication workspaces
 * are reused across panels. All ranks must agree on the selector. No factorization or
 * pivot bitwise equivalence between the methods is promised.
 *
 * Requires square blocks (mb == nb).  Corresponds to ScaLAPACK
 * PZGETRF / PDGETRF. ia,ja are one-based global indices; m,n are extents of
 * A(ia:ia+m-1,ja:ja+n-1). Independent, unaligned offsets are supported. Only
 * this region is changed, including its previously computed L columns when
 * later pivots are applied. Empty regions access no data. All handle ranks
 * must provide consistent region and descriptor metadata.
 * Check INFO before using A and IPIV. On a positive INFO, the selected region
 * may be partially modified. Call PGETRS or PGETRI only after successful
 * factorization.
 *
 * @tparam T   Scalar type.
 * @param m        Number of selected rows.
 * @param n        Number of selected columns.
 * @param A      Pointer in the selected backend to matrix A (input/output -- L+U factors).
 * @param handle   Handle owning the process grid and stream.
 * @param ia      First selected global row (one-based).
 * @param ja      First selected global column (one-based).
 * @param descA    ScaLAPACK int[9] descriptor for A (mb == nb required).
 * @param ipiv     Pivot array in the selected backend (host for CPU, device for GPU),
 *                 distributed by local descriptor row; values are
 *                absolute global one-based pivot rows. Other entries stay unchanged.
 * @param info     0 on success; >0 is the failing one-based position within the selected submatrix (early stop).
 */
template <typename T>
void pgetrf(
    const DdlaHandle_t& handle,
    int m, int n,
    T* A, int ia, int ja, const int* descA,
    int* ipiv, // selected backend
    int& info  // host
);

/**
 * @brief Distributed LU factorization without pivoting: A = L * U.
 *
 * Right-looking block algorithm: at each step the nb x nb diagonal block is
 * factored with the local getrf_nopiv kernel, the right/lower panels are
 * computed via trsm, and the trailing submatrix is updated via gemm. The
 * communication pattern mirrors pgetrf_bpiv, but no row pivots are applied:
 * L has an implicit unit diagonal and is stored strictly below the diagonal,
 * U on and above it. Requires square blocks (mb == nb). Factors the whole
 * described matrix (no sub-matrix offsets). Corresponds to the no-pivot
 * variant of ScaLAPACK PxGETRF.
 *
 * @tparam T   Scalar type.
 * @param m        Number of rows of A.
 * @param n        Number of columns of A.
 * @param A      Pointer in the selected backend to matrix A (input/output -- L+U factors).
 * @param handle   Handle owning the process grid and stream.
 * @param descA    ScaLAPACK int[9] descriptor for A (mb == nb required).
 * @param info     0 on success; >0 if U(k,k) is exactly zero.
 */
template <typename T>
void pgetrf_nopiv(
    const DdlaHandle_t& handle,
    int m, int n,
    T* A, const int* descA,
    int& info  // host
);

/**
 * @brief Distributed LU solve: solve op(A) * X = B (side='L') or
 *        X * op(A) = B (side='R') using the factors from a successful pgetrf.
 *
 * Steps for side='L', trans='N': apply row pivots (plapiv), forward solve
 * L*Y=B (ptrtrs), backward solve U*X=Y (ptrtrs).  Other side/trans
 * combinations apply the trsm sequence in the mirrored order and apply the
 * pivot permutation on the solution side (rows for side='L', columns for
 * side='R').
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to LU factors (from pgetrf).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param ipiv    Pivot array from pgetrf in the selected backend (host for CPU, device for GPU).
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B (same MB as A; rows for
 *                side 'L' / columns for side 'R' distributed like A's).
 */
template <typename T>
void pgetrs(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    const int* ipiv, // selected backend
    T* B, const int* descB
);

/**
 * @brief Distributed LU solve without pivoting: solve op(A) * X = B
 *        (side='L') or X * op(A) = B (side='R') using the LU factors
 *        produced by pgetrf_nopiv.
 *
 * Because no pivoting is used, the solution is obtained by two triangular
 * solves in the mirrored order for side='R' / trans='T','C'.
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to LU factors (from pgetrf_nopiv).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B.
 */
template <typename T>
void pgetrs_nopiv(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    T* B, const int* descB
);

/**
 * @brief Distributed linear-system solver (driver): solve op(A) * X = B
 *        (side='L') or X * op(A) = B (side='R').
 *
 * Convenience wrapper: pgetrf (LU) + pgetrs (solve).  Corresponds to
 * ScaLAPACK PZGESV / PDGESV.
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of square matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to A (input: coefficient; output: LU factors).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B.
 * @throws std::runtime_error if LU factorization fails (info != 0).
 */
template <typename T>
void pgesv(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    T* B, const int* descB
);

/**
 * @brief Distributed linear-system solver without pivoting (driver): solve
 *        op(A) * X = B (side='L') or X * op(A) = B (side='R').
 *
 * Convenience wrapper: pgetrf_nopiv (LU) + pgetrs_nopiv (solve).
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of square matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to A (input: coefficient; output: LU factors).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B.
 * @throws std::runtime_error if LU factorization fails (info != 0).
 */
template <typename T>
void pgesv_nopiv(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    T* B, const int* descB
);

/**
 * @brief Distributed block LU factorization with partial pivoting within
 *        each block row: A = P * L * U.
 *
 * Right-looking block algorithm. Each nb x nb diagonal block is factored with
 * the local getrf (partial pivoting inside the block, P1 A_block = L1 U1);
 * the block permutation is applied to the full rows -- the already-factored
 * columns as well as the right panel -- the U and L panels are computed via
 * trsm, and the trailing submatrix is updated via gemm. Every block's row
 * swaps cover every column, including the L part, so the output is a standard
 * LU factorization usable with any standard triangular solve.
 *
 * The pivot array @p pivots is a backend array (host for CPU, device for GPU)
 * holding 1-based offsets within each diagonal block, one entry per local row
 * of the block's process row; the block permutations act on disjoint row sets,
 * so pgetrs_bpiv applies them without any data movement. Requires square
 * blocks (mb == nb). Factors the whole described matrix (no sub-matrix
 * offsets).
 *
 * @tparam T   Scalar type.
 * @param m        Number of rows of A.
 * @param n        Number of columns of A.
 * @param A      Pointer in the selected backend to matrix A (input/output -- L+U factors).
 * @param handle   Handle owning the process grid and stream.
 * @param descA    ScaLAPACK int[9] descriptor for A (mb == nb required).
 * @param pivots   Pivot array in the selected backend (output, 1-based block-local offsets, length >= local rows).
 * @param info     0 on success; >0 if a diagonal block is singular.
 */
template <typename T>
void pgetrf_bpiv(
    const DdlaHandle_t& handle,
    int m, int n,
    T* A, const int* descA,
    int* pivots, // host for CPU, device for GPU
    int& info  // host
);

/**
 * @brief Distributed solve using the block LU factors from pgetrf_bpiv:
 *        solve op(A) * X = B (side='L') or X * op(A) = B (side='R').
 *
 * pgetrf_bpiv performs block-partial pivoting: each nb x nb diagonal block is
 * factored with a local getrf and its row permutation is applied to the full
 * rows (already-factored columns and right panel) with laswp in forward
 * order, yielding a standard A = P*L*U.  Its pivot array @p pivots is a
 * backend array holding 1-based offsets *within* each diagonal block (kept on
 * the owning process row).  The block permutations act on disjoint row sets,
 * so they commute and each block's swaps are local to one process row
 * (side='L') or process column (side='R'); pgetrs_bpiv applies them without
 * any data movement.
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to LU factors (from pgetrf_bpiv).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param pivots  Pivot array in the selected backend from pgetrf_bpiv (block-local, 1-based).
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B.
 */
template <typename T>
void pgetrs_bpiv(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    int* pivots, // host for CPU, device for GPU
    T* B, const int* descB
);

/**
 * @brief Distributed linear-system solver using block-partial-pivoting LU
 *        (driver): solve op(A) * X = B (side='L') or X * op(A) = B
 *        (side='R').
 *
 * Convenience wrapper: pgetrf_bpiv (block LU with partial pivoting within
 * each block row) + pgetrs_bpiv (solve).
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of square matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to A (input: coefficient; output: LU factors).
 * @param handle  Handle owning the process grid and stream.
 * @param descA   ScaLAPACK int[9] descriptor for A.
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB   ScaLAPACK int[9] descriptor for B.
 * @throws std::runtime_error if LU factorization fails (info != 0).
 */
template <typename T>
void pgesv_bpiv(
    const DdlaHandle_t& handle,
    char side, char trans, int n, int nrhs,
    T* A, const int* descA,
    T* B, const int* descB
);


/**
 * @brief Distributed matrix-matrix multiplication:
 *        C := alpha * op(A) * op(B) + beta * C.
 *
 * Uses a 2D block-cyclic data distribution. Automatically selects AB (keep
 * C in place), BC (keep A in place), or AC (keep B in place) using estimated
 * communication volume. BC/AC communicate thin panels and reduce partial
 * products to C's owners; the output remains distributed, not replicated.
 * Communication uses MPI/NCCL/RCCL according to the build configuration.
 * Supports all standard transpose options:
 *   - 'N': op(X) = X
 *   - 'T': op(X) = X^T
 *   - 'C': op(X) = X^H  (conjugate-transpose)
 *
 * When transa or transb is not 'N', the descriptors must be
 * ScaLAPACK-compatible (e.g. for A^T, mb(C) == nb(A) and irsrc(C) == icsrc(A)).
 * The process grid may be rectangular.
 *
 * All three descriptors (@p descA, @p descB, @p descC) are interpreted
 * against the same @p handle (same backend and process grid).
 * CPU handles require host pointers; GPU handles require device pointers
 * allocated in the selected-accelerator memory space.  No implicit
 * migration between address spaces is performed.
 *
 * @tparam T    Scalar type.
 * @param handle   Handle owning the process grid, stream and backend.
 * @param transa   Operation applied to A ('N','T','C').
 * @param transb   Operation applied to B ('N','T','C').
 * @param m        Rows of op(A) and C.
 * @param n        Cols of op(B) and C.
 * @param k        Cols of op(A) / rows of op(B).
 * @param alpha    Scalar multiplier for A*B.
 * @param A      Pointer to distributed A (host for CPU, device for GPU).
 * @param descA    ScaLAPACK int[9] descriptor for A.
 * @param B      Pointer to distributed B (host for CPU, device for GPU).
 * @param descB    ScaLAPACK int[9] descriptor for B.
 * @param beta     Scalar multiplier for C.
 * @param C      Pointer to distributed C (input/output; host for CPU, device for GPU).
 * @param descC    ScaLAPACK int[9] descriptor for C.
 */
template <typename T>
void pgemm(
    const DdlaHandle_t& handle,
    char transa, char transb,
    int m, int n, int k,
    const T& alpha,
    const T* A, const int* descA,
    const T* B, const int* descB,
    const T& beta,
    T* C, const int* descC
);


/**
 * @brief Distributed Householder QR factorization, A = Q R (ScaLAPACK PxGEQRF).
 *
 * Factorizes the leading m x n block, k = min(m,n). R occupies the upper
 * trapezoid and the Householder vectors lie below its diagonal, with implicit
 * unit entries. Q = H(1)...H(k), where H(j) = I - tau(j) v(j) v(j)^H.
 * The complex diagonal of R is real.
 *
 * A uses backend memory. tau uses HOST memory, indexed by local column and
 * replicated across process rows, with storage for at least LOCc(n) entries.
 * Entries belonging to columns without reflectors are preserved. Descriptors
 * may describe larger parent matrices and use unequal row/column block sizes
 * and arbitrary valid process sources. Parent entries and padding are preserved.
 *
 * DDLA_QR_PANEL selects the gathered panel (gather, default) or the in-place
 * distributed panel (inplace). All ranks must select the same policy and
 * factorization. The gathered GPU panel follows the vendor QR sign convention.
 *
 * @tparam T float, double, complex<float> or complex<double>.
 * @param handle Handle owning the process grid and stream.
 * @param m Rows of the leading block, 0 <= m <= descA[M_].
 * @param n Columns of the leading block, 0 <= n <= descA[N_].
 * @param A Distributed matrix, overwritten with R and reflector vectors.
 * @param descA ScaLAPACK int[9] descriptor for A.
 * @param tau HOST reflector scalars, indexed by local column.
 * @param info HOST status, zero on success. Invalid arguments throw collectively.
 */
template <typename T>
void pgeqrf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info);

/**
 * @brief Solve min ||A_original X - B_original|| using pgeqrf factors.
 *
 * Requires m >= n >= 0, nrhs >= 0 and full column rank. A is the read-only
 * m-by-n QR factorization returned by pgeqrf. tau is read-only HOST
 * storage with the same local-column indexing and process-row replication
 * as pgeqrf's output. No explicit Q is formed.
 *
 * B's leading m-by-nrhs region is overwritten by Q^H B, then its first n
 * rows are replaced by the least-squares solution X. Rows n through m-1
 * retain the transformed residual. Parent entries and padding are preserved.
 * A needs square blocks. B must share A's row block size and row source,
 * while B's column block size and source may differ. A and B use backend
 * memory and B must be disjoint from A and tau. Descriptors may be larger
 * than the logical matrices. n=0 or nrhs=0 leaves B untouched and permits
 * null data pointers. info=0 on return. Invalid arguments throw collectively.
 * Rank deficiency is not detected, as in the underlying triangular solve.
 */
template <typename T>
void pgeqrs(const DdlaHandle_t& handle, int m, int n, int nrhs,
            const T* A, const int* descA, const T* tau,
            T* B, const int* descB, int& info);

/**
 * @brief Compute a real bidiagonal SVD B = U diag(s) V^T by distributed divide and conquer.
 * @tparam T float or double. d, e and s are host vectors on every rank.
 * @param uplo 'U': upper bidiagonal; 'L': lower bidiagonal.
 * @param n Order of the bidiagonal matrix.
 * @param d Length n diagonal, destroyed on exit.
 * @param e Length max(0,n-1) off-diagonal, destroyed on exit.
 * @param s Length n singular values, descending and replicated on every rank.
 * @param U This rank's contiguous rows of all n left singular-vector columns.
 * @param V This rank's contiguous rows of all n right singular-vector columns,
 * returning V rather than V^T. Both factors are column-major in backend memory.
 * Communicator rank q among P ranks owns n/P+(q<n%P) rows starting at
 * q*(n/P)+min(q,n%P). For n>0, U and V must be non-null on every rank, including
 * ranks owning no rows (any valid backend pointer is accepted there).
 * @param ld Local leading dimension of both factors, at least max(1, local rows).
 * Padding and storage beyond the first n columns are preserved.
 * @param info Zero on success. Invalid arguments or numerical failure throw.
 * All ranks participate, including ranks without rows. Both factors remain
 * row-distributed throughout the solve and on return; no descriptor conversion
 * or full replicated factor is used. Scalar vectors and bounded panels may be replicated.
 */
template <typename T>
void pbdsdc(const DdlaHandle_t& handle, char uplo, int n,
            T* d, T* e, T* s, T* U, T* V, int ld, int& info);

// Bidiagonalization and SVD interfaces used by the registered solver sources.
template <typename T>
void pgebrd(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA,
            typename real_type<T>::type* d, typename real_type<T>::type* e,
            T* tauq, T* taup,
            int& info);

template <typename T>
void pgesvd(const DdlaHandle_t& handle,
            char jobu, char jobvt,
            int m, int n,
            T* A, const int* descA,
            typename real_type<T>::type* s,
            T* U, const int* descU,
            T* VT, const int* descVT,
            int& info);

template <typename T>
void punmbr(const DdlaHandle_t& handle,
            char vect, char side, char trans,
            int m, int n, int k,
            const T* A, const int* descA,
            const T* tau,
            T* C, const int* descC,
            int& info);

/**
 * @brief Distributed Householder QL factorization, A = Q L (ScaLAPACK PxGEQLF).
 *
 * Factorizes the leading m x n block, k = min(m,n), from right to left.
 * L occupies the lower trapezoid, whose diagonal has row index m-n+j for
 * column j. Reflector vectors lie above it, with implicit unit entries, and
 * Q = H(k)...H(1). The complex diagonal of L is real.
 * For m < n, the last k columns carry reflectors. tau uses their original
 * local-column indices, so storage for LOCc(n) entries is required.
 * Tau entries outside those columns are preserved.
 *
 * Backend memory, descriptor, parent-storage, collective validation and
 * DDLA_QR_PANEL conventions follow pgeqrf.
 *
 * @param handle Handle owning the process grid and stream.
 * @param m Rows of the leading block, 0 <= m <= descA[M_].
 * @param n Columns of the leading block, 0 <= n <= descA[N_].
 * @param A Distributed matrix, overwritten with L and reflector vectors.
 * @param descA ScaLAPACK int[9] descriptor for A.
 * @param tau HOST reflector scalars, indexed by local column.
 * @param info HOST status, zero on success. Invalid arguments throw collectively.
 */
template <typename T>
void pgeqlf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info);

/**
 * @brief Distributed Householder LQ factorization, A = L * Q.
 *
 * Factorizes the leading m-by-n block. L occupies the lower trapezoid;
 * reflector tails occupy the remaining part of each of the first k rows,
 * k=min(m,n), with implicit unit entries. For complex T the stored tails are
 * conjugated. Q = H(k)^H ... H(1)^H, H(i)=I-tau(i)*v(i)*v(i)^H.
 *
 * A uses backend memory. tau is HOST memory indexed by local row, replicated
 * across process columns; provide LOCr(m) entries. Entries for rows without
 * reflectors, parent-matrix entries and LLD padding are preserved. Unequal
 * block sizes, arbitrary valid sources and both grid orderings are supported.
 * DDLA_QR_PANEL selects the same gathered/inplace policy as pgeqrf.
 * The extra matrix-sized adjoint buffer has the input's local ownership;
 * QR uses bounded panels; no scratch grows as a replicated global matrix.
 *
 * @param handle Handle owning the process grid and stream.
 * @param m Rows of the leading block, 0 <= m <= descA[M_].
 * @param n Columns of the leading block, 0 <= n <= descA[N_].
 * @param A Distributed matrix, overwritten with L and reflector vectors.
 * @param descA ScaLAPACK int[9] descriptor for A.
 * @param tau HOST scalars, local-row indexed, storage for LOCr(m).
 * @param info HOST status, zero on success; invalid arguments throw collectively.
 */
template <typename T>
void pgelqf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info);

/**
 * @brief Distributed Householder RQ factorization, A = R * Q.
 *
 * R occupies the upper trapezoid, with diagonal column n-m+i in row i.
 * Reflector tails precede that diagonal in the final k=min(m,n) rows;
 * complex tails are conjugated. Q = H(1)^H ... H(k)^H.
 * tau is HOST, local-row indexed (LOCr(m) entries). For m>n only the final
 * k rows carry scalars; entries for earlier rows are preserved.
 * Memory placement, descriptor/parent-storage rules, panel policy and
 * collective error behavior otherwise follow pgelqf.
 */
template <typename T>
void pgerqf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info);


/**
 * @brief Distributed addition: C(ic:ic+m-1,jc:jc+n-1) = alpha*op(A) + beta*op(B).
 *
 * Inputs and output may use different block sizes, source coordinates and
 * submatrix offsets. Aligned N regions with matching owners use local copies.
 * Aligned regions use whole-slab owner shifts for N, and whole-slab transpose
 * exchanges on square grids. Other layouts exchange rectangles split at both
 * input and output block boundaries. The whole-slab message path requires
 * m*n <= INT_MAX. All six origins are one-based global indices. ia/ja and
 * ib/jb locate stored inputs before N/T/C is applied, so transposed inputs
 * have n stored rows and m stored columns.
 * A zero coefficient leaves that input unread. Only the requested output
 * region is modified. C may alias an input; input values are consumed before
 * output is written.
 *
 * @tparam T       Scalar type.
 * @param handle   Handle owning the process grid and stream.
 * @param transa   Operation for A ('N','T','C').
 * @param transb   Operation for B ('N','T','C').
 * @param m        Rows of the output region.
 * @param n        Columns of the output region.
 * @param alpha    Multiplier for op(A).
 * @param A        Distributed input A in the selected backend.
 * @param ia       Starting global row in stored A (one-based).
 * @param ja       Starting global column in stored A (one-based).
 * @param descA    ScaLAPACK int[9] descriptor for A.
 * @param beta     Multiplier for op(B).
 * @param B        Distributed input B in the selected backend.
 * @param ib       Starting global row in stored B (one-based).
 * @param jb       Starting global column in stored B (one-based).
 * @param descB    ScaLAPACK int[9] descriptor for B.
 * @param C        Distributed output C in the selected backend.
 * @param ic       Starting global row in C (one-based).
 * @param jc       Starting global column in C (one-based).
 * @param descC    ScaLAPACK int[9] descriptor for C.
 */
template <typename T>
void pgeadd(
    const DdlaHandle_t& handle, char transa, char transb,
    int m, int n,
    const T& alpha, const T* A, int ia, int ja, const int* descA,
    const T& beta, const T* B, int ib, int jb, const int* descB,
    T* C, int ic, int jc, const int* descC
);

/**
 * @brief Add a scalar to the diagonal of a distributed square matrix.
 *
 * For every global diagonal element A(i,i) with 0 <= i < n, add alpha.
 * Only the locally owned portion of the 2D block-cyclic distribution is
 * updated; no inter-process communication is required.  The descriptor may
 * describe a matrix larger than the logical leading-block sub-matrix: pass
 * n < 0 (the default) to add over the whole matrix, or a positive n to touch
 * only the leading n x n block.
 *
 * Supported combinations match LibRPA's DeviceConnector::pdam:
 *   (float,float), (double,double),
 *   (float, complex<float>), (complex<float>, complex<float>),
 *   (double, complex<double>), (complex<double>, complex<double>).
 *
 * @tparam T1  Scalar type of the value to add.
 * @tparam T2  Element type of the distributed matrix A.
 * @param handle Handle owning the process grid and stream.
 * @param alpha  Scalar to add to each diagonal element.
 * @param A    Pointer in the selected backend to distributed matrix A (input/output).
 * @param descA  ScaLAPACK int[9] descriptor for A (may describe a matrix
 *               larger than the leading n x n sub-matrix touched).
 * @param n      Logical order of the leading sub-matrix (<= desc[DDLA_M_]);
 *               n < 0 means the whole matrix.  Default -1.
 */
template <typename T1, typename T2>
void pdam(const DdlaHandle_t& handle, const T1& alpha, T2* A, const int* descA, int n = -1);

/**
 * @brief Distributed Cholesky factorization.
 *
 * Factors a Hermitian positive-definite distributed matrix using the selected
 * CPU or GPU backend.  Algorithm: factor diagonal block
 * (potrf), broadcast factor, solve off-diagonal (trsm), update trailing
 * submatrix via gemm/herk.  With uplo='L', computes A = L * L^H.
 * With uplo='U', computes A = U^H * U.
 * Use the factor in the selected triangle; HIP vendor POTRF may overwrite the opposite triangle.
 *
 * @tparam T   Scalar type (float, double, complex<float>, complex<double>).
 * @param uplo     'L' or 'U' -- triangle of A to store and factor.
 * @param n        Order of A (<= desc.m(), desc.n()).
 * @param A        Pointer in the selected backend to A (input: Hermitian pos-def; output: Cholesky factor).
 * @param ia       Reserved; must be 1 (1-based).  The factor operates on the
 *                 leading n x n sub-matrix anchored at global (0,0).
 * @param ja       Reserved; must be 1 (1-based).
 * @param handle   Handle owning the process grid and stream.
 * @param descA    ScaLAPACK int[9] descriptor for A (mb == nb required).
 *                 Any rectangular process grid, grid order and valid RSRC/CSRC
 *                 are supported (also by pposv).
 * @param info     0 on success, >0 if not positive-definite.
 *
 * The descriptor may describe a matrix larger than the logical n-by-n
 * sub-matrix (leading block anchored at global (0,0)); only the leading
 * n x n block is factored. Check INFO before using A. On a positive INFO,
 * the leading n x n region may be partially modified (including previously
 * computed factor blocks); call ppotrs or ppotri only after successful
 * factorization (INFO == 0).
 */
template <typename T>
void ppotrf(
    const DdlaHandle_t& handle,
    char uplo, int n,
    T* A, int ia, int ja, const int* descA,
    int& info // host pointer
);

/**
 * @brief Trace-truncated pivoted Cholesky of a positive semidefinite matrix.
 *
 * Reads the selected triangle ('L' or 'U') of the leading n-by-n block of A,
 * a real symmetric or complex Hermitian matrix on the handle's 2D grid.
 * A is preserved. Produces A ~= L * L^H in the original row order. The
 * algorithm stops when the residual trace is <= trace_tol or max_rank
 * columns have been accepted. trace_tol is a nonnegative absolute tolerance.
 *
 * Divide n rows among P communicator ranks in contiguous slabs: rank p
 * owns floor(n/P) + (p < n%P) rows starting at p*floor(n/P) + min(p,n%P).
 * L is an ldl-by-max_rank backend buffer in column-major order, with
 * ldl >= max(1, local rows). Only the first rank columns and their active
 * rows are written. A and L may not alias. With P=1, L has all n rows.
 *
 * piv is a host array of max_rank entries on every rank. The first rank
 * entries are the one-based original indices in selection order. Equal
 * residual pivots are chosen in order of increasing original index.
 * rank and residual_trace are replicated host outputs. info is zero on a
 * normal stop, including at max_rank even if residual_trace > trace_tol.
 * A detected invalid residual gives info=rank+1 and residual_trace=NaN.
 * The routine assumes finite PSD input and does not certify that property.
 */
template <typename T>
void ppstrf(const DdlaHandle_t& handle, char uplo, int n, const T* A, const int* descA,
            int max_rank, T* L, int ldl, double trace_tol, int* piv,
            int& rank, double& residual_trace, int& info);

/**
 * @brief Single-process Cholesky factorization from the bottom-right corner.
 *
 * With uplo='U', computes A = U * U^H and overwrites the upper triangle with
 * U.  With uplo='L', computes A = L^H * L and overwrites the lower triangle
 * with L.  In either mode the opposite triangle is not referenced or written.
 * These are bottom-right factorizations and therefore reverse the product
 * order used by the corresponding standard LAPACK POTRF convention.
 * Check INFO before using A; on a positive INFO, the matrix may be
 * partially modified.
 *
 * @tparam T      Scalar type (float, double, complex<float>, complex<double>).
 * @param uplo    'U' for A = U * U^H or 'L' for A = L^H * L.
 * @param n       Order of A.
 * @param A     Pointer in the selected backend to A.
 * @param lda     Leading dimension of A.
 * @param info    0 on success; i > 0 identifies the failed reverse pivot.
 * @param handle  DDLA handle owning the selected backend stream and BLAS handle.
 */
template <typename T>
void potrf_bottom_right(
    char uplo, int n, T* A, int lda,
    int& info, const DdlaHandle_t& handle
);

/**
 * @brief Distributed Cholesky factorization from the bottom-right corner.
 *
 * With uplo='U', computes A = U * U^H and overwrites the upper triangle with
 * U.  With uplo='L', computes A = L^H * L and overwrites the lower triangle
 * with L.  The matrix descriptor must use square blocks on a square process
 * grid; row and column source processes may differ.
 *
 * @tparam T            Scalar type (float, double, complex<float>,
 *                      complex<double>).
 * @param uplo          'U' for A = U * U^H or 'L' for A = L^H * L.
 * @param n             Order of A (<= desc.m(), desc.n()).
 * @param A           Pointer in the selected backend to the local block-cyclic storage of A.
 * @param handle        Handle owning the process grid and stream.
 * @param descA         ScaLAPACK int[9] descriptor for the distributed matrix A.
 * @param info          0 on success; i > 0 identifies the failed global pivot.
 *
 * The descriptor may describe a matrix larger than the logical n-by-n
 * sub-matrix (leading block anchored at global (0,0)); only the leading
 * n x n block is factored. Check INFO before using A; on a positive INFO,
 * the leading n x n block may be partially modified.
 */
template <typename T>
void ppotrf_bottom_right(
    const DdlaHandle_t& handle,
    char uplo, int n, T* A,
    const int* descA, int& info
);

/**
 * @brief Distributed solve using Cholesky factorization: solve
 *        op(A) * X = B (side='L') or X * op(A) = B (side='R').
 *
 * Solves a Hermitian positive-definite system using the factor from a
 * successful ppotrf.  For side='L', uplo='L' it applies L then L^H; the trsm order
 * is mirrored for side='R'.  Because A is Hermitian, op(A) == A for both
 * trans='N' and trans='C' (identical code path); trans='T' is not
 * supported.
 *
 * @tparam T   Scalar type.
 * @param side     'L' -- solve op(A)*X = B (B is n x nrhs);
 *                 'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param uplo     'L' or 'U' -- triangle containing the Cholesky factor.
 * @param trans    'N' or 'C' (equivalent for Hermitian A).
 * @param n        Order of A.
 * @param nrhs     Number of right-hand sides.
 * @param A      Pointer in the selected backend to Cholesky factor (from a successful ppotrf).
 * @param handle   Handle owning the process grid and stream.
 * @param descA    ScaLAPACK int[9] descriptor for A.
 * @param B      Pointer in the selected backend to RHS / solution B (input/output).
 * @param descB    ScaLAPACK int[9] descriptor for B: same MB as A, and B's
 *                 rows (side 'L') / columns (side 'R') distributed like A's
 *                 (equal RSRC, resp. equal NB and CSRC).
 */
template <typename T>
void ppotrs(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans,
    int n, int nrhs,
    const T* A, const int* descA,
    T* B, const int* descB
);

/**
 * @brief Distributed solver for Hermitian positive-definite systems
 *        (driver): solve op(A) * X = B (side='L') or X * op(A) = B
 *        (side='R') via Cholesky factorization.
 *
 * Convenience wrapper:  ppotrf + ppotrs.  Corresponds to ScaLAPACK PZPOSV.
 * Check INFO before using A or B; on a positive INFO, A may be partially
 * modified and B is left untouched.
 *
 * @tparam T   Scalar type.
 * @param side     'L' -- solve op(A)*X = B (B is n x nrhs);
 *                 'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param uplo     'L' or 'U' -- triangle of A to store and factor.
 * @param trans    'N' or 'C' (equivalent for Hermitian A).
 * @param n        Order of A.
 * @param nrhs     Number of right-hand sides.
 * @param A      Pointer in the selected backend to A (input: pos-def; output: Cholesky factor).
 * @param ia       Reserved; must be 1 (1-based).  Solves operate on the
 *                 leading n x n / n x nrhs sub-matrices anchored at (0,0).
 * @param ja       Reserved; must be 1 (1-based).
 * @param handle   Handle owning the process grid and stream.
 * @param descA    ScaLAPACK int[9] descriptor for A.
 * @param B      Pointer in the selected backend to RHS / solution B (input/output).
 * @param ib       Reserved; must be 1 (1-based).
 * @param jb       Reserved; must be 1 (1-based).
 * @param descB    ScaLAPACK int[9] descriptor for B.
 * @param info     Output: 0 on success, >0 if not positive-definite.
 */
template <typename T>
void pposv(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans,
    int n, int nrhs,
    T* A, int ia, int ja, const int* descA,
    T* B, int ib, int jb, const int* descB,
    int& info // host pointer
);


// ---------------------------------------------------------------------------
// Single-GPU / backend-neutral template interfaces.
//
// Declarations consolidated here from the per-routine headers, which moved
// to src/ (private). The definitions live in the corresponding src/*.cpp
// files as explicit instantiations exported from the shared library, or in
// the private headers for inline wrappers.
// ---------------------------------------------------------------------------

template <typename T>
void gemm(
    const DdlaHandle_t& handle,
    char transa, char transb,
    int m, int n, int k,
    const T& alpha,
    const T* A, int lda,
    const T* B, int ldb,
    const T& beta,
    T* C, int ldc);

/**
 * @brief Single-process real-by-complex GEMM:
 * C := alpha * op(A) * op(B) + beta * C.
 *
 * Column-major matrices; R is float or double, B/C and alpha/beta have
 * type std::complex<R>. Flags accept N/T/C (case insensitive); C on real A
 * is T. Leading dimensions are in elements of each matrix's own type.
 * Inputs must not overlap C. CPU pointers are host pointers; GPU pointers
 * are device pointers and work is ordered on the handle's BLAS stream.
 * No communication is performed. The backend must match the handle.
 *
 * Zero m/n returns without accessing matrices. If alpha == 0 or k == 0,
 * A/B are not accessed; beta == 0 never reads C. Invalid flags, dimensions,
 * leading dimensions, required null pointers or handles throw.
 * CPU and large GPU products use bounded column panels of real GEMM;
 * small GPU products use a fused tiled kernel with no temporary matrices.
 */
template <typename R>
void gemm(
    const DdlaHandle_t& handle,
    char transa, char transb,
    int m, int n, int k,
    const std::complex<R>& alpha,
    const R* A, int lda,
    const std::complex<R>* B, int ldb,
    const std::complex<R>& beta,
    std::complex<R>* C, int ldc);

/**
 * @brief Hermitian rank-k update: C := alpha*A*A**H + beta*C  ('N')  or
 *        C := alpha*A**H*A + beta*C.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xHERK (xSYRK for the real scalar types), the GPU handle path
 * calls cuBLAS/hipBLAS.  CPU consumes HOST pointers, GPU DEVICE pointers.
 *
 * @p alpha and @p beta are the REAL type of @p T (the xHERK convention).  For
 * the real scalar types this is xSYRK, and a conjugate-transpose request is
 * normalised to a plain transpose.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param uplo   'U' or 'L' -- which triangle of C is updated.
 * @param trans  'N' or 'C' (also accepts 'T').
 * @param n      Order of C.
 * @param k      Inner dimension (columns of A when @p trans is 'N').
 * @param alpha  Real scaling factor for A*A**H.
 * @param A      Input matrix.
 * @param lda    Leading dimension of A.
 * @param beta   Real scaling factor for C.
 * @param C      In/out matrix; only the @p uplo triangle is referenced.
 * @param ldc    Leading dimension of C.
 */
template <typename T>
void herk(
    const DdlaHandle_t& handle,
    char uplo, char trans,
    int n, int k,
    const typename real_type<T>::type& alpha,
    const T* A, int lda,
    const typename real_type<T>::type& beta,
    T* C, int ldc);

/**
 * @brief Hermitian rank-2k update: C := alpha*A*B**H + conj(alpha)*B*A**H +
 *        beta*C  ('N')  or  C := alpha*A**H*B + conj(alpha)*B**H*A + beta*C.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xHER2K (xSYR2K for the real scalar types), the GPU
 * instantiation calls cuBLAS/hipBLAS.  CPU consumes HOST pointers, GPU DEVICE
 * pointers.
 *
 * Following the xHER2K convention (and cuBLAS v2), @p alpha is COMPLEX while
 * @p beta is REAL.  For the real scalar types this is xSYR2K, where both
 * scalars are real and a conjugate-transpose request is normalised to a plain
 * transpose.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param uplo   'U' or 'L' -- which triangle of C is updated.
 * @param trans  'N' or 'C' (also accepts 'T').
 * @param n      Order of C.
 * @param k      Inner dimension (columns of A and B when @p trans is 'N').
 * @param alpha  Complex scaling factor for A*B**H.
 * @param A      First input matrix.
 * @param lda    Leading dimension of A.
 * @param B      Second input matrix.
 * @param ldb    Leading dimension of B.
 * @param beta   Real scaling factor for C.
 * @param C      In/out matrix; only the @p uplo triangle is referenced.
 * @param ldc    Leading dimension of C.
 */
template <typename T>
void her2k(
    const DdlaHandle_t& handle,
    char uplo, char trans,
    int n, int k,
    const T& alpha,
    const T* A, int lda,
    const T* B, int ldb,
    const typename real_type<T>::type& beta,
    T* C, int ldc);

/**
 * @brief Hermitian matrix-vector product: y := alpha*A*x + beta*y.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xHEMV (xSYMV for the real scalar types), the GPU handle path
 * calls cuBLAS/hipBLAS.  CPU consumes HOST pointers, GPU DEVICE pointers.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param uplo   'U' or 'L' -- which triangle of A is referenced.
 * @param n      Order of A and length of x and y.
 * @param alpha  Scaling factor for A*x.
 * @param A      Hermitian input matrix.
 * @param lda    Leading dimension of A.
 * @param x      Input vector.
 * @param incx   Stride between elements of x.
 * @param beta   Scaling factor for y.
 * @param y      In/out vector.
 * @param incy   Stride between elements of y.
 */
template <typename T>
void hemv(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    const T& alpha,
    const T* A, int lda,
    const T* x, int incx,
    const T& beta,
    T* y, int incy);

/**
 * @brief Hermitian matrix-matrix product: C := alpha*A*B + beta*C  ('L')  or
 *        C := alpha*B*A + beta*C  ('R').
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xHEMM (xSYMM for the real scalar types), the GPU handle path
 * calls cuBLAS/hipBLAS.  CPU consumes HOST pointers, GPU DEVICE pointers.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param side   'L' (A multiplies B on the left) or 'R' (on the right).
 * @param uplo   'U' or 'L' -- which triangle of A is referenced.
 * @param m      Number of rows of C.
 * @param n      Number of columns of C.
 * @param alpha  Scaling factor for the product.
 * @param A      Hermitian input matrix.
 * @param lda    Leading dimension of A.
 * @param B      Input matrix.
 * @param ldb    Leading dimension of B.
 * @param beta   Scaling factor for C.
 * @param C      In/out matrix.
 * @param ldc    Leading dimension of C.
 */
template <typename T>
void hemm(
    const DdlaHandle_t& handle,
    char side, char uplo,
    int m, int n,
    const T& alpha,
    const T* A, int lda,
    const T* B, int ldb,
    const T& beta,
    T* C, int ldc);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void hemm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const std::complex<R>& alpha, const R* A, int lda,
    const std::complex<R>* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);
template <typename R>
void hemm(const DdlaHandle_t& handle, char side, char uplo, int m, int n,
    const std::complex<R>& alpha, const std::complex<R>* A, int lda,
    const R* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);


/**
 * @brief Local HEMM with only uploC of a general n-by-n C updated.
 * Same input/output triangle and coefficient semantics as phemmt. A/B/C
 * use column-major backend memory with leading dimensions at least max(1,n).
 * Real scalar types use symmetric A. C must be disjoint from A/B. The call
 * performs no rank communication. Temporary storage holds one bounded input
 * panel and diagonal GEMMT scratch. Private check/query/run components allow reuse.
 */
template <typename T>
void hemmt(const DdlaHandle_t& handle,char side,char uploA,char uploC,int n,
    const T& alpha,const T* A,int lda,const T* B,int ldb,const T& beta,T* C,int ldc);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void hemmt(const DdlaHandle_t& handle, char side, char uploA, char uploC, int n,
    const std::complex<R>& alpha, const R* A, int lda,
    const std::complex<R>* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);
template <typename R>
void hemmt(const DdlaHandle_t& handle, char side, char uploA, char uploC, int n,
    const std::complex<R>& alpha, const std::complex<R>* A, int lda,
    const R* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);


/**
 * @brief Local SYMM updating only uploC of a general n-by-n C.
 * Same symmetric input, selected output and coefficient semantics as psymmt.
 * A/B/C use column-major backend memory, with lda/ldb/ldc >= max(1,n).
 * Complex A keeps its diagonal and reflects uploA without conjugation.
 * alpha=0 reads no A/B, beta=0 reads no selected C, and n=0 or
 * alpha=0,beta=1 permits null data pointers. Inputs and opposite C are preserved.
 * The call uses the shared bounded HEMMT panel workspace and performs no MPI
 * communication. Backend and four scalar types follow symm.
 */
template <typename T>
void symmt(const DdlaHandle_t& handle,char side,char uploA,char uploC,int n,
    const T& alpha,const T* A,int lda,const T* B,int ldb,const T& beta,T* C,int ldc);

/**
 * @brief Hermitian rank-2 update: A := alpha*x*y**H + conj(alpha)*y*x**H + A.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xHER2 (xSYR2 for the real scalar types), the GPU handle path
 * calls cuBLAS/hipBLAS.  CPU consumes HOST pointers, GPU DEVICE pointers.
 *
 * There is no @p beta and no transpose flag: the update is applied in place to
 * @p A, which is therefore the LAST argument (matching xHER2 / cuBLAS v2).
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param uplo   'U' or 'L' -- which triangle of A is updated.
 * @param n      Order of A and length of x and y.
 * @param alpha  Scaling factor for x*y**H.
 * @param x      First input vector.
 * @param incx   Stride between elements of x.
 * @param y      Second input vector.
 * @param incy   Stride between elements of y.
 * @param A      In/out Hermitian matrix; only the @p uplo triangle is updated.
 * @param lda    Leading dimension of A.
 */
template <typename T>
void her2(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    const T& alpha,
    const T* x, int incx,
    const T* y, int incy,
    T* A, int lda);

/**
 * @brief Matrix-vector product: y := alpha*op(A)*x + beta*y.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xGEMV, the GPU handle path calls cuBLAS/hipBLAS.  CPU
 * consumes HOST pointers, GPU DEVICE pointers.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param trans  'N' (y := alpha*A*x + beta*y), 'T' or 'C' (y :=
 *               alpha*A**T*x / alpha*A**H*x + beta*y).
 * @param m      Number of rows of A (and length of y under 'N').
 * @param n      Number of columns of A (and length of x).
 * @param alpha  Scaling factor for op(A)*x.
 * @param A      Input matrix.
 * @param lda    Leading dimension of A.
 * @param x      Input vector of length n ('N') or m (otherwise).
 * @param incx   Stride between elements of x.
 * @param beta   Scaling factor for y.
 * @param y      In/out vector of length m ('N') or n (otherwise).
 * @param incy   Stride between elements of y.
 */
template <typename T>
void gemv(
    const DdlaHandle_t& handle,
    char trans, int m, int n,
    const T& alpha,
    const T* A, int lda,
    const T* x, int incx,
    const T& beta,
    T* y, int incy);

/**
 * @brief Triangular matrix-vector product: x := op(A)*x, IN PLACE.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xTRMV, the GPU handle path calls cuBLAS/hipBLAS.  CPU
 * consumes HOST pointers, GPU DEVICE pointers.
 *
 * @p x is modified in place, so a caller that needs the original vector must
 * keep its own copy (or re-upload it) before comparing results.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param uplo   'U' or 'L' -- which triangle of A is referenced.
 * @param trans  'N' (x := A*x), 'T' or 'C' (x := A**T*x / A**H*x).
 * @param diag   'U' (unit diagonal, A's diagonal not referenced) or 'N'.
 * @param n      Order of A and length of x.
 * @param A      Input triangular matrix.
 * @param lda    Leading dimension of A.
 * @param x      In/out vector, overwritten with op(A)*x.
 * @param incx   Stride between elements of x.
 */
template <typename T>
void trmv(
    const DdlaHandle_t& handle,
    char uplo, char trans, char diag,
    int n,
    const T* A, int lda,
    T* x, int incx);

/**
 * @brief Euclidean norm: result := ||x||_2.
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xNRM2/xCNRM2/xZNRM2, the GPU handle path calls
 * cuBLAS/hipBLAS.  The result is written THROUGH THE POINTER @p result, not
 * returned by value, because the two backends disagree on the pointer's
 * address space:
 *   - GPU handles: @p result is DEVICE memory.  The GPU handle path forces
 *     the vendor handle into DEVICE pointer mode for the call (and restores
 *     the previous mode afterwards); passing a host pointer there is undefined.
 *   - CPU handles: @p result is HOST memory.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param n      Length of x.
 * @param x      Input vector.
 * @param incx   Stride between elements of x.
 * @param result Scalar result; DEVICE memory for GPU handles, HOST memory for
 *               CPU handles.  Always the REAL type of @p T.
 */
template <typename T>
void nrm2(
    const DdlaHandle_t& handle,
    int n,
    const T* x, int incx,
    typename real_type<T>::type* result);

/**
 * @brief Conjugate dot product: result := x**H * y (plain dot for real types).
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xDOT for real scalars and CBLAS's output-pointer xDOTC for
 * complex scalars. CPU-enabled builds require cblas_cdotc_sub and
 * cblas_zdotc_sub from the selected BLAS library. The GPU arm calls cuBLAS/hipBLAS. The result
 * is written THROUGH THE POINTER @p result, not returned by value, because the
 * two backends disagree on the pointer's address space:
 *   - GPU handles: @p result is DEVICE memory.  The GPU handle path forces
 *     the vendor handle into DEVICE pointer mode for the call (and restores
 *     the previous mode afterwards); passing a host pointer there is undefined.
 *   - CPU handles: @p result is HOST memory.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param n      Length of x and y.
 * @param x      First input vector, conjugated in the product.
 * @param incx   Stride between elements of x.
 * @param y      Second input vector.
 * @param incy   Stride between elements of y.
 * @param result Scalar result; DEVICE memory for GPU handles, HOST memory for
 *               CPU handles.  Same scalar type as @p x and @p y.
 */
template <typename T>
void dotc(
    const DdlaHandle_t& handle,
    int n,
    const T* x, int incx,
    const T* y, int incy,
    T* result);

/**
 * @brief Triangular solve with multiple right-hand sides:
 *        side='L' -> B := alpha*op(A)**-1*B  (A is m-by-m),
 *        side='R' -> B := alpha*B*op(A)**-1  (A is n-by-n).
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * calls Fortran xTRSM, the GPU handle path calls cuBLAS/hipBLAS.  CPU
 * consumes HOST pointers, GPU DEVICE pointers.
 *
 * @p A and @p B are non-const: the vendor prototypes require non-const
 * pointers even though A is only read.  @p B is read and written in place.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param side   'L' or 'R' -- whether op(A) multiplies B on the left or right.
 * @param uplo   'U' or 'L' -- which triangle of A holds the factor.
 * @param trans  'N', 'T' or 'C' -- op(A) = A, A**T or A**H.
 * @param diag   'U' (unit diagonal) or 'N' (non-unit).
 * @param m      Rows of B (and order of A when @p side is 'L').
 * @param n      Columns of B (and order of A when @p side is 'R').
 * @param alpha  Scaling factor applied to the solution.
 * @param A      Triangular factor; only the @p uplo triangle is referenced.
 * @param lda    Leading dimension of A.
 * @param B      Right-hand sides (in) / solution (out).
 * @param ldb    Leading dimension of B.
 */
template <typename T>
void trsm(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T& alpha,
    T* A, int lda,
    T* B, int ldb);

/**
 * @brief Batched triangular matrix solve over arrays of pointers:
 *        op(A[i]) * X[i] = alpha * B[i] (side='L'), or
 *        X[i] * op(A[i]) = alpha * B[i] (side='R'), overwriting B[i].
 *
 * Pointer arrays Aarray/Barray and matrix storage live in handle memory
 * (host on CPU handles; device on GPU handles). CPU handles parallelize
 * whole solves across OpenMP threads via the handle's host-thread budget
 * with BLAS held to one thread; GPU handles dispatch to cuBLAS/hipBLAS
 * xtrsmBatched. B[i] must not overlap A[i].
 */
template <typename T>
void trsmBatched(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T& alpha,
    const T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    int batchCount);

/**
 * @brief Local symmetric rank-k update: C := alpha*A*A^T + beta*C (N),
 *        or alpha*A^T*A + beta*C (T). Only uplo of C is updated.
 * @tparam T float, double, complex<float> or complex<double>.
 * @param trans N/T for complex inputs; real inputs also accept C as T.
 * Complex symmetry uses no conjugation. Use herk for a Hermitian update.
 */
template <typename T>
void syrk(
    const DdlaHandle_t& handle,
    char uplo, char trans,
    int n, int k,
    const T& alpha,
    const T* A, int lda,
    const T& beta,
    T* C, int ldc);

/**
 * @brief In-place triangular matrix multiply:
 *        side='L' -> B := alpha*op(A)*B  (A m-by-m),
 *        side='R' -> B := alpha*B*op(A)  (A n-by-n).
 *
 * The CPU arm calls Fortran xTRMM. The GPU arm calls cuBLAS/hipBLAS with
 * B as both input and output. CPU pointers are host memory; GPU pointers
 * are device memory. A must not overlap B. Leading-dimension padding is
 * untouched. Empty matrices leave B untouched; alpha=0 zeros the logical
 * matrix without reading A or the old B, and A may then be null.
 * Flags are case-insensitive; invalid flags or dimensions throw.
 *
 * @tparam T float, double, complex<float> or complex<double>.
 * @param handle Handle selecting execution backend and memory domain.
 * @param side 'L' or 'R': side on which op(A) multiplies B.
 * @param uplo 'U' or 'L': referenced triangle of A.
 * @param trans 'N', 'T' or 'C': op(A) = A, A**T or A**H.
 * @param diag 'U' (implicit unit diagonal) or 'N' (stored diagonal).
 * @param m Rows of B.
 * @param n Columns of B.
 * @param alpha Scaling factor.
 * @param A Read-only triangular factor; unused triangle/implicit diagonal not read.
 * @param lda Leading dimension of A, at least max(1,side=='L'?m:n).
 * @param B Input matrix overwritten by the product.
 * @param ldb Leading dimension of B, at least max(1,m).
 */
template <typename T>
void trmm(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T& alpha,
    const T* A, int lda,
    T* B, int ldb);

/**
 * @brief Single-process triangular-by-triangular multiply with per-operand
 *        triangle and transpose flags:
 *        C := alpha*op(A)*op(B) + beta*C, op(X) in {X, X**T, X**H}.
 *
 * Each operand reads only the triangle of its stored matrix named by uplo_a
 * / uplo_b; a transpose flag flips that operand's EFFECTIVE triangle.
 * Matching effective triangles give a triangular result: upper x upper
 * writes the upper triangle of C, lower x lower the lower triangle, and in
 * both cases the opposite triangle of C is preserved.  An upper x lower or
 * lower x upper product fills a FULL C, and beta then applies to all of it.
 * transa/transb accept N/T/C (case insensitive); C conjugates complex
 * operands and equals T for real ones.
 *
 * Matrices are column-major n-by-n with explicit (non-unit) diagonals.
 * Unused input triangles and leading-dimension padding are never accessed.
 * A and B may coincide; C must not overlap either input, including padding.
 * CPU handles take host pointers; GPU handles take device pointers and enqueue
 * work on the handle stream. No process-grid collectives are performed.
 *
 * With alpha=0, A and B are not referenced and may be null. With beta=0,
 * the written region of C need not be initialized. n=0, or alpha=0 and beta=1,
 * is a no-op and all matrix pointers may be null. Leading dimensions must
 * still be >= max(1,n). Invalid flags, dimensions, pointers or overlap throw
 * std::invalid_argument; a null handle throws std::runtime_error.
 *
 * @tparam T float, double, std::complex<float> or std::complex<double>.
 *
 * @param uplo_a 'U' or 'L' (case insensitive): triangle of stored A read.
 * @param transa 'N', 'T' or 'C' (case insensitive): op applied to A.
 * @param uplo_b 'U' or 'L' (case insensitive): triangle of stored B read.
 * @param transb 'N', 'T' or 'C' (case insensitive): op applied to B.
 */
template <typename T>
void trtrm(const DdlaHandle_t& handle, char uplo_a, char transa, char uplo_b, char transb,
           int n, const T& alpha, const T* A, int lda, const T* B, int ldb,
           const T& beta, T* C, int ldc);

/**
 * @brief Batched matrix multiply over arrays of pointers: for each
 *        i in [0, batchCount),
 *        C[i] := alpha*op(A[i])*op(B[i]) + beta*C[i].
 *
 * Same unified handle-driven form as @ref gemm: the CPU handle path
 * loops over Fortran xGEMM, the GPU handle path calls cuBLAS/hipBLAS
 * xgemmBatched.  Everything lives where the handle's memory does: on a CPU
 * handle the matrices AND the arrays of pointers are host memory, on a GPU
 * handle both are device memory (the vendor routine reads the pointer arrays
 * on the device).
 *
 * CPU threading: a CPU handle runs the loop on its host-thread budget (the
 * same one geam uses, fixed by ddlaSet), every OpenMP thread computing whole
 * products, so each core handles one matrix multiplication at a time.  The
 * BLAS library's own thread count (OpenBLAS / MKL) is held at one for the
 * duration of the loop and restored after it.  With one thread or a single
 * product the loop is serial and the BLAS keeps its threads.  The C[i] must
 * not overlap (the cuBLAS contract as well); the result does not depend on
 * the thread count.
 *
 * @tparam T       float, double, complex<float> or complex<double>.
 * @param handle     Handle selecting execution backend and memory domain.
 * @param transa     'N', 'T' or 'C' -- op(A[i]).
 * @param transb     'N', 'T' or 'C' -- op(B[i]).
 * @param m          Rows of op(A[i]) and C[i].
 * @param n          Columns of op(B[i]) and C[i].
 * @param k          Shared inner dimension.
 * @param alpha      Scaling factor for the product.
 * @param Aarray     Array of @p batchCount pointers to the left operands.
 * @param lda        Leading dimension of every A[i].
 * @param Barray     Array of @p batchCount pointers to the right operands.
 * @param ldb        Leading dimension of every B[i].
 * @param beta       Scaling factor for C.
 * @param Carray     Array of @p batchCount pointers to the in/out results.
 * @param ldc        Leading dimension of every C[i].
 * @param batchCount Number of matrix triples.
 */
template <typename T>
void gemmBatched(
    const DdlaHandle_t& handle,
    char transa, char transb,
    int m, int n, int k,
    const T& alpha,
    const T* const Aarray[], int lda,
    const T* const Barray[], int ldb,
    const T& beta,
    T* const Carray[], int ldc,
    int batchCount);
/** @brief Mixed real/complex GEMM over backend-resident pointer arrays.
 * One input is real and the other complex, with matching float/double
 * precision and complex alpha, beta and C. Flags and zero coefficients
 * follow GEMM. Output matrices must not overlap inputs or each other.
 */
template <typename R>
void gemmBatched(const DdlaHandle_t& handle, char transa, char transb, int m, int n, int k,
    const std::complex<R>& alpha, const R* const Aarray[], int lda,
    const std::complex<R>* const Barray[], int ldb, const std::complex<R>& beta,
    std::complex<R>* const Carray[], int ldc, int batchCount);
template <typename R>
void gemmBatched(const DdlaHandle_t& handle, char transa, char transb, int m, int n, int k,
    const std::complex<R>& alpha, const std::complex<R>* const Aarray[], int lda,
    const R* const Barray[], int ldb, const std::complex<R>& beta,
    std::complex<R>* const Carray[], int ldc, int batchCount);


/**
 * @brief Backend-neutral matrix add / transpose-copy: C := alpha * op(A) + beta * op(B).
 *
 * op(X) is X, X^T or X^H for transX = 'N', 'T', 'C' (either case).  C is m x n (column-major, leading
 * dimension ldc); op(A) and op(B) are m x n, so A is m x n for 'N' and n x m otherwise, and likewise B.
 * Same call shape as ddla::gemm: the handle, then the LAPACK character flags.
 * The handle selects execution and the memory domain.
 *
 * - Scaled transpose-copy (what omatcopy was): beta = 0, B = nullptr,
 *   `geam<T>(h, 'T', 'N', m, n, alpha, A, lda, T(0), nullptr, 1, C, ldc)`.
 * - beta == 0 means B is not read (and may be nullptr).  On the CPU backend alpha == 0 likewise leaves A
 *   unread.  The GPU backend is cuBLAS / hipBLAS geam, which reads the operands it is given (0 * NaN is NaN
 *   there) and, for beta == 0, aliases B to A.
 * - alpha == 1 with beta == 0 on a CPU handle moves the bits of A unchanged (-0.0, Inf and NaN survive).
 * - C may be A (or B) when that operand is 'N' and the leading dimensions agree.
 * - A CPU handle uses its OpenMP budget fixed by ddlaSet: positive DDLA_EIG_THREADS overrides
 *   OMP_NUM_THREADS; otherwise each allowed CPU contributes 1 / the node-local ranks sharing it,
 *   with the sum rounded down to at least one. Environment/affinity changes require another ddlaSet.
 *   The result does not depend on the thread count.
 * - Throws std::runtime_error for a null handle, an
 *   invalid flag, a null A or C, a null B with beta != 0, or a leading dimension smaller than the row count of
 *   its matrix.  m <= 0 or n <= 0 returns without touching memory.
 *
 * @param handle  Handle selecting execution backend and memory domain.
 * @param transa  'N', 'T' or 'C' -- op(A).
 * @param transb  'N', 'T' or 'C' -- op(B); ignored when beta == 0.
 * @param m       Rows of op(A), op(B) and C.
 * @param n       Columns of op(A), op(B) and C.
 * @param alpha   Scaling factor for op(A).
 * @param A       First operand (never null).
 * @param lda     Leading dimension of A.
 * @param beta    Scaling factor for op(B).
 * @param B       Second operand; may be nullptr when beta == 0.
 * @param ldb     Leading dimension of B (not looked at when beta == 0).
 * @param C       Result.
 * @param ldc     Leading dimension of C.
 */
template <typename T>
void geam(const DdlaHandle_t& handle, char transa, char transb, int m, int n,
          const T& alpha, const T* A, int lda,
          const T& beta, const T* B, int ldb,
          T* C, int ldc);

/**
 * @brief Execute a batch of GEMMs whose dimensions and leading dimensions may differ.
 *
 * The kernels are device code, so this operation requires a GPU handle.
 * A CPU or null handle throws std::invalid_argument, including an empty batch.
 * Dimension, leading-dimension and matrix-pointer arrays are device resident. The operation is
 * enqueued on the handle's stream.  A zero batch count is a no-op.
 */
template <typename T>
void gemmVbatched(
    const DdlaHandle_t& handle,
    char transA, char transB,
    int* d_m, int* d_n, int* d_k,
    T alpha,
    const T* const* d_A_array, int* d_lda,
    const T* const* d_B_array, int* d_ldb,
    T beta,
    T** d_C_array, int* d_ldc,
    int batch_count);

/**
 * @brief Two dependent variable-size GEMM stages that share a reusable temporary.
 *
 * Stage zero writes through the full batch-count temporary pointer array d_C_array_0.
 * Both stages use the corresponding pointer entries for each host-resident segment in segment_sizes.
 * Entries in different segments may alias to reuse temporary device storage.
 * Stage-zero beta must be zero, every segment must be positive, and the segment total must
 * equal batch_count. Backend rules as for gemmVbatched.
 */
template <typename T>
void gemmVbatched2s(
    const DdlaHandle_t& handle,
    char transA_0, char transB_0,
    int* d_m_0, int* d_n_0, int* d_k_0,
    T alpha_0,
    const T* const* d_A_array_0, int* d_lda_0,
    const T* const* d_B_array_0, int* d_ldb_0,
    T beta_0,
    T** d_C_array_0, int* d_ldc_0,
    char transA_1, char transB_1,
    int* d_m_1, int* d_n_1, int* d_k_1,
    T alpha_1,
    const T* const* d_AB_array_1,
    int* d_lda_1, int* d_ldb_1,
    T beta_1,
    T** d_C_array_1, int* d_ldc_1,
    bool C0_left,
    int batch_count,
    const int* segment_sizes,
    int segment_count);


/**
 * @brief Native mixed variable-size GEMM with complex alpha, beta and output.
 *
 * Arrays and matrix data use handle-selected memory (host for CPU, device for GPU).
 * Leading dimensions and N/T/C modes have GEMM semantics; C on a real operand is T.
 * Metadata is validated before output writes. A zero product does not read input
 * matrices; beta zero does not read old output. An empty batch is a no-op.
 */
template <typename R>
void gemmVbatched(const DdlaHandle_t& handle, char transA, char transB,
    int* m, int* n, int* k, std::complex<R> alpha,
    const R* const* A, int* lda, const std::complex<R>* const* B, int* ldb,
    std::complex<R> beta, std::complex<R>** C, int* ldc, int batch_count);

/**
 * @brief Two dependent native mixed GEMM stages with a complex intermediate.
 *
 * Stage zero uses the typed inputs below. The other stage-one operand is real;
 * C0_left selects C0*AB1 or AB1*C0. Its logical shape and leading dimension must
 * match C0. Stage-zero beta must be zero. Positive host segment sizes must sum
 * to batch_count. Different segments may reuse C0 storage; each segment's two
 * stages finish in stream order before the next segment starts. Within one
 * segment, matrix output regions must be disjoint. Backend and zero-product
 * rules are those of the mixed gemmVbatched overload.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    std::complex<R> alpha_0, const R* const* A_0, int* lda_0,
    const std::complex<R>* const* B_0, int* ldb_0, std::complex<R> beta_0,
    std::complex<R>** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const R* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Native mixed variable-size GEMM with complex alpha, beta and output.
 *
 * Arrays and matrix data use handle-selected memory (host for CPU, device for GPU).
 * Leading dimensions and N/T/C modes have GEMM semantics; C on a real operand is T.
 * Metadata is validated before output writes. A zero product does not read input
 * matrices; beta zero does not read old output. An empty batch is a no-op.
 */
template <typename R>
void gemmVbatched(const DdlaHandle_t& handle, char transA, char transB,
    int* m, int* n, int* k, std::complex<R> alpha,
    const std::complex<R>* const* A, int* lda, const R* const* B, int* ldb,
    std::complex<R> beta, std::complex<R>** C, int* ldc, int batch_count);

/**
 * @brief Two dependent native mixed GEMM stages with a complex intermediate.
 *
 * Stage zero uses the typed inputs below. The other stage-one operand is real;
 * C0_left selects C0*AB1 or AB1*C0. Its logical shape and leading dimension must
 * match C0. Stage-zero beta must be zero. Positive host segment sizes must sum
 * to batch_count. Different segments may reuse C0 storage; each segment's two
 * stages finish in stream order before the next segment starts. Within one
 * segment, matrix output regions must be disjoint. Backend and zero-product
 * rules are those of the mixed gemmVbatched overload.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    std::complex<R> alpha_0, const std::complex<R>* const* A_0, int* lda_0,
    const R* const* B_0, int* ldb_0, std::complex<R> beta_0,
    std::complex<R>** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const R* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Two dependent variable-size stages with native operand domains.
 *
 * This overload uses R by std::complex<R> in stage zero and a std::complex<R> external stage-one
 * operand. C0_left selects intermediate*external or external*intermediate.
 * Metadata residence, zero-product rules, segment ordering, nonoverlap and
 * leading-dimension contracts are those of the mixed two-stage overloads above.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    std::complex<R> alpha_0, const R* const* A_0, int* lda_0,
    const std::complex<R>* const* B_0, int* ldb_0, std::complex<R> beta_0,
    std::complex<R>** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const std::complex<R>* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Two dependent variable-size stages with native operand domains.
 *
 * This overload uses std::complex<R> by R in stage zero and a std::complex<R> external stage-one
 * operand. C0_left selects intermediate*external or external*intermediate.
 * Metadata residence, zero-product rules, segment ordering, nonoverlap and
 * leading-dimension contracts are those of the mixed two-stage overloads above.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    std::complex<R> alpha_0, const std::complex<R>* const* A_0, int* lda_0,
    const R* const* B_0, int* ldb_0, std::complex<R> beta_0,
    std::complex<R>** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const std::complex<R>* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Two dependent variable-size stages with native operand domains.
 *
 * This overload uses std::complex<R> by std::complex<R> in stage zero and a R external stage-one
 * operand. C0_left selects intermediate*external or external*intermediate.
 * Metadata residence, zero-product rules, segment ordering, nonoverlap and
 * leading-dimension contracts are those of the mixed two-stage overloads above.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    std::complex<R> alpha_0, const std::complex<R>* const* A_0, int* lda_0,
    const std::complex<R>* const* B_0, int* ldb_0, std::complex<R> beta_0,
    std::complex<R>** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const R* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Two dependent variable-size stages with native operand domains.
 *
 * This overload uses R by R in stage zero and a std::complex<R> external stage-one
 * operand. C0_left selects intermediate*external or external*intermediate.
 * Metadata residence, zero-product rules, segment ordering, nonoverlap and
 * leading-dimension contracts are those of the mixed two-stage overloads above.
 */
template <typename R>
void gemmVbatched2s(const DdlaHandle_t& handle,
    char transA_0, char transB_0, int* m_0, int* n_0, int* k_0,
    R alpha_0, const R* const* A_0, int* lda_0,
    const R* const* B_0, int* ldb_0, R beta_0,
    R** C_0, int* ldc_0,
    char transA_1, char transB_1, int* m_1, int* n_1, int* k_1,
    std::complex<R> alpha_1, const std::complex<R>* const* AB_1, int* lda_1, int* ldb_1,
    std::complex<R> beta_1, std::complex<R>** C_1, int* ldc_1,
    bool C0_left, int batch_count, const int* segment_sizes, int segment_count);

/**
 * @brief Fill a buffer with independent uniform random values in [0, 1) on a CPU handle and
 * (0, 1] on a GPU handle (the vendor generators exclude 0 and include 1).
 *
 * `data` lives where the handle's backend does: host memory for a CPU handle, device memory for a GPU handle.  The CPU
 * arm uses std::mt19937_64 seeded from the system clock; the GPU arm uses the vendor RNG (curand on CUDA, hiprand on
 * HIP) on the handle's stream and returns once the values are written.  The two are not bit-for-bit reproducible
 * against each other.  Complex types are filled with 2N independent real draws (real part first, then imaginary part).
 *
 * A non-positive `lengthOfData` is a safe no-op; `data` may be nullptr then.
 *
 * Supported T: float, double, std::complex<float>, std::complex<double>.
 */
template <typename T>
void random_generate(const DdlaHandle_t& handle, T* data, const int64_t& lengthOfData);

/** @brief Write a column-major m-by-n matrix in the handle's memory domain.
 * CPU handles read host memory directly. GPU handles read device memory on
 * their own stream and synchronize that stream before formatting the host copy.
 * Host arrays require a CPU handle even when GPU support is available.
 * A null A/filename or nonpositive dimensions remain silent no-ops; a null
 * handle throws std::runtime_error. Supports the four standard scalar types.
 */
template <typename T>
void write_matrix(const DdlaHandle_t& handle, const T* A, int m, int n, const char* filename);

template <typename T>
void scal(const DdlaHandle_t& handle, int n, const T& alpha, T* x, int incx);

/** @brief Divide a local vector by a nonzero, finite HOST scalar in place.
 * Supports matching real/complex types and real divisors of complex vectors.
 * x resides in the handle's memory domain; active vectors need incx > 0.
 * n == 0 is a no-op. No caller workspace or communication is needed.
 * CPU real divisors use LAPACK xRSCL with direct division at extreme ranges;
 * complex divisors use guarded BLAS scaling or xLADIV. CUDA/HIP share a
 * stream-ordered division kernel.
 * The result has the usual floating-point rounding and representable range.
 */
template <typename T, typename Alpha = T>
void rscl(const DdlaHandle_t& handle, int n, const Alpha& divisor, T* x, int incx);
/** @brief Scale an m-by-n matrix region in place, preserving its padding.
 * Alpha zero overwrites active entries without reading their old values.
 * Unlike the vector overload, lda is a column-major leading dimension.
 */
template <typename T>
void scal(const DdlaHandle_t& handle, int m, int n, const T& alpha, T* A, int lda);

/** @brief Collective matrix-region scaling in a block-cyclic descriptor.
 * Scales the leading m-by-n region, with no redistribution or workspace.
 * Alpha zero overwrites active entries without reading them.
 */
template <typename T>
void pscal(const DdlaHandle_t& handle, int m, int n, const T& alpha,
           T* A, const int* descA);

/** @brief Scale a batch of nonoverlapping m-by-n matrix regions in place.
 * Pointer arrays reside in the handle backend. Padding is preserved, alpha
 * zero never reads old entries, and the operation requires no workspace.
 */
template <typename T>
void scalBatched(const DdlaHandle_t& handle, int m, int n, const T& alpha,
                 T* const Aarray[], int lda, int batchCount);
/** @brief Real-coefficient scaling of complex matrix regions, componentwise.
 * Precision must match. Zero alpha never reads old entries; padding is kept.
 * T is the matrix type; Alpha is inferred, so scal<T> needs no cast.
 */
template <typename T, typename Alpha>
typename std::enable_if<
    std::is_same<T, std::complex<Alpha>>::value,
    void
>::type
scal(const DdlaHandle_t& h,int m,int n,const Alpha& alpha,T* A,int lda);
template <typename T, typename Alpha>
typename std::enable_if<
    std::is_same<T, std::complex<Alpha>>::value,
    void
>::type
pscal(const DdlaHandle_t& h,int m,int n,const Alpha& alpha,T* A,const int* descA);
template <typename T, typename Alpha>
typename std::enable_if<
    std::is_same<T, std::complex<Alpha>>::value,
    void
>::type
scalBatched(const DdlaHandle_t& h,int m,int n,const Alpha& alpha,T* const Aarray[],int lda,int count);




template <typename T>
void axpy(const DdlaHandle_t& handle, int n, const T& alpha,
          const T* x, int incx, T* y, int incy);

template <typename T>
void iamax(const DdlaHandle_t& handle, int n, const T* x, int incx, int& result);

/**
 * @brief Handle-driven BLAS Level-1 swap: x <-> y.
 *
 * `n` elements of x and y with strides incx / incy (a negative stride walks the vector backwards, the BLAS
 * convention); both strides must be nonzero and x, y must not overlap.  CPU: ?swap on host pointers.  GPU: cuBLAS /
 * hipBLAS swap on device pointers, enqueued on the handle's stream.  n <= 0 returns.
 */
template <typename T>
void swap(const DdlaHandle_t& handle, int n, T* x, int incx, T* y, int incy);

template <typename T>
void geru(const DdlaHandle_t& handle, int m, int n, const T& alpha,
          const T* x, int incx, const T* y, int incy, T* A, int lda);

/**
 * @brief Handle-driven conjugate rank-1 update: A := alpha * x * y^H + A.
 *
 * This is the routine LAPACK's xLARF uses to apply a Householder reflector
 * from the left:  A := A - tau * v * w^H.  The update touches the leading
 * m x n submatrix of A only.
 */
template <typename T>
void gerc(const DdlaHandle_t& handle, int m, int n, const T& alpha,
          const T* x, int incx, const T* y, int incy, T* A, int lda);

/**
 * @brief Handle-driven LU factorization with partial pivoting, A = P * L * U (LAPACK ?getrf).
 *
 * A is m x n column-major with lda >= max(1, m); on exit it holds L (unit lower triangular, diagonal not stored) and
 * U.  `ipiv` has min(m, n) entries: row i was interchanged with row ipiv[i] (1-based, LAPACK convention).  `info` is
 * 0 on success and k > 0 when U(k, k) is exactly zero (the factorization is complete, but U is singular); invalid
 * arguments throw instead of reporting a negative value.
 *
 * Every pointer lives where the backend does: host memory for a CPU handle, device memory for a GPU handle -- `ipiv`
 * and `info` included.  A GPU call is asynchronous on the handle's stream, so `info` is valid once the stream has been
 * synchronized.  m <= 0 or n <= 0 sets *info = 0 and returns.
 */
template <typename T>
void getrf(const DdlaHandle_t& handle, int m, int n, T* A, int lda, int* ipiv, int* info);

/**
 * @brief Handle-driven Cholesky factorization of a Hermitian (symmetric) positive-definite matrix (LAPACK ?potrf):
 * A = U^H * U for uplo = 'U', A = L * L^H for uplo = 'L'.
 *
 * A is n x n column-major with lda >= max(1, n). The `uplo` triangle defines A on entry and contains the factor on exit.
 * The opposite output triangle is unspecified: HIP/DTK may overwrite it. Leading-dimension padding is preserved.
 * See docs/hip-dtk.md for tested DTK versions. `info` is 0 on success and k > 0 when the leading minor is not positive definite.
 * Pointer placement, asynchrony and the n <= 0 case are as for getrf.
 */
template <typename T>
void potrf(const DdlaHandle_t& handle, char uplo, int n, T* A, int lda, int* info);

/**
 * @brief Batched Cholesky factorization over arrays of pointers:
 *        A[i] = U[i]^H * U[i] for uplo='U', A[i] = L[i] * L[i]^H for uplo='L'.
 *
 * Aarray, each matrix Aarray[i] (n x n, lda >= max(1, n)), and infoArray
 * live in handle memory (host on CPU handles; device on GPU handles).
 * Only the uplo triangle is read; the opposite triangle is unspecified.
 * Leading-dimension padding is preserved. batchCount == 0 or n == 0 sets
 * infoArray[0..batchCount-1] = 0 without failing.
 */
template <typename T>
void potrfBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[], int lda,
    int* infoArray,
    int batchCount);

/**
 * @brief Handle-driven row interchanges (LAPACK ?laswp): for i = k1..k2 (1-based), swap row i of the n-column
 * matrix A with row ipiv[k1 - 1 + (i - k1) * |incx|].
 *
 * Rows run k1..k2 for incx > 0 and k2..k1 for incx < 0, so incx = -1 undoes incx = 1 for the same pivots.  `ipiv`
 * (1-based row numbers, as ?getrf produces them) must hold at least k2 * |incx| entries; it lives with A (device memory
 * on a GPU handle).  lda >= max(1, k2).  n <= 0 or k1 > k2 returns.
 */
template <typename T>
void laswp(const DdlaHandle_t& handle, int n, T* A, int lda, int k1, int k2, const int* ipiv, int incx);

/**
 * @brief Handle-driven QR or QL factorization of one matrix (LAPACK ?geqrf / ?geqlf): A = Q * R for uplo = 'U',
 * A = Q * L for uplo = 'L'.
 *
 * A is m x n column-major with lda >= max(1, m); k = min(m, n) Householder reflectors H(i) = I - tau(i) v(i) v(i)^H are
 * produced and Q = H(1) ... H(k) (QR) or H(k) ... H(1) (QL).  The factors are stored exactly as LAPACK stores them.
 * 'U' (?geqrf): R is on and above the diagonal, v(i) has its unit entry at row i and lies below it.  'L' (?geqlf): L is
 * on and below the diagonal of the last k columns (the bottom n x n block for m >= n), v(i) has its unit entry at row
 * m - k + i of column n - k + i and lies above it; tau(i) belongs to that column.  `tau` has k entries.  For complex T
 * the diagonal of R / L is real.  The reflector scalars follow LAPACK ?larfg (beta = -sign(Re alpha) ||(alpha, x)||),
 * so tau = 0 and an untouched column when x = 0 and alpha is real.  One difference on the GPU: the vendor routine takes a
 * pivot alpha of exactly -0.0 as +0 (LAPACK takes it as negative), so for such a pivot beta has the opposite sign and the
 * reflectors after it differ from LAPACK's; the factorization is valid either way.
 *
 * Every pointer lives where the backend does: host memory for a CPU handle, device memory for a GPU handle.  A GPU call
 * is asynchronous on the handle's stream (the vendor scratch is allocated and freed stream-ordered).  The GPU
 * implementation has no ?geqlf to call: 'L' factors the row- and column-reversed copy J A J with the vendor geqrf.
 * m <= 0 or n <= 0 returns; invalid arguments (null handle, uplo other than 'U'/'u'/'L'/'l',
 * negative sizes, lda < max(1, m), null A or tau) throw.
 */
template <typename T>
void geqrf(const DdlaHandle_t& handle, char uplo, int m, int n, T* A, int lda, T* tau);

/**
 * @brief Local Householder LQ factorization, A = L * Q.
 *
 * A is column-major, lda>=max(1,m), and is overwritten in LAPACK GELQF
 * storage: L on/below the diagonal, row reflector tails above it.
 * tau contains k=min(m,n) compact scalars. A and tau both use backend memory.
 * For complex T, Q=H(k)^H...H(1)^H and stored vector tails are conjugated.
 * CPU uses native LAPACK; GPU uses the QR of A^H and retains its sign convention.
 * Empty factorizations access neither A nor tau. Padding is preserved.
 */
template <typename T>
void gelqf(const DdlaHandle_t& handle, int m, int n, T* A, int lda, T* tau);

/**
 * @brief Local Householder RQ factorization, A = R * Q.
 *
 * A and compact tau (min(m,n) entries) use backend memory. R is the upper
 * trapezoid with diagonal column n-m+i in row i. Row reflector tails precede
 * the diagonal in the final k=min(m,n) rows, in LAPACK GERQF storage.
 * Q=H(1)^H...H(k)^H; complex vector tails are conjugated.
 * CPU uses native LAPACK; GPU reuses QL of A^H. Padding and empty-call rules
 * follow gelqf.
 */
template <typename T>
void gerqf(const DdlaHandle_t& handle, int m, int n, T* A, int lda, T* tau);


/**
 * @brief Handle-driven triangular factor of a block reflector (LAPACK ?larft, STOREV = 'C'): the T of the compact-WY
 * form H = I - V T V^H of k Householder reflectors H(i) = I - tau(i) v(i) v(i)^H.
 *
 * V is n x k column-major with ldv >= max(1, n), tau holds k scalars, T is k x k with ldt >= k, and k <= n.
 * direct = 'F': H = H(1) H(2) ... H(k), T is upper triangular; v(i) has its unit entry at row i and lies below it, as
 * ?geqrf stores it.  direct = 'B': H = H(k) ... H(2) H(1), T is lower triangular; v(i) has its unit entry at row n - k + i
 * and lies above it, as ?geqlf stores it.  Only the strictly lower (F) / upper (B) trapezoid of V is read: the unit
 * entries and the zeros are implied, so the output of geqrf can be passed as it is (R / L stays in V's other triangle).
 * T(i,i) = tau(i).  T is written completely: LAPACK leaves the triangle T does not own alone, here it is zeroed, so T
 * can be shipped or transposed as a block; the rows of a padded T (ldt > k) are not touched.  Only storev = 'C'
 * (columnwise, the geqrf layout) is supported.  V is not modified (the CPU LAPACK may touch its unit entries while it
 * runs and restores them).
 *
 * Every pointer lives where the backend does: host memory for a CPU handle, device memory for a GPU handle, tau
 * included.  The CPU handle path calls LAPACK ?larft.  The GPU one needs no vendor routine (cuSOLVER has
 * cusolverDnXlarft only from CUDA 12.4, hipSOLVER none): it forms V^H V with herk on an explicit unit-triangular head /
 * tail of V and runs the column recurrence of T in one small kernel, asynchronously on the handle's stream (a k x k
 * scratch pair is allocated and freed stream-ordered).  k <= 0 returns; invalid arguments (null handle, direct other than 'F'/'B', storev other than 'C', negative sizes, k > n, ldv < max(1, n), ldt < k, null
 * V / tau / T) throw.
 */
template <typename T>
void larft(const DdlaHandle_t& handle, char direct, char storev, int n, int k, T* V, int ldv, const T* tau, T* Tmat,
           int ldt);

// Interfaces for the registered reflector and mixed-domain operations.
/**
 * @brief Distributed mixed-domain product, real A and complex B/C.
 *
 * Same descriptor, transpose, backend and collective contract as pgemm above.
 * Alpha and beta are complex. The real operand remains real during panel
 * communication; local products use the mixed-domain gemm overload. 'C' on
 * the real operand means transpose. AB, AC and BC schedules are supported.
 * alpha=0 or k=0 does not read A/B; beta=0 does not read the previous C.
 * Null local storage is allowed when that rank owns no active entries.
 */
template <typename R>
void pgemm(const DdlaHandle_t& handle, char transa, char transb,
           int m, int n, int k, const std::complex<R>& alpha,
           const R* A, const int* descA,
           const std::complex<R>* B, const int* descB,
           const std::complex<R>& beta, std::complex<R>* C, const int* descC);

/** @brief Distributed mixed-domain product, complex A/C and real B.
 *  Shares the contract of the real-by-complex overload above.
 */
template <typename R>
void pgemm(const DdlaHandle_t& handle, char transa, char transb,
           int m, int n, int k, const std::complex<R>& alpha,
           const std::complex<R>* A, const int* descA,
           const R* B, const int* descB,
           const std::complex<R>& beta, std::complex<R>* C, const int* descC);

/**
 * @brief Reduce a full distributed Hermitian matrix to band form.
 * A has square source-zero blocks. nbw divides the block size. Both triangles
 * of A are workspace; upper band entries and implicit-unit reflector tails
 * remain in A. tmat is backend storage replicated across ranks, with
 * ((n-1)/nbw) slots of nbw-by-nbw compact reflector factors (zero for n=0).
 * Supports all four scalar types and owns its internal workspace.
 */
template <typename T>
void phe2hb(const DdlaHandle_t& handle, int n, T* A, const int* descA,
            int nbw, T* tmat, int& info);

/**
 * @brief Apply the full-to-band transform produced by phe2hb to distributed Z.
 * trans='N' applies Q; 'C' applies Q^H and maps band eigenvectors back to the
 * original matrix. 'T' is accepted as an alias of 'C', including complex types.
 * A and tmat are read-only backend storage from phe2hb. Z's leading n-by-n
 * region is overwritten and must be disjoint from the factors. Its row block
 * size and source match A; its column distribution may differ. A has square
 * source-zero blocks and nbw divides its block size. Parent data and padding
 * outside the active region are preserved. No panels means identity.
 * GPU execution combines adjacent panel pairs in bounded device workspace.
 * The operation owns internal workspace; info is zero on success.
 * Argument checks are local; callers provide consistent arguments on all ranks.
 */
template <typename T>
void punmtr_he2hb(
    const DdlaHandle_t& handle,
    char trans,
    int n, int nbw,
    const T* A, const int* descA,
    const T* tmat,
    T* Z, const int* descZ,
    int& info
);

/**
 * @brief Complete a local Hermitian matrix in place from uplo='U' or 'L'.
 * Only the selected triangle of the leading n-by-n column-major block is read.
 * The opposite triangle is filled with its conjugate transpose and the diagonal
 * is made real. Other columns and lda padding are preserved. CPU uses host
 * storage; GPU uses backend storage and queues work on the handle stream.
 * No workspace or communication. n=0 permits null A and ignores lda.
 */
template <typename T>
void herm_complete(const DdlaHandle_t& handle, char uplo, int n, T* A, int lda);

/**
 * @brief Complete a local symmetric matrix in place from uplo='U' or 'L'.
 * Same layout and ordering as herm_complete; copies without conjugation and
 * preserves the diagonal, including its imaginary part for complex types.
 */
template <typename T>
void syrm_complete(const DdlaHandle_t& handle, char uplo, int n, T* A, int lda);

/**
 * @brief Batched Hermitian completion from uplo='U' or 'L' over pointer arrays.
 *
 * For each i in [0, batchCount), completes Aarray[i] in place using conjugate
 * reflection across the diagonal and zeros complex imaginary diagonal parts
 * (identical to syrmBatched for real scalar types). Only the leading n x n
 * region is modified; padding outside [0, n) is preserved. Pointer arrays
 * and matrices reside in handle memory.
 */
template <typename T>
void hermBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[], int lda,
    int batchCount);

/**
 * @brief Batched symmetric completion from uplo='U' or 'L' over pointer arrays.
 *
 * Copies the stored triangle of each Aarray[i] across the diagonal without
 * conjugation and leaves diagonal entries intact (including complex values).
 */
template <typename T>
void syrmBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[], int lda,
    int batchCount);

/**
 * @brief Complete a distributed symmetric matrix from uplo='U' or 'L'.
 * Copies the stored triangle of the leading n-by-n block across the diagonal
 * without conjugation; the diagonal is unchanged, including complex values.
 * A remains block-cyclic and padding/parent data are preserved. Blocks must
 * be square with RSRC=CSRC=0. All ranks participate, including empty ranks.
 * Owns rank-local workspace with the same distribution bounds as pherm_complete.
 */
template <typename T>
void psyrm_complete(const DdlaHandle_t& handle, char uplo, int n, T* A, const int* descA);

/**
 * @brief Complete a distributed Hermitian matrix from uplo='U' or 'L'.
 * Same distribution contract as psyrm_complete; conjugates the copied entries
 * and makes the diagonal real. The unselected triangle is never read.
 */
template <typename T>
void pherm_complete(
    const DdlaHandle_t& handle,
    char uplo, int n,
    T* A, const int* descA
);

/**
 * @brief Reduce the leading n-by-n Hermitian matrix to real tridiagonal form.
 *
 * Only uplo='U'/'L' is referenced and overwritten; the opposite triangle and
 * parent/padding entries are preserved. Blocks must be square with source
 * coordinates zero. d[n] and e[n-1] are replicated HOST outputs; tau[n-1]
 * is replicated backend memory. A and tau use the handle's backend memory.
 * n=0 permits null data; n=1 does not reference e/tau. info=0 on success;
 * invalid arguments and non-finite reductions throw collectively.
 *
 * Native LibDDLA reflector storage: for j=1..n-1 (zero-based A), v_j has
 * support [0,j), unit entry j-1, and zeros thereafter. Upper storage holds
 * v_j[0:j-1) in A(0:j-1,j); lower storage holds their conjugates in
 * A(j,0:j-1). Let H_j=I-tau[j-1]*v_j*v_j^H and Q=(H_1*...*H_{n-1})^H;
 * Q^H*A_original*Q has diagonal d and off-diagonal e. Use the stored-reflector
 * punmtr overload to apply Q. This is a handle-first LibDDLA interface;
 * tau distribution/conjugation and lower reflector storage differ from
 * ScaLAPACK's Fortran P?HETRD representation. Outputs must be disjoint.
 */
template <typename T>
void phetrd(const DdlaHandle_t& handle, char uplo, int n, T* A, const int* descA,
    typename real_type<T>::type* d, typename real_type<T>::type* e, T* tau, int& info);

/**
 * @brief Apply Q from phetrd's stored reflectors to distributed C.
 *
 * side L/R applies op(Q) on the left/right of C's leading m-by-n region.
 * Q's order is m for L and n for R; trans N/C applies Q/Q^H (real T is
 * accepted). uplo selects phetrd's native reflector storage in A, described
 * above. A/tau are read-only backend memory; C must be disjoint from them.
 * A has square source-zero blocks. C's applied row/column block size and
 * source match A; its other distribution may differ. The unused triangle of
 * A and C's parent/padding entries are untouched. All ranks participate.
 * Globally empty C or an order below two references no data pointers.
 * The existing explicit (V,T) overload remains available for prepared blocks.
 */
template <typename T>
void punmtr(const DdlaHandle_t& handle, char side, char uplo, char trans, int m, int n,
    const T* A, const int* descA, const T* tau, T* C, const int* descC);

/**
 * @brief Apply a prepared block H = I - V Tmat V^H to distributed C.
 *
 * side='L': C := op(H) C; side='R': C := C op(H), on C's leading m-by-n
 * region. trans='N' applies H and 'C' its adjoint; real types also accept 'T'.
 * This is LibDDLA's explicit (V,T) block interface, rather than a stored-A/tau
 * interface. uplo selects the upper/lower triangle of the k-by-k Tmat; its
 * other triangle is never read. Tmat is replicated across the process grid.
 *
 * V holds k explicit columns (including unit entries and zeros). For 'L' its
 * local rows match C's first m rows and it is replicated across process
 * columns. For 'R' its local rows match C's first n columns and it is replicated
 * across process rows. ldv >= max(1, local V rows), ldt >= max(1,k).
 * V and Tmat are read-only; active C must be disjoint from both. Descriptor
 * parent data and leading-dimension padding outside active C are preserved.
 * All pointers use backend memory. Empty m/n/k touches no data and permits
 * null V/Tmat/C. Checks and workspace allocation are collective; GPU execution
 * is stream ordered. Internal callers reuse the no-check, allocation-free run.
 */
template <typename T>
void punmtr(const DdlaHandle_t& handle, char side, char uplo, char trans,
    int m, int n, int k, const T* V, int ldv, const T* Tmat, int ldt,
    T* C, const int* descC);

/**
 * @brief Single-process complex-by-real GEMM:
 * C := alpha * op(A) * op(B) + beta * C.
 *
 * Mirror of the real-by-complex form above: A/C and alpha/beta have type
 * std::complex<R>, B is real. Flags accept N/T/C (case insensitive); C on
 * real B is T, while C on complex A conjugates. Leading dimensions are in
 * elements of each matrix's own type; the remaining contract (overlap,
 * pointers, null/zero/alpha-zero semantics, exceptions) matches the
 * real-by-complex form. The CPU arm shares its internally-threaded packed
 * GEMM engine with the operand roles swapped; the GPU arm packs
 * [Re op(A); Im op(A)] into one real matrix and drives a single real GEMM
 * per column panel.
 */
template <typename R>
void gemm(
    const DdlaHandle_t& handle,
    char transa, char transb,
    int m, int n, int k,
    const std::complex<R>& alpha,
    const std::complex<R>* A, int lda,
    const R* B, int ldb,
    const std::complex<R>& beta,
    std::complex<R>* C, int ldc);

/**
 * @brief Local symmetric tridiagonal eigensolver (all four scalar output types).
 *
 * compz='N' computes eigenvalues only; 'I' also writes tridiagonal eigenvectors;
 * 'V' replaces the input orthogonal/unitary Z with Z times those eigenvectors.
 * D (n), E (max(0,n-1)) and info are HOST storage on both backends. On success,
 * D contains ascending eigenvalues; E is destroyed. Z is column-major in the
 * handle's backend memory, ldz >= max(1,n); padding is preserved. Z/ldz are
 * ignored for 'N'; n=0 permits null arrays. All active arrays must be disjoint.
 *
 * CPU uses LAPACK S/D/C/ZSTEDC. GPU uses host LAPACK leaves/secular roots and
 * device vector updates; values-only uses host LAPACK. The call completes
 * before return, owns its workspace and performs no MPI communication. Different
 * ranks may solve different local problems. Initialize a GPU handle with ddlaSet
 * first, as for other local BLAS operations. info is LAPACK's status on CPU and
 * for values-only, zero on GPU-vector success; a GPU D&C numerical failure sets
 * info=1 and throws. Invalid arguments and runtime failures throw.
 */
template<typename T>
void stedc(const DdlaHandle_t& handle, char compz, int n,
           typename real_type<T>::type* d, typename real_type<T>::type* e,
           T* Z, int ldz, int& info);

/**
 * @brief Diagonalize a replicated real symmetric tridiagonal matrix collectively.
 * @tparam T float or double. d, e and w are host vectors on every rank.
 * @param jobz 'N': eigenvalues only; 'V': eigenvalues and row-distributed vectors.
 * @param diag_in Length n diagonal, destroyed on exit.
 * @param e_in Length max(0,n-1) off-diagonal, destroyed on exit.
 * @param w Length n eigenvalues in ascending order, replicated on every rank.
 * @param z This rank's contiguous rows of all n eigenvector columns, column-major
 * in backend memory. For communicator rank q among P ranks, rows start at
 * q*(n/P)+min(q,n%P), with n/P+(q<n%P) rows. Column j corresponds to w[j].
 * May be null on ranks owning no rows. Ignored for 'N'.
 * @param nblk Positive distribution block size. Contiguous block-aligned local
 * subproblems are balanced across ranks; oversized blocks use equal row cuts.
 * @param ldz Local leading dimension, at least max(1, local row count) for 'V'.
 * Padding and storage beyond the first n columns are preserved. Ignored for 'N'.
 * @param info Zero on success. Invalid arguments or numerical failure throw.
 * All ranks participate, including ranks without rows. Eigenvectors remain
 * row-distributed throughout the divide-and-conquer tree and on return.
 * There is no descriptor-output overload or implicit 2D redistribution.
 */
template <typename T>
void pstedc(
    const DdlaHandle_t& handle,
    char jobz, int n, int nblk,
    typename real_type<T>::type* diag_in,
    typename real_type<T>::type* e_in,
    typename real_type<T>::type* w,
    typename real_type<T>::type* z, int ldz,
    int& info
);

/**
 * @brief Single-process symmetric eigensolver (float or double).
 *
 * jobz='N' returns eigenvalues; 'V' also overwrites A with eigenvectors.
 * Reads only uplo='U'/'L', destroys the active n-by-n block, and preserves
 * leading-dimension padding. A, w (ascending), and info are all in the handle's
 * backend memory, including device memory for GPU calls. No MPI communication.
 * info is zero on success, negative for a vendor argument error and positive
 * for nonconvergence. GPU work is ordered on the handle stream; synchronize
 * before consuming results on the host. n=0 only sets info to zero.
 */
template <typename T>
void syevd(const DdlaHandle_t& handle, char jobz, char uplo, int n,
           T* A, int lda, T* w, int* info);

/**
 * @brief Single-process Hermitian eigensolver (complex float or double).
 *
 * Same storage, job, triangle and info conventions as syevd; w has the real
 * component type. The imaginary diagonal is ignored. Eigenvectors replace A.
 */
template <typename T>
void heevd(const DdlaHandle_t& handle, char jobz, char uplo, int n,
           T* A, int lda, typename real_type<T>::type* w, int* info);

/**
 * @brief Local generalized Hermitian-definite solve A X = B X diag(w).
 *
 * B must be positive definite. UPLO selects the stored triangle of A/B;
 * A is destroyed (replaced by B-orthonormal eigenvectors for jobz='V'),
 * and B is replaced by its Cholesky factor. A/B must not overlap.
 * w and info live in the handle's backend, as for heevd/syevd. Parent
 * columns and leading-dimension padding are preserved. No MPI collective.
 * info=0 succeeds; 1..n denotes eigensolver failure; n+i means B's
 * leading minor i is not positive definite. Only A X = B X Lambda is supported.
 */
template<typename T>
void hegvd(const DdlaHandle_t& handle, char jobz, char uplo, int n,
           T* A, int lda, T* B, int ldb, typename real_type<T>::type* w, int* info);
// Real symmetric-definite counterpart (float/double).
template<typename T>
void sygvd(const DdlaHandle_t& handle, char jobz, char uplo, int n,
           T* A, int lda, T* B, int ldb, T* w, int* info);

/**
 * @brief Batched real symmetric eigensolver over pointer arrays (float/double).
 *
 * For each i in [0, batchCount), solves A[i] Z[i] = Z[i] diag(W[i]) in the
 * ascending eigenvalue order. All n eigenvalues are stored in Warray[i][0..n-1].
 * Only the `uplo` triangle of each Aarray[i] is read; Aarray[i] is destroyed
 * on exit. When jobz == 'V' and nev > 0, the leading n x nev columns of
 * Zarray[i] receive orthonormal eigenvectors; Zarray may alias Aarray (with
 * ldz == lda), and separate Zarray leaves rows [n, ldz) and columns >= nev
 * untouched. Pointer arrays, matrices, Warray[i] and infoArray live in the
 * handle's memory domain. On GPU handles, `DDLA_EVD_ALGO` selects the solver
 * route (`auto` by default, or `1stage`, `2stage`, `loop`); `sygvdBatched`,
 * `heevdBatched`, and `hegvdBatched` share the same selector.
 */
template <typename T>
void syevdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount);

/**
 * @brief Batched complex Hermitian eigensolver over pointer arrays.
 *
 * Same storage, nev, Zarray aliasing, Warray, infoArray and pointer-placement
 * contract as syevdBatched; Warray[i] holds elements of typename real_type<T>::type.
 */
template <typename T>
void heevdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount);

/**
 * @brief Batched generalized real symmetric-definite eigensolver:
 *        A[i] X[i] = B[i] X[i] diag(W[i]) for positive-definite B[i].
 *
 * Only the `uplo` triangles of A[i] and B[i] are read. B[i] is overwritten by
 * its Cholesky factor; if B[i] is not positive definite at leading minor k,
 * infoArray[i] = n + k and A[i], W[i] (and separate Z[i]) remain unchanged.
 * All n eigenvalues are written to Warray[i]; when jobz == 'V' and nev > 0,
 * B-orthonormal eigenvectors for the lowest nev eigenvalues are written to
 * Zarray[i] (Zarray may alias Aarray when ldz == lda).
 */
template <typename T>
void sygvdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    T* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount);

/**
 * @brief Batched generalized complex Hermitian-definite eigensolver over pointer arrays.
 *
 * Complex counterpart of sygvdBatched with real eigenvalue pointers Warray[i].
 */
template <typename T>
void hegvdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount);

/**
 * @brief Distributed type-1 Hermitian/symmetric reduction using a fixed factor.
 *
 * factorB is a caller-owned triangular factor, such as the result of ppotrf.
 * For UPLO='L', B=L L^H and A becomes L^-1 A L^-H. For UPLO='U',
 * B=U^H U and A becomes U^-H A U^-1. Only the selected input triangles
 * are read. The complete leading n-by-n A is written with real complex
 * diagonals; factorB, its unused triangle, and all parent/padding entries
 * remain unchanged. A and factorB must have disjoint active spans.
 *
 * A/factorB need matching square source-zero descriptor blocks and extents
 * covering n-by-n. The caller supplies a valid factor with nonzero diagonal;
 * this operation neither factors B nor tests positive definiteness. It
 * supports only this type-1 congruence. Workspace is managed internally;
 * matrix-sized intermediates remain distributed, with bounded block storage
 * and descriptor-rounding overhead. n=0 accesses no matrix entries.
 * Invalid arguments or rank-inconsistent metadata throw collectively.
 */
template<typename T>
void phegst(const DdlaHandle_t& handle, char uplo, int n,
            T* A, const int* descA, const T* factorB, const int* descB);

/**
 * @brief Distributed generalized Hermitian-definite solve A Z = B Z diag(w).
 *
 * Returns all n ascending host eigenvalues and, for V, the lowest nev
 * B-orthonormal eigenvectors. 0<=nev<=n; nev=0 ignores Z/descZ.
 * A/B need matching square source-zero blocks; Z follows pheevd's output
 * restrictions and covers n-by-nev. Only UPLO of A/B is read. A is destroyed;
 * B is overwritten by its Cholesky factor. A and Z may alias; B must be
 * disjoint from A and active Z. Outside the leading active blocks is preserved.
 * Every matrix-sized intermediate stays distributed; no root gather.
 * info is a host reference; n+i reports B's non-positive leading minor i.
 * Backend, arguments and rank-inconsistent metadata errors throw collectively.
 */
template<typename T>
void phegvd(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
            T* A, const int* descA, T* B, const int* descB,
            typename real_type<T>::type* w, T* Z, const int* descZ, int& info);

/**
 * @brief Opt-in Chebyshev-filtered partial Hermitian eigensolver.
 *
 * Returns nev ascending Ritz values in HOST w[0:nev] on every rank and the
 * corresponding leading n-by-nev block of distributed Z. Unlike pheevd,
 * w has length nev, not n; nev=0 performs no matrix-data operations and ignores
 * Z/descZ. The explicit controls have no defaults. This method is never
 * selected automatically by pheevd or DDLA_EIGEN_METHOD.
 *
 * q=nev+nex must satisfy 0<=nev<=n and 0<=nex<=n-nev. A needs square
 * source-zero descriptor blocks and an n-by-n leading extent; Z needs n rows
 * and nev columns, with any valid descriptor distribution. Only UPLO of A is
 * read; imaginary complex diagonals and the other triangle are ignored.
 * A is mutable/destroyed by binary scaling and full Hermitian completion.
 * Outside active blocks, parent regions and LLD padding are preserved.
 * A and Z may alias: warm Z is copied before any A write, and final Z is
 * written after the final A application. Host w and active Z must be disjoint.
 * warm_start=true reads the first nev columns of Z; false never reads Z.
 * Extra directions and small perturbations of every warm column are random.
 *
 * Uses fixed-degree filtering, distributed QR/Rayleigh-Ritz and internally
 * managed workspace. All matrix-sized storage stays distributed, subject to
 * descriptor/block rounding and linear panel overhead when q is below the
 * process count. Adequate randomized overlap with the wanted invariant
 * subspace is assumed. The normwise residual test does not independently
 * certify that no lower eigenvalue was missed.
 *
 * tolerance must be finite and positive, max_iterations>=0 and degree>=1.
 * Success tests ||Ax-lambda*x||_2 / ((||A||_inf+|lambda|)*||x||_2) <= tolerance
 * using the returned, rounded eigenvalue; the zero/zero residual is zero.
 * iterations counts completed filter/Ritz sweeps. converged counts requested
 * pairs satisfying that criterion, not a locked prefix. info=0 means all
 * requested pairs passed; info=1 returns the available Ritz approximations
 * at the iteration limit. Other positive codes: 2 rank/numerical breakdown,
 * 3 nonfinite stored input or warm vectors, 4 irreversible binary scaling,
 * 5 projected eigensolve failure, 6 eigenvalues unrepresentable at tolerance.
 * A/Z outputs are not promised for codes 2--5; scaling/nonfinite checks precede
 * A mutation. Argument/backend/rank-inconsistent metadata errors throw
 * collectively. The handle selects CPU or GPU; no backend template is public.
 */
template <typename T>
void pheevd_chebyshev(const DdlaHandle_t& handle, char uplo, int n, int nev, int nex,
    T* A, const int* descA, typename real_type<T>::type* w, T* Z, const int* descZ,
    double tolerance, int max_iterations, int degree, bool warm_start,
    int& iterations, int& converged, int& info);

// Hermitian eigensolver interfaces; shared by CPU and GPU backends.
// The eigensolvers below follow ELPA: return all n ascending eigenvalues and
// the eigenvectors for the lowest nev eigenvalues (0 <= nev <= n). For V,
// descZ needs at least n rows and nev columns. Only that leading block is
// written; larger parent columns and leading-dimension padding are preserved,
// except where Z overlaps A, whose active n-by-n block is destroyed.
// nev=0 is eigenvalues-only and ignores Z/descZ. For N, nev is validated but
// no eigenvectors are returned. nev is required; use nev=n for all vectors.
// The reductions and tridiagonal D&C still compute the full spectrum; only
// redistribution and back-transforms are restricted to the requested vectors.

template <typename T>
struct hb2st_rot {
    int j0;
    typename real_type<T>::type c;
    T s;
};

/**
 * @brief Distributed Hermitian eigensolver with runtime method selection.
 *
 * When DDLA_EIGEN_METHOD is unset, empty or auto, single-rank GPU calls use
 * the local vendor solver. Single-rank CPU calls keep the local solver for
 * partial vectors and orders below 512. Full-vector CPU problems from order
 * 512 can use the existing one-/two-stage methods; real problems below 4096
 * retain the local fallback when the one-stage profile is ineligible.
 * Complex eigenvalues-only CPU calls use two-stage from order 2048.
 * Multiple ranks choose one-stage or two-stage from scalar type, order, job,
 * block/grid layout, cached host budget, shared-node topology and GPU support.
 * Eligible multi-rank CPU grids on one node use one-stage for full vectors
 * below order 2048. Additional one-stage profiles cover 30-core Hygon CPUs
 * and selected CUDA/HIP devices. See the README for sizes and layouts.
 * Nonempty two-stage tuning options (e.g. DDLA_EIG_NBW) select two-stage in auto mode.
 * DDLA_EIGEN_METHOD=one_stage or two_stage forces that explicit method.
 * The selector is read on every call and must agree across the process grid.
 * Invalid values or inconsistent selections throw collectively before either
 * algorithm starts. The explicit method entries ignore this variable.
 * Both methods read only UPLO, destroy A, and keep A/Z distributed; w is a
 * host array on every rank. See the explicit entries for method requirements.
 */


template <typename T>
void pheevd(
    const DdlaHandle_t& handle,
    char jobz, char uplo, int n, int nev,
    T* A, const int* descA,
    typename real_type<T>::type* w,
    T* Z, const int* descZ,
    int& info
);

/**
 * @brief Two-stage Hermitian eigensolver: full to band to tridiagonal.
 *
 * Same arguments as pheevd. Ignores DDLA_EIGEN_METHOD. All dense matrices
 * remain distributed; the requested band width is reduced on multiple ranks
 * when needed to bound per-rank storage. Reads only UPLO and destroys A.
 * Automatic Givens/Householder and band selection retains conservative
 * fallbacks outside measured profiles. On one CUDA SM70 node using NCCL, eight ranks
 * in a row-major 2x4 grid, one host worker/rank and block64, full-vector double solves
 * from4096 use Householder/band64; complex-double defaults from16384.
 * Stage2 uses CPU below16384 and GPU from16384. DDLA_EIG_NBW is respected;
 * explicit band64 also permits complex-double from8192, while explicit band16
 * selects Householder only for double from32768. Other widths retain Givens.
 * Eigenvalues-only, other devices/grids/thread budgets and float types retain
 * their existing GPU policy. CPU band selection prefers the largest block-size
 * divisor in [32,64], then the smallest in (64,128], then the largest in
 * [16,32); smaller blocks keep their own width. The distributed storage limit
 * can reduce that width. Automatic CPU Householder chasing requires order
 * at least 2048, a band of at least 16 dividing the block size, one shared-memory
 * node, at most 128 ranks and 64 host workers per rank, and either eigenvalues
 * only or all eigenvectors. Explicit engine and legacy chase settings take
 * precedence. Both algorithms keep quadratic storage distributed.
 */


template <typename T>
void pheevd_two_stage(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, int& info);


/**
 * @brief Direct one-stage Hermitian eigensolver using Householder tridiagonalization.
 *
 * Reads the input triangle selected by UPLO. The reduction usually uses both
 * halves of A as workspace. Tuned Hygon CPU layouts update the stored triangle.
 * Callers must treat both triangles of A as destroyed. The
 * padding outside the active leading block remains unchanged unless it
 * overlaps Z.
 * w is a host array on every rank; Z remains distributed in descZ. Supports
 * N/V, U/L and all four scalar types. Requires square,
 * source-zero blocks for A and matching output row distribution. The direct
 * reduction buffers 32 rank-two updates; eigenvectors use blocked compact WY.
 * This explicit entry ignores DDLA_EIGEN_METHOD.
 *
 * On affected CUDA/cuBLAS versions, large direct reductions temporarily
 * disable the default process-wide cuBLASLt heuristic cache. An explicit
 * CUBLASLT_HEURISTICS_CACHE_CAPACITY setting is respected. Capacity is
 * restored on return; discarded cache entries are not restored. Coordinate
 * concurrent changes to this vendor process-wide setting.
 */


template <typename T>
void pheevd_one_stage(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, int& info);

/**
 * @brief Find the nev eigenvalues nearest a real target and optionally their vectors.
 *
 * Collective standard symmetric/Hermitian problem. All ranks supply the same
 * finite target and 0 <= nev <= n. On success info is zero and w holds only
 * nev ascending eigenvalues on each host. Equal computed distances prefer the
 * smaller eigenvalue. JOBZ='V' writes the corresponding n by nev distributed
 * columns of Z. JOBZ='N' ignores Z and descZ. For nev=0 no data is accessed.
 * Use pheevd_one_stage's A/Z descriptor and overwrite rules. Keep w disjoint
 * from A and Z. Invalid arguments and numerical failures throw collectively.
 *
 * Uses distributed one-stage reduction, host tridiagonal bisection and, for
 * vectors, selected inverse iteration and distributed back-transformation.
 * Ignores DDLA_EIGEN_METHOD and DDLA_EIG_TRIDIAGONAL.
 */
template <typename T>
void pheevd_target(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    typename real_type<T>::type target, T* A, const int* descA,
    typename real_type<T>::type* w, T* Z, const int* descZ, int& info);

/**
 * @brief Thick-restarted Hermitian Krylov-Schur for a few distributed eigenpairs.
 *
 * which is "LA" (largest algebraic), "SA" (smallest algebraic), "LM"
 * (largest magnitude), or "TM" (nearest to target by shift-and-invert).
 * Only TM factors a shifted matrix. It uses pivoted distributed LU and
 * reuses the factors. A singular shift returns info=4. Use pheevd_target
 * when the shift may coincide with an eigenvalue.
 *
 * For nev>0 require nev < ncv <= n, or nev=ncv=n for a full space.
 * ncv is the maximum basis dimension. max_iterations >= 1 counts complete
 * expansion/projection cycles. tolerance must be positive and finite.
 * Optional host counters report completed cycles and converged pairs.
 * On info=0 or 1, w holds nev ascending values on every host, with matching
 * columns in the leading n-by-nev block of Z. The residual test uses
 * ||Ax-wx||_2 <= tolerance (||A||_inf + |w|) ||x||_2 on the original problem.
 * Selection assumes adequate starting overlap. A small residual alone does
 * not certify the global spectral index. Equal selection scores favor the
 * lower algebraic value. nev=0 ignores matrix data and outputs.
 *
 * Read UPLO of A with square source-zero blocks. A is destroyed by scaling
 * and Hermitian completion. Z may use any valid 2D block-cyclic layout.
 * A, w and Z must be disjoint. Invalid arguments throw collectively.
 * info=0 means convergence, 1 iteration limit, 2 numerical breakdown,
 * 3 nonfinite input, 4 singular shift, 5 projected solve failure, 6 scaling
 * or representability failure. Only 0 and 1 promise eigenpair outputs.
 */
template <typename T>
void pheevd_krylov(const DdlaHandle_t& handle, char uplo, int n, int nev,
    const char* which, int ncv, T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, double tolerance, int max_iterations, int& info,
    typename real_type<T>::type target = 0, int* iterations = nullptr, int* converged = nullptr);

/**
 * @brief Hermitian eigensolvers that access only the UPLO triangle of A.
 *
 * Use 'U' for the upper triangle or 'L' for the lower triangle in ordinary
 * 2D block-cyclic storage. The other triangle and the padding of A are
 * preserved. The selected triangle may be overwritten. JOBZ, NEV, descriptors,
 * host eigenvalues w and distributed eigenvectors Z follow pheevd. The local
 * storage for A, w and active Z must be disjoint. JOBZ='N' or NEV=0 ignores Z.
 *
 * pheevd_uplo follows DDLA_EIGEN_METHOD and the ordinary automatic selector.
 * The explicit one-stage entry reduces the stored triangle directly. The
 * two-stage entry copies the stored triangle to a compact distributed work
 * matrix so that the band reduction can use both halves of that workspace.
 */
template <typename T>
void pheevd_uplo(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, int& info);

template <typename T>
void pheevd_one_stage_uplo(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, int& info);

template <typename T>
void pheevd_two_stage_uplo(const DdlaHandle_t& handle, char jobz, char uplo, int n, int nev,
    T* A, const int* descA, typename real_type<T>::type* w,
    T* Z, const int* descZ, int& info);

/**
 * @brief Single-process general matrix product updating one output triangle.
 *
 * Compute uplo='U' or 'L' of C := alpha*op(A)*op(B) + beta*C.
 * op(A) is n-by-k and op(B) is k-by-n. A and B are general matrices;
 * no symmetry or Hermitian structure is assumed. The opposite triangle and
 * padding are untouched. C uses ordinary column-major, not packed, storage.
 *
 * Matrices reside in the handle's backend memory. lda/ldb/ldc are column
 * strides in elements, with conventional BLAS minimum leading dimensions.
 * C must not overlap A/B. No rank communication is performed. Products
 * use batched GEMM with temporary diagonal blocks and pointer tables;
 * private workspace-size/run components allow callers to reuse that memory.
 * GPU work is ordered on the handle's stream without extra synchronization.
 *
 * beta=0 reads no old C; alpha=0 or k=0 reads no A/B. n=0 and
 * alpha=0,beta=1 are no-ops. Complex alpha, beta and diagonal entries are
 * unrestricted. Flags are case-insensitive; transa/transb are N/T/C.
 * The four standard real/complex scalar types are supported.
 */
template <typename T>
void gemmt(const DdlaHandle_t& handle, char uplo,
    char transa, char transb, int n, int k,
    const T& alpha, const T* A, int lda, const T* B, int ldb,
    const T& beta, T* C, int ldc);
/** @brief Mixed real/complex product with matching float/double precision.
 * Flags, storage and zero coefficients follow the same-type operation.
 * Alpha, beta and C are complex. A real structured input is symmetric;
 * a complex Hermitian input ignores its imaginary diagonal.
 */
template <typename R>
void gemmt(const DdlaHandle_t& handle, char uplo, char transa, char transb, int n, int k,
    const std::complex<R>& alpha, const R* A, int lda,
    const std::complex<R>* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);
template <typename R>
void gemmt(const DdlaHandle_t& handle, char uplo, char transa, char transb, int n, int k,
    const std::complex<R>& alpha, const std::complex<R>* A, int lda,
    const R* B, int ldb, const std::complex<R>& beta,
    std::complex<R>* C, int ldc);


/**
 * @brief Distributed C := alpha*op(A)*op(B) + beta*C, aligned with trtrm.
 *
 * uplo_a/uplo_b name the stored triangles; transa/transb are N/T/C and flip
 * the effective triangle for T/C. C conjugates complex entries and equals T
 * for real types. Flags are case insensitive. Matching effective triangles
 * update only that triangle of C, preserving the opposite half; mixed
 * effective triangles update all of C. Diagonals are explicit (non-unit).
 *
 * All descriptors use matching square blocks and source coordinates. Larger
 * descriptors and padded leading dimensions are supported; only the leading
 * n-by-n region participates. C must not overlap either active input. With
 * alpha=0, A/B are not referenced and may be null; beta=0 does not read old C.
 * n=0 or alpha=0,beta=1 is a no-op. Empty ranks may pass null local buffers.
 * All grid ranks must participate with matching global operation arguments.
 *
 * A single rank uses local trtrm. For multi-rank NN products the CPU uses
 * a batched triangular sweep. GPUs broadcast contiguous, masked panels and
 * use rectangular GEMMs with triangular stores on matching diagonal tiles.
 * Transposed operands use pgeadd to redistribute bounded panels without
 * replicating full matrices.
 */
template <typename T>
void ptrtrm(const DdlaHandle_t& handle, char uplo_a, char transa, char uplo_b, char transb,
    int n, const T& alpha, const T* A, const int* descA, const T* B, const int* descB,
    const T& beta, T* C, const int* descC);

/** LDL factorization/solve family. Pivoted variants use LAPACK Bunch-Kaufman
 * storage and 1-based host IPIV (replicated length n for distributed calls).
 * _nopiv uses only 1x1 pivots and info>0 reports a zero pivot. Both triangles
 * are supported, only the selected triangle is read/written. SY is transpose
 * symmetric, HE is Hermitian (real HE agrees with SY). Solve overwrites B.
 * info is host memory. Local hetrf<GPU, std::complex<double>> and all four
 * scalar types of hetrf_nopiv<GPU>, phetrf<GPU>, phetrf_nopiv<GPU>, phetrs<GPU>
 * and phetrs_nopiv<GPU> keep matrix arithmetic on the GPU. CPU and GPU HE
 * distributed calls keep quadratic matrix storage 2D block-cyclic.
 * DDLA_LDLT_PANEL=gather (default) caches at most 64 columns on rank 0 and
 * uses one extra distributed n-by-n matrix for pivoted phetrf. Setting it to
 * inplace updates only the caller's selected triangle without that matrix.
 * Both modes replicate bounded-width panel vectors, not a full dense matrix.
 * No-pivot phetrf always updates the selected triangle in place.
 * HE distributed solves compose permutations, unit triangular solves and
 * block-diagonal scaling. Const input factors are copied to distributed
 * storage only when pivot conversion or descriptor normalization requires it;
 * RHS temporaries are also distributed. IPIV and INFO remain host data.
 * Distributed SY and HE use the same block-cyclic factor and solve engines.
 * Complex SY uses transpose updates and complex diagonal blocks. Complex HE
 * uses conjugate-transpose updates and real diagonal entries. Local GPU
 * hetrs/hetrs_nopiv use host staging.
 * Flags/global metadata must agree across ranks.
 */
template <typename T>
void sytrf(const DdlaHandle_t& h, char uplo, int n, T* A, int lda, int* ipiv, int& info);
template <typename T>
void sytrs(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, int lda, const int* ipiv, T* B, int ldb, int& info);
template <typename T>
void sytrf_nopiv(const DdlaHandle_t& h, char uplo, int n, T* A, int lda, int& info);
template <typename T>
void sytrs_nopiv(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, int lda, T* B, int ldb, int& info);
template <typename T>
void hetrf(const DdlaHandle_t& h, char uplo, int n, T* A, int lda, int* ipiv, int& info);
template <typename T>
void hetrs(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, int lda, const int* ipiv, T* B, int ldb, int& info);
template <typename T>
void hetrf_nopiv(const DdlaHandle_t& h, char uplo, int n, T* A, int lda, int& info);
template <typename T>
void hetrs_nopiv(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, int lda, T* B, int ldb, int& info);
template <typename T>
void psytrf(const DdlaHandle_t& h, char uplo, int n, T* A, const int* descA, int* ipiv, int& info);
template <typename T>
void psytrs(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, const int* descA, const int* ipiv, T* B, const int* descB, int& info);
template <typename T>
void psytrf_nopiv(const DdlaHandle_t& h, char uplo, int n, T* A, const int* descA, int& info);
template <typename T>
void psytrs_nopiv(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, const int* descA, T* B, const int* descB, int& info);
template <typename T>
void phetrf(const DdlaHandle_t& h, char uplo, int n, T* A, const int* descA, int* ipiv, int& info);
template <typename T>
void phetrs(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, const int* descA, const int* ipiv, T* B, const int* descB, int& info);
template <typename T>
void phetrf_nopiv(const DdlaHandle_t& h, char uplo, int n, T* A, const int* descA, int& info);
template <typename T>
void phetrs_nopiv(const DdlaHandle_t& h, char uplo, int n, int nrhs, const T* A, const int* descA, T* B, const int* descB, int& info);


/** Apply Q from geqrf('U') or pgeqrf, with Q=H(1)...H(k).
 * side L/R and trans N/C are supported; real T is also accepted.
 * The ORMQR name includes complex unitary arithmetic (LAPACK UNMQR).
 * Local A and tau use backend memory. Distributed tau is HOST local-column
 * storage returned by pgeqrf, replicated across process rows. A and tau are
 * read-only and disjoint from C. Only reflector tails below R are read.
 * Distributed descriptors may have different blocks and source coordinates.
 * Only the leading m by n of C is modified. info is zero on success and
 * invalid arguments throw (collectively for distributed interfaces).
 * Distributed scratch includes replicated nq by min(k,32) panels per rank.
 */
template <typename T>
void ormqr(const DdlaHandle_t& h,char side,char trans,int m,int n,int k,
           const T* A,int lda,const T* tau,T* C,int ldc,int& info);
template <typename T>
void pormqr(const DdlaHandle_t& h,char side,char trans,int m,int n,int k,
            const T* A,const int* descA,const T* tau,T* C,const int* descC,int& info);
/** Replace the leading m by n of QR factors A by the first n columns of Q.
 * Requires m>=n>=k>=0. k=0 generates the corresponding identity columns.
 * The ORGQR name includes complex arithmetic (LAPACK UNGQR). tau follows
 * ORMQR/PORMQR memory and ownership conventions and must be disjoint from A.
 * Parent entries and leading-dimension padding are preserved. Reflector tails
 * are saved before A is overwritten. info is zero on success.
 */
template <typename T>
void orgqr(const DdlaHandle_t& h,int m,int n,int k,T* A,int lda,const T* tau,int& info);
template <typename T>
void porgqr(const DdlaHandle_t& h,int m,int n,int k,T* A,const int* descA,const T* tau,int& info);

/**
 * @brief Principal natural logarithm of the determinant of the diagonal of A.
 * Reads only A(i,i), i=0..n-1; performs no factorization or pivot correction.
 * A is column-major in the handle's memory space. result is a host complex
 * scalar for all four real/complex scalar types, with phase in (-pi,pi].
 * The magnitude is accumulated in log space, without forming a product.
 * An empty diagonal returns 0; a zero diagonal entry returns (-infinity,0).
 * Nonfinite diagonal entries throw without changing result. Off-diagonal
 * entries and padding are ignored. The input remains unchanged; result must
 * not overlap it. GPU execution completes the scalar reduction before return.
 */
template<typename T>
void diag_logdet(const DdlaHandle_t& h, int n, const T* A, int lda,
                 std::complex<typename real_type<T>::type>& result);

/**
 * @brief Distributed diag_logdet of the leading n-by-n block of A.
 * Uses the handle's 2D block-cyclic grid and descA, including rectangular
 * blocks, nonzero source coordinates and padded local leading dimensions.
 * Every rank receives the same host result. Only scalar totals are reduced
 * through the handle's MPI communicator; no matrix is gathered or copied.
 * All ranks must call collectively with matching n and descriptor geometry.
 * Other numerical/input/output semantics are those of diag_logdet.
 */
template<typename T>
void pdiag_logdet(const DdlaHandle_t& h, int n, const T* A, const int* descA,
                  std::complex<typename real_type<T>::type>& result);

/**
 * @name Level 2 BLAS
 * Column-major BLAS storage and vector increments apply. Band matrices store
 * the main diagonal in row ku (general), k (upper), or 0 (lower), zero-based.
 * Packed matrices store successive columns of the selected triangle without
 * padding. Unit triangular diagonals are implicit. Batched GEMV outputs must
 * be disjoint.
 * @{
 */
/// General band matrix-vector product with kl subdiagonals and ku superdiagonals.
template <typename T>
void gbmv(const DdlaHandle_t& handle,
    char trans, int m, int n, int kl, int ku, const T& alpha, const T* A, int lda,
    const T* x, int incx, const T& beta, T* y, int incy);

/// Real rank-one update A += alpha*x*y^T.
template <typename T>
void ger(const DdlaHandle_t& handle,
    int m, int n, const T& alpha, const T* x, int incx, const T* y, int incy, T* A,
    int lda);

/// Real symmetric band matrix-vector product.
template <typename T>
void sbmv(const DdlaHandle_t& handle,
    char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy);

/// Real symmetric packed matrix-vector product.
template <typename T>
void spmv(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* A, const T* x, int incx, const T& beta, T* y,
    int incy);

/// Real symmetric packed rank-one update.
template <typename T>
void spr(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* x, int incx, T* A);

/// Real symmetric packed rank-two update.
template <typename T>
void spr2(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* x, int incx, const T* y, int incy, T* A);

/// Symmetric matrix-vector product, including unconjugated complex symmetry.
template <typename T>
void symv(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy);

/// Symmetric rank-one update A += alpha*x*x^T.
template <typename T>
void syr(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* x, int incx, T* A, int lda);

/// Symmetric rank-two update A += alpha*(x*y^T + y*x^T).
template <typename T>
void syr2(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* x, int incx, const T* y, int incy, T* A,
    int lda);

/// In-place triangular band matrix-vector product.
template <typename T>
void tbmv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n, int k, const T* A, int lda, T* x, int incx);

/// In-place solve with a triangular band matrix.
template <typename T>
void tbsv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n, int k, const T* A, int lda, T* x, int incx);

/// In-place triangular packed matrix-vector product.
template <typename T>
void tpmv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n, const T* AP, T* x, int incx);

/// In-place solve with a triangular packed matrix.
template <typename T>
void tpsv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n, const T* AP, T* x, int incx);

/// In-place solve op(A)*x = b with a dense triangular matrix.
template <typename T>
void trsv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n, const T* A, int lda, T* x, int incx);

/// Complex Hermitian band matrix-vector product.
template <typename T>
void hbmv(const DdlaHandle_t& handle,
    char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy);

/// Complex Hermitian packed matrix-vector product.
template <typename T>
void hpmv(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* A, const T* x, int incx, const T& beta, T* y,
    int incy);

/// Hermitian rank-one update A += alpha*x*x^H with real alpha.
template <typename T>
void her(const DdlaHandle_t& handle,
    char uplo, int n, const typename real_type<T>::type& alpha, const T* x, int incx, T* A,
    int lda);

/// Hermitian packed rank-one update with real alpha.
template <typename T>
void hpr(const DdlaHandle_t& handle,
    char uplo, int n, const typename real_type<T>::type& alpha, const T* x, int incx, T* A);

/// Hermitian packed rank-two update A += alpha*x*y^H + conj(alpha)*y*x^H.
template <typename T>
void hpr2(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha, const T* x, int incx, const T* y, int incy, T* A);

/// Independent GEMVs. Pointer tables and buffers reside in the handle memory space.
template <typename T>
void gemvBatched(const DdlaHandle_t& handle,
    char trans, int m, int n, const T& alpha, const T* const Aarray[], int lda,
    const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount);

/// Independent GEMVs at nonzero batch strides, measured in elements.
template <typename T>
void gemvStridedBatched(const DdlaHandle_t& handle,
    char trans, int m, int n, const T& alpha, const T* A, int lda, long long strideA,
    const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount);
/// @}

/**
 * @name Distributed Level 2 BLAS
 * Collective on the handle grid. A, x and y use block-cyclic descriptors;
 * ia/ja, ix/jx and iy/jy are one-based global starting coordinates. A vector
 * increment of 1 selects a column and the descriptor's global row count
 * selects a row. For a 1-by-N descriptor, increment 1 selects the row.
 * uplo selects the stored triangle of the addressed submatrix.
 * @{
 */
/// Distributed y = alpha*op(A)*x + beta*y.
template <typename T>
void pgemv(const DdlaHandle_t& handle,
    char trans, int m, int n, const T& alpha,
    const T* A, int ia, int ja, const int* descA,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T& beta,
    T* y, int iy, int jy, const int* descY, int incy);

/// Distributed real symmetric matrix-vector product.
template <typename T>
void psymv(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha,
    const T* A, int ia, int ja, const int* descA,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T& beta,
    T* y, int iy, int jy, const int* descY, int incy);

/// Distributed complex Hermitian matrix-vector product.
template <typename T>
void phemv(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha,
    const T* A, int ia, int ja, const int* descA,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T& beta,
    T* y, int iy, int jy, const int* descY, int incy);

/// Distributed in-place triangular product x = op(A)*x.
template <typename T>
void ptrmv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n,
    const T* A, int ia, int ja, const int* descA,
    T* x, int ix, int jx, const int* descX, int incx);

/// Distributed triangular solve op(A)*x = b, overwriting x.
template <typename T>
void ptrsv(const DdlaHandle_t& handle,
    char uplo, char trans, char diag, int n,
    const T* A, int ia, int ja, const int* descA,
    T* x, int ix, int jx, const int* descX, int incx);

/// Distributed real rank-one update A += alpha*x*y^T.
template <typename T>
void pger(const DdlaHandle_t& handle,
    int m, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T* y, int iy, int jy, const int* descY, int incy,
    T* A, int ia, int ja, const int* descA);

/// Distributed unconjugated complex rank-one update A += alpha*x*y^T.
template <typename T>
void pgeru(const DdlaHandle_t& handle,
    int m, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T* y, int iy, int jy, const int* descY, int incy,
    T* A, int ia, int ja, const int* descA);

/// Distributed conjugated complex rank-one update A += alpha*x*y^H.
template <typename T>
void pgerc(const DdlaHandle_t& handle,
    int m, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T* y, int iy, int jy, const int* descY, int incy,
    T* A, int ia, int ja, const int* descA);

/// Distributed real symmetric rank-one update.
template <typename T>
void psyr(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    T* A, int ia, int ja, const int* descA);

/// Distributed complex Hermitian rank-one update with real alpha.
template <typename T>
void pher(const DdlaHandle_t& handle,
    char uplo, int n, const typename real_type<T>::type& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    T* A, int ia, int ja, const int* descA);

/// Distributed real symmetric rank-two update.
template <typename T>
void psyr2(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T* y, int iy, int jy, const int* descY, int incy,
    T* A, int ia, int ja, const int* descA);

/// Distributed complex Hermitian rank-two update.
template <typename T>
void pher2(const DdlaHandle_t& handle,
    char uplo, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descX, int incx,
    const T* y, int iy, int jy, const int* descY, int incy,
    T* A, int ia, int ja, const int* descA);
/// @}


/** @brief Local Level-1 vector copy, sum of absolute values and minimum index.
 * These routines accept nonnegative n and positive increments for nonempty
 * vectors in the handle's memory domain. Empty vectors permit null arrays.
 * copy supports float/double, their complex types, and int; other routines
 * support the four floating scalar types. Complex absolute values use
 * abs(real)+abs(imag). iamin returns a one-based vector position in a HOST
 * int, zero for n=0. asum writes a REAL scalar to HOST memory on CPU and
 * DEVICE memory on GPU, like nrm2. copy requires disjoint selected vectors.
 */
template <typename T>
void copy(const DdlaHandle_t& handle, int n, const T* x, int incx,
          T* y, int incy);
template <typename T>
void asum(const DdlaHandle_t& handle, int n, const T* x, int incx,
          typename real_type<T>::type* result);
template <typename T>
void iamin(const DdlaHandle_t& handle, int n, const T* x, int incx, int& result);

/** @brief Unconjugated dot product, result := x**T * y.
 * All four floating scalar types are supported; positive vector increments
 * are required for nonempty input. result has the same backend-pointer
 * convention as dotc: HOST on CPU and DEVICE on GPU.
 */
template <typename T>
void dotu(const DdlaHandle_t& handle, int n, const T* x, int incx,
          const T* y, int incy, T* result);

/** @brief Apply a plane rotation to two disjoint local vectors.
 * x' = c*x+s*y, y' = c*y-conj(s)*x, with real HOST c and HOST s of type T.
 * For real T, conj(s)=s. All four floating types are supported. Nonempty
 * vectors require positive increments. rotm applies the real modified
 * Givens transform described by the five HOST parameters [flag,h11,h21,
 * h12,h22]; flags -2,-1,0,1 follow BLAS. rotm supports float/double only.
 */
template <typename T>
void rot(const DdlaHandle_t& handle, int n, T* x, int incx, T* y, int incy,
         const typename real_type<T>::type& c, const T& s);
template <typename T>
void rotm(const DdlaHandle_t& handle, int n, T* x, int incx, T* y, int incy,
          const T* param);

/** @brief Generate native BLAS Givens or modified Givens parameters.
 * All scalar pointers, including y1 and param[5], reside in the handle's
 * backend memory. rotg supports all four floating types and writes real c;
 * rotmg supports float/double. Input/output overwrite rules are BLAS rules.
 */
template <typename T>
void rotg(const DdlaHandle_t& handle, T* a, T* b,
          typename real_type<T>::type* c, T* s);
template <typename T>
void rotmg(const DdlaHandle_t& handle, T* d1, T* d2, T* x1,
           const T* y1, T* param);

/** @brief Real-coefficient scaling of a complex local vector.
 * Precision must match; alpha is HOST and x uses backend memory. Nonempty
 * vectors require a positive increment. Existing same-type and matrix scal
 * overloads remain available.
 */
template <typename T, typename Alpha>
typename std::enable_if<
    std::is_same<T, std::complex<Alpha>>::value, void
>::type
scal(const DdlaHandle_t& handle, int n, const Alpha& alpha, T* x, int incx);

/** @brief Distributed Level-1 reductions over a matrix row or column segment.
 * All ranks call with matching n, one-based ix/jx and descriptor geometry.
 * incx equal to descX[M_] selects a ROW (priority when M_=1); otherwise
 * incx=1 selects a COLUMN. Other increments are invalid. X is distributed
 * in backend memory; descriptors and every result reference are HOST.
 * Results are replicated on ALL handle ranks, extending the owning-grid-axis
 * result scope of ScaLAPACK PBLAS. Only scalar reductions communicate.
 * pamax/pamin return the original signed/complex entry and its one-based
 * GLOBAL row/column coordinate, not its position relative to ix/jx. Complex
 * comparisons use abs(real)+abs(imag); ties use the smallest global coordinate.
 * Empty vectors return value/index zero. Local vendor extrema behavior for
 * nonfinite values is retained. pasum uses BLAS absolute values; pnrm2 uses
 * stable Euclidean norm combination. All four floating types are supported.
 */
template <typename T>
void pamax(const DdlaHandle_t& handle, int n, const T* X,
           int ix, int jx, const int* descX, int incx, T& value, int& index);
template <typename T>
void pamin(const DdlaHandle_t& handle, int n, const T* X,
           int ix, int jx, const int* descX, int incx, T& value, int& index);
template <typename T>
void pasum(const DdlaHandle_t& handle, int n, const T* X,
           int ix, int jx, const int* descX, int incx,
           typename real_type<T>::type& result);
template <typename T>
void pnrm2(const DdlaHandle_t& handle, int n, const T* X,
           int ix, int jx, const int* descX, int incx,
           typename real_type<T>::type& result);

/** @brief Distributed dot products with a HOST result on every rank.
 * Vector geometry follows pamax. Independent block sizes, source coordinates,
 * origins and row/column orientations are supported through redistribution.
 * pdot supports real types; pdotu (no conjugation) and pdotc (conjugate X)
 * support complex types. Empty products return zero.
 */
template <typename T>
void pdot(const DdlaHandle_t& handle, int n,
          const T* X, int ix, int jx, const int* descX, int incx,
          const T* Y, int iy, int jy, const int* descY, int incy, T& result);
template <typename T>
void pdotu(const DdlaHandle_t& handle, int n,
           const T* X, int ix, int jx, const int* descX, int incx,
           const T* Y, int iy, int jy, const int* descY, int incy, T& result);
template <typename T>
void pdotc(const DdlaHandle_t& handle, int n,
           const T* X, int ix, int jx, const int* descX, int incx,
           const T* Y, int iy, int jy, const int* descY, int incy, T& result);

/** @brief Distributed vector copy or y := alpha*x+y.
 * Vector selection and layout support follow pdot. Parent entries and local
 * leading-dimension padding outside the selected vectors are preserved.
 * Copies snapshot source data, permitting selected source/destination overlap.
 * Temporary payload is proportional to locally owned vector data rather than
 * the parent matrix. No matrix is gathered. pcopy supports the four floating
 * scalar types and int (PBLAS PICOPY); paxpy supports the four floating types.
 * alpha is a replicated HOST scalar supplied identically on every rank.
 */
template <typename T>
void pcopy(const DdlaHandle_t& handle, int n,
           const T* X, int ix, int jx, const int* descX, int incx,
           T* Y, int iy, int jy, const int* descY, int incy);
template <typename T>
void paxpy(const DdlaHandle_t& handle, int n, const T& alpha,
           const T* X, int ix, int jx, const int* descX, int incx,
           T* Y, int iy, int jy, const int* descY, int incy);

/** @brief Scale a distributed row/column vector; retain matrix pscal overloads.
 * Vector selection follows pamax. alpha is replicated HOST input. The mixed
 * overload accepts a real coefficient with a complex vector of the matching
 * precision (PBLAS PCSSCAL/PZDSCAL). No vector redistribution is needed.
 */
template <typename T>
void pscal(const DdlaHandle_t& handle, int n, const T& alpha,
           T* X, int ix, int jx, const int* descX, int incx);
template <typename T, typename Alpha>
typename std::enable_if<
    std::is_same<T, std::complex<Alpha>>::value, void
>::type
pscal(const DdlaHandle_t& handle, int n, const Alpha& alpha,
      T* X, int ix, int jx, const int* descX, int incx);

/** @brief Distributed plane or modified Givens rotation.
 * The arithmetic and replicated HOST coefficients follow rot/rotm; vector
 * geometry/layouts follow pdot. The two selected output vectors must be
 * disjoint, including when they are distinct views of one parent matrix.
 * prot supports all four floating types; protm supports real types only.
 */
template <typename T>
void prot(const DdlaHandle_t& handle, int n,
          T* X, int ix, int jx, const int* descX, int incx,
          T* Y, int iy, int jy, const int* descY, int incy,
          const typename real_type<T>::type& c, const T& s);
template <typename T>
void protm(const DdlaHandle_t& handle, int n,
           T* X, int ix, int jx, const int* descX, int incx,
           T* Y, int iy, int jy, const int* descY, int incy, const T* param);

/** @brief Collective generation of Givens parameters from rank zero's inputs.
 * Every argument is HOST memory. Rank zero's input a/b (or d1/d2/x1/y1) is
 * authoritative; generated outputs are broadcast to all ranks. Overwrite
 * rules follow rotg/rotmg. protg supports all four floating types, protmg
 * float/double. param is a five-element HOST array. Scratch is constant size.
 */
template <typename T>
void protg(const DdlaHandle_t& handle, T& a, T& b,
           typename real_type<T>::type& c, T& s);
template <typename T>
void protmg(const DdlaHandle_t& handle, T& d1, T& d2, T& x1,
            const T& y1, T* param);


/** @brief Invert a local triangular matrix or Cholesky factor in place.
 * trtri inverts the selected U/L triangle. diag='U' treats the diagonal as
 * implicit ones, neither reads nor overwrites its stored entries; diag='N'
 * uses explicit diagonal entries. The opposite triangle and leading-dimension
 * padding are preserved. potri takes the U/L factor produced by potrf and
 * returns only the selected triangle of the inverse Hermitian matrix.
 * Both routines support all four floating scalar types. A and the scalar
 * INFO pointer use backend memory: HOST for CPU, DEVICE for GPU. INFO is zero
 * on success, or the first one-based zero diagonal index when singular.
 * Empty n=0 permits null A but requires INFO. Invalid arguments throw.
 * Calls use the handle stream; synchronize before inspecting DEVICE INFO.
 */
template <typename T>
void trtri(const DdlaHandle_t& handle, char uplo, char diag, int n,
           T* A, int lda, int* info);
template <typename T>
void potri(const DdlaHandle_t& handle, char uplo, int n,
           T* A, int lda, int* info);

/** @brief Invert a distributed triangular matrix in place.
 * Inverts the selected U/L triangle of the leading n-by-n block using the
 * handle's process grid and a square-block ScaLAPACK descriptor. Rectangular
 * grids, source coordinates and padded parent descriptors are supported.
 * diag='U' ignores and preserves the stored diagonal; diag='N' uses it.
 * The opposite triangle, parent entries outside the leading block and local
 * padding are preserved. All matrix data and quadratic scratch remain
 * distributed in backend memory; no full matrix is gathered. INFO is a HOST
 * reference on every rank, zero on success or the first one-based zero
 * diagonal index. All ranks call with matching metadata; invalid arguments
 * throw collectively. Supports all four floating scalar types.
 */
template <typename T>
void ptrtri(const DdlaHandle_t& handle, char uplo, char diag, int n,
            T* A, const int* descA, int& info);

/** @brief Invert a distributed Hermitian matrix from its Cholesky factor.
 * A contains the U/L factor from a successful ppotrf in the leading n-by-n block.
 * Only the selected triangle is replaced by the inverse; the other triangle,
 * parent entries outside the block and local padding are preserved relative
 * to the supplied factor. Descriptor, backend ownership, collective checking
 * and HOST INFO conventions follow ptrtri. A zero factor diagonal reports
 * its first one-based index. Supports all four floating scalar types.
 */
template <typename T>
void ppotri(const DdlaHandle_t& handle, char uplo, int n,
            T* A, const int* descA, int& info);

/** @brief In-place inverse from distributed LU factors.
 * pgetri consumes the leading n-by-n factors from a successful pgetrf. ipiv is
 * read-only backend storage with pgetrf's distributed one-based global row
 * indices, local-row ownership and process-column replication. pgetri_nopiv
 * consumes pgetrf_nopiv factors without pivots. pgetri_bpiv consumes the
 * factors and block-relative backend pivots produced by pgetrf_bpiv; these
 * pivot formats are not interchangeable. All three overwrite the leading
 * block with the full inverse, preserving the parent matrix outside it and
 * local leading-dimension padding. Pivots are preserved. Square blocks on
 * arbitrary process-grid shapes and nonzero source coordinates are supported.
 * All matrix-sized storage remains distributed, including scratch; no full
 * matrix is gathered on any rank. INFO is a HOST reference replicated on
 * every rank: zero on success, or the first one-based zero U diagonal index.
 * Every rank calls with matching metadata. Empty n=0 permits null data and
 * pivot pointers. Invalid arguments throw collectively. Supports all four
 * floating scalar types and both backend memory domains.
 */
template <typename T>
void pgetri(const DdlaHandle_t& handle, int n, T* A, const int* descA,
            const int* ipiv, int& info);
template <typename T>
void pgetri_nopiv(const DdlaHandle_t& handle, int n, T* A,
                  const int* descA, int& info);
template <typename T>
void pgetri_bpiv(const DdlaHandle_t& handle, int n, T* A, const int* descA,
                 const int* ipiv, int& info);

} // namespace ddla

#endif // DDLA_H
