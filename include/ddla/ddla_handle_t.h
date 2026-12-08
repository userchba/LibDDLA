#ifndef DDLA_HANDLE_T_H
#define DDLA_HANDLE_T_H

#include <cstddef>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <mpi.h>
#include <ddla/ddla_config.h>

namespace ddla {

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------
enum class DdlaBackend {
    CPU,  ///< CPU-only (host BLAS, MPI communication)
    GPU   ///< GPU (CUDA or HIP, depending on build configuration)
};

/// Communication selected by each handle, independently of its compute backend.
enum class DdlaCommunication {
    MPI = 0,           ///< Host MPI on CPU; device buffers require GPU-aware MPI on GPU.
    // Value 1 is retired. Preserve the existing numeric value of CCL.
    CCL = 2            ///< NCCL/RCCL, when compiled into the library (GPU handles only).
};

/// Status codes returned by the public API functions.
enum class ddlaStatus_t {
    DDLA_STATUS_SUCCESS = 0,        ///< Operation completed successfully.
    DDLA_STATUS_INVALID_HANDLE,     ///< Null or invalid handle.
    DDLA_STATUS_INVALID_VALUE,      ///< Null pointer, invalid enum value, etc.
    DDLA_STATUS_ALLOC_FAILED,       ///< Memory allocation failed.
    DDLA_STATUS_BACKEND_UNAVAILABLE,///< Requested backend not compiled in.
    DDLA_STATUS_INTERNAL_ERROR      ///< Vendor library / device error.
};

// ---------------------------------------------------------------------------
// Opaque handle
// ---------------------------------------------------------------------------
class DdlaStream;                      // concrete type in private header
using DdlaHandle_t = DdlaStream*;      // ABI: opaque pointer

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

/// Create a handle with an explicitly requested CPU or GPU backend.
/// Every handle must select its backend here; there is no implicit default.
/// @throws std::runtime_error if the requested backend is unavailable.
ddlaStatus_t ddlaInit(DdlaHandle_t& handle, DdlaBackend requested_backend);

/// Initialize process grid and allocate backend resources.
/// The caller owns MPI initialization. Request at least MPI_THREAD_FUNNELED
/// and call MPI-using LibDDLA operations from the MPI-initializing thread.
/// Internal numerical workers do not make MPI calls.
/// Backend is resolved and validated collectively.
ddlaStatus_t ddlaSet(DdlaHandle_t handle, const MPI_Comm& comm = MPI_COMM_WORLD,
                      char major = 'R');

/// Initialize with explicit grid dimensions.
ddlaStatus_t ddlaSet(DdlaHandle_t handle, const MPI_Comm& comm,
                      int nprows, int npcols,
                      char major = 'R');

/// Release all resources; idempotent (safe to call multiple times).
/// For a configured multi-rank CCL handle, every grid rank must release the
/// handle in the same order before MPI_Finalize. Destruction waits until all
/// ranks have completed their queued work before releasing peer buffers.
ddlaStatus_t ddlaDestroy(DdlaHandle_t& handle);

// ---------------------------------------------------------------------------
// Backend queries
// ---------------------------------------------------------------------------

/// True if the library was compiled with support for the given backend.
bool ddlaBackendAvailable(DdlaBackend backend);

/// Return the resolved backend for this handle.
/// @throws std::runtime_error if @p handle is null.
DdlaBackend ddlaGetBackend(const DdlaHandle_t& handle);

/// Select communication before or after ddlaSet. Before ddlaSet this is local
/// and allocates no resources. Afterwards every rank in the handle communicator
/// must call it, with the same valid handle and mode, on the MPI-initializing
/// thread. Inconsistent/invalid choices or active internal communication groups
/// return INVALID_VALUE collectively; unsupported modes return BACKEND_UNAVAILABLE.
/// Rejected choices preserve the previous mode. Null returns INVALID_HANDLE.
/// Actual changes finish all handle queues and create/release CCL communicators
/// as needed; an unchanged choice performs agreement but no resource/queue work.
/// Do not call concurrently with any operation, or inside a group on any handle.
/// A repeated ddlaSet preserves the selection. GPU defaults to CCL when linked,
/// otherwise MPI; CPU always defaults to MPI.
ddlaStatus_t ddlaSetCommunication(const DdlaHandle_t& handle, DdlaCommunication mode);

/// Return the selected mode, including before ddlaSet; null throws runtime_error.
DdlaCommunication ddlaGetCommunication(const DdlaHandle_t& handle);

/// Local capability query; false for null handles, invalid modes or unsupported
/// backend/mode pairs. GPU MPI availability does not certify the MPI installation
/// accepts device pointers: choosing it is the caller's responsibility.
bool ddlaCommunicationAvailable(const DdlaHandle_t& handle, DdlaCommunication mode);

/// Rank numbering for grid-buffer communication. Row ranks are grid column
/// coordinates, column ranks are grid row coordinates.
enum class DdlaCommScope { Grid, Row, Col };

/// Broadcast a contiguous buffer in the selected process group. All ranks in
/// the group supply the same byte count and root. Buffers reside on the handle's
/// backend. Operations are ordered on the handle's compute stream.
ddlaStatus_t ddlaBroadcast(const DdlaHandle_t& handle, DdlaCommScope scope,
                           void* buffer, std::size_t bytes, int root);

/// Exchange equally sized contiguous buffers with one peer in the selected
/// group. Both peers call with the same byte count and nonoverlapping send
/// and receive buffers. Buffers and ordering follow ddlaBroadcast.
ddlaStatus_t ddlaExchange(const DdlaHandle_t& handle, DdlaCommScope scope,
                          const void* send, void* recv, std::size_t bytes, int peer);

// ---------------------------------------------------------------------------
// Memory, copies, events and queries (vendor-neutral)
//
// Every function takes the handle FIRST and returns a ddlaStatus_t; no CUDA or HIP type and no stream appears in
// a signature.  The handle owns its work queue and every function below runs on it, in call order (the only
// functions that expose the vendor stream underneath are ddlaGetStream / ddlaSetStream further down).  A CPU
// handle runs the host equivalent (malloc, memcpy, no-op event calls); a GPU handle runs the vendor call.  All
// of them return DDLA_STATUS_INVALID_HANDLE for a null handle.
// ---------------------------------------------------------------------------

/// Opaque event: a marked point in the work queued on a handle (always null for a CPU handle).
using ddlaEvent_t = void*;

/// Allocate backend-appropriate memory.
///
/// CPU handles allocate host memory (malloc).  GPU handles allocate device memory, ordered on the handle's queue.
///
/// - Returns DDLA_STATUS_INVALID_VALUE if @p ptr is null,
///   DDLA_STATUS_INVALID_HANDLE if @p handle is null.
/// - Zero-byte allocation: sets @p *ptr = nullptr and returns
///   DDLA_STATUS_SUCCESS.  No backend call is made.
/// - Nonzero CPU allocation: DDLA_STATUS_SUCCESS on success,
///   DDLA_STATUS_ALLOC_FAILED if malloc fails.
/// - Nonzero GPU allocation: DDLA_STATUS_SUCCESS on success,
///   DDLA_STATUS_INTERNAL_ERROR on device error.
///
/// @param handle     Backend handle (must not be null).
/// @param[out] ptr   Set to the allocated pointer on success.
/// @param bytes      Allocation size in bytes.
ddlaStatus_t ddlaMalloc(const DdlaHandle_t& handle, void** ptr, std::size_t bytes);

/// Typed forms of ddlaMalloc: `double* p; ddlaMalloc(handle, &p, n * sizeof(double))` needs no cast.
template <typename T>
inline ddlaStatus_t ddlaMalloc(const DdlaHandle_t& handle, T** ptr, std::size_t bytes)
{
    return ddlaMalloc(handle, reinterpret_cast<void**>(ptr), bytes);
}

/// Free backend-appropriate memory.
///
/// - Returns DDLA_STATUS_INVALID_HANDLE if @p handle is null.
/// - Freeing a null pointer is a valid no-op (DDLA_STATUS_SUCCESS).
/// - CPU handles free host memory; GPU handles free device memory, ordered on the handle's queue.
ddlaStatus_t ddlaFree(const DdlaHandle_t& handle, void* ptr);

/// Allocate / free page-locked (pinned) host memory.  Copies from pinned memory are true asynchronous DMA,
/// while a copy from pageable memory first synchronizes the handle's queue.  A CPU handle uses malloc / free.
/// Zero bytes sets @p *ptr = nullptr and succeeds; freeing a null pointer succeeds.
ddlaStatus_t ddlaMallocHost(const DdlaHandle_t& handle, void** ptr, std::size_t bytes);
template <typename T>
inline ddlaStatus_t ddlaMallocHost(const DdlaHandle_t& handle, T** ptr, std::size_t bytes)
{
    return ddlaMallocHost(handle, reinterpret_cast<void**>(ptr), bytes);
}
ddlaStatus_t ddlaFreeHost(const DdlaHandle_t& handle, void* ptr);

/// Copy @p bytes contiguous bytes from @p src to @p dst on the handle's queue.
///
/// There is no direction argument.  A CPU handle copies host to host.  A GPU handle asks the GPU runtime
/// where @p src and @p dst live and picks the direction itself:
///
///   - host to host: an ordinary memcpy, performed immediately on the calling thread.  It is NOT ordered
///     after work already queued on the handle: call ddlaSynchronize first if a buffer is still the target
///     of an asynchronous copy or kernel.
///   - host to device, device to host, device to device: an asynchronous copy on the handle's queue
///     (call ddlaSynchronize before reading a device-to-host result).
///
/// Memory allocated by ddlaMalloc on a GPU handle (or by the vendor runtime's device allocator) and managed
/// memory count as device memory; pageable, pinned and registered host memory count as host memory.  The source and destination
/// regions must not overlap.
///
/// - Returns DDLA_STATUS_INVALID_HANDLE if @p handle is null.
/// - Zero-byte copy: returns DDLA_STATUS_SUCCESS without dereferencing @p src or @p dst.
/// - Nonzero copy: returns DDLA_STATUS_INVALID_VALUE if @p src or @p dst is null.
/// - A GPU handle returns DDLA_STATUS_INTERNAL_ERROR if the runtime cannot classify a pointer or reports
///   a device error.
ddlaStatus_t ddlaMemcpy(const DdlaHandle_t& handle, void* dst, const void* src, std::size_t bytes);

/// Copy a @p height-row, @p width-byte rectangle between two pitched
/// (row-major, byte-addressed) buffers, like cudaMemcpy2D.
///
/// @p dpitch and @p spitch are the distances in bytes between the starts
/// of consecutive rows of @p dst and @p src; @p width is the number of bytes
/// copied per row.  The direction is derived exactly as for ddlaMemcpy, from the handle and from where the
/// first byte of each rectangle lives.
///
/// - Returns DDLA_STATUS_INVALID_HANDLE if @p handle is null.
/// - Empty copy (@p width or @p height is zero): returns
///   DDLA_STATUS_SUCCESS without dereferencing @p src or @p dst.
/// - Otherwise returns DDLA_STATUS_INVALID_VALUE if @p src or @p dst is
///   null, or if @p dpitch or @p spitch is smaller than @p width.
/// - Host-to-host copies complete before returning and may use the CPU handle's
///   worker threads for large rectangles. Other ordering and CPU-handle behavior
///   are the same as for ddlaMemcpy. The rectangles must not overlap.
ddlaStatus_t ddlaMemcpy2D(const DdlaHandle_t& handle, void* dst, std::size_t dpitch,
                           const void* src, std::size_t spitch,
                           std::size_t width, std::size_t height);

/// Set @p bytes bytes of @p ptr to @p value on the handle's queue.  A GPU handle needs
/// device, managed or pinned memory; a CPU handle calls memset.  Zero bytes succeeds without touching
/// @p ptr; a null @p ptr with a nonzero size is DDLA_STATUS_INVALID_VALUE.
// Byte fill: large CPU ranges use the handle's cached host-worker budget;
// GPU fills remain asynchronous on the handle stream.
ddlaStatus_t ddlaMemset(const DdlaHandle_t& handle, void* ptr, int value, std::size_t bytes);

/// Local column-major triangular memory operations (no transpose/conjugation).
/// U selects row <= column, L selects row >= column; lowercase is accepted.
/// include_diagonal=false selects the strict triangle. Leading dimensions are
/// in elements, unlike ddlaMemcpy2D's byte pitches. The opposite triangle and
/// leading-dimension padding are untouched. T must be trivially copyable.
///
/// ddlaMemsetTri repeats the low byte of value in every selected element,
/// just like ddlaMemset: value=0 produces numerical zero for DDLA scalar types;
/// value=1 is a byte pattern, not numerical 1. CPU handles need host memory;
/// GPU handles need device/managed memory and enqueue one kernel.
///
/// ddlaMemcpyTri derives transfer direction like ddlaMemcpy. Host copies are
/// synchronous and may use OpenMP for large matrices. Device copies use one
/// kernel; host/device transfers enqueue contiguous selected column segments.
/// GPU work uses the handle queue; synchronize before consuming host results.
/// Host-to-host work on a GPU handle is immediate and does not wait for queued
/// device work. Regions must not overlap, except identical pointer/LD self-copy.
///
/// Null handle is INVALID_HANDLE. Invalid uplo, negative extents, insufficient
/// LD, overflowing byte spans or null pointers for a nonempty selection are
/// INVALID_VALUE. An empty selection succeeds without accessing pointers/LDs.
namespace detail {
    ddlaStatus_t memset_tri(const DdlaHandle_t&, char, int, int, void*, int, int,
                            std::size_t, bool);
    ddlaStatus_t memcpy_tri(const DdlaHandle_t&, char, int, int, void*, int,
                            const void*, int, std::size_t, bool);
}

template <class T>
ddlaStatus_t ddlaMemsetTri(const DdlaHandle_t& handle, char uplo, int m, int n,
                           T* ptr, int lda, int value = 0, bool include_diagonal = true)
{
    static_assert(std::is_trivially_copyable<T>::value, "triangular memory requires trivial elements");
    return detail::memset_tri(handle, uplo, m, n, ptr, lda, value, sizeof(T), include_diagonal);
}

template <class T>
ddlaStatus_t ddlaMemcpyTri(const DdlaHandle_t& handle, char uplo, int m, int n,
                           T* dst, int ldd, const T* src, int lds,
                           bool include_diagonal = true)
{
    static_assert(std::is_trivially_copyable<T>::value, "triangular memory requires trivial elements");
    return detail::memcpy_tri(handle, uplo, m, n, dst, ldd, src, lds, sizeof(T), include_diagonal);
}

/// Block until everything queued on the handle has finished.
ddlaStatus_t ddlaSynchronize(const DdlaHandle_t& handle);

/// Block until all work on the handle's device has finished (a CPU handle: no-op).
ddlaStatus_t ddlaDeviceSynchronize(const DdlaHandle_t& handle);

/// Events (a CPU handle: no-ops).  ddlaEventRecord marks the current end of the work queued on the handle;
/// ddlaEventWait makes the work queued on the handle FROM NOW ON wait for the marked point without blocking the
/// calling thread; ddlaEventSynchronize blocks the calling thread until the marked point has completed.  This is
/// how the library orders two phases that it overlaps (the eigensolver
/// back-transform): no stream is ever exposed.
ddlaStatus_t ddlaEventCreate(const DdlaHandle_t& handle, ddlaEvent_t* event);
ddlaStatus_t ddlaEventDestroy(const DdlaHandle_t& handle, ddlaEvent_t event);
ddlaStatus_t ddlaEventRecord(const DdlaHandle_t& handle, ddlaEvent_t event);
ddlaStatus_t ddlaEventWait(const DdlaHandle_t& handle, ddlaEvent_t event);
ddlaStatus_t ddlaEventSynchronize(const DdlaHandle_t& handle, ddlaEvent_t event);

/// Return (and clear) the error left behind by an earlier asynchronous call or kernel launch on this thread:
/// the check after `kernel<<<...>>>(...)`.  A CPU handle always returns DDLA_STATUS_SUCCESS.
ddlaStatus_t ddlaGetLastError(const DdlaHandle_t& handle);

/// Make the handle's device current on the CALLING thread.  A thread created after ddlaSet starts on
/// device 0, so a helper thread that issues ddla* calls on a GPU handle calls this first.  CPU: no-op.
ddlaStatus_t ddlaSetDevice(const DdlaHandle_t& handle);

/// Number of devices visible to the process (a CPU handle: 1).
ddlaStatus_t ddlaGetDeviceCount(const DdlaHandle_t& handle, int* count);

/// Free and total device memory in bytes (a CPU handle: 0 and 0).
ddlaStatus_t ddlaMemGetInfo(const DdlaHandle_t& handle, std::size_t* free_bytes, std::size_t* total_bytes);

/// Name of a status code; for DDLA_STATUS_INTERNAL_ERROR it also carries the vendor message of the last
/// failed vendor call on the calling thread.  The pointer stays valid until the next call on this thread.
const char* ddlaGetErrorString(ddlaStatus_t status);

/// Replace the compute stream of an initialized GPU handle. The call finishes
/// outstanding work on the handle's queues and rebinds its BLAS/solver handles.
/// On success the handle owns @p stream and destroys the previous non-null
/// compute stream. The caller must not separately destroy a transferred stream.
/// On failure ownership stays with the caller and the previous bindings remain
/// in effect, unless a vendor rollback itself fails (reported by exception).
///
/// Passing the current stream is a no-op. A null stream selects the native
/// default stream, which is synchronized but never destroyed by the handle.
/// An uninitialized handle, an active communication group, or a private data/
/// level queue passed as the replacement returns DDLA_STATUS_INVALID_VALUE.
///
/// @throws std::runtime_error if the handle uses the CPU backend or a native
/// GPU operation fails. CPU handles have no device stream.
ddlaStatus_t ddlaSetStream(const DdlaHandle_t& handle, void* stream);

// ---------------------------------------------------------------------------
// Public accessors (replace direct field access)
// ---------------------------------------------------------------------------

/// Return the duplicated MPI communicator owned by the handle.
MPI_Comm ddlaGetCommunicator(const DdlaHandle_t& handle);

/// Return the row communicator (processes in the same grid row).
MPI_Comm ddlaGetRowCommunicator(const DdlaHandle_t& handle);

/// Return the column communicator (processes in the same grid column).
MPI_Comm ddlaGetColCommunicator(const DdlaHandle_t& handle);

/// Rank of this process within the handle's communicator.
int ddlaGetRank(const DdlaHandle_t& handle);

/// Size of the handle's communicator.
int ddlaGetSize(const DdlaHandle_t& handle);

/// Process-grid row and column coordinates of this rank.
void ddlaGetGridCoords(const DdlaHandle_t& handle,
                          int& myprow, int& mypcol);

/// Number of process rows and columns in the grid.
void ddlaGetGridDims(const DdlaHandle_t& handle,
                        int& nprows, int& npcols);

/// Convert a rank to (row, col) process-grid coordinates.
void ddlaRankToRc(const DdlaHandle_t& handle,
                     int rank, int& row, int& col);

/// Convert (row, col) process-grid coordinates to a rank.
int ddlaRcToRank(const DdlaHandle_t& handle, int row, int col);

/// Return the compute stream (GPU: device stream; CPU: nullptr/0).
void* ddlaGetStream(const DdlaHandle_t& handle);

/// Check a ddlaStatus_t returned by a public API function.
///
/// Throws std::runtime_error with file:line context (and, for a vendor failure, the vendor message from
/// ddlaGetErrorString) when @p status is not DDLA_STATUS_SUCCESS.
inline void DDLA_CHECK(ddlaStatus_t status,
                       const char* file = __builtin_FILE(),
                       int line = __builtin_LINE())
{
    if (status != ddlaStatus_t::DDLA_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("ddla error ") +
            std::to_string(static_cast<int>(status)) + " (" + ddlaGetErrorString(status) + ") at " + file + ":" +
            std::to_string(line));
    }
}

} // namespace ddla

#endif // DDLA_HANDLE_T_H
