// Test-only LD_PRELOAD allocator failures. Never linked into LibDDLA.
#include <ddla/ddla_handle_t.h>
#include "allocation_attribution_probe_api.h"
#include "allocation_frame_classifier.h"
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <new>
#include <cstdint>
#include <unistd.h>

namespace {
std::atomic<int> armed{0}; // 1: ddlaMalloc (backend storage), 2: C++ host storage
std::atomic<unsigned> fired{0};
std::atomic<std::size_t> failed_bytes{0},target_bytes{0};
std::atomic<unsigned> target_ordinal{0};
thread_local unsigned resolving = 0;
const char* own_path = nullptr;
char executable[4096]{};
std::atomic<bool> probe_enabled{false};
std::atomic<std::size_t> probe_target{0};
std::atomic_flag probe_lock=ATOMIC_FLAG_INIT;
AllocationProbeSnapshot probe{};
struct ResolutionGuard {
    ResolutionGuard() { ++resolving; }
    ~ResolutionGuard() { --resolving; }
};
template <typename F> F next_own(F self)
{
    ResolutionGuard guard;
    void* address = nullptr;
    static_assert(sizeof(address) == sizeof(self), "function pointer ABI");
    std::memcpy(&address, &self, sizeof(address));
    Dl_info info{};
    if (!dladdr(address, &info) || !info.dli_sname) return nullptr;
    address = dlsym(RTLD_NEXT, info.dli_sname);
    F result = nullptr;
    std::memcpy(&result, &address, sizeof(result));
    return result;
}
bool library_caller(AllocationAttribution* record=nullptr)
{
    if(resolving)return false;
    ResolutionGuard guard;
    return allocation_test::inspect(own_path,executable,record)==AllocationProbeOwner::Library;
}
void record_matching(std::size_t bytes,const AllocationAttribution& owner)
{
    while(probe_lock.test_and_set(std::memory_order_acquire)){}
    if(probe_enabled.load(std::memory_order_relaxed)&&bytes==probe_target.load(std::memory_order_relaxed)) {
        ++probe.matching;
        if(owner.owner==AllocationProbeOwner::Library) {
            ++probe.library;
            if(owner.peeled_helpers)++probe.library_with_helper;
            if(!owner.legacy_library)++probe.legacy_rejected_library;
        } else if(owner.owner==AllocationProbeOwner::Fixture)++probe.fixture;
        else if(owner.owner==AllocationProbeOwner::Other)++probe.other;
        else ++probe.unknown;
        if(probe.record_count<16)probe.records[probe.record_count++]={bytes,owner};
    }
    probe_lock.clear(std::memory_order_release);
}
bool fail(int kind, std::size_t bytes)
{
    if (resolving || !bytes || armed.load(std::memory_order_relaxed) != kind) return false;
    int expected = kind;
    if (!armed.compare_exchange_strong(expected, 0)) return false;
    // Disarm before constructing the exception or entering the caller's handler.
    failed_bytes.store(bytes);
    fired.fetch_add(1);
    char message[128];
    const int n = std::snprintf(message, sizeof(message),
        "PBLAS_ALLOCATION_FAULT kind=%d bytes=%zu\n", kind, bytes);
    if (n > 0) (void)write(STDERR_FILENO, message, std::size_t(n));
    return true;
}
void* allocate(std::size_t size, std::size_t alignment = 0)
{
    const int mode=armed.load(std::memory_order_relaxed);
    const bool matching=!resolving&&probe_enabled.load(std::memory_order_relaxed)&&size==probe_target.load(std::memory_order_relaxed);
    if(!resolving&&(mode==2||mode==3||matching)) {
        AllocationAttribution owner{};
        const bool managed=library_caller(matching?&owner:nullptr);
        if(matching)record_matching(size,owner);
        if(managed) {
            if(mode==2&&fail(2,size))throw std::bad_alloc();
            if(mode==3&&size==target_bytes.load()&&target_ordinal.fetch_sub(1)==1&&fail(3,size))
                throw std::bad_alloc();
        }
    }
    for (;;) {
        void* result = nullptr;
        if (alignment) {
            if (posix_memalign(&result, alignment, size ? size : 1) != 0) result = nullptr;
        } else result = std::malloc(size ? size : 1);
        if (result) return result;
        const auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}
}

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { try { return allocate(n); } catch (...) { return nullptr; } }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { try { return allocate(n); } catch (...) { return nullptr; } }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { try { return allocate(n, std::size_t(a)); } catch (...) { return nullptr; } }
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { try { return allocate(n, std::size_t(a)); } catch (...) { return nullptr; } }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }

namespace ddla {
using MallocFn = ddlaStatus_t (*)(const DdlaHandle_t&, void**, std::size_t);
static MallocFn real_malloc()
{
    static MallocFn fn = next_own<MallocFn>(&ddlaMalloc);
    return fn;
}
ddlaStatus_t ddlaMalloc(const DdlaHandle_t& h, void** pointer, std::size_t bytes)
{
    if (fail(1, bytes)) {
        *pointer = nullptr;
        return ddlaStatus_t::DDLA_STATUS_ALLOC_FAILED;
    }
    const auto fn = real_malloc();
    return fn ? fn(h, pointer, bytes) : ddlaStatus_t::DDLA_STATUS_INTERNAL_ERROR;
}
}

extern "C" int pblas_alloc_failure_prewarm()
{
    ResolutionGuard guard;
    Dl_info info{};
    // Resolve stack walking and symbol lookup before enabling failures.
    void* frames[32];
    (void)backtrace(frames, 32);
    if (dladdr(frames[0], &info)) own_path = info.dli_fname;
    const auto length=readlink("/proc/self/exe",executable,sizeof(executable)-1);
    if(length>0)executable[length]=0;
    return ddla::real_malloc() && own_path ? 1 : 0;
}
extern "C" void pblas_alloc_failure_arm(int kind)
{
    fired.store(0);
    failed_bytes.store(0);
    armed.store(kind);
}
extern "C" void pblas_alloc_failure_disarm() { armed.store(0);probe_enabled.store(false); }
extern "C" unsigned pblas_alloc_failure_fired() { return fired.load(); }
extern "C" std::size_t pblas_alloc_failure_bytes() { return failed_bytes.load(); }

extern "C" void pblas_alloc_failure_arm_host_bytes(std::size_t bytes,unsigned ordinal)
{
    staging_allocation_probe_begin(bytes);
    fired.store(0);failed_bytes.store(0);target_bytes.store(bytes);target_ordinal.store(ordinal);
    armed.store(bytes && ordinal ? 3 : 0);
}
extern "C" void staging_allocation_probe_begin(std::size_t bytes)
{
    probe_enabled.store(false);
    while(probe_lock.test_and_set(std::memory_order_acquire)){}
    probe={};probe_target.store(bytes);probe_lock.clear(std::memory_order_release);
    probe_enabled.store(bytes!=0,std::memory_order_release);
}
extern "C" void staging_allocation_probe_end(AllocationProbeSnapshot* result)
{
    probe_enabled.store(false,std::memory_order_release);
    while(probe_lock.test_and_set(std::memory_order_acquire)){}
    probe.remaining_ordinal=target_ordinal.load();
    if(result)*result=probe;
    probe_lock.clear(std::memory_order_release);
}
extern "C" void staging_allocation_probe_dump(int rank,const char* operation)
{
    AllocationProbeSnapshot result{};staging_allocation_probe_end(&result);
    char line[2048];
    int n=std::snprintf(line,sizeof(line),"ALLOCATION_ATTRIBUTION_SUMMARY operation=%s rank=%d matching=%llu library=%llu fixture=%llu other=%llu unknown=%llu library_with_helper=%llu legacy_rejected_library=%llu remaining_ordinal=%u\n",
        operation?operation:"",rank,(unsigned long long)result.matching,(unsigned long long)result.library,
        (unsigned long long)result.fixture,(unsigned long long)result.other,(unsigned long long)result.unknown,
        (unsigned long long)result.library_with_helper,(unsigned long long)result.legacy_rejected_library,result.remaining_ordinal);
    if(n>0)(void)write(STDERR_FILENO,line,std::min(std::size_t(n),sizeof(line)-1));
    for(unsigned i=0;i<result.record_count;++i) {
        const auto& r=result.records[i];const auto& a=r.attribution;
        n=std::snprintf(line,sizeof(line),"ALLOCATION_ATTRIBUTION_RECORD operation=%s rank=%d bytes=%zu owner=%u legacy_library=%u peeled_helpers=%u first_file=%s first_symbol=%s helper_file=%s owner_file=%s owner_symbol=%s\n",
            operation?operation:"",rank,r.bytes,unsigned(a.owner),a.legacy_library,a.peeled_helpers,
            a.first_file,a.first_symbol,a.helper_file,a.owner_file,a.owner_symbol);
        if(n>0)(void)write(STDERR_FILENO,line,std::min(std::size_t(n),sizeof(line)-1));
    }
}
