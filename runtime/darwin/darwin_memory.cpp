#include "darwin_abi.hpp"

#include <sys/mman.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../core/logger.hpp"

#ifndef PR_SET_VMA
#define PR_SET_VMA 0x53564d41
#define PR_SET_VMA_ANON_NAME 0
#endif

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_MEM";

// Anonymous memory the game maps itself carries this name in /proc/self/smaps ("[anon:cyp_guest]"), so
// darwin_log_memory_owners() can tell the engine's own pools from the runtime's allocations.
constexpr char kGuestVmaName[] = "cyp_guest";

// madvise() calls of the game by Darwin advice value (0..15): how often and over how many bytes. Shows whether
// the engine hands memory back at all, and which advice values it really uses.
constexpr int kAdviceSlots = 16;
std::atomic<uint64_t> g_madv_calls[kAdviceSlots];
std::atomic<uint64_t> g_madv_bytes[kAdviceSlots];
std::atomic<uint64_t> g_madv_logged{0};  // bit n: advice n (64 = any other value) already named in the log

// Darwin <sys/mman.h> madvise advice values (xnu bsd/sys/mman.h).
constexpr int kDarwinMadvNormal = 0, kDarwinMadvRandom = 1, kDarwinMadvSequential = 2, kDarwinMadvWillNeed = 3,
              kDarwinMadvDontNeed = 4, kDarwinMadvFree = 5, kDarwinMadvZeroWiredPages = 6,
              kDarwinMadvFreeReusable = 7, kDarwinMadvFreeReuse = 8, kDarwinMadvCanReuse = 9, kDarwinMadvPageout = 10,
              kDarwinMadvZero = 11;

// Linux values newer than some headers.
#ifndef MADV_FREE
#define MADV_FREE 8
#endif
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

// Darwin mmap() flags beyond those in darwin_abi.hpp (xnu bsd/sys/mman.h).
constexpr int kDarwinMapRename = 0x0020, kDarwinMapNoReserve = 0x0040, kDarwinMapNoExtend = 0x0100,
              kDarwinMapHasSemaphore = 0x0200, kDarwinMapNoCache = 0x0400, kDarwinMapResilientCodesign = 0x2000,
              kDarwinMapResilientMedia = 0x4000, kDarwinMap32Bit = 0x8000, kDarwinMapTranslatedAllowExecute = 0x20000,
              kDarwinMapUnix03 = 0x40000, kDarwinMapTpro = 0x80000;
std::atomic<uint32_t> g_mmap_flags_logged{0};  // flag bits already named in the log

const char* darwin_mmap_flag_name(int bit) {
    switch (bit) {
        case kDarwinMapRename: return "MAP_RENAME";
        case kDarwinMapNoExtend: return "MAP_NOEXTEND";
        case kDarwinMapHasSemaphore: return "MAP_HASSEMAPHORE";
        case kDarwinMapNoCache: return "MAP_NOCACHE";
        case kDarwinMapResilientCodesign: return "MAP_RESILIENT_CODESIGN";
        case kDarwinMapResilientMedia: return "MAP_RESILIENT_MEDIA";
        case kDarwinMap32Bit: return "MAP_32BIT";
        case kDarwinMapTranslatedAllowExecute: return "MAP_TRANSLATED_ALLOW_EXECUTE";
        case kDarwinMapUnix03: return "MAP_UNIX03";
        case kDarwinMapTpro: return "MAP_TPRO";
        default: return "unknown";
    }
}

// Shared, private, fixed, anonymous and no-reserve have Linux equivalents; MAP_JIT is handled by darwin_mmap. Any
// other bit (hints such as MAP_NOCACHE, or flags Linux has no counterpart for) is dropped and named in the log once.
int mmap_flags_darwin_to_linux(int dflags, void* addr, size_t len) {
    int lflags = 0;
    if (dflags & kDarwinMapShared) lflags |= MAP_SHARED;
    if (dflags & kDarwinMapPrivate) lflags |= MAP_PRIVATE;
    if (dflags & kDarwinMapFixed) lflags |= MAP_FIXED;
    if (dflags & kDarwinMapAnon) lflags |= MAP_ANONYMOUS;
    if (dflags & kDarwinMapNoReserve) lflags |= MAP_NORESERVE;
    const uint32_t dropped = static_cast<uint32_t>(dflags) & ~static_cast<uint32_t>(
        kDarwinMapShared | kDarwinMapPrivate | kDarwinMapFixed | kDarwinMapAnon | kDarwinMapNoReserve | kDarwinMapJit);
    for (uint32_t rest = dropped; rest != 0; rest &= rest - 1) {
        const uint32_t bit = rest & (~rest + 1);
        if (g_mmap_flags_logged.fetch_or(bit, std::memory_order_relaxed) & bit) continue;
        CYP_LOGW(kTag, "mmap flag 0x%x (%s) has no Linux counterpart and is dropped (first seen: addr=%p len=%zu, "
                 "flags=0x%x); logged once", bit, darwin_mmap_flag_name(static_cast<int>(bit)), addr, len, dflags);
    }
    return lflags;
}

void log_advice_once(int advice, const char* what, void* addr, size_t len) {
    const uint64_t bit = uint64_t{1} << (advice >= 0 && advice < 63 ? advice : 63);
    if (g_madv_logged.fetch_or(bit, std::memory_order_relaxed) & bit) return;
    CYP_LOGW(kTag, "madvise(%p, %zu, Darwin advice %d): %s; logged once", addr, len, advice, what);
}

// MADV_ZERO: the range reads as zeros afterwards. Whole pages inside it are dropped (MADV_DONTNEED gives
// zero-filled pages on the next touch for the private anonymous memory the game's allocators use, without
// committing them); the partial pages at the two ends are cleared in place.
int madvise_zero(void* addr, size_t len) {
    const auto page = static_cast<uintptr_t>(getpagesize());
    const auto start = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t end = start + len;
    const uintptr_t inner_lo = (start + page - 1) & ~(page - 1);
    const uintptr_t inner_hi = end & ~(page - 1);
    if (inner_lo >= inner_hi) {
        std::memset(addr, 0, len);
        return 0;
    }
    if (::madvise(reinterpret_cast<void*>(inner_lo), inner_hi - inner_lo, MADV_DONTNEED) != 0) return -1;
    std::memset(addr, 0, inner_lo - start);
    std::memset(reinterpret_cast<void*>(inner_hi), 0, end - inner_hi);
    return 0;
}

}  // namespace

extern "C" void* darwin_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t offset) {
    int lflags = mmap_flags_darwin_to_linux(flags, addr, len);
    // On Darwin, MAP_JIT requests RWX; Android requires W^X or RW first.
    int effective_prot = prot;
    if ((flags & kDarwinMapJit) && (prot & PROT_EXEC) && (prot & PROT_WRITE)) {
        CYP_LOGW(kTag, "MAP_JIT RWX requested (len=%zu); mapping RW first", len);
        effective_prot = PROT_READ | PROT_WRITE;
    }
    void* p = ::mmap(addr, len, effective_prot, lflags, fd, offset);
    if (p == MAP_FAILED) {
        sync_darwin_errno_from_host();
        CYP_LOGW(kTag, "mmap FAILED(addr=%p, len=%zu [0x%zx], prot=0x%x, flags=0x%x, fd=%d) errno=%d",
                 addr, len, len, prot, flags, fd, errno);
    } else {
        // A name for the memory statistics only; a kernel without anonymous VMA names refuses it and nothing changes.
        if (lflags & MAP_ANONYMOUS) ::prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, p, len, kGuestVmaName);
        if (len >= (64ULL << 20)) CYP_LOGI(kTag, "mmap(len=%zu [0x%zx], prot=0x%x) -> %p", len, len, prot, p);
    }
    return p;
}

extern "C" int darwin_munmap(void* addr, size_t len) {
    int r = ::munmap(addr, len);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_mprotect(void* addr, size_t len, int prot) {
    int r = ::mprotect(addr, len, prot);
    if (r < 0) sync_darwin_errno_from_host();
    if (r == 0 && (prot & PROT_EXEC)) {
        __builtin___clear_cache(static_cast<char*>(addr), static_cast<char*>(addr) + len);
    }
    return r;
}

// Every Darwin advice value is translated by meaning, not passed through as a number (Darwin 4 = "deactivate, keep
// the data" is Linux 4 = "drop the data"; Darwin 5..11 are other things than Linux 5..11):
//   NORMAL / RANDOM / SEQUENTIAL / WILLNEED (0-3)  -> the same Linux hints.
//   DONTNEED (4)          -> MADV_COLD: xnu only deactivates the pages, their contents stay (no-op where the
//                            kernel lacks MADV_COLD).
//   FREE (5), FREE_REUSABLE (7) -> MADV_FREE: the contents may be dropped lazily, the pages count as free;
//                            MADV_DONTNEED where MADV_FREE is refused (EINVAL: shared or file-backed memory).
//   FREE_REUSE (8)        -> nothing: Linux takes a lazily freed page back on the first write by itself.
//   CAN_REUSE (9)         -> 0 ("can be reused"), as xnu answers for anonymous private memory.
//   ZERO_WIRED_PAGES (6)  -> nothing (no wired pages here).
//   PAGEOUT (10)          -> MADV_PAGEOUT, MADV_COLD where refused; contents stay either way.
//   ZERO (11)             -> the range reads as zeros (madvise_zero).
//   anything else         -> EINVAL, as xnu; named in the log once per value.
extern "C" int darwin_madvise(void* addr, size_t len, int advice) {
    if (advice >= 0 && advice < kAdviceSlots) {
        g_madv_calls[advice].fetch_add(1, std::memory_order_relaxed);
        g_madv_bytes[advice].fetch_add(len, std::memory_order_relaxed);
    }
    int r = 0;
    switch (advice) {
        case kDarwinMadvNormal: r = ::madvise(addr, len, MADV_NORMAL); break;
        case kDarwinMadvRandom: r = ::madvise(addr, len, MADV_RANDOM); break;
        case kDarwinMadvSequential: r = ::madvise(addr, len, MADV_SEQUENTIAL); break;
        case kDarwinMadvWillNeed: r = ::madvise(addr, len, MADV_WILLNEED); break;
        case kDarwinMadvDontNeed:
            r = ::madvise(addr, len, MADV_COLD);
            if (r != 0 && errno == EINVAL) {
                log_advice_once(advice, "MADV_COLD refused by the kernel, treated as a hint only", addr, len);
                r = 0;
            }
            break;
        case kDarwinMadvFree:
        case kDarwinMadvFreeReusable:
            r = ::madvise(addr, len, MADV_FREE);
            if (r != 0 && errno == EINVAL) {
                log_advice_once(advice, "MADV_FREE refused (EINVAL: not private anonymous memory?), MADV_DONTNEED used "
                                "instead", addr, len);
                r = ::madvise(addr, len, MADV_DONTNEED);
            }
            break;
        case kDarwinMadvFreeReuse:
            return 0;
        case kDarwinMadvCanReuse:
        case kDarwinMadvZeroWiredPages:
            log_advice_once(advice, advice == kDarwinMadvCanReuse ? "answered 0 (reusable)" : "no-op (no wired pages)",
                            addr, len);
            return 0;
        case kDarwinMadvPageout:
            r = ::madvise(addr, len, MADV_PAGEOUT);
            if (r != 0 && errno == EINVAL) r = ::madvise(addr, len, MADV_COLD);
            if (r != 0 && errno == EINVAL) r = 0;  // a hint: contents stay either way
            break;
        case kDarwinMadvZero:
            log_advice_once(advice, "MADV_ZERO: whole pages dropped (zero-filled on next touch), partial pages cleared",
                            addr, len);
            r = madvise_zero(addr, len);
            break;
        default:
            log_advice_once(advice, "unknown advice, EINVAL returned", addr, len);
            errno = EINVAL;
            r = -1;
            break;
    }
    if (r < 0) {
        const int err = errno;
        const uint64_t bit = uint64_t{1} << (advice >= 0 && advice < 63 ? advice : 63);
        static std::atomic<uint64_t> s_failure_logged{0};
        if (!(s_failure_logged.fetch_or(bit, std::memory_order_relaxed) & bit) && advice >= 0 && advice < kAdviceSlots) {
            CYP_LOGW(kTag, "madvise(%p, %zu, Darwin advice %d) failed: errno %d (first failure of this advice)", addr,
                     len, advice, err);
        }
        errno = err;
        sync_darwin_errno_from_host();
    }
    return r;
}

// One line with the process's memory by owner: resident and swapped megabytes of every kind of mapping in
// /proc/self/smaps. Reading that file takes tens of milliseconds in a process this size, so the caller runs this on
// a thread of its own, about once a minute.
extern "C" void darwin_log_memory_owners() {
    FILE* f = std::fopen("/proc/self/smaps", "re");
    if (!f) {
        CYP_LOGW(kTag, "Memory by owner: /proc/self/smaps is not readable (errno %d)", errno);
        return;
    }
    enum Owner { kGuest, kHeap, kGpu, kGameFiles, kOtherAnon, kOtherFiles, kOwners };
    // LazyFree: pages given back with MADV_FREE (Darwin FREE / FREE_REUSABLE) that the kernel has not reclaimed yet.
    // They still count in Rss but are free memory; the resident figures below leave them out.
    unsigned long long rss[kOwners] = {}, swap[kOwners] = {}, lazy[kOwners] = {};
    Owner cur = kOtherAnon;
    char line[768];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long a = 0, b = 0;
        char perms[8];
        int name_at = 0;
        if (std::sscanf(line, "%lx-%lx %7s %*s %*s %*s %n", &a, &b, perms, &name_at) == 3 && name_at > 0) {
            const char* name = line + name_at;
            if (std::strstr(name, kGuestVmaName)) cur = kGuest;
            else if (std::strstr(name, "[anon:scudo") || std::strstr(name, "[anon:libc_malloc") || std::strstr(name, "[heap]")) cur = kHeap;
            else if (std::strstr(name, "kgsl")) cur = kGpu;
            else if (name[0] == '/') cur = (std::strstr(name, ".archive") || std::strstr(name, "Cyberpunk2077")) ? kGameFiles : kOtherFiles;
            else cur = kOtherAnon;
            continue;
        }
        unsigned long long kb = 0;
        if (std::sscanf(line, "Rss: %llu kB", &kb) == 1) rss[cur] += kb;
        else if (std::sscanf(line, "Swap: %llu kB", &kb) == 1) swap[cur] += kb;
        else if (std::sscanf(line, "LazyFree: %llu kB", &kb) == 1) lazy[cur] += kb;
    }
    std::fclose(f);
    unsigned long long lazy_other = 0;
    for (int o = 0; o < kOwners; ++o) {
        rss[o] -= std::min(rss[o], lazy[o]);
        if (o != kGuest) lazy_other += lazy[o];
    }
    char madv[224] = "";
    size_t used = 0;
    for (int i = 0; i < kAdviceSlots && used < sizeof(madv) - 48; ++i) {
        const uint64_t n = g_madv_calls[i].load(std::memory_order_relaxed);
        if (!n) continue;
        used += static_cast<size_t>(std::snprintf(madv + used, sizeof(madv) - used, "%sadvice %d: %llu calls over %llu MiB",
                                                  used ? ", " : "", i, static_cast<unsigned long long>(n),
                                                  static_cast<unsigned long long>(g_madv_bytes[i].load(std::memory_order_relaxed) >> 20)));
    }
    CYP_LOGI(kTag, "Memory by owner, resident + swapped MiB: game's own mappings %llu + %llu | malloc heap %llu + %llu | "
             "GPU memory mapped %llu + %llu | game files %llu | other anonymous %llu + %llu | other files %llu | "
             "lazily freed (MADV_FREE, not counted above): game %llu, rest %llu | "
             "madvise from the game (Darwin advice numbers): %s",
             rss[kGuest] >> 10, swap[kGuest] >> 10, rss[kHeap] >> 10, swap[kHeap] >> 10, rss[kGpu] >> 10, swap[kGpu] >> 10,
             rss[kGameFiles] >> 10, rss[kOtherAnon] >> 10, swap[kOtherAnon] >> 10, rss[kOtherFiles] >> 10,
             lazy[kGuest] >> 10, lazy_other >> 10, madv[0] ? madv : "none so far");
}

extern "C" void darwin_memset_pattern16(void* b, const void* pattern16, size_t len) {
    auto* dst = static_cast<uint8_t*>(b);
    const auto* pat = static_cast<const uint8_t*>(pattern16);
    while (len >= 16) {
        std::memcpy(dst, pat, 16);
        dst += 16;
        len -= 16;
    }
    if (len > 0) {
        std::memcpy(dst, pat, len);
    }
}

extern "C" void darwin_bzero(void* s, size_t n) {
    std::memset(s, 0, n);
}

}  // namespace cyport::darwin
