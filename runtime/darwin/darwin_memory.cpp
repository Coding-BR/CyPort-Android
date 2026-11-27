#include "darwin_abi.hpp"

#include <sys/mman.h>
#include <sys/prctl.h>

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

int mmap_flags_darwin_to_linux(int dflags) {
    int lflags = 0;
    if (dflags & kDarwinMapShared) lflags |= MAP_SHARED;
    if (dflags & kDarwinMapPrivate) lflags |= MAP_PRIVATE;
    if (dflags & kDarwinMapFixed) lflags |= MAP_FIXED;
    if (dflags & kDarwinMapAnon) lflags |= MAP_ANONYMOUS;
    return lflags;
}

}  // namespace

extern "C" void* darwin_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t offset) {
    int lflags = mmap_flags_darwin_to_linux(flags);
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

extern "C" int darwin_madvise(void* addr, size_t len, int advice) {
    if (advice >= 0 && advice < kAdviceSlots) {
        g_madv_calls[advice].fetch_add(1, std::memory_order_relaxed);
        g_madv_bytes[advice].fetch_add(len, std::memory_order_relaxed);
    }
    // Map Darwin MADV_FREE (5) / MADV_DONTNEED (4) -> Linux MADV_DONTNEED (4)
    int ladvice = advice;
    if (advice == 5 /* MADV_FREE */ || advice == 7 /* MADV_FREE_REUSABLE */) {
        ladvice = MADV_DONTNEED;
    } else if (advice == 8 /* MADV_FREE_REUSE */) {
        return 0;
    }
    int r = ::madvise(addr, len, ladvice);
    if (r < 0) sync_darwin_errno_from_host();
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
    unsigned long long rss[kOwners] = {}, swap[kOwners] = {};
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
    }
    std::fclose(f);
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
             "madvise from the game (Darwin advice numbers): %s",
             rss[kGuest] >> 10, swap[kGuest] >> 10, rss[kHeap] >> 10, swap[kHeap] >> 10, rss[kGpu] >> 10, swap[kGpu] >> 10,
             rss[kGameFiles] >> 10, rss[kOtherAnon] >> 10, swap[kOtherAnon] >> 10, rss[kOtherFiles] >> 10,
             madv[0] ? madv : "none so far");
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
