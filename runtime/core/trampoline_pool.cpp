#include "trampoline_pool.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "logger.hpp"

namespace cyport {
namespace {

constexpr const char* kTag = "CYP_STUB";
constexpr size_t kStubBytes = 24;

struct StubEntry {
    std::string lib;
    std::string sym;
};

std::mutex g_stub_mtx;
std::vector<StubEntry> g_entries;
std::unordered_set<uint32_t> g_logged_calls;
std::vector<void*> g_pages;
uint8_t* g_cur_page = nullptr;
size_t g_cur_used = 0;
size_t g_page_size = 0;

}  // namespace

extern "C" void cyp_on_unresolved_call(uint32_t id, uintptr_t lr, uint64_t x0, uint64_t x1) {
    std::string lib = "?";
    std::string sym = "?";
    bool first_hit = false;
    {
        std::lock_guard lock(g_stub_mtx);
        if (id < g_entries.size()) {
            lib = g_entries[id].lib;
            sym = g_entries[id].sym;
        }
        first_hit = g_logged_calls.insert(id).second;
    }
    if (first_hit) {
        CYP_LOGW(kTag, "CALL UNRESOLVED [%s] %s (LR=0x%llx, x0=0x%llx, x1=0x%llx)",
                 lib.c_str(), sym.c_str(),
                 static_cast<unsigned long long>(lr),
                 static_cast<unsigned long long>(x0),
                 static_cast<unsigned long long>(x1));
    }
}

#if defined(__aarch64__)
extern "C" void cyp_unresolved_trampoline_entry();
__asm__(
    ".text\n"
    ".align 4\n"
    ".global cyp_unresolved_trampoline_entry\n"
    ".type cyp_unresolved_trampoline_entry, %function\n"
    "cyp_unresolved_trampoline_entry:\n"
    "  stp x29, x30, [sp, #-64]!\n"
    "  mov x29, sp\n"
    "  stp x2, x3, [sp, #16]\n"
    "  stp x4, x5, [sp, #32]\n"
    "  mov x3, x1\n"   // arg3: orig x1
    "  mov x2, x0\n"   // arg2: orig x0
    "  mov x1, x30\n"  // arg1: caller LR
    "  mov w0, w16\n"  // arg0: stub id
    "  bl  cyp_on_unresolved_call\n"
    "  ldp x4, x5, [sp, #32]\n"
    "  ldp x2, x3, [sp, #16]\n"
    "  ldp x29, x30, [sp], #64\n"
    "  mov x0, #0\n"
    "  mov x1, #0\n"
    "  fmov d0, xzr\n"
    "  ret\n"
);
#else
extern "C" void cyp_unresolved_trampoline_entry() {}
#endif

TrampolinePool::~TrampolinePool() {
    std::lock_guard lock(g_stub_mtx);
    for (void* p : g_pages) {
        if (p && g_page_size > 0) munmap(p, g_page_size);
    }
    g_pages.clear();
    g_cur_page = nullptr;
    g_cur_used = 0;
}

void* TrampolinePool::allocate_stub(const std::string& lib_name, const std::string& sym_name) {
    std::lock_guard lock(g_stub_mtx);
    if (g_page_size == 0) g_page_size = static_cast<size_t>(getpagesize());

    if (!g_cur_page || g_cur_used + kStubBytes > g_page_size) {
        void* p = mmap(nullptr, g_page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return nullptr;
        g_pages.push_back(p);
        g_cur_page = static_cast<uint8_t*>(p);
        g_cur_used = 0;
    }

    uint32_t id = static_cast<uint32_t>(g_entries.size());
    g_entries.push_back({lib_name, sym_name});

    uint8_t* slot = g_cur_page + g_cur_used;
    g_cur_used += kStubBytes;

    // Temporarily RW to emit stub, then RX
    mprotect(g_cur_page, g_page_size, PROT_READ | PROT_WRITE);

    // ARM64 stub:
    // +0: movz w16, #(id & 0xFFFF)          -> 0x52800010 | ((id & 0xFFFF) << 5)
    // +4: movk w16, #((id>>16)&0xFFFF),lsl16 -> 0x72A00010 | (((id >> 16) & 0xFFFF) << 5)
    // +8: ldr  x17, [pc, #8]                -> 0x58000051
    // +12: br  x17                          -> 0xD61F0220
    // +16: .quad cyp_unresolved_trampoline_entry
    uint32_t insn0 = 0x52800010u | ((id & 0xFFFFu) << 5);
    uint32_t insn1 = 0x72A00010u | (((id >> 16) & 0xFFFFu) << 5);
    uint32_t insn2 = 0x58000051u;
    uint32_t insn3 = 0xD61F0220u;
    uint64_t target = reinterpret_cast<uint64_t>(&cyp_unresolved_trampoline_entry);

    std::memcpy(slot + 0, &insn0, 4);
    std::memcpy(slot + 4, &insn1, 4);
    std::memcpy(slot + 8, &insn2, 4);
    std::memcpy(slot + 12, &insn3, 4);
    std::memcpy(slot + 16, &target, 8);

    mprotect(g_cur_page, g_page_size, PROT_READ | PROT_EXEC);
    __builtin___clear_cache(reinterpret_cast<char*>(slot), reinterpret_cast<char*>(slot + kStubBytes));
    return slot;
}

size_t TrampolinePool::stub_count() const {
    std::lock_guard lock(g_stub_mtx);
    return g_entries.size();
}

}  // namespace cyport
