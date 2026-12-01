#include "libcxx_bridge.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <locale>
#include <mutex>
#include <new>
#include <random>
#include <regex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"
#include "darwin_abi.hpp"

// Direct declarations of NDK libc++abi / libc++ symbols that have identical C++ ABI
extern "C" {
void* __cxa_allocate_exception(size_t thrown_size);
void __cxa_free_exception(void* thrown_exception);
void __cxa_throw(void* thrown_exception, void* tinfo, void (*dest)(void*));
void* __cxa_begin_catch(void* exceptionObject);
void __cxa_end_catch();
void __cxa_rethrow();
void __cxa_bad_typeid();
void __cxa_pure_virtual();
int __cxa_atexit(void (*func)(void*), void* arg, void* dso_handle);
int __cxa_guard_acquire(uint64_t* guard);
void __cxa_guard_release(uint64_t* guard);
void __cxa_guard_abort(uint64_t* guard);
void* __dynamic_cast(const void* sub, const void* src, const void* dst, ptrdiff_t src2dst_offset);
int __gxx_personality_v0(int, int, uint64_t, void*, void*);
void _Unwind_Resume(void*);
}

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_CXX";

using NewFn = void* (*)(size_t);
using DeleteFn = void (*)(void*);

loader::SymbolResolver* g_resolver = nullptr;

// The guest's operator new / delete (whatever "__Znwm" / "__ZdlPv" bind to, the host's unless an image overrides
// them), so that strings the bridge grows can be freed by the game and vice versa. Resolved once, on first use: by
// then every image is mapped and bound (only guest code calls the bridge). Until the runtime audit of 2026-11-30
// every allocation looked the symbols up again (two std::string temporaries and the resolver's maps per call).
std::atomic<NewFn> g_guest_new{nullptr};
std::atomic<DeleteFn> g_guest_delete{nullptr};
std::mutex g_guest_alloc_mtx;  // first resolution only

NewFn guest_new_fn() {
    if (NewFn fn = g_guest_new.load(std::memory_order_acquire)) return fn;
    if (!g_resolver) return static_cast<NewFn>(&::operator new);  // before register_libcxx_symbols: not cached
    std::lock_guard lock(g_guest_alloc_mtx);
    NewFn fn = g_guest_new.load(std::memory_order_relaxed);
    if (!fn) {
        void* p = g_resolver->resolve("<WEAK_LOOKUP>", "__Znwm", true);
        fn = p ? reinterpret_cast<NewFn>(p) : static_cast<NewFn>(&::operator new);
        g_guest_new.store(fn, std::memory_order_release);
    }
    return fn;
}

DeleteFn guest_delete_fn() {
    if (DeleteFn fn = g_guest_delete.load(std::memory_order_acquire)) return fn;
    if (!g_resolver) return static_cast<DeleteFn>(&::operator delete);
    std::lock_guard lock(g_guest_alloc_mtx);
    DeleteFn fn = g_guest_delete.load(std::memory_order_relaxed);
    if (!fn) {
        void* p = g_resolver->resolve("<WEAK_LOOKUP>", "__ZdlPv", true);
        fn = p ? reinterpret_cast<DeleteFn>(p) : static_cast<DeleteFn>(&::operator delete);
        g_guest_delete.store(fn, std::memory_order_release);
    }
    return fn;
}

void* guest_alloc(size_t sz) { return guest_new_fn()(sz); }

void guest_free(void* p) {
    if (p) guest_delete_fn()(p);
}

// Log-line budget for messages that can come once per call: the first 16, then the 32nd, 64th, ... (n = 1-based).
bool log_this_occurrence(uint64_t n) { return n <= 16 || (n & (n - 1)) == 0; }

// Exact Apple ARM64 std::__1::basic_string<char> layout (_LIBCPP_ABI_ALTERNATE_STRING_LAYOUT, 24 bytes)
struct alignas(8) DarwinString {
    static constexpr size_t kShortCap = 22;
    static constexpr uint64_t kLongFlag64 = 1ULL << 63;
    static constexpr uint8_t kLongFlagByte = 0x80u;

    union {
        struct {
            char data[23];
            uint8_t size;
        } s;
        struct {
            char* data;
            size_t size;
            size_t cap;  // MSB = 1 when long
        } l;
    };

    bool is_long() const { return (s.size & kLongFlagByte) != 0; }
    size_t size() const { return is_long() ? l.size : static_cast<size_t>(s.size); }
    // libc++ keeps the allocated element count in the long form's cap field, so the usable capacity is one less
    // (the terminator). Up to 0.1.132 this returned the count itself: a string the game had allocated and a bridge
    // call then filled to exactly that many characters got its terminator written one byte past the allocation.
    size_t capacity() const { return is_long() ? (l.cap & ~kLongFlag64) - 1 : kShortCap; }
    const char* data() const { return is_long() ? l.data : s.data; }
    char* mutable_data() { return is_long() ? l.data : s.data; }

    void set_short_size(size_t n) { s.size = static_cast<uint8_t>(n); }

    void init_empty() {
        std::memset(this, 0, sizeof(*this));
    }

    void assign_bytes(const char* src, size_t n) {
        if (n <= capacity()) {
            char* dst = mutable_data();
            if (n > 0 && src) std::memmove(dst, src, n);
            dst[n] = '\0';
            if (is_long()) l.size = n;
            else set_short_size(n);
            return;
        }
        size_t new_cap = std::max(n, capacity() * 2);
        new_cap = (new_cap + 15) & ~size_t{15};
        char* buf = static_cast<char*>(guest_alloc(new_cap + 1));
        if (n > 0 && src) std::memcpy(buf, src, n);
        buf[n] = '\0';
        if (is_long() && l.data) guest_free(l.data);
        l.data = buf;
        l.size = n;
        l.cap = (new_cap + 1) | kLongFlag64;
    }

    void reserve(size_t req) {
        if (req <= capacity()) return;
        size_t new_cap = std::max(req, capacity() * 2);
        new_cap = (new_cap + 15) & ~size_t{15};
        char* buf = static_cast<char*>(guest_alloc(new_cap + 1));
        size_t cur_sz = size();
        if (cur_sz > 0) std::memcpy(buf, data(), cur_sz);
        buf[cur_sz] = '\0';
        if (is_long() && l.data) guest_free(l.data);
        l.data = buf;
        l.size = cur_sz;
        l.cap = (new_cap + 1) | kLongFlag64;
    }

    void destroy() {
        if (is_long() && l.data) {
            guest_free(l.data);
            l.data = nullptr;
        }
    }
};
static_assert(sizeof(DarwinString) == 24);

void dstr_dtor(DarwinString* self) {
    if (self) self->destroy();
}

DarwinString* dstr_assign_cstr(DarwinString* self, const char* s) {
    self->assign_bytes(s, s ? std::strlen(s) : 0);
    return self;
}

DarwinString* dstr_assign_nc(DarwinString* self, size_t n, char c) {
    self->reserve(n);
    char* dst = self->mutable_data();
    std::memset(dst, c, n);
    dst[n] = '\0';
    if (self->is_long()) self->l.size = n;
    else self->set_short_size(n);
    return self;
}

DarwinString* dstr_assign_copy(DarwinString* self, const DarwinString* other) {
    if (self != other) {
        self->assign_bytes(other->data(), other->size());
    }
    return self;
}

DarwinString* dstr_assign_char(DarwinString* self, char c) {
    self->assign_bytes(&c, 1);
    return self;
}

DarwinString* dstr_append_cstr(DarwinString* self, const char* s) {
    size_t add = s ? std::strlen(s) : 0;
    size_t cur = self->size();
    self->reserve(cur + add);
    char* dst = self->mutable_data();
    if (add > 0) std::memcpy(dst + cur, s, add);
    dst[cur + add] = '\0';
    if (self->is_long()) self->l.size = cur + add;
    else self->set_short_size(cur + add);
    return self;
}

DarwinString* dstr_append_n(DarwinString* self, const char* s, size_t n) {
    size_t cur = self->size();
    self->reserve(cur + n);
    char* dst = self->mutable_data();
    if (n > 0 && s) std::memcpy(dst + cur, s, n);
    dst[cur + n] = '\0';
    if (self->is_long()) self->l.size = cur + n;
    else self->set_short_size(cur + n);
    return self;
}

void dstr_push_back(DarwinString* self, char c) {
    dstr_append_n(self, &c, 1);
}

DarwinString* dstr_resize_c(DarwinString* self, size_t n, char c) {
    size_t cur = self->size();
    if (n > cur) {
        self->reserve(n);
        std::memset(self->mutable_data() + cur, c, n - cur);
    }
    self->mutable_data()[n] = '\0';
    if (self->is_long()) self->l.size = n;
    else self->set_short_size(n);
    return self;
}

void dstr_reserve(DarwinString* self, size_t cap) {
    self->reserve(cap);
}

DarwinString* dstr_erase(DarwinString* self, size_t pos, size_t n) {
    size_t cur = self->size();
    if (pos >= cur) return self;
    size_t rem = std::min(n, cur - pos);
    char* d = self->mutable_data();
    std::memmove(d + pos, d + pos + rem, cur - pos - rem + 1);
    size_t ns = cur - rem;
    if (self->is_long()) self->l.size = ns;
    else self->set_short_size(ns);
    return self;
}

DarwinString* dstr_insert_n(DarwinString* self, size_t pos, const char* s, size_t n) {
    size_t cur = self->size();
    if (pos > cur) pos = cur;
    self->reserve(cur + n);
    char* d = self->mutable_data();
    std::memmove(d + pos + n, d + pos, cur - pos + 1);
    if (n > 0 && s) std::memcpy(d + pos, s, n);
    size_t ns = cur + n;
    if (self->is_long()) self->l.size = ns;
    else self->set_short_size(ns);
    return self;
}

DarwinString* dstr_insert_cstr(DarwinString* self, size_t pos, const char* s) {
    return dstr_insert_n(self, pos, s, s ? std::strlen(s) : 0);
}

DarwinString* dstr_replace_n(DarwinString* self, size_t pos, size_t n1, const char* s, size_t n2) {
    dstr_erase(self, pos, n1);
    return dstr_insert_n(self, pos, s, n2);
}

size_t dstr_find(const DarwinString* self, char c, size_t pos) {
    size_t sz = self->size();
    const char* d = self->data();
    for (size_t i = pos; i < sz; ++i) {
        if (d[i] == c) return i;
    }
    return size_t(-1);
}

size_t dstr_rfind(const DarwinString* self, char c, size_t pos) {
    size_t sz = self->size();
    if (sz == 0) return size_t(-1);
    size_t i = std::min(pos, sz - 1);
    const char* d = self->data();
    while (true) {
        if (d[i] == c) return i;
        if (i == 0) break;
        --i;
    }
    return size_t(-1);
}

int dstr_compare_cstr(const DarwinString* self, const char* s) {
    std::string_view a(self->data(), self->size());
    std::string_view b(s ? s : "");
    return a.compare(b);
}

int dstr_compare_sub(const DarwinString* self, size_t p1, size_t n1, const DarwinString* other, size_t p2, size_t n2) {
    std::string_view a(self->data(), self->size());
    std::string_view b(other->data(), other->size());
    return a.substr(p1, n1).compare(b.substr(p2, n2));
}

DarwinString dstr_concat_cstr_dstr(const char* lhs, const DarwinString* rhs) {
    DarwinString out;
    out.init_empty();
    dstr_append_cstr(&out, lhs);
    dstr_append_n(&out, rhs->data(), rhs->size());
    return out;
}

template <typename T>
DarwinString darwin_to_string_fmt(const char* fmt, T val) {
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), fmt, val);
    DarwinString out;
    out.init_empty();
    if (n > 0) out.assign_bytes(buf, static_cast<size_t>(n));
    return out;
}

DarwinString d_to_string_i(int v) { return darwin_to_string_fmt("%d", v); }
DarwinString d_to_string_u(unsigned v) { return darwin_to_string_fmt("%u", v); }
DarwinString d_to_string_l(long v) { return darwin_to_string_fmt("%ld", v); }
DarwinString d_to_string_ul(unsigned long v) { return darwin_to_string_fmt("%lu", v); }
DarwinString d_to_string_ll(long long v) { return darwin_to_string_fmt("%lld", v); }
DarwinString d_to_string_ull(unsigned long long v) { return darwin_to_string_fmt("%llu", v); }

unsigned long long d_stoull(const DarwinString* s, size_t* idx, int base) {
    std::string tmp(s->data(), s->size());
    return std::stoull(tmp, idx, base);
}

// Apple filesystem::path wraps a single 24-byte DarwinString
struct DarwinPath {
    DarwinString pn;
};

std::string_view dpath_filename(const DarwinPath* p) {
    if (!p) return {};
    const char* s = p->pn.data();
    size_t n = p->pn.size();
    std::filesystem::path fp(std::string_view(s, n));
    std::string r = fp.filename().string();
    if (r.empty() || r.size() > n || std::memcmp(s + (n - r.size()), r.data(), r.size()) != 0) return {};
    return std::string_view(s + (n - r.size()), r.size());
}

std::string_view dpath_parent(const DarwinPath* p) {
    if (!p) return {};
    const char* s = p->pn.data();
    size_t n = p->pn.size();
    std::filesystem::path fp(std::string_view(s, n));
    std::string r = fp.parent_path().string();
    if (r.empty() || r.size() > n || std::memcmp(s, r.data(), r.size()) != 0) return {};
    return std::string_view(s, r.size());
}

std::string_view dpath_stem(const DarwinPath* p) {
    std::string_view fn = dpath_filename(p);
    if (fn.empty()) return {};
    std::filesystem::path fp(fn);
    std::string r = fp.stem().string();
    if (r.empty() || r.size() > fn.size() || std::memcmp(fn.data(), r.data(), r.size()) != 0) return {};
    return std::string_view(fn.data(), r.size());
}

int dpath_compare(const DarwinPath* p, std::string_view sv) {
    std::filesystem::path fp(std::string_view(p->pn.data(), p->pn.size()));
    return fp.compare(std::filesystem::path(sv));
}

struct DarwinErrorCode {
    int val;
    const std::error_category* cat;
};

struct DarwinFileStatus {
    int type;
    unsigned perms;
};

DarwinFileStatus d_fs_status(const DarwinPath* p, DarwinErrorCode* ec) {
    std::error_code lec;
    std::filesystem::path fp(std::string_view(p->pn.data(), p->pn.size()));
    auto st = std::filesystem::status(fp, lec);
    // The game asks this per file it opens: rate-limited (it was one line per call).
    static std::atomic<uint64_t> s_calls{0};
    const uint64_t n = s_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (log_this_occurrence(n)) {
        CYP_LOGI(kTag, "fs::status('%s') -> type=%d ec=%d (call %llu; logged: the first 16, then every power of two)",
                 p->pn.data(), static_cast<int>(st.type()), lec.value(), static_cast<unsigned long long>(n));
    }
    if (ec) {
        ec->val = lec.value();
        ec->cat = &lec.category();
    }
    return {static_cast<int>(st.type()), static_cast<unsigned>(st.permissions())};
}

DarwinString d_error_code_message(const DarwinErrorCode* ec) {
    std::string msg = ec && ec->cat ? ec->cat->message(ec->val) : std::strerror(ec ? ec->val : 0);
    DarwinString out;
    out.init_empty();
    out.assign_bytes(msg.data(), msg.size());
    return out;
}

void d_logic_error_ctor_dstr(std::logic_error* self, const DarwinString* s) {
    new (self) std::logic_error(std::string(s->data(), s->size()));
}

void d_call_once(volatile unsigned long* flag, void* arg, void (*func)(void*)) {
    constexpr unsigned long kPending = 1UL;
    constexpr unsigned long kDone = ~0UL;
    if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) == kDone) return;
    static std::mutex s_mtx;
    static std::condition_variable s_cv;
    std::unique_lock lock(s_mtx);
    while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) == kPending) {
        s_cv.wait(lock);
    }
    if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) == kDone) return;
    __atomic_store_n(flag, kPending, __ATOMIC_RELAXED);
    lock.unlock();
    try {
        if (func) func(arg);
    } catch (...) {
        lock.lock();
        __atomic_store_n(flag, 0UL, __ATOMIC_RELEASE);
        s_cv.notify_all();
        throw;
    }
    lock.lock();
    __atomic_store_n(flag, kDone, __ATOMIC_RELEASE);
    s_cv.notify_all();
}

#if defined(__aarch64__)
extern "C" void cyp_verbose_abort_stk(const char* fmt, void* stk) {
    struct Aarch64VaList { void* stack; void* gr_top; void* vr_top; int gr_offs; int vr_offs; };
    Aarch64VaList v{stk, nullptr, nullptr, 0, 0};
    va_list ap;
    std::memcpy(&ap, &v, sizeof(ap));
    char buf[1024];
    std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "libcpp verbose abort", ap);
    CYP_LOGE(kTag, "%s", buf);
    std::abort();
}
extern "C" void d_verbose_abort(const char* fmt, ...);
__asm__(
    ".text\n"
    ".align 2\n"
    ".global d_verbose_abort\n"
    "d_verbose_abort:\n"
    "  mov x1, sp\n"
    "  b cyp_verbose_abort_stk\n"
);
#else
void d_verbose_abort(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char buf[1024];
    std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "libcpp verbose abort", ap);
    va_end(ap);
    CYP_LOGE(kTag, "%s", buf);
    std::abort();
}
#endif

void d_random_device_ctor(void* self, const DarwinString* /*token*/) {
    if (self) std::memset(self, 0, 8);
}
unsigned int d_random_device_call(void* /*self*/) {
    return arc4random();
}
void d_random_device_dtor(void* /*self*/) {}

}  // namespace

// Darwin-ABI pthread primitives from darwin_threads.cpp (translate 0x32AAABA7 / 0x3CB0B1BB)
extern "C" {
int darwin_pthread_mutexattr_init(cyport::darwin::DarwinPthreadMutexAttr*);
int darwin_pthread_mutexattr_destroy(cyport::darwin::DarwinPthreadMutexAttr*);
int darwin_pthread_mutexattr_settype(cyport::darwin::DarwinPthreadMutexAttr*, int);
int darwin_pthread_mutex_init(cyport::darwin::DarwinPthreadMutex*, const cyport::darwin::DarwinPthreadMutexAttr*);
int darwin_pthread_mutex_destroy(cyport::darwin::DarwinPthreadMutex*);
int darwin_pthread_mutex_lock(cyport::darwin::DarwinPthreadMutex*);
int darwin_pthread_mutex_trylock(cyport::darwin::DarwinPthreadMutex*);
int darwin_pthread_mutex_unlock(cyport::darwin::DarwinPthreadMutex*);
int darwin_pthread_cond_destroy(cyport::darwin::DarwinPthreadCond*);
int darwin_pthread_cond_wait(cyport::darwin::DarwinPthreadCond*, cyport::darwin::DarwinPthreadMutex*);
int darwin_pthread_cond_timedwait(cyport::darwin::DarwinPthreadCond*, cyport::darwin::DarwinPthreadMutex*, const cyport::darwin::DarwinTimespec*);
int darwin_pthread_cond_signal(cyport::darwin::DarwinPthreadCond*);
int darwin_pthread_cond_broadcast(cyport::darwin::DarwinPthreadCond*);
}

namespace {

using cyport::darwin::DarwinPthreadCond;
using cyport::darwin::DarwinPthreadMutex;
using cyport::darwin::DarwinPthreadMutexAttr;
using cyport::darwin::DarwinTimespec;

// Apple std::__1::mutex is 64B wrapping Darwin pthread_mutex_t (sig = 0x32AAABA7).
// The autorelease checkpoint (objc_runtime.hpp) is keyed on this call's return address: one compare when it does not
// match. It runs before the lock is taken, so releasing objects never happens under the game's mutex.
void d_mutex_lock(DarwinPthreadMutex* m) {
    cyport::objc::autorelease_checkpoint(__builtin_return_address(0));
    if (!m) return;
    int rc = darwin_pthread_mutex_lock(m);
    if (rc != 0) std::__ndk1::__throw_system_error(rc, "mutex lock failed");
}
bool d_mutex_try_lock(DarwinPthreadMutex* m) {
    return m && darwin_pthread_mutex_trylock(m) == 0;
}
void d_mutex_unlock(DarwinPthreadMutex* m) {
    if (m) darwin_pthread_mutex_unlock(m);
}
void d_mutex_dtor(DarwinPthreadMutex* m) {
    if (m) darwin_pthread_mutex_destroy(m);
}

// Apple std::__1::recursive_mutex is also 64B wrapping Darwin pthread_mutex_t.
void d_rmutex_ctor(DarwinPthreadMutex* m) {
    if (!m) return;
    DarwinPthreadMutexAttr attr{};
    darwin_pthread_mutexattr_init(&attr);
    darwin_pthread_mutexattr_settype(&attr, 2 /*PTHREAD_MUTEX_RECURSIVE*/);
    darwin_pthread_mutex_init(m, &attr);
    darwin_pthread_mutexattr_destroy(&attr);
}
void d_rmutex_lock(DarwinPthreadMutex* m) {
    if (!m) return;
    if (m->sig != 0x4D324452LL) d_rmutex_ctor(m);
    int rc = darwin_pthread_mutex_lock(m);
    if (rc != 0) std::__ndk1::__throw_system_error(rc, "recursive_mutex lock failed");
}
void d_rmutex_unlock(DarwinPthreadMutex* m) {
    if (m) darwin_pthread_mutex_unlock(m);
}
void d_rmutex_dtor(DarwinPthreadMutex* m) {
    if (m) darwin_pthread_mutex_destroy(m);
}

// Apple std::__1::condition_variable is 48B wrapping Darwin pthread_cond_t (sig = 0x3CB0B1BB).
// unique_lock<mutex> stores { mutex* __m_; bool __owns_; }.
void d_cv_wait(DarwinPthreadCond* c, DarwinPthreadMutex** lk) {
    if (c && lk && *lk) darwin_pthread_cond_wait(c, *lk);
}
void d_cv_do_timed_wait(DarwinPthreadCond* c, DarwinPthreadMutex** lk, int64_t tp_ns) {
    if (!c || !lk || !*lk) return;
    DarwinTimespec ts{};
    if (tp_ns > 0) {
        ts.tv_sec = tp_ns / 1000000000LL;
        ts.tv_nsec = tp_ns % 1000000000LL;
    }
    darwin_pthread_cond_timedwait(c, *lk, &ts);
}
void d_cv_notify_one(DarwinPthreadCond* c) {
    if (c) darwin_pthread_cond_signal(c);
}
void d_cv_notify_all(DarwinPthreadCond* c) {
    if (c) darwin_pthread_cond_broadcast(c);
}
void d_cv_dtor(DarwinPthreadCond* c) {
    if (c) darwin_pthread_cond_destroy(c);
}

// Binary-identical layout to Apple std::__1::__shared_mutex_base (168 bytes) and
// std::__1::shared_timed_mutex so inline ~__shared_mutex_base() field dtors work safely.
struct DarwinSharedMutexBase {
    DarwinPthreadMutex mut;
    DarwinPthreadCond gate1;
    DarwinPthreadCond gate2;
    uint32_t state;
    uint32_t pad;
};
static_assert(sizeof(DarwinSharedMutexBase) == 168);

constexpr uint32_t kWriteEntered = 1U << 31;
constexpr uint32_t kReadersMask = ~kWriteEntered;

void d_shared_mutex_ctor(DarwinSharedMutexBase* sm) {
    if (sm) std::memset(sm, 0, sizeof(*sm));
}
void d_shared_mutex_lock(DarwinSharedMutexBase* sm) {
    if (!sm) return;
    darwin_pthread_mutex_lock(&sm->mut);
    while (sm->state & kWriteEntered) {
        darwin_pthread_cond_wait(&sm->gate1, &sm->mut);
    }
    sm->state |= kWriteEntered;
    while (sm->state & kReadersMask) {
        darwin_pthread_cond_wait(&sm->gate2, &sm->mut);
    }
    darwin_pthread_mutex_unlock(&sm->mut);
}
bool d_shared_mutex_try_lock(DarwinSharedMutexBase* sm) {
    if (!sm) return false;
    darwin_pthread_mutex_lock(&sm->mut);
    bool acquired = (sm->state == 0);
    if (acquired) sm->state = kWriteEntered;
    darwin_pthread_mutex_unlock(&sm->mut);
    return acquired;
}
void d_shared_mutex_unlock(DarwinSharedMutexBase* sm) {
    if (!sm) return;
    darwin_pthread_mutex_lock(&sm->mut);
    sm->state = 0;
    darwin_pthread_cond_broadcast(&sm->gate1);
    darwin_pthread_mutex_unlock(&sm->mut);
}
void d_shared_mutex_lock_shared(DarwinSharedMutexBase* sm) {
    if (!sm) return;
    darwin_pthread_mutex_lock(&sm->mut);
    while ((sm->state & kWriteEntered) || ((sm->state & kReadersMask) == kReadersMask)) {
        darwin_pthread_cond_wait(&sm->gate1, &sm->mut);
    }
    uint32_t num_readers = (sm->state & kReadersMask) + 1;
    sm->state = (sm->state & kWriteEntered) | num_readers;
    darwin_pthread_mutex_unlock(&sm->mut);
}
void d_shared_mutex_unlock_shared(DarwinSharedMutexBase* sm) {
    if (!sm) return;
    darwin_pthread_mutex_lock(&sm->mut);
    uint32_t num_readers = (sm->state & kReadersMask) - 1;
    sm->state = (sm->state & kWriteEntered) | num_readers;
    if (sm->state & kWriteEntered) {
        if (num_readers == 0) darwin_pthread_cond_signal(&sm->gate2);
    } else if (num_readers == kReadersMask - 1) {
        darwin_pthread_cond_signal(&sm->gate1);
    }
    darwin_pthread_mutex_unlock(&sm->mut);
}

}  // namespace

// Resolve NDK std::__ndk1 symbols directly via asm symbol labels so we can bind
// identical-ABI non-string symbols (chrono, thread, locale, exceptions, etc.)
extern "C" {

void ndk_thread_join(std::thread*) __asm__("_ZNSt6__ndk16thread4joinEv");
void ndk_thread_detach(std::thread*) __asm__("_ZNSt6__ndk16thread6detachEv");
void ndk_thread_dtor(std::thread*) __asm__("_ZNSt6__ndk16threadD1Ev");

void ndk_shared_weak_dtor(void*) __asm__("_ZNSt6__ndk119__shared_weak_countD2Ev");
void ndk_shared_weak_release(void*) __asm__("_ZNSt6__ndk119__shared_weak_count14__release_weakEv");
void* ndk_shared_weak_lock(void*) __asm__("_ZNSt6__ndk119__shared_weak_count4lockEv");
const void* ndk_shared_weak_get_deleter(const void*, const std::type_info&) __asm__("_ZNKSt6__ndk119__shared_weak_count13__get_deleterERKSt9type_info");

void* ndk_get_sp_mut(const void*) __asm__("_ZNSt6__ndk112__get_sp_mutEPKv");
void ndk_sp_mut_lock(void*) __asm__("_ZNSt6__ndk18__sp_mut4lockEv");
void ndk_sp_mut_unlock(void*) __asm__("_ZNSt6__ndk18__sp_mut6unlockEv");

int64_t ndk_steady_now() __asm__("_ZNSt6__ndk16chrono12steady_clock3nowEv");
int64_t ndk_system_now() __asm__("_ZNSt6__ndk16chrono12system_clock3nowEv");
time_t ndk_system_to_time_t(const void*) __asm__("_ZNSt6__ndk16chrono12system_clock9to_time_tERKNS0_10time_pointIS1_NS0_8durationIxNS_5ratioILl1ELl1000000EEEEEEE");
int64_t ndk_system_from_time_t(time_t) __asm__("_ZNSt6__ndk16chrono12system_clock11from_time_tEl");

const void* ndk_system_category() __asm__("_ZNSt6__ndk115system_categoryEv");
const void* ndk_generic_category() __asm__("_ZNSt6__ndk116generic_categoryEv");
void ndk_throw_system_error(int, const char*) __asm__("_ZNSt6__ndk120__throw_system_errorEiPKc");

void ndk_next_prime(size_t) __asm__("_ZNSt6__ndk112__next_primeEm");
void* ndk_align(size_t, size_t, void*&, size_t&) __asm__("_ZNSt6__ndk15alignEmmRPvRm");

void ndk_throw_runtime_err(const char*) __asm__("_ZNSt6__ndk121__throw_runtime_errorEPKc");
void ndk_logic_err_c1(void*, const char*) __asm__("_ZNSt11logic_errorC1EPKc");
void ndk_logic_err_c2(void*, const char*) __asm__("_ZNSt11logic_errorC2EPKc");
void ndk_logic_err_copy(void*, const void*) __asm__("_ZNSt11logic_errorC1ERKS_");
void ndk_logic_err_d1(void*) __asm__("_ZNSt11logic_errorD1Ev");
void ndk_logic_err_d2(void*) __asm__("_ZNSt11logic_errorD2Ev");
const char* ndk_logic_err_what(const void*) __asm__("_ZNKSt11logic_error4whatEv");
void ndk_runtime_err_c1(void*, const char*) __asm__("_ZNSt13runtime_errorC1EPKc");
void ndk_runtime_err_c2(void*, const char*) __asm__("_ZNSt13runtime_errorC2EPKc");
void ndk_runtime_err_copy(void*, const void*) __asm__("_ZNSt13runtime_errorC2ERKS_");
void ndk_runtime_err_d1(void*) __asm__("_ZNSt13runtime_errorD1Ev");
void ndk_runtime_err_d2(void*) __asm__("_ZNSt13runtime_errorD2Ev");
const char* ndk_runtime_err_what(const void*) __asm__("_ZNKSt13runtime_error4whatEv");
void ndk_bad_alloc_c1(void*) __asm__("_ZNSt9bad_allocC1Ev");
void ndk_bad_alloc_d1(void*) __asm__("_ZNSt9bad_allocD1Ev");
void ndk_bad_cast_c1(void*) __asm__("_ZNSt8bad_castC1Ev");
void ndk_bad_cast_d1(void*) __asm__("_ZNSt8bad_castD1Ev");
void ndk_bad_arr_c1(void*) __asm__("_ZNSt20bad_array_new_lengthC1Ev");
void ndk_bad_arr_d1(void*) __asm__("_ZNSt20bad_array_new_lengthD1Ev");
void ndk_exc_d2(void*) __asm__("_ZNSt9exceptionD2Ev");
const char* ndk_exc_what(const void*) __asm__("_ZNKSt9exception4whatEv");
void ndk_len_err_d1(void*) __asm__("_ZNSt12length_errorD1Ev");
void ndk_oor_err_d1(void*) __asm__("_ZNSt12out_of_rangeD1Ev");
void ndk_dom_err_d1(void*) __asm__("_ZNSt12domain_errorD1Ev");
void ndk_bad_weak_d1(void*) __asm__("_ZNSt6__ndk112bad_weak_ptrD1Ev");
void ndk_bad_fn_d1(void*) __asm__("_ZNSt6__ndk117bad_function_callD1Ev");
extern void* ndk_vtv_class_ti[] __asm__("_ZTVN10__cxxabiv117__class_type_infoE");
extern void* ndk_vtv_si_ti[] __asm__("_ZTVN10__cxxabiv120__si_class_type_infoE");
extern void* ndk_vtv_vmi_ti[] __asm__("_ZTVN10__cxxabiv121__vmi_class_type_infoE");
extern void* ndk_vtv_ptr_ti[] __asm__("_ZTVN10__cxxabiv119__pointer_type_infoE");
extern void* ndk_vtv_fn_ti[] __asm__("_ZTVN10__cxxabiv120__function_type_infoE");
extern void* ndk_zti_runtime_err[] __asm__("_ZTISt13runtime_error");
extern void* ndk_zti_bad_alloc[] __asm__("_ZTISt9bad_alloc");
extern void* ndk_zti_bad_cast[] __asm__("_ZTISt8bad_cast");
extern void* ndk_zti_exc[] __asm__("_ZTISt9exception");
extern void* ndk_zti_len_err[] __asm__("_ZTISt12length_error");
extern void* ndk_zti_oor_err[] __asm__("_ZTISt12out_of_range");
extern void* ndk_zti_regex_err[] __asm__("_ZTINSt6__ndk111regex_errorE");
extern void* ndk_zti_bad_weak[] __asm__("_ZTINSt6__ndk112bad_weak_ptrE");
extern void* ndk_zti_err_cat[] __asm__("_ZTINSt6__ndk114error_categoryE");
extern void* ndk_zti_sw_cnt[] __asm__("_ZTINSt6__ndk119__shared_weak_countE");
extern void* ndk_zti_loc_facet[] __asm__("_ZTINSt6__ndk16locale5facetE");
extern void* ndk_zti_istream[] __asm__("_ZTINSt6__ndk113basic_istreamIcNS_11char_traitsIcEEEE");
extern void* ndk_zti_ostream[] __asm__("_ZTINSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEEE");
extern void* ndk_zti_iostream[] __asm__("_ZTINSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEEE");
extern void* ndk_zti_ios_fail[] __asm__("_ZTINSt6__ndk18ios_base7failureE");
extern void* ndk_ztv_istream[] __asm__("_ZTVNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEEE");
extern void* ndk_ztv_dom_err[] __asm__("_ZTVSt12domain_error");
extern void* ndk_ztv_len_err[] __asm__("_ZTVSt12length_error");
extern void* ndk_ztv_oor_err[] __asm__("_ZTVSt12out_of_range");
extern void* ndk_ztv_bad_weak[] __asm__("_ZTVNSt6__ndk112bad_weak_ptrE");
extern void* ndk_ztv_streambuf[] __asm__("_ZTVNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEE");
extern void* ndk_ztt_sstream[] __asm__("_ZTTNSt6__ndk118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE");
extern void* ndk_ztv_sstream[] __asm__("_ZTVNSt6__ndk118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE");
extern void* ndk_cout[] __asm__("_ZNSt6__ndk14coutE");
extern void* ndk_cerr[] __asm__("_ZNSt6__ndk14cerrE");
extern void* ndk_nothrow[] __asm__("_ZSt7nothrow");

struct DarwinLocalePod {
    void* p;
};

void _ZNSt6__ndk18ios_base4initEPv(void*, void*);
void _ZNSt6__ndk18ios_base5clearEj(void*, unsigned int);
void _ZNSt6__ndk18ios_base33__set_badbit_and_consider_rethrowEv(void*);
DarwinLocalePod _ZNKSt6__ndk18ios_base6getlocEv(const void*);
void* _ZNSt6__ndk19basic_iosIcNS_11char_traitsIcEEED2Ev(void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc(void*, char);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5flushEv(void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5writeEPKcl(void*, const char*, long);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_(void*, void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryD1Ev(void*);
void _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED0Ev(void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED1Ev(void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED2Ev(void*, void*);
void _ZTv0_n24_NSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED0Ev(void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEPNS_15basic_streambufIcS2_EE(void*, void*);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEb(void*, bool);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEd(void*, double);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEi(void*, int);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEj(void*, unsigned int);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEm(void*, unsigned long);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEt(void*, unsigned short);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEx(void*, long long);
void* _ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEy(void*, unsigned long long);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE6sentryC1ERS3_b(void*, void*, bool);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED2Ev(void*, void*);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED1Ev(void*);
void _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED0Ev(void*);
void _ZTv0_n24_NSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED0Ev(void*);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE3getEv(void*);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE4readEPcl(void*, char*, long);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE6ignoreEli(void*, long, int);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE7getlineEPclc(void*, char*, long, char);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERd(void*, double&);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERf(void*, float&);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERj(void*, unsigned int&);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERl(void*, long&);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERt(void*, unsigned short&);
void* _ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERy(void*, unsigned long long&);
void* _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEC2Ev(void*);
void* _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEED2Ev(void*);
int _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE4syncEv(void*);
void _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE5imbueERKNS_6localeE(void*, const void*);
int _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE5uflowEv(void*);
void* _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6setbufEPcl(void*, char*, long);
long _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6xsgetnEPcl(void*, char*, long);
long _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6xsputnEPKcl(void*, const char*, long);
int _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE8overflowEi(void*, int);
int _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9pbackfailEi(void*, int);
long _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9showmanycEv(void*);
int _ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9underflowEv(void*);
void _ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev(void*);
void* _ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED1Ev(void*);
void* _ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED2Ev(void*, void*);
void _ZThn16_NSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev(void*);
void _ZTv0_n24_NSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev(void*);
void* _ZNSt6__ndk16localeC1Ev(void*);
void* _ZNSt6__ndk16localeC1ERKS0_(void*, const void*);
void* _ZNSt6__ndk16localeD1Ev(void*);
void* _ZNSt6__ndk16localeaSERKS0_(void*, const void*);
bool _ZNKSt6__ndk16locale9has_facetERNS0_2idE(const void*, void*);
const void* _ZNKSt6__ndk16locale9use_facetERNS0_2idE(const void*, void*);
void _ZNSt6__ndk16locale5facet16__on_zero_sharedEv(void*);
void* _ZNSt6__ndk16locale5facetD2Ev(void*);
void* _ZNSt6__ndk16locale14__install_ctorERKS0_PNS0_5facetEl(void*, const void*, void*, long);
long _ZNSt6__ndk16locale2id5__getEv(void*);
const void* _ZNSt6__ndk16locale7classicEv();
bool _ZNKSt6__ndk16localeeqERKS0_(const void*, const void*);
extern void* _ZNSt6__ndk15ctypeIcE2idE[];
extern void* _ZNSt6__ndk15ctypeIwE2idE[];
extern void* _ZNSt6__ndk17collateIcE2idE[];
extern void* _ZNSt6__ndk18numpunctIcE2idE[];
extern void* _ZNSt6__ndk18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE2idE[];
void _ZNKSt6__ndk18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE3getES4_S4_RNS_8ios_baseERjP2tmPKcSC_(
    const void*, void*, void*, void*, void*, unsigned int&, void*, const char*, const char*);
int _ZNSt6__ndk115__get_classnameEPKcb(const char*, bool);
int _ZNSt6__ndk120__get_collation_nameEPKc(const char*);
uint32_t _ZNKSt6__ndk123__match_any_but_newlineIcE6__execERNS_7__stateIcEE(const void*, void*);
void* _ZNSt6__ndk111regex_errorC1ENS_15regex_constants10error_typeE(void*, int);
void* _ZNSt6__ndk111regex_errorD1Ev(void*);
void* _ZNSt6__ndk112system_errorC1ENS_10error_codeE(void*, std::error_code);
void* _ZNSt6__ndk112system_errorC1ENS_10error_codeEPKc(void*, std::error_code, const char*);
void* _ZNSt6__ndk112system_errorD1Ev(void*);
void _ZNSt6__ndk114error_categoryD2Ev(void*);
struct DarwinErrCondPod {
    int val;
    const void* cat;
};
DarwinErrCondPod _ZNKSt6__ndk114error_category23default_error_conditionEi(const void*, int);
bool _ZNKSt6__ndk114error_category10equivalentEiRKNS_15error_conditionE(const void*, int, const std::error_condition&);
bool _ZNKSt6__ndk114error_category10equivalentERKNS_10error_codeEi(const void*, const std::error_code&, int);
void* _ZNSt11logic_errorC2ERKS_(void*, const void*);
void* _ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEEC1Ev(void*);
void* _ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEED1Ev(void*);
void* _ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEE4openEPKcj(void*, const char*, unsigned int);
}

// Darwin __thread_struct & __thread_local_data (used by libREDGalaxy64 / std::thread)
struct DarwinThreadStruct {
    void* imp;
};
pthread_key_t g_tls_struct_key;
pthread_once_t g_tls_struct_once = PTHREAD_ONCE_INIT;
uint64_t g_tls_struct_slot = 0;

void init_tls_struct_key() {
    pthread_key_create(&g_tls_struct_key, nullptr);
    g_tls_struct_slot = static_cast<uint64_t>(static_cast<uint32_t>(g_tls_struct_key));
}

void* d_thread_local_data() {
    pthread_once(&g_tls_struct_once, init_tls_struct_key);
    return &g_tls_struct_slot;
}

DarwinThreadStruct* d_thread_struct_ctor(DarwinThreadStruct* s) {
    if (s) s->imp = nullptr;
    return s;
}

DarwinThreadStruct* d_thread_struct_dtor(DarwinThreadStruct* s) {
    if (s) s->imp = nullptr;
    return s;
}

// Promise / Future<void> (__assoc_sub_state)
struct DarwinAssocSubState {
    void* vtable_or_pad = nullptr;
    std::atomic<long> shared_count{1};
    std::mutex mtx;
    std::condition_variable cv;
    bool ready = false;
    bool has_future = false;
};

struct DarwinPromiseVoid {
    DarwinAssocSubState* state = nullptr;
};

DarwinPromiseVoid* d_promise_void_ctor(DarwinPromiseVoid* self) {
    if (self) self->state = new DarwinAssocSubState();
    return self;
}

DarwinPromiseVoid* d_promise_void_dtor(DarwinPromiseVoid* self) {
    if (self && self->state) {
        if (self->state->shared_count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete self->state;
        }
        self->state = nullptr;
    }
    return self;
}

DarwinAssocSubState* d_promise_void_get_future(DarwinPromiseVoid* self) {
    if (!self || !self->state) return nullptr;
    self->state->shared_count.fetch_add(1, std::memory_order_relaxed);
    self->state->has_future = true;
    return self->state;
}

void d_promise_void_set_value(DarwinPromiseVoid* self) {
    if (!self || !self->state) return;
    {
        std::lock_guard<std::mutex> lock(self->state->mtx);
        self->state->ready = true;
    }
    self->state->cv.notify_all();
}

void d_assoc_sub_state_wait(DarwinAssocSubState* state) {
    if (!state) return;
    std::unique_lock<std::mutex> lock(state->mtx);
    state->cv.wait(lock, [state]() { return state->ready; });
}

void d_future_void_dtor(DarwinPromiseVoid* self) {
    d_promise_void_dtor(self);
}

struct DarwinStrPod {
    union {
        struct {
            char* data;
            size_t size;
            size_t cap_is_long;
        } l;
        struct {
            char data[23];
            uint8_t size_and_flag;
        } s;
    };
    bool is_long() const noexcept { return (s.size_and_flag & 0x80u) != 0; }
    size_t length() const noexcept { return is_long() ? l.size : static_cast<size_t>(s.size_and_flag & 0x7Fu); }
    const char* c_str() const noexcept { return is_long() ? (l.data ? l.data : "") : s.data; }
    char* data_mut() noexcept { return is_long() ? l.data : s.data; }
};

struct DarwinFpos {
    uint8_t st[128];
    int64_t off;
};
static_assert(sizeof(DarwinFpos) == 136, "Darwin fpos<__mbstate_t> must be 136 bytes");

DarwinFpos d_streambuf_seekoff(void*, int64_t, int, unsigned int) {
    DarwinFpos res{};
    res.off = -1;
    return res;
}
DarwinFpos d_streambuf_seekpos(void*, DarwinFpos, unsigned int) {
    DarwinFpos res{};
    res.off = -1;
    return res;
}

std::string_view dpath_root_directory(const DarwinStrPod* p) {
    if (!p) return {};
    const char* s = p->c_str();
    size_t n = p->length();
    std::filesystem::path np(std::string_view(s, n));
    std::string r = np.root_directory().native();
    if (r.empty() || r.size() > n || std::memcmp(s, r.data(), r.size()) != 0) return {};
    return std::string_view(s, r.size());
}

template <typename S>
void dstr_grow_by_impl(void (*reserve_fn)(S*, size_t), S* self, size_t old_cap, size_t delta,
                       size_t old_sz, size_t n_copy, size_t n_del, size_t n_add) {
    if (!self) return;
    auto* pod = reinterpret_cast<DarwinStrPod*>(self);
    size_t cur_sz = std::min(old_sz, pod->length());
    std::string prefix(pod->c_str(), std::min(n_copy, cur_sz));
    std::string suffix;
    if (n_copy + n_del < cur_sz) {
        suffix.assign(pod->c_str() + n_copy + n_del, cur_sz - (n_copy + n_del));
    }
    size_t need = std::max(old_cap + delta, cur_sz + delta);
    reserve_fn(self, need);
    char* d = pod->data_mut();
    if (!prefix.empty()) std::memcpy(d, prefix.data(), prefix.size());
    if (!suffix.empty()) std::memcpy(d + n_copy + n_add, suffix.data(), suffix.size());
    size_t new_sz = (cur_sz >= n_del ? cur_sz - n_del : 0) + n_add;
    if (pod->is_long()) {
        pod->l.size = new_sz;
    } else {
        pod->s.size_and_flag = static_cast<uint8_t>(new_sz & 0x7Fu);
    }
    d[new_sz] = '\0';
}

DarwinStrPod d_locale_name(const void* /*loc*/) {
    DarwinStrPod out{};
    out.s.data[0] = 'C';
    out.s.data[1] = '\0';
    out.s.size_and_flag = 1;
    return out;
}

template <typename T>
void d_sort_less(T* first, T* last, void* /*comp*/) {
    if (first && last && first < last) {
        std::sort(first, last);
    }
}

template <void* (*DtorFn)(void*)>
void* d_thunk_n16(void* self) {
    return DtorFn(static_cast<uint8_t*>(self) - 16);
}

template <void* (*DtorFn)(void*)>
void* d_vthunk_n24(void* self) {
    uint8_t* base = static_cast<uint8_t*>(self);
    void** vtbl = *reinterpret_cast<void***>(base);
    intptr_t vbase_off = reinterpret_cast<intptr_t>(vtbl[-3]);
    return DtorFn(base + vbase_off);
}

// --- What libGalaxy.dylib and libGameServicesGOG.dylib import (GOG game services) -----------------------------
// None of this was called while the game dropped its services library at start (darwin_dlerror, up to 0.1.129).
// Objects whose layout is the same in Apple's and the NDK's libc++ (facets, exception classes, exception_ptr) are
// bound straight to the NDK's symbols; everything that carries a std::string / std::wstring is written against
// Apple's layout.
extern "C" {
void ndk_codecvt_w_c2() __asm__("_ZNSt6__ndk17codecvtIwc9mbstate_tEC2Em");
void ndk_codecvt_w_d2() __asm__("_ZNSt6__ndk17codecvtIwc9mbstate_tED2Ev");
void ndk_cu8w_unshift() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE10do_unshiftER9mbstate_tPcS4_RS4_");
void ndk_cu8w_encoding() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE11do_encodingEv");
void ndk_cu8w_max_length() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE13do_max_lengthEv");
void ndk_cu8w_noconv() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE16do_always_noconvEv");
void ndk_cu8w_in() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE5do_inER9mbstate_tPKcS5_RS5_PwS7_RS7_");
void ndk_cu8w_out() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE6do_outER9mbstate_tPKwS5_RS5_PcS7_RS7_");
void ndk_cu8w_length() __asm__("_ZNKSt6__ndk114__codecvt_utf8IwE9do_lengthER9mbstate_tPKcS5_m");
void ndk_narrow_utf8_32_d1() __asm__("_ZNSt6__ndk116__narrow_to_utf8ILm32EED1Ev");
extern void* ndk_codecvt_c_id[] __asm__("_ZNSt6__ndk17codecvtIcc9mbstate_tE2idE");
extern void* ndk_codecvt_w_id[] __asm__("_ZNSt6__ndk17codecvtIwc9mbstate_tE2idE");
extern void* ndk_messages_c_id[] __asm__("_ZNSt6__ndk18messagesIcE2idE");
extern void* ndk_zti_codecvt_w[] __asm__("_ZTINSt6__ndk17codecvtIwc9mbstate_tEE");
extern void* ndk_zti_cu8w[] __asm__("_ZTINSt6__ndk114__codecvt_utf8IwEE");
extern void* ndk_ztv_narrow_utf8_32[] __asm__("_ZTVNSt6__ndk116__narrow_to_utf8ILm32EEE");
extern void* ndk_zti_streambuf_c[] __asm__("_ZTINSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEE");

void ndk_range_err_d1() __asm__("_ZNSt11range_errorD1Ev");
void ndk_len_err_d2() __asm__("_ZNSt12length_errorD2Ev");
void ndk_inv_arg_d1() __asm__("_ZNSt16invalid_argumentD1Ev");
void ndk_inv_arg_d2() __asm__("_ZNSt16invalid_argumentD2Ev");
void ndk_bad_cast_c2() __asm__("_ZNSt8bad_castC2Ev");
void ndk_bad_cast_d2() __asm__("_ZNSt8bad_castD2Ev");
void ndk_bad_alloc_d2() __asm__("_ZNSt9bad_allocD2Ev");
void ndk_bad_alloc_what() __asm__("_ZNKSt9bad_alloc4whatEv");
void ndk_runtime_err_assign() __asm__("_ZNSt13runtime_erroraSERKS_");
void ndk_exc_ptr_copy() __asm__("_ZNSt13exception_ptrC1ERKS_");
void ndk_exc_ptr_dtor() __asm__("_ZNSt13exception_ptrD1Ev");
void ndk_exc_ptr_assign() __asm__("_ZNSt13exception_ptraSERKS_");
void ndk_current_exception() __asm__("_ZSt17current_exceptionv");
void ndk_rethrow_exception() __asm__("_ZSt17rethrow_exceptionSt13exception_ptr");
void ndk_cxa_call_unexpected() __asm__("__cxa_call_unexpected");
void ndk_cxa_demangle() __asm__("__cxa_demangle");
extern void* ndk_zti_logic_err[] __asm__("_ZTISt11logic_error");
extern void* ndk_zti_range_err[] __asm__("_ZTISt11range_error");
extern void* ndk_zti_dom_err[] __asm__("_ZTISt12domain_error");
extern void* ndk_zti_inv_arg[] __asm__("_ZTISt16invalid_argument");
extern void* ndk_zti_bad_variant[] __asm__("_ZTISt18bad_variant_access");
extern void* ndk_zti_bad_arr[] __asm__("_ZTISt20bad_array_new_length");
extern void* ndk_ztv_range_err[] __asm__("_ZTVSt11range_error");
extern void* ndk_ztv_inv_arg[] __asm__("_ZTVSt16invalid_argument");
extern void* ndk_ztv_bad_variant[] __asm__("_ZTVSt18bad_variant_access");
extern void* ndk_ztv_bad_alloc[] __asm__("_ZTVSt9bad_alloc");
extern void* ndk_ztv_bad_fn[] __asm__("_ZTVNSt6__ndk117bad_function_callE");
extern void* ndk_zti_char[] __asm__("_ZTIc");
extern void* ndk_zti_float[] __asm__("_ZTIf");
extern void* ndk_zti_uchar[] __asm__("_ZTIh");
extern void* ndk_zti_uint[] __asm__("_ZTIj");
extern void* ndk_zti_ushort[] __asm__("_ZTIt");
extern void* ndk_zti_void[] __asm__("_ZTIv");
extern void* ndk_zti_ullong[] __asm__("_ZTIy");
}

void d_runtime_error_ctor_dstr(std::runtime_error* self, const DarwinString* s) {
    new (self) std::runtime_error(std::string(s->data(), s->size()));
}

// std::string members beyond the ones the game itself calls.
size_t dstr_find_cstr_n(const DarwinString* self, const char* s, size_t pos, size_t n) {
    return std::string_view(self->data(), self->size()).find(std::string_view(s, n), pos);
}
int dstr_compare_pos_cstr_n(const DarwinString* self, size_t pos, size_t n1, const char* s, size_t n2) {
    const std::string_view a(self->data(), self->size());
    if (pos > a.size()) std::__throw_out_of_range("basic_string");
    return a.substr(pos, n1).compare(std::string_view(s, n2));
}
char* dstr_at(DarwinString* self, size_t i) {
    if (i >= self->size()) std::__throw_out_of_range("basic_string");
    return self->mutable_data() + i;
}
void dstr_init_n(DarwinString* self, const char* s, size_t n) {
    self->init_empty();
    self->assign_bytes(s, n);
}
DarwinString* dstr_assign_n(DarwinString* self, const char* s, size_t n) {
    self->assign_bytes(s, n);  // memmove inside the buffer, copy before the old buffer is freed: `s` may alias
    return self;
}
DarwinString* dstr_append_fill(DarwinString* self, size_t n, char c) {
    return dstr_resize_c(self, self->size() + n, c);
}
DarwinString* dstr_append_sub(DarwinString* self, const DarwinString* other, size_t pos, size_t n) {
    const size_t osz = other->size();
    if (pos > osz) std::__throw_out_of_range("basic_string");
    const std::string part(other->data() + pos, std::min(n, osz - pos));  // `other` may be `self`
    return dstr_append_n(self, part.data(), part.size());
}
DarwinString* dstr_insert_fill(DarwinString* self, size_t pos, size_t n, char c) {
    const std::string fill(n, c);
    return dstr_insert_n(self, pos, fill.data(), fill.size());
}
char* dstr_insert_iter_char(DarwinString* self, const char* where, char c) {
    const size_t idx = static_cast<size_t>(where - self->data());
    dstr_insert_n(self, idx, &c, 1);
    return self->mutable_data() + idx;
}
void dstr_ctor_copy(DarwinString* self, const DarwinString* other) {
    self->init_empty();
    self->assign_bytes(other->data(), other->size());
}
void dstr_ctor_sub(DarwinString* self, const DarwinString* other, size_t pos, size_t n, const void* /*alloc*/) {
    const size_t osz = other->size();
    if (pos > osz) std::__throw_out_of_range("basic_string");
    self->init_empty();
    self->assign_bytes(other->data() + pos, std::min(n, osz - pos));
}
DarwinString d_to_string_d(double v) { return darwin_to_string_fmt("%f", v); }
char g_placeholder_1 = 0;  // std::placeholders::_1: an empty object, only its address is used

// Apple's std::wstring: the same 24-byte alternate layout as std::string with 4-byte characters. Short form: 5
// characters (4 + terminator), 3 bytes of padding, size in byte 23; long form: pointer, size, allocated count with
// the top bit set.
struct alignas(8) DarwinWString {
    static constexpr size_t kShortCap = 4;
    static constexpr uint64_t kLongFlag64 = 1ULL << 63;
    union {
        struct {
            wchar_t data[5];
            uint8_t pad[3];
            uint8_t size;
        } s;
        struct {
            wchar_t* data;
            size_t size;
            size_t cap;
        } l;
    };
    bool is_long() const { return (s.size & 0x80u) != 0; }
    size_t size() const { return is_long() ? l.size : static_cast<size_t>(s.size); }
    size_t capacity() const { return is_long() ? (l.cap & ~kLongFlag64) - 1 : kShortCap; }
    const wchar_t* data() const { return is_long() ? l.data : s.data; }
    // Replaces the contents; `src` may point into the current buffer.
    void set(const wchar_t* src, size_t n) {
        if (n <= capacity()) {
            wchar_t* dst = is_long() ? l.data : s.data;
            if (n) std::memmove(dst, src, n * sizeof(wchar_t));
            dst[n] = L'\0';
            if (is_long()) l.size = n;
            else s.size = static_cast<uint8_t>(n);
            return;
        }
        const size_t count = (n + 1 + 3) & ~size_t{3};
        auto* buf = static_cast<wchar_t*>(guest_alloc(count * sizeof(wchar_t)));
        if (n) std::memcpy(buf, src, n * sizeof(wchar_t));
        buf[n] = L'\0';
        if (is_long() && l.data) guest_free(l.data);
        l.data = buf;
        l.size = n;
        l.cap = count | kLongFlag64;
    }
};
static_assert(sizeof(DarwinWString) == 24 && sizeof(wchar_t) == 4);

void dwstr_ctor_copy(DarwinWString* self, const DarwinWString* other) {
    std::memset(self, 0, sizeof(*self));
    self->set(other->data(), other->size());
}
DarwinWString* dwstr_append_n(DarwinWString* self, const wchar_t* s, size_t n) {
    std::wstring all(self->data(), self->size());
    all.append(s, n);
    self->set(all.data(), all.size());
    return self;
}
void dwstr_resize(DarwinWString* self, size_t n, wchar_t c) {
    std::wstring all(self->data(), self->size());
    all.resize(n, c);
    self->set(all.data(), all.size());
}
// libc++'s __grow_by: a larger buffer with the first n_copy characters kept, a gap of n_add, then the tail that
// followed the n_del removed ones. The caller writes the gap and the new size.
void dwstr_grow_by(DarwinWString* self, size_t old_cap, size_t delta_cap, size_t old_sz, size_t n_copy, size_t n_del,
                   size_t n_add) {
    const size_t want = std::max(old_cap + delta_cap, 2 * old_cap);
    const size_t count = (want + 1 + 3) & ~size_t{3};
    auto* buf = static_cast<wchar_t*>(guest_alloc(count * sizeof(wchar_t)));
    const wchar_t* old = self->data();
    if (n_copy) std::memcpy(buf, old, n_copy * sizeof(wchar_t));
    const size_t tail = old_sz - n_del - n_copy;
    if (tail) std::memcpy(buf + n_copy + n_add, old + n_copy + n_del, tail * sizeof(wchar_t));
    const size_t keep_size = self->size();
    if (self->is_long() && self->l.data) guest_free(self->l.data);
    self->l.data = buf;
    self->l.size = keep_size;
    self->l.cap = count | DarwinWString::kLongFlag64;
}

// Apple's arm64 C++ ABI (clang's AppleARM64 ABI, an ARM C++ ABI variant) makes constructors and non-deleting
// destructors (C1 / C2 / D1 / D2) return `this` in x0, and Mach-O callers use it: libGalaxy's inlined
// basic_filebuf<char>::basic_filebuf() stores its vtable through the x0 that basic_streambuf<char>'s C2 returns
// (libGalaxy+0xeac24..0xeac34). The NDK's functions follow the generic AArch64 C++ ABI and return nothing, so x0
// held garbage (SIGSEGV addr=0x10 in log 20261125_101111, GOG services on). Every constructor / destructor the
// bridge registers goes through this wrapper, which calls the native function and hands `this` back.
template <auto F>
struct ThisReturning;
template <typename R, typename Self, typename... A, R (*F)(Self, A...)>
struct ThisReturning<F> {
    static void* call(Self self, A... args) {
        F(self, args...);
        return (void*)self;  // NOLINT: Self is the object pointer, possibly const-qualified
    }
};
template <typename R, R (*F)()>
struct ThisReturning<F> {  // declared without parameters (the object pointer still arrives in x0)
    static void* call(void* self) {
        reinterpret_cast<void (*)(void*)>(F)(self);
        return self;
    }
};

void register_libcxx_symbols(loader::SymbolResolver& resolver) {
    g_resolver = &resolver;

    auto reg = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("libc++.1.dylib", name, reinterpret_cast<void*>(ptr));
    };

    // C++ ABI / Exceptions / Unwind
    reg("___cxa_allocate_exception", &__cxa_allocate_exception);
    reg("___cxa_free_exception", &__cxa_free_exception);
    // One line per thrown type at its 1st, 2nd, 4th, 8th ... throw (it was one line per throw), with the type's name
    // from the type_info (Apple arm64 marks non-unique RTTI names with bit 63 of the name pointer).
    reg("___cxa_throw", +[](void* thrown, void* tinfo, void (*dest)(void*)) {
        static std::mutex s_mtx;
        static std::unordered_map<const void*, uint64_t> s_by_type;
        uint64_t n = 0;
        {
            std::lock_guard lock(s_mtx);
            n = ++s_by_type[tinfo];
        }
        if ((n & (n - 1)) == 0) {
            const char* name = "?";
            if (tinfo) {
                const auto raw = reinterpret_cast<uintptr_t>(static_cast<const char* const*>(tinfo)[1]);
                if (const auto masked = raw & ~(uintptr_t{1} << 63)) name = reinterpret_cast<const char*>(masked);
            }
            CYP_LOGW("CYP_CXX", "__cxa_throw(obj=%p, type %s, tinfo=%p): throw #%llu of this type", thrown, name, tinfo,
                     static_cast<unsigned long long>(n));
        }
        __cxa_throw(thrown, tinfo, dest);
    });
    reg("___cxa_begin_catch", &__cxa_begin_catch);
    reg("___cxa_end_catch", &__cxa_end_catch);
    reg("___cxa_rethrow", &__cxa_rethrow);
    reg("___cxa_bad_typeid", &__cxa_bad_typeid);
    reg("___cxa_pure_virtual", &__cxa_pure_virtual);
    reg("___cxa_atexit", &__cxa_atexit);
    reg("___cxa_guard_acquire", &__cxa_guard_acquire);
    reg("___cxa_guard_release", &__cxa_guard_release);
    reg("___cxa_guard_abort", &__cxa_guard_abort);
    reg("___dynamic_cast", &__dynamic_cast);
    reg("___gxx_personality_v0", &__gxx_personality_v0);
    reg("__Unwind_Resume", &_Unwind_Resume);
    reg("__ZSt9terminatev", &std::terminate);

    // Weak fallback for global new/delete (overridden by guest executable exports if present)
    resolver.register_macho_export("libc++.1.dylib", "__Znwm", reinterpret_cast<void*>(static_cast<void* (*)(size_t)>(&::operator new)), true);
    resolver.register_macho_export("libc++.1.dylib", "__Znam", reinterpret_cast<void*>(static_cast<void* (*)(size_t)>(&::operator new[])), true);
    resolver.register_macho_export("libc++.1.dylib", "__ZdlPv", reinterpret_cast<void*>(static_cast<void (*)(void*)>(&::operator delete)), true);
    resolver.register_macho_export("libc++.1.dylib", "__ZdaPv", reinterpret_cast<void*>(static_cast<void (*)(void*)>(&::operator delete[])), true);
    resolver.register_macho_export("libc++.1.dylib", "__ZdlPvSt11align_val_t", reinterpret_cast<void*>(static_cast<void (*)(void*, std::align_val_t)>(&::operator delete)), true);
    resolver.register_macho_export("libc++.1.dylib", "__ZnwmRKSt9nothrow_t", reinterpret_cast<void*>(static_cast<void* (*)(size_t, const std::nothrow_t&)>(&::operator new)), true);

    // Apple 24-byte DarwinString methods
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev", &ThisReturning<&dstr_dtor>::call);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc", &dstr_assign_cstr);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEmc", &dstr_assign_nc);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSERKS5_", &dstr_assign_copy);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEaSEc", &dstr_assign_char);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc", &dstr_append_cstr);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKcm", &dstr_append_n);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9push_backEc", &dstr_push_back);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6resizeEmc", &dstr_resize_c);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7reserveEm", &dstr_reserve);
    using ReserveFn = decltype(&dstr_reserve);
    using DStrPtr = decltype([]<typename S>(void(*)(S*, size_t)) -> S* { return nullptr; }(ReserveFn{}));
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE9__grow_byEmmmmmm",
        +[](DStrPtr self, size_t old_cap, size_t delta, size_t old_sz, size_t n_copy, size_t n_del, size_t n_add) {
            dstr_grow_by_impl(&dstr_reserve, self, old_cap, delta, old_sz, n_copy, n_del, n_add);
        });
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5eraseEmm", &dstr_erase);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKc", &dstr_insert_cstr);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKcm", &dstr_insert_n);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7replaceEmmPKcm", &dstr_replace_n);
    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEcm", &dstr_find);
    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE5rfindEcm", &dstr_rfind);
    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEPKc", &dstr_compare_cstr);
    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmRKS5_mm", &dstr_compare_sub);
    reg("__ZNSt3__1plIcNS_11char_traitsIcEENS_9allocatorIcEEEENS_12basic_stringIT_T0_T1_EEPKS6_RKS9_", &dstr_concat_cstr_dstr);
    reg("__ZNSt3__19to_stringEi", &d_to_string_i);
    reg("__ZNSt3__19to_stringEj", &d_to_string_u);
    reg("__ZNSt3__19to_stringEl", &d_to_string_l);
    reg("__ZNSt3__19to_stringEm", &d_to_string_ul);
    reg("__ZNSt3__19to_stringEx", &d_to_string_ll);
    reg("__ZNSt3__19to_stringEy", &d_to_string_ull);
    reg("__ZNSt3__16stoullERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEEPmi", &d_stoull);

    // Filesystem::path (Apple 24-byte DarwinString wrapper)
    reg("__ZNKSt3__14__fs10filesystem4path10__filenameEv", &dpath_filename);
    reg("__ZNKSt3__14__fs10filesystem4path13__parent_pathEv", &dpath_parent);
    reg("__ZNKSt3__14__fs10filesystem4path6__stemEv", &dpath_stem);
    reg("__ZNKSt3__14__fs10filesystem4path16__root_directoryEv", &dpath_root_directory);
    reg("__ZNKSt3__14__fs10filesystem4path9__compareENS_17basic_string_viewIcNS_11char_traitsIcEEEE", &dpath_compare);
    reg("__ZNSt3__14__fs10filesystem8__statusERKNS1_4pathEPNS_10error_codeE", &d_fs_status);
    reg("__ZNKSt3__110error_code7messageEv", &d_error_code_message);
    reg("__ZNSt11logic_errorC1ERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE", &ThisReturning<&d_logic_error_ctor_dstr>::call);

    // Synchronization / Threads / Chrono / Memory / Utilities
    reg("__ZNSt3__15mutex4lockEv", &d_mutex_lock);
    reg("__ZNSt3__15mutex8try_lockEv", &d_mutex_try_lock);
    reg("__ZNSt3__15mutex6unlockEv", &d_mutex_unlock);
    reg("__ZNSt3__15mutexD1Ev", &ThisReturning<&d_mutex_dtor>::call);
    reg("__ZNSt3__118condition_variable4waitERNS_11unique_lockINS_5mutexEEE", &d_cv_wait);
    reg("__ZNSt3__118condition_variable15__do_timed_waitERNS_11unique_lockINS_5mutexEEENS_6chrono10time_pointINS5_12system_clockENS5_8durationIxNS_5ratioILl1ELl1000000000EEEEEEE",
        &d_cv_do_timed_wait);
    reg("__ZNSt3__118condition_variable10notify_oneEv", &d_cv_notify_one);
    reg("__ZNSt3__118condition_variable10notify_allEv", &d_cv_notify_all);
    reg("__ZNSt3__118condition_variableD1Ev", &ThisReturning<&d_cv_dtor>::call);
    reg("__ZNSt3__119__shared_mutex_baseC1Ev", &ThisReturning<&d_shared_mutex_ctor>::call);
    reg("__ZNSt3__119__shared_mutex_base4lockEv", &d_shared_mutex_lock);
    reg("__ZNSt3__119__shared_mutex_base8try_lockEv", &d_shared_mutex_try_lock);
    reg("__ZNSt3__119__shared_mutex_base6unlockEv", &d_shared_mutex_unlock);
    reg("__ZNSt3__119__shared_mutex_base11lock_sharedEv", &d_shared_mutex_lock_shared);
    reg("__ZNSt3__119__shared_mutex_base13unlock_sharedEv", &d_shared_mutex_unlock_shared);
    reg("__ZNSt3__16thread4joinEv", &ndk_thread_join);
    reg("__ZNSt3__16thread6detachEv", &ndk_thread_detach);
    reg("__ZNSt3__16threadD1Ev", &ThisReturning<&ndk_thread_dtor>::call);
    reg("__ZNSt3__115__thread_structC1Ev", &ThisReturning<&d_thread_struct_ctor>::call);
    reg("__ZNSt3__115__thread_structD1Ev", &ThisReturning<&d_thread_struct_dtor>::call);
    reg("__ZNSt3__119__thread_local_dataEv", &d_thread_local_data);
    reg("__ZNSt3__17promiseIvEC1Ev", &ThisReturning<&d_promise_void_ctor>::call);
    reg("__ZNSt3__17promiseIvED1Ev", &ThisReturning<&d_promise_void_dtor>::call);
    reg("__ZNSt3__17promiseIvE10get_futureEv", &d_promise_void_get_future);
    reg("__ZNSt3__17promiseIvE9set_valueEv", &d_promise_void_set_value);
    reg("__ZNSt3__117__assoc_sub_state4waitEv", &d_assoc_sub_state_wait);
    reg("__ZNSt3__16futureIvED1Ev", &ThisReturning<&d_future_void_dtor>::call);

    // Streams, locales, facets, sort, error_category
    reg("__ZNSt3__14coutE", ndk_cout);
    reg("__ZNSt3__14cerrE", ndk_cerr);
    reg("__ZSt7nothrow", ndk_nothrow);
    reg("__ZNSt3__18ios_base4initEPv", &_ZNSt6__ndk18ios_base4initEPv);
    reg("__ZNSt3__18ios_base5clearEj", &_ZNSt6__ndk18ios_base5clearEj);
    reg("__ZNSt3__18ios_base33__set_badbit_and_consider_rethrowEv", &_ZNSt6__ndk18ios_base33__set_badbit_and_consider_rethrowEv);
    reg("__ZNKSt3__18ios_base6getlocEv", &_ZNKSt6__ndk18ios_base6getlocEv);
    reg("__ZNSt3__19basic_iosIcNS_11char_traitsIcEEED2Ev", &ThisReturning<&_ZNSt6__ndk19basic_iosIcNS_11char_traitsIcEEED2Ev>::call);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE3putEc", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE3putEc);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE5flushEv", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5flushEv);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE5writeEPKcl", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE5writeEPKcl);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_", &ThisReturning<&_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryC1ERS3_>::call);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEE6sentryD1Ev", &ThisReturning<&_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEE6sentryD1Ev>::call);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEED0Ev", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEED1Ev", &ThisReturning<&_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED1Ev>::call);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEED2Ev", &ThisReturning<&_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED2Ev>::call);
    reg("__ZTv0_n24_NSt3__113basic_ostreamIcNS_11char_traitsIcEEED0Ev", &_ZTv0_n24_NSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZTv0_n24_NSt3__113basic_ostreamIcNS_11char_traitsIcEEED1Ev", &d_vthunk_n24<_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEED1Ev>);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEPNS_15basic_streambufIcS2_EE", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEPNS_15basic_streambufIcS2_EE);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEb", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEb);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEd", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEd);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEi", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEi);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEj", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEj);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEm", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEm);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEt", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEt);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEx", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEx);
    reg("__ZNSt3__113basic_ostreamIcNS_11char_traitsIcEEElsEy", &_ZNSt6__ndk113basic_ostreamIcNS_11char_traitsIcEEElsEy);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE6sentryC1ERS3_b", &ThisReturning<&_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE6sentryC1ERS3_b>::call);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEED0Ev", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEED1Ev", &ThisReturning<&_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED1Ev>::call);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEED2Ev", &ThisReturning<&_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED2Ev>::call);
    reg("__ZTv0_n24_NSt3__113basic_istreamIcNS_11char_traitsIcEEED0Ev", &_ZTv0_n24_NSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZTv0_n24_NSt3__113basic_istreamIcNS_11char_traitsIcEEED1Ev", &d_vthunk_n24<_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEED1Ev>);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE3getEv", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE3getEv);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE4readEPcl", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE4readEPcl);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE6ignoreEli", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE6ignoreEli);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEE7getlineEPclc", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEE7getlineEPclc);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERd", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERd);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERf", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERf);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERj", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERj);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERl", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERl);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERt", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERt);
    reg("__ZNSt3__113basic_istreamIcNS_11char_traitsIcEEErsERy", &_ZNSt6__ndk113basic_istreamIcNS_11char_traitsIcEEErsERy);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEEC2Ev", &ThisReturning<&_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEEC2Ev>::call);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEED2Ev", &ThisReturning<&_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEED2Ev>::call);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE4syncEv", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE4syncEv);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE5imbueERKNS_6localeE", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE5imbueERKNS_6localeE);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE5uflowEv", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE5uflowEv);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE6setbufEPcl", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6setbufEPcl);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE6xsgetnEPcl", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6xsgetnEPcl);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE6xsputnEPKcl", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE6xsputnEPKcl);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE7seekoffExNS_8ios_base7seekdirEj", &d_streambuf_seekoff);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE7seekposENS_4fposI11__mbstate_tEEj", &d_streambuf_seekpos);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE8overflowEi", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE8overflowEi);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE9pbackfailEi", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9pbackfailEi);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE9showmanycEv", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9showmanycEv);
    reg("__ZNSt3__115basic_streambufIcNS_11char_traitsIcEEE9underflowEv", &_ZNSt6__ndk115basic_streambufIcNS_11char_traitsIcEEE9underflowEv);
    reg("__ZTVNSt3__113basic_istreamIcNS_11char_traitsIcEEEE", ndk_ztv_istream);
    reg("__ZTINSt3__113basic_istreamIcNS_11char_traitsIcEEEE", ndk_zti_istream);
    reg("__ZTINSt3__113basic_ostreamIcNS_11char_traitsIcEEEE", ndk_zti_ostream);
    reg("__ZTINSt3__114basic_iostreamIcNS_11char_traitsIcEEEE", ndk_zti_iostream);
    reg("__ZTINSt3__18ios_base7failureE", ndk_zti_ios_fail);
    reg("__ZNSt3__114basic_iostreamIcNS_11char_traitsIcEEED0Ev", &_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZNSt3__114basic_iostreamIcNS_11char_traitsIcEEED1Ev", &ThisReturning<&_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED1Ev>::call);
    reg("__ZNSt3__114basic_iostreamIcNS_11char_traitsIcEEED2Ev", &ThisReturning<&_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED2Ev>::call);
    reg("__ZThn16_NSt3__114basic_iostreamIcNS_11char_traitsIcEEED0Ev", &_ZThn16_NSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZThn16_NSt3__114basic_iostreamIcNS_11char_traitsIcEEED1Ev", &d_thunk_n16<_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED1Ev>);
    reg("__ZTv0_n24_NSt3__114basic_iostreamIcNS_11char_traitsIcEEED0Ev", &_ZTv0_n24_NSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED0Ev);
    reg("__ZTv0_n24_NSt3__114basic_iostreamIcNS_11char_traitsIcEEED1Ev", &d_vthunk_n24<_ZNSt6__ndk114basic_iostreamIcNS_11char_traitsIcEEED1Ev>);
    reg("__ZNKSt3__16locale4nameEv", &d_locale_name);
    reg("__ZNSt3__16localeC1Ev", &ThisReturning<&_ZNSt6__ndk16localeC1Ev>::call);
    reg("__ZNSt3__16localeC1ERKS0_", &ThisReturning<&_ZNSt6__ndk16localeC1ERKS0_>::call);
    reg("__ZNSt3__16localeD1Ev", &ThisReturning<&_ZNSt6__ndk16localeD1Ev>::call);
    reg("__ZNSt3__16localeaSERKS0_", &_ZNSt6__ndk16localeaSERKS0_);
    reg("__ZNKSt3__16locale9has_facetERNS0_2idE", &_ZNKSt6__ndk16locale9has_facetERNS0_2idE);
    reg("__ZNKSt3__16locale9use_facetERNS0_2idE", &_ZNKSt6__ndk16locale9use_facetERNS0_2idE);
    reg("__ZNSt3__16locale5facet16__on_zero_sharedEv", &_ZNSt6__ndk16locale5facet16__on_zero_sharedEv);
    reg("__ZNSt3__16locale5facetD2Ev", &ThisReturning<&_ZNSt6__ndk16locale5facetD2Ev>::call);
    reg("__ZNSt3__16locale14__install_ctorERKS0_PNS0_5facetEl", &_ZNSt6__ndk16locale14__install_ctorERKS0_PNS0_5facetEl);
    reg("__ZNSt3__16locale2id5__getEv", &_ZNSt6__ndk16locale2id5__getEv);
    reg("__ZNSt3__16locale7classicEv", &_ZNSt6__ndk16locale7classicEv);
    reg("__ZNKSt3__16localeeqERKS0_", &_ZNKSt6__ndk16localeeqERKS0_);
    reg("__ZNSt3__15ctypeIcE2idE", _ZNSt6__ndk15ctypeIcE2idE);
    reg("__ZNSt3__15ctypeIwE2idE", _ZNSt6__ndk15ctypeIwE2idE);
    reg("__ZNSt3__17collateIcE2idE", _ZNSt6__ndk17collateIcE2idE);
    reg("__ZNSt3__18numpunctIcE2idE", _ZNSt6__ndk18numpunctIcE2idE);
    reg("__ZNSt3__18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE2idE", _ZNSt6__ndk18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE2idE);
    reg("__ZNKSt3__18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE3getES4_S4_RNS_8ios_baseERjP2tmPKcSC_", &_ZNKSt6__ndk18time_getIcNS_19istreambuf_iteratorIcNS_11char_traitsIcEEEEE3getES4_S4_RNS_8ios_baseERjP2tmPKcSC_);
    reg("__ZNSt3__115__get_classnameEPKcb", &_ZNSt6__ndk115__get_classnameEPKcb);
    reg("__ZNSt3__120__get_collation_nameEPKc", &_ZNSt6__ndk120__get_collation_nameEPKc);
    reg("__ZNKSt3__123__match_any_but_newlineIcE6__execERNS_7__stateIcEE", &_ZNKSt6__ndk123__match_any_but_newlineIcE6__execERNS_7__stateIcEE);
    reg("__ZNSt3__111regex_errorC1ENS_15regex_constants10error_typeE", &ThisReturning<&_ZNSt6__ndk111regex_errorC1ENS_15regex_constants10error_typeE>::call);
    reg("__ZNSt3__111regex_errorD1Ev", &ThisReturning<&_ZNSt6__ndk111regex_errorD1Ev>::call);
    reg("__ZNSt3__112system_errorC1ENS_10error_codeE", &ThisReturning<&_ZNSt6__ndk112system_errorC1ENS_10error_codeE>::call);
    reg("__ZNSt3__112system_errorC1ENS_10error_codeEPKc", &ThisReturning<&_ZNSt6__ndk112system_errorC1ENS_10error_codeEPKc>::call);
    reg("__ZNSt3__112system_errorD1Ev", &ThisReturning<&_ZNSt6__ndk112system_errorD1Ev>::call);
    reg("__ZNSt3__114error_categoryD2Ev", &ThisReturning<&_ZNSt6__ndk114error_categoryD2Ev>::call);
    reg("__ZNKSt3__114error_category23default_error_conditionEi", &_ZNKSt6__ndk114error_category23default_error_conditionEi);
    reg("__ZNKSt3__114error_category10equivalentEiRKNS_15error_conditionE", &_ZNKSt6__ndk114error_category10equivalentEiRKNS_15error_conditionE);
    reg("__ZNKSt3__114error_category10equivalentERKNS_10error_codeEi", &_ZNKSt6__ndk114error_category10equivalentERKNS_10error_codeEi);
    reg("__ZNSt11logic_errorC2ERKS_", &ThisReturning<&_ZNSt11logic_errorC2ERKS_>::call);
    reg("__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEEC1Ev", &ThisReturning<&_ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEEC1Ev>::call);
    reg("__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEED1Ev", &ThisReturning<&_ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEED1Ev>::call);
    reg("__ZNSt3__113basic_filebufIcNS_11char_traitsIcEEE4openEPKcj", &_ZNSt6__ndk113basic_filebufIcNS_11char_traitsIcEEE4openEPKcj);
    reg("__ZNSt3__16__sortIRNS_6__lessIaaEEPaEEvT0_S5_T_", &d_sort_less<signed char>);
    reg("__ZNSt3__16__sortIRNS_6__lessIddEEPdEEvT0_S5_T_", &d_sort_less<double>);
    reg("__ZNSt3__16__sortIRNS_6__lessIffEEPfEEvT0_S5_T_", &d_sort_less<float>);
    reg("__ZNSt3__16__sortIRNS_6__lessIhhEEPhEEvT0_S5_T_", &d_sort_less<unsigned char>);
    reg("__ZNSt3__16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_", &d_sort_less<int>);
    reg("__ZNSt3__16__sortIRNS_6__lessIjjEEPjEEvT0_S5_T_", &d_sort_less<unsigned int>);
    reg("__ZNSt3__16__sortIRNS_6__lessIssEEPsEEvT0_S5_T_", &d_sort_less<short>);
    reg("__ZNSt3__16__sortIRNS_6__lessIttEEPtEEvT0_S5_T_", &d_sort_less<unsigned short>);
    reg("__ZNSt3__16__sortIRNS_6__lessIxxEEPxEEvT0_S5_T_", &d_sort_less<long long>);
    reg("__ZNSt3__16__sortIRNS_6__lessIyyEEPyEEvT0_S5_T_", &d_sort_less<unsigned long long>);
    reg("__ZTINSt3__111regex_errorE", ndk_zti_regex_err);
    reg("__ZTINSt3__112bad_weak_ptrE", ndk_zti_bad_weak);
    reg("__ZTINSt3__114error_categoryE", ndk_zti_err_cat);
    reg("__ZTINSt3__119__shared_weak_countE", ndk_zti_sw_cnt);
    reg("__ZTINSt3__16locale5facetE", ndk_zti_loc_facet);
    reg("__ZTVSt12domain_error", ndk_ztv_dom_err);
    reg("__ZTVSt12length_error", ndk_ztv_len_err);
    reg("__ZTVSt12out_of_range", ndk_ztv_oor_err);
    reg("__ZTVNSt3__112bad_weak_ptrE", ndk_ztv_bad_weak);
    reg("__ZTVNSt3__115basic_streambufIcNS_11char_traitsIcEEEE", ndk_ztv_streambuf);
    reg("__ZTTNSt3__118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE", ndk_ztt_sstream);
    reg("__ZTVNSt3__118basic_stringstreamIcNS_11char_traitsIcEENS_9allocatorIcEEEE", ndk_ztv_sstream);
    reg("__ZNSt3__119__shared_weak_countD2Ev", &ThisReturning<&ndk_shared_weak_dtor>::call);
    reg("__ZNSt3__119__shared_weak_count14__release_weakEv", &ndk_shared_weak_release);
    reg("__ZNSt3__119__shared_weak_count4lockEv", &ndk_shared_weak_lock);
    reg("__ZNKSt3__119__shared_weak_count13__get_deleterERKSt9type_info", &ndk_shared_weak_get_deleter);
    reg("__ZNSt3__112__get_sp_mutEPKv", &ndk_get_sp_mut);
    reg("__ZNSt3__18__sp_mut4lockEv", &ndk_sp_mut_lock);
    reg("__ZNSt3__18__sp_mut6unlockEv", &ndk_sp_mut_unlock);
    reg("__ZNSt3__111__call_onceERVmPvPFvS2_E", &d_call_once);
    reg("__ZNSt3__16chrono12steady_clock3nowEv", &ndk_steady_now);
    reg("__ZNSt3__16chrono12system_clock3nowEv", &ndk_system_now);
    reg("__ZNSt3__16chrono12system_clock9to_time_tERKNS0_10time_pointIS1_NS0_8durationIxNS_5ratioILl1ELl1000000EEEEEEE", &ndk_system_to_time_t);
    reg("__ZNSt3__16chrono12system_clock11from_time_tEl", &ndk_system_from_time_t);
    reg("__ZNSt3__115system_categoryEv", &ndk_system_category);
    reg("__ZNSt3__116generic_categoryEv", &ndk_generic_category);
    reg("__ZNSt3__120__throw_system_errorEiPKc", &ndk_throw_system_error);
    reg("__ZNSt3__112__next_primeEm", &ndk_next_prime);
    reg("__ZNSt3__15alignEmmRPvRm", &ndk_align);
    reg("__ZNSt3__122__libcpp_verbose_abortEPKcz", &d_verbose_abort);
    reg("__ZNSt3__113random_deviceC1ERKNS_12basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE", &ThisReturning<&d_random_device_ctor>::call);
    reg("__ZNSt3__113random_deviceclEv", &d_random_device_call);
    reg("__ZNSt3__113random_deviceD1Ev", &ThisReturning<&d_random_device_dtor>::call);

    reg("__ZNSt3__115recursive_mutexC1Ev", &ThisReturning<&d_rmutex_ctor>::call);
    reg("__ZNSt3__115recursive_mutexD1Ev", &ThisReturning<&d_rmutex_dtor>::call);
    reg("__ZNSt3__115recursive_mutex4lockEv", &d_rmutex_lock);
    reg("__ZNSt3__115recursive_mutex6unlockEv", &d_rmutex_unlock);

    reg("__ZNSt3__118shared_timed_mutexC1Ev", &ThisReturning<&d_shared_mutex_ctor>::call);
    reg("__ZNSt3__118shared_timed_mutex4lockEv", &d_shared_mutex_lock);
    reg("__ZNSt3__118shared_timed_mutex8try_lockEv", &d_shared_mutex_try_lock);
    reg("__ZNSt3__118shared_timed_mutex6unlockEv", &d_shared_mutex_unlock);
    reg("__ZNSt3__118shared_timed_mutex11lock_sharedEv", &d_shared_mutex_lock_shared);
    reg("__ZNSt3__118shared_timed_mutex13unlock_sharedEv", &d_shared_mutex_unlock_shared);

    reg("__ZNSt3__121__throw_runtime_errorEPKc", &ndk_throw_runtime_err);
    reg("__ZNSt11logic_errorC1EPKc", &ThisReturning<&ndk_logic_err_c1>::call);
    reg("__ZNSt11logic_errorC2EPKc", &ThisReturning<&ndk_logic_err_c2>::call);
    reg("__ZNSt11logic_errorC1ERKS_", &ThisReturning<&ndk_logic_err_copy>::call);
    reg("__ZNSt11logic_errorD1Ev", &ThisReturning<&ndk_logic_err_d1>::call);
    reg("__ZNSt11logic_errorD2Ev", &ThisReturning<&ndk_logic_err_d2>::call);
    reg("__ZNKSt11logic_error4whatEv", &ndk_logic_err_what);
    reg("__ZNSt13runtime_errorC1EPKc", &ThisReturning<&ndk_runtime_err_c1>::call);
    reg("__ZNSt13runtime_errorC2EPKc", &ThisReturning<&ndk_runtime_err_c2>::call);
    reg("__ZNSt13runtime_errorC2ERKS_", &ThisReturning<&ndk_runtime_err_copy>::call);
    reg("__ZNSt13runtime_errorD1Ev", &ThisReturning<&ndk_runtime_err_d1>::call);
    reg("__ZNSt13runtime_errorD2Ev", &ThisReturning<&ndk_runtime_err_d2>::call);
    reg("__ZNKSt13runtime_error4whatEv", &ndk_runtime_err_what);
    reg("__ZNSt9bad_allocC1Ev", &ThisReturning<&ndk_bad_alloc_c1>::call);
    reg("__ZNSt9bad_allocD1Ev", &ThisReturning<&ndk_bad_alloc_d1>::call);
    reg("__ZNSt8bad_castC1Ev", &ThisReturning<&ndk_bad_cast_c1>::call);
    reg("__ZNSt8bad_castD1Ev", &ThisReturning<&ndk_bad_cast_d1>::call);
    reg("__ZNSt20bad_array_new_lengthC1Ev", &ThisReturning<&ndk_bad_arr_c1>::call);
    reg("__ZNSt20bad_array_new_lengthD1Ev", &ThisReturning<&ndk_bad_arr_d1>::call);
    reg("__ZNSt9exceptionD2Ev", &ThisReturning<&ndk_exc_d2>::call);
    reg("__ZNKSt9exception4whatEv", &ndk_exc_what);
    reg("__ZNSt12length_errorD1Ev", &ThisReturning<&ndk_len_err_d1>::call);
    reg("__ZNSt12out_of_rangeD1Ev", &ThisReturning<&ndk_oor_err_d1>::call);
    reg("__ZNSt12domain_errorD1Ev", &ThisReturning<&ndk_dom_err_d1>::call);
    reg("__ZNSt3__112bad_weak_ptrD1Ev", &ThisReturning<&ndk_bad_weak_d1>::call);
    reg("__ZNSt3__117bad_function_callD1Ev", &ThisReturning<&ndk_bad_fn_d1>::call);
    reg("__ZTVN10__cxxabiv117__class_type_infoE", ndk_vtv_class_ti);
    reg("__ZTVN10__cxxabiv120__si_class_type_infoE", ndk_vtv_si_ti);
    reg("__ZTVN10__cxxabiv121__vmi_class_type_infoE", ndk_vtv_vmi_ti);
    reg("__ZTVN10__cxxabiv119__pointer_type_infoE", ndk_vtv_ptr_ti);
    reg("__ZTVN10__cxxabiv120__function_type_infoE", ndk_vtv_fn_ti);
    reg("__ZTISt13runtime_error", ndk_zti_runtime_err);
    reg("__ZTISt9bad_alloc", ndk_zti_bad_alloc);
    reg("__ZTISt8bad_cast", ndk_zti_bad_cast);
    reg("__ZTISt9exception", ndk_zti_exc);
    reg("__ZTISt12length_error", ndk_zti_len_err);
    reg("__ZTISt12out_of_range", ndk_zti_oor_err);

    // GOG game services (libGalaxy.dylib, libGameServicesGOG.dylib): see the block above this function.
    reg("__ZNSt3__17codecvtIwc11__mbstate_tEC2Em", &ThisReturning<&ndk_codecvt_w_c2>::call);
    reg("__ZNSt3__17codecvtIwc11__mbstate_tED2Ev", &ThisReturning<&ndk_codecvt_w_d2>::call);
    reg("__ZNSt3__17codecvtIcc11__mbstate_tE2idE", ndk_codecvt_c_id);
    reg("__ZNSt3__17codecvtIwc11__mbstate_tE2idE", ndk_codecvt_w_id);
    reg("__ZNSt3__18messagesIcE2idE", ndk_messages_c_id);
    reg("__ZTINSt3__17codecvtIwc11__mbstate_tEE", ndk_zti_codecvt_w);
    reg("__ZTINSt3__114__codecvt_utf8IwEE", ndk_zti_cu8w);
    reg("__ZNKSt3__114__codecvt_utf8IwE10do_unshiftER11__mbstate_tPcS4_RS4_", &ndk_cu8w_unshift);
    reg("__ZNKSt3__114__codecvt_utf8IwE11do_encodingEv", &ndk_cu8w_encoding);
    reg("__ZNKSt3__114__codecvt_utf8IwE13do_max_lengthEv", &ndk_cu8w_max_length);
    reg("__ZNKSt3__114__codecvt_utf8IwE16do_always_noconvEv", &ndk_cu8w_noconv);
    reg("__ZNKSt3__114__codecvt_utf8IwE5do_inER11__mbstate_tPKcS5_RS5_PwS7_RS7_", &ndk_cu8w_in);
    reg("__ZNKSt3__114__codecvt_utf8IwE6do_outER11__mbstate_tPKwS5_RS5_PcS7_RS7_", &ndk_cu8w_out);
    reg("__ZNKSt3__114__codecvt_utf8IwE9do_lengthER11__mbstate_tPKcS5_m", &ndk_cu8w_length);
    reg("__ZTVNSt3__116__narrow_to_utf8ILm32EEE", ndk_ztv_narrow_utf8_32);
    reg("__ZNSt3__116__narrow_to_utf8ILm32EED1Ev", &ThisReturning<&ndk_narrow_utf8_32_d1>::call);
    reg("__ZTINSt3__115basic_streambufIcNS_11char_traitsIcEEEE", ndk_zti_streambuf_c);

    reg("__ZNSt13runtime_errorC1ERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE", &ThisReturning<&d_runtime_error_ctor_dstr>::call);
    reg("__ZNSt13runtime_errorC2ERKNSt3__112basic_stringIcNS0_11char_traitsIcEENS0_9allocatorIcEEEE", &ThisReturning<&d_runtime_error_ctor_dstr>::call);
    reg("__ZNSt13runtime_erroraSERKS_", &ndk_runtime_err_assign);
    reg("__ZNSt11range_errorD1Ev", &ThisReturning<&ndk_range_err_d1>::call);
    reg("__ZNSt12length_errorD2Ev", &ThisReturning<&ndk_len_err_d2>::call);
    reg("__ZNSt16invalid_argumentD1Ev", &ThisReturning<&ndk_inv_arg_d1>::call);
    reg("__ZNSt16invalid_argumentD2Ev", &ThisReturning<&ndk_inv_arg_d2>::call);
    reg("__ZNSt8bad_castC2Ev", &ThisReturning<&ndk_bad_cast_c2>::call);
    reg("__ZNSt8bad_castD2Ev", &ThisReturning<&ndk_bad_cast_d2>::call);
    reg("__ZNSt9bad_allocD2Ev", &ThisReturning<&ndk_bad_alloc_d2>::call);
    reg("__ZNKSt9bad_alloc4whatEv", &ndk_bad_alloc_what);
    reg("__ZNSt13exception_ptrC1ERKS_", &ThisReturning<&ndk_exc_ptr_copy>::call);
    reg("__ZNSt13exception_ptrD1Ev", &ThisReturning<&ndk_exc_ptr_dtor>::call);
    reg("__ZNSt13exception_ptraSERKS_", &ndk_exc_ptr_assign);
    reg("__ZSt17current_exceptionv", &ndk_current_exception);
    reg("__ZSt17rethrow_exceptionSt13exception_ptr", &ndk_rethrow_exception);
    reg("___cxa_call_unexpected", &ndk_cxa_call_unexpected);
    reg("___cxa_demangle", &ndk_cxa_demangle);
    reg("__ZnamRKSt9nothrow_t", static_cast<void* (*)(size_t, const std::nothrow_t&)>(&::operator new[]));
    reg("__ZNSt3__16threadD2Ev", &ThisReturning<&ndk_thread_dtor>::call);
    reg("__ZTISt11logic_error", ndk_zti_logic_err);
    reg("__ZTISt11range_error", ndk_zti_range_err);
    reg("__ZTISt12domain_error", ndk_zti_dom_err);
    reg("__ZTISt16invalid_argument", ndk_zti_inv_arg);
    reg("__ZTISt18bad_variant_access", ndk_zti_bad_variant);
    reg("__ZTISt20bad_array_new_length", ndk_zti_bad_arr);
    reg("__ZTVSt11range_error", ndk_ztv_range_err);
    reg("__ZTVSt16invalid_argument", ndk_ztv_inv_arg);
    reg("__ZTVSt18bad_variant_access", ndk_ztv_bad_variant);
    reg("__ZTVSt9bad_alloc", ndk_ztv_bad_alloc);
    reg("__ZTVNSt3__117bad_function_callE", ndk_ztv_bad_fn);
    reg("__ZTIc", ndk_zti_char);
    reg("__ZTIf", ndk_zti_float);
    reg("__ZTIh", ndk_zti_uchar);
    reg("__ZTIj", ndk_zti_uint);
    reg("__ZTIt", ndk_zti_ushort);
    reg("__ZTIv", ndk_zti_void);
    reg("__ZTIy", ndk_zti_ullong);

    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE4findEPKcmm", &dstr_find_cstr_n);
    reg("__ZNKSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE7compareEmmPKcm", &dstr_compare_pos_cstr_n);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE2atEm", &dstr_at);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6__initEPKcm", &dstr_init_n);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKcm", &dstr_assign_n);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEmc", &dstr_append_fill);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendERKS5_mm", &dstr_append_sub);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmmc", &dstr_insert_fill);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertENS_11__wrap_iterIPKcEEc",
        &dstr_insert_iter_char);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_", &ThisReturning<&dstr_ctor_copy>::call);
    reg("__ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEC1ERKS5_mmRKS4_", &ThisReturning<&dstr_ctor_sub>::call);
    reg("__ZNKSt3__121__basic_string_commonILb1EE20__throw_length_errorEv",
        +[](const void*) { std::__throw_length_error("basic_string"); });
    reg("__ZNKSt3__120__vector_base_commonILb1EE20__throw_length_errorEv",
        +[](const void*) { std::__throw_length_error("vector"); });
    reg("__ZNKSt3__120__vector_base_commonILb1EE20__throw_out_of_rangeEv",
        +[](const void*) { std::__throw_out_of_range("vector"); });
    reg("__ZNSt3__19to_stringEd", &d_to_string_d);
    reg("__ZNSt3__112placeholders2_1E", &g_placeholder_1);

    reg("__ZNSt3__112basic_stringIwNS_11char_traitsIwEENS_9allocatorIwEEEC1ERKS5_", &ThisReturning<&dwstr_ctor_copy>::call);
    reg("__ZNSt3__112basic_stringIwNS_11char_traitsIwEENS_9allocatorIwEEE6appendEPKwm", &dwstr_append_n);
    reg("__ZNSt3__112basic_stringIwNS_11char_traitsIwEENS_9allocatorIwEEE6resizeEmw", &dwstr_resize);
    reg("__ZNSt3__112basic_stringIwNS_11char_traitsIwEENS_9allocatorIwEEE9__grow_byEmmmmmm", &dwstr_grow_by);
}

}  // namespace cyport::darwin
