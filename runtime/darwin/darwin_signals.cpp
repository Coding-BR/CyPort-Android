#include "darwin_abi.hpp"

#include <csignal>
#include <cstdint>
#include <cstring>

#include "../core/logger.hpp"

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_SIG";

struct DarwinSigaction {
    void* handler;  // void (*)(int) or void (*)(int, siginfo_t*, void*)
    uint32_t sa_mask;
    int32_t sa_flags;
};

int darwin_sig_to_linux(int dsig) {
    switch (dsig) {
        case 10: return SIGBUS;   // Darwin SIGBUS=10 -> Linux 7
        case 12: return SIGSYS;   // Darwin SIGSYS=12 -> Linux 31
        case 16: return SIGURG;   // Darwin SIGURG=16 -> Linux 23
        case 17: return SIGSTOP;  // Darwin SIGSTOP=17 -> Linux 19
        case 18: return SIGTSTP;  // Darwin SIGTSTP=18 -> Linux 20
        case 19: return SIGCONT;  // Darwin SIGCONT=19 -> Linux 18
        case 20: return SIGCHLD;  // Darwin SIGCHLD=20 -> Linux 17
        case 23: return SIGIO;    // Darwin SIGIO=23 -> Linux 29
        case 30: return SIGUSR1;  // Darwin SIGUSR1=30 -> Linux 10
        case 31: return SIGUSR2;  // Darwin SIGUSR2=31 -> Linux 12
        default: return dsig;     // 1..6, 8, 9, 11(SIGSEGV), 13..15 match
    }
}

void darwin_sigset_to_linux(uint32_t dmask, sigset_t* lset) {
    sigemptyset(lset);
    for (int s = 1; s < 32; ++s) {
        if (dmask & (1u << (s - 1))) {
            int ls = darwin_sig_to_linux(s);
            if (ls > 0 && ls < 64) sigaddset(lset, ls);
        }
    }
}

uint32_t linux_sigset_to_darwin(const sigset_t* lset) {
    uint32_t dmask = 0;
    if (!lset) return 0;
    for (int s = 1; s < 32; ++s) {
        int ls = darwin_sig_to_linux(s);
        if (ls > 0 && sigismember(lset, ls) == 1) {
            dmask |= (1u << (s - 1));
        }
    }
    return dmask;
}

// Darwin sigprocmask how: SIG_BLOCK=1, SIG_UNBLOCK=2, SIG_SETMASK=3
// Linux sigprocmask how:  SIG_BLOCK=0, SIG_UNBLOCK=1, SIG_SETMASK=2
int darwin_how_to_linux(int dhow) {
    if (dhow == 1) return SIG_BLOCK;
    if (dhow == 2) return SIG_UNBLOCK;
    if (dhow == 3) return SIG_SETMASK;
    return SIG_SETMASK;
}

}  // namespace

extern "C" int darwin_sigprocmask(int how, const uint32_t* set, uint32_t* oset) {
    sigset_t lset{};
    sigset_t loset{};
    if (set) darwin_sigset_to_linux(*set, &lset);
    int r = sigprocmask(darwin_how_to_linux(how), set ? &lset : nullptr, oset ? &loset : nullptr);
    if (r == 0 && oset) *oset = linux_sigset_to_darwin(&loset);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_pthread_sigmask(int how, const uint32_t* set, uint32_t* oset) {
    sigset_t lset{};
    sigset_t loset{};
    if (set) darwin_sigset_to_linux(*set, &lset);
    int r = pthread_sigmask(darwin_how_to_linux(how), set ? &lset : nullptr, oset ? &loset : nullptr);
    if (r == 0 && oset) *oset = linux_sigset_to_darwin(&loset);
    return linux_errno_to_darwin(r);
}

extern "C" int darwin_sigaction(int sig, const DarwinSigaction* act, DarwinSigaction* oact) {
    int lsig = darwin_sig_to_linux(sig);
    struct sigaction lact{};
    struct sigaction loact{};
    if (act) {
        if (act->sa_flags & 0x0040 /* SA_SIGINFO */) {
            lact.sa_sigaction = reinterpret_cast<void (*)(int, siginfo_t*, void*)>(act->handler);
            lact.sa_flags = SA_SIGINFO;
        } else {
            lact.sa_handler = reinterpret_cast<void (*)(int)>(act->handler);
            lact.sa_flags = 0;
        }
        if (act->sa_flags & 0x0002 /* SA_RESTART */) lact.sa_flags |= SA_RESTART;
        if (act->sa_flags & 0x0004 /* SA_RESETHAND */) lact.sa_flags |= SA_RESETHAND;
        if (act->sa_flags & 0x0010 /* SA_NODEFER */) lact.sa_flags |= SA_NODEFER;
        darwin_sigset_to_linux(act->sa_mask, &lact.sa_mask);
    }
    int r = sigaction(lsig, act ? &lact : nullptr, oact ? &loact : nullptr);
    if (r == 0 && oact) {
        oact->handler = (loact.sa_flags & SA_SIGINFO)
                            ? reinterpret_cast<void*>(loact.sa_sigaction)
                            : reinterpret_cast<void*>(loact.sa_handler);
        oact->sa_mask = linux_sigset_to_darwin(&loact.sa_mask);
        oact->sa_flags = 0;
        if (loact.sa_flags & SA_SIGINFO) oact->sa_flags |= 0x0040;
    }
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" void* darwin_signal(int sig, void* handler) {
    DarwinSigaction act{handler, 0, 0};
    DarwinSigaction old{};
    if (darwin_sigaction(sig, &act, &old) != 0) {
        return reinterpret_cast<void*>(-1);
    }
    return old.handler;
}

// Pure ARM64 Darwin jmp_buf (192B) / sigjmp_buf (196B) layout:
// +0..+175:  x19..x30, sp, d8..d15 (21 * 8 = 168 bytes)
// +176..+179: savemask (int32)
// +180..+183: saved darwin sigmask (uint32)
#if defined(__aarch64__)
extern "C" int darwin_setjmp(void* env);
extern "C" void darwin_longjmp(void* env, int val);
extern "C" int darwin_sigsetjmp(void* env, int savemask);
extern "C" void darwin_siglongjmp(void* env, int val);

extern "C" void cyp_save_sigmask_helper(void* env, int savemask) {
    *reinterpret_cast<int32_t*>(static_cast<uint8_t*>(env) + 176) = savemask;
    if (savemask != 0) {
        uint32_t mask = 0;
        darwin_sigprocmask(1 /* SIG_BLOCK */, nullptr, &mask);
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(env) + 180) = mask;
    }
}

extern "C" void cyp_restore_sigmask_helper(void* env) {
    int32_t savemask = *reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(env) + 176);
    if (savemask != 0) {
        uint32_t mask = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(env) + 180);
        darwin_sigprocmask(3 /* SIG_SETMASK */, &mask, nullptr);
    }
}

__asm__(
    ".text\n"
    ".align 4\n"
    ".global darwin_setjmp\n"
    ".type darwin_setjmp, %function\n"
    "darwin_setjmp:\n"
    "  mov x1, #0\n"
    ".global darwin_sigsetjmp\n"
    ".type darwin_sigsetjmp, %function\n"
    "darwin_sigsetjmp:\n"
    "  stp x19, x20, [x0, #0]\n"
    "  stp x21, x22, [x0, #16]\n"
    "  stp x23, x24, [x0, #32]\n"
    "  stp x25, x26, [x0, #48]\n"
    "  stp x27, x28, [x0, #64]\n"
    "  stp x29, x30, [x0, #80]\n"
    "  mov x9, sp\n"
    "  str x9, [x0, #96]\n"
    "  stp d8,  d9,  [x0, #104]\n"
    "  stp d10, d11, [x0, #120]\n"
    "  stp d12, d13, [x0, #136]\n"
    "  stp d14, d15, [x0, #152]\n"
    "  stp x29, x30, [sp, #-16]!\n"
    "  bl  cyp_save_sigmask_helper\n"
    "  ldp x29, x30, [sp], #16\n"
    "  mov w0, #0\n"
    "  ret\n"

    ".align 4\n"
    ".global darwin_longjmp\n"
    ".type darwin_longjmp, %function\n"
    "darwin_longjmp:\n"
    ".global darwin_siglongjmp\n"
    ".type darwin_siglongjmp, %function\n"
    "darwin_siglongjmp:\n"
    "  stp x0, x1, [sp, #-16]!\n"
    "  bl  cyp_restore_sigmask_helper\n"
    "  ldp x0, x1, [sp], #16\n"
    "  ldp x19, x20, [x0, #0]\n"
    "  ldp x21, x22, [x0, #16]\n"
    "  ldp x23, x24, [x0, #32]\n"
    "  ldp x25, x26, [x0, #48]\n"
    "  ldp x27, x28, [x0, #64]\n"
    "  ldp x29, x30, [x0, #80]\n"
    "  ldr x9, [x0, #96]\n"
    "  mov sp, x9\n"
    "  ldp d8,  d9,  [x0, #104]\n"
    "  ldp d10, d11, [x0, #120]\n"
    "  ldp d12, d13, [x0, #136]\n"
    "  ldp d14, d15, [x0, #152]\n"
    "  cmp w1, #0\n"
    "  csinc w0, w1, wzr, ne\n"
    "  ret\n"
);
#endif

}  // namespace cyport::darwin
