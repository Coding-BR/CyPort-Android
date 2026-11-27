#pragma once

// Clang thread-safety analysis (-Wthread-safety; tools/build_apk.py turns it on for the whole runtime together with
// _LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS, which makes std::mutex / std::lock_guard / std::unique_lock known to it).
//
// A variable marked CYP_GUARDED_BY(mtx) may only be touched with `mtx` held; a function marked CYP_REQUIRES(mtx) may
// only be called with it held. The compiler then reports every access that cannot be proven to hold the lock, at
// build time, instead of a rare crash on the phone. Unannotated code is not checked, so modules are annotated one
// at a time (docs/optimization-audit-3.md, C5 lists what is covered).
//
// Lambdas are analysed as functions of their own: a predicate passed to std::condition_variable::wait runs with the
// lock held but cannot say so, hence CYP_NO_THREAD_SAFETY_ANALYSIS on such lambdas.

#if defined(__clang__)
#define CYP_TSA(x) __attribute__((x))
#else
#define CYP_TSA(x)
#endif

#define CYP_CAPABILITY(name) CYP_TSA(capability(name))
#define CYP_SCOPED_CAPABILITY CYP_TSA(scoped_lockable)
#define CYP_GUARDED_BY(mtx) CYP_TSA(guarded_by(mtx))
#define CYP_PT_GUARDED_BY(mtx) CYP_TSA(pt_guarded_by(mtx))
#define CYP_REQUIRES(...) CYP_TSA(requires_capability(__VA_ARGS__))
#define CYP_REQUIRES_SHARED(...) CYP_TSA(requires_shared_capability(__VA_ARGS__))
#define CYP_EXCLUDES(...) CYP_TSA(locks_excluded(__VA_ARGS__))
#define CYP_ACQUIRE(...) CYP_TSA(acquire_capability(__VA_ARGS__))
#define CYP_ACQUIRE_SHARED(...) CYP_TSA(acquire_shared_capability(__VA_ARGS__))
#define CYP_RELEASE(...) CYP_TSA(release_capability(__VA_ARGS__))
#define CYP_RELEASE_SHARED(...) CYP_TSA(release_shared_capability(__VA_ARGS__))
#define CYP_NO_THREAD_SAFETY_ANALYSIS CYP_TSA(no_thread_safety_analysis)

#include <mutex>

namespace cyport {

// std::unique_lock the analysis can follow. libc++ annotates std::mutex, std::lock_guard and std::scoped_lock, but
// not std::unique_lock, so guarded variables touched under a unique_lock (every condition-variable wait) would be
// reported as unprotected. Pass std_lock() to std::condition_variable::wait.
class CYP_SCOPED_CAPABILITY UniqueLock {
public:
    explicit UniqueLock(std::mutex& m) CYP_ACQUIRE(m) : lk_(m) {}
    ~UniqueLock() CYP_RELEASE() {}
    UniqueLock(const UniqueLock&) = delete;
    UniqueLock& operator=(const UniqueLock&) = delete;

    void lock() CYP_ACQUIRE() { lk_.lock(); }
    void unlock() CYP_RELEASE() { lk_.unlock(); }
    std::unique_lock<std::mutex>& std_lock() { return lk_; }

private:
    std::unique_lock<std::mutex> lk_;
};

}  // namespace cyport
