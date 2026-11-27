// Real ARM64 Mach-O guest exercising Darwin ABI shims on Android.
#include <stdint.h>
#include <stddef.h>

typedef struct { int64_t sig; char opaque[56]; } darwin_pthread_mutex_t;
typedef struct { uint32_t numer; uint32_t denom; } mach_timebase_info_data_t;
typedef struct {
    int32_t st_dev; uint16_t st_mode; uint16_t st_nlink; uint64_t st_ino;
    uint32_t st_uid; uint32_t st_gid; int32_t st_rdev; uint32_t _pad0;
    int64_t atim[2]; int64_t mtim[2]; int64_t ctim[2]; int64_t btim[2];
    int64_t st_size; int64_t st_blocks; int32_t st_blksize;
    uint32_t st_flags; uint32_t st_gen; int32_t st_lspare; int64_t st_qspare[2];
} darwin_stat_t;

extern int* __error(void);
extern int open(const char*, int, ...);
extern int close(int);
extern int fstat(int, darwin_stat_t*);
extern int pthread_mutex_lock(darwin_pthread_mutex_t*);
extern int pthread_mutex_unlock(darwin_pthread_mutex_t*);
extern void os_unfair_lock_lock_with_flags(uint32_t*, uint32_t);
extern void os_unfair_lock_unlock(uint32_t*);
extern uint64_t mach_absolute_time(void);
extern int mach_timebase_info(mach_timebase_info_data_t*);
extern int sysctlbyname(const char*, void*, size_t*, const void*, size_t);
extern void* dispatch_get_global_queue(long, unsigned long);
extern void dispatch_async(void*, void*);
extern void* dispatch_semaphore_create(long);
extern long dispatch_semaphore_signal(void*);
extern long dispatch_semaphore_wait(void*, uint64_t);

// Darwin static PTHREAD_MUTEX_INITIALIZER
static darwin_pthread_mutex_t g_mtx = {0x32AAABA7LL, {0}};
static uint32_t g_unfair = 0;

int main(int argc, char** argv) {
    (void)argc;
    // 1. Static Darwin mutex + unfair lock
    if (pthread_mutex_lock(&g_mtx) != 0) return -1;
    os_unfair_lock_lock_with_flags(&g_unfair, 0);
    os_unfair_lock_unlock(&g_unfair);
    pthread_mutex_unlock(&g_mtx);

    // 2. sysctlbyname
    int32_t ncpu = 0;
    size_t sz = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &sz, 0, 0) != 0 || ncpu <= 0) return -2;

    uint64_t mem = 0;
    sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, 0, 0) != 0 || mem < (1ULL << 30)) return -3;

    // 3. mach time
    mach_timebase_info_data_t tb = {0};
    mach_timebase_info(&tb);
    uint64_t t0 = mach_absolute_time();
    if (tb.numer == 0 || tb.denom == 0 || t0 == 0) return -4;

    // 4. fstat on argv[0] (the Mach-O binary itself!) & ENOENT check
    int bad_fd = open("/nonexistent_cyport_probe_file", 0);
    if (bad_fd != -1 || *__error() != 2 /* ENOENT */) return -5;

    int fd = open(argv[0], 0);
    if (fd < 0) return -6;
    darwin_stat_t st = {0};
    int sr = fstat(fd, &st);
    close(fd);
    if (sr != 0 || st.st_size < 1024) return -7;

    // 5. libdispatch async + semaphore (with Block)
    void* sem = dispatch_semaphore_create(0);
    __block int async_val = 0;
    dispatch_async(dispatch_get_global_queue(0, 0), ^{
        async_val = 77;
        dispatch_semaphore_signal(sem);
    });
    dispatch_semaphore_wait(sem, ~0ULL);
    if (async_val != 77) return -8;

    return ncpu * 1000 + async_val;
}
