// Test dependency Mach-O dylib (Stage 3 test)
extern int shim_host_mul(int a, int b);

static int g_dep_ctor_val = 0;

__attribute__((constructor))
static void dep_init(void) {
    g_dep_ctor_val = 50;
}

__attribute__((visibility("default")))
int dep_compute(int x) {
    // 50 + shim_host_mul(x, 10)
    return g_dep_ctor_val + shim_host_mul(x, 10);
}
