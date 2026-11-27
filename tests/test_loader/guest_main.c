// Test main Mach-O executable (Stage 3 test)
extern int dep_compute(int x);

__thread int t_acc = 100;
static int g_main_ctor_val = 0;

__attribute__((constructor))
static void main_init(void) {
    g_main_ctor_val = 20;
}

__attribute__((visibility("default")))
int test_tls_accumulate(int delta) {
    t_acc += delta;
    return t_acc;
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    // dep_compute(15) = 50 + 15*10 = 200
    // g_main_ctor_val = 20
    // test_tls_accumulate(50) -> 150? wait let's return 200 + 20 + 50 = 270 without touching t_acc=100?
    // Wait: main thread TLS is separate from worker threads anyway! Let's exercise main thread TLS too:
    int tls_v = test_tls_accumulate(-50); // 100 - 50 = 50
    return dep_compute(15) + g_main_ctor_val + tls_v; // 200 + 20 + 50 = 270
}
