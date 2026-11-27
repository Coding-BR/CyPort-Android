// Minimal standalone ARM64 Mach-O guest binary for Gate 1 (macho_test).
// Uses zero external OS libraries; receives a host callback struct from the loader.

typedef struct {
    int (*host_add)(int a, int b);
    int (*host_spawn_and_run)(int (*fn)(int), int arg);
} HostApi;

static volatile int g_data_counter = 100;

static int helper_in_guest(int x) {
    return x * 3 + g_data_counter;
}

// Entry point called by CyPort-Android Gate-1 loader (offset via LC_MAIN or exported symbol)
int _start_guest(const HostApi *api, int input) {
    int sum = api->host_add(input, 7);
    g_data_counter += 23; // verifies writable __DATA
    int thr_res = api->host_spawn_and_run(helper_in_guest, sum);
    return thr_res;
}
