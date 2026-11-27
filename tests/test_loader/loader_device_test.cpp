#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../../runtime/core/logger.hpp"
#include "../../runtime/loader/dyld_compat.hpp"
#include "../../runtime/loader/macho_image.hpp"
#include "../../runtime/loader/macho_mapper.hpp"
#include "../../runtime/loader/symbol_resolver.hpp"
#include "../../runtime/loader/tls_manager.hpp"

namespace {

int g_host_calls = 0;

extern "C" int shim_host_mul(int a, int b) {
    ++g_host_calls;
    return a * b;
}

}  // namespace

int main(int argc, char** argv) {
    cyport::set_min_log_level(cyport::LogLevel::Info);

    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s [--map-only] <app_main.macho>\n", argv[0]);
        return 2;
    }

    bool map_only = false;
    const char* target_path = argv[1];
    if (std::strcmp(argv[1], "--map-only") == 0) {
        if (argc < 3) {
            std::fprintf(stderr, "Usage: %s --map-only <app_main.macho>\n", argv[0]);
            return 2;
        }
        map_only = true;
        target_path = argv[2];
    }

    cyport::loader::SymbolResolver resolver;
    resolver.register_host_library_symbol("libSystem.B.dylib", "__tlv_bootstrap",
                                          reinterpret_cast<void*>(&cyport::loader::cyport_tlv_bootstrap));
    resolver.register_host_library_symbol("libSystem.B.dylib", "__tlv_atexit",
                                          reinterpret_cast<void*>(&cyport::loader::cyport_tlv_atexit));
    resolver.register_host_symbol("dyld_stub_binder", reinterpret_cast<void*>(+[](void) {}));
    resolver.register_host_symbol("_shim_host_mul", reinterpret_cast<void*>(&shim_host_mul));

    if (map_only) {
        // Suppress per-symbol unresolved spam during dry-run real-binary map test
        resolver.set_unresolved_handler([](const std::string&, const std::string&) -> void* {
            return reinterpret_cast<void*>(0xDEAD0001ULL);
        });
    }

    cyport::loader::DyldRuntime dyld(resolver);
    std::string err;
    auto* main_img = dyld.load_image(target_path, err, !map_only);
    if (!main_img) {
        std::fprintf(stderr, "FAIL load_image: %s\n", err.c_str());
        return 1;
    }

    if (map_only) {
        std::printf("MAP-ONLY SUCCESS! Loaded %u image(s), main base=0x%llx, entry=%p, unresolved=%zu\n",
                    dyld.image_count(),
                    static_cast<unsigned long long>(main_img->base),
                    main_img->entry_point(),
                    resolver.unresolved_log().size());
        for (uint32_t i = 0; i < dyld.image_count(); ++i) {
            std::printf("  [%u] %s @ %p (slide=0x%llx)\n",
                        i, dyld.image_name(i), dyld.image_header(i),
                        static_cast<unsigned long long>(dyld.image_vmaddr_slide(i)));
        }
        return 0;
    }

    if (!resolver.unresolved_log().empty()) {
        std::fprintf(stderr, "FAIL unresolved imports: %zu\n", resolver.unresolved_log().size());
        for (const auto& s : resolver.unresolved_log()) {
            std::fprintf(stderr, "  - %s\n", s.c_str());
        }
        return 1;
    }

    if (dyld.image_count() < 2) {
        std::fprintf(stderr, "FAIL expected >= 2 loaded images (main + dep dylib), got %u\n", dyld.image_count());
        return 1;
    }

    auto* entry = reinterpret_cast<int (*)(int, char**)>(main_img->entry_point());
    if (!entry) {
        std::fprintf(stderr, "FAIL missing LC_MAIN entry point\n");
        return 1;
    }

    // Test 1: Run main Mach-O entry point (verifies __mod_init_func/__init_offsets,
    // cross-dylib call, host shim call, and main thread TLS).
    int r1 = entry(1, argv);
    std::printf("[Test 1] main entry returned %d (host_calls=%d)\n", r1, g_host_calls);

    // Test 2: Call exported TLS-using function across two separate threads to verify
    // independent per-thread Darwin TLS blocks!
    auto* tls_fn = reinterpret_cast<int (*)(int)>(dyld.lookup_symbol(main_img, "test_tls_accumulate"));
    if (!tls_fn) {
        std::fprintf(stderr, "FAIL lookup_symbol test_tls_accumulate\n");
        return 1;
    }

    int t1_res = 0;
    int t2_res = 0;
    std::thread th1([&]() {
        tls_fn(10);
        t1_res = tls_fn(5);  // initial(100) + 10 + 5 = 115
    });
    std::thread th2([&]() {
        tls_fn(20);
        t2_res = tls_fn(3);  // initial(100) + 20 + 3 = 123 (isolated from th1!)
    });
    th1.join();
    th2.join();

    std::printf("[Test 2] TLS isolation: th1=%d (exp 115), th2=%d (exp 123)\n", t1_res, t2_res);

    if (r1 != 270 || g_host_calls != 1 || t1_res != 115 || t2_res != 123) {
        std::fprintf(stderr, "FAIL unexpected test results!\n");
        return 1;
    }

    std::printf("ALL STAGE 3 LOADER TESTS PASSED!\n");
    return 0;
}
