#include <unistd.h>

#include <cassert>
#include <cstdint>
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

// The loader's lines go to logcat on Android; the test prints them as well.
void print_log_line(cyport::LogLevel /*level*/, const char* tag, const char* msg) {
    std::printf("[%s] %s\n", tag ? tag : "CYP", msg);
}

void print_rss(const char* when) {
    if (FILE* f = std::fopen("/proc/self/status", "re")) {
        char line[256];
        long anon = -1, file = -1;
        while (std::fgets(line, sizeof(line), f)) {
            long v = 0;
            if (std::sscanf(line, "RssAnon: %ld", &v) == 1) anon = v;
            if (std::sscanf(line, "RssFile: %ld", &v) == 1) file = v;
        }
        std::fclose(f);
        std::printf("[RSS] %s: RssAnon %ld KiB, RssFile %ld KiB\n", when, anon, file);
    }
}

// The /proc/self/maps line of the mapping that holds `addr` ("" when none does).
std::string maps_line_for(uintptr_t addr) {
    std::string found;
    if (FILE* f = std::fopen("/proc/self/maps", "re")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long lo = 0, hi = 0;
            if (std::sscanf(line, "%lx-%lx", &lo, &hi) == 2 && addr >= lo && addr < hi) {
                found = line;
                if (!found.empty() && found.back() == '\n') found.pop_back();
                break;
            }
        }
        std::fclose(f);
    }
    return found;
}

// __LINKEDIT of the image is mapped from its file (the maps line names a path), not an anonymous copy, when it
// holds at least one whole page (a smaller one is copied). True when that holds.
bool check_linkedit_file_backed(const cyport::loader::LoadedImage& img) {
    uint64_t filesize = 0;
    for (const auto& s : img.parsed.segments) {
        if (s.segname == "__LINKEDIT") filesize = s.filesize;
    }
    const bool expect_file = filesize >= static_cast<uint64_t>(getpagesize());
    for (const auto& ms : img.mapped_segments) {
        if (ms.segname != "__LINKEDIT") continue;
        const std::string line = maps_line_for(ms.start);
        const bool file_backed = line.find(" /") != std::string::npos;
        std::printf("[LINKEDIT] %s (%llu bytes in the file, expected %s): %s\n", img.parsed.path.c_str(),
                    static_cast<unsigned long long>(filesize), expect_file ? "file-backed" : "a copy", line.c_str());
        return file_backed == expect_file;
    }
    std::printf("[LINKEDIT] %s: no __LINKEDIT segment\n", img.parsed.path.c_str());
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    cyport::set_min_log_level(cyport::LogLevel::Info);
    cyport::set_log_sink(&print_log_line);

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

    print_rss("after load_image");
    const bool linkedit_file_backed = check_linkedit_file_backed(*main_img);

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
        // After loading, the exports trie is read from the mapped __LINKEDIT (dlsym path) and the flat tables keep
        // the executable's names: every 500th trie export through both.
        size_t checked = 0, trie_bad = 0, table_bad = 0;
        uint64_t index = 0;
        main_img->parsed.for_each_trie_export([&](const std::string& name, uint64_t vm_off, bool) {
            if (index++ % 500 != 0) return;
            ++checked;
            void* expect = reinterpret_cast<void*>(main_img->base + vm_off);
            if (dyld.lookup_symbol(main_img, name) != expect) ++trie_bad;
            if (resolver.resolve("<WEAK_LOOKUP>", name, true) != expect) ++table_bad;
        });
        std::printf("[Exports] %zu sampled: %zu wrong through the trie (dlsym), %zu wrong through the flat tables\n",
                    checked, trie_bad, table_bad);
        std::printf("[LINKEDIT] mapped as expected: %s\n", linkedit_file_backed ? "yes" : "NO");
        if (checked == 0 || trie_bad != 0 || table_bad != 0 || !linkedit_file_backed) {
            std::fprintf(stderr, "FAIL export lookups after loading, or __LINKEDIT mapping\n");
            return 1;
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
    // The executable's export names are views into its __LINKEDIT in the flat tables: a flat lookup finds the same
    // address as the trie walk of dlsym, and so does a lookup by a name in a buffer of its own.
    std::string flat_name = "_test_tls_accumulate";
    void* flat = resolver.resolve("<FLAT_LOOKUP>", flat_name, false);
    std::printf("[Test 3] flat lookup %s -> %p, dlsym -> %p; __LINKEDIT mapped as expected: %s\n", flat_name.c_str(),
                flat, reinterpret_cast<void*>(tls_fn), linkedit_file_backed ? "yes" : "NO");
    if (flat != reinterpret_cast<void*>(tls_fn) || !linkedit_file_backed) {
        std::fprintf(stderr, "FAIL flat-table lookup or __LINKEDIT mapping\n");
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
