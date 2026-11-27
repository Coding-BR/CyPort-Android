#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "../../runtime/core/logger.hpp"
#include "../../runtime/darwin/darwin_crt.hpp"
#include "../../runtime/darwin/libcxx_bridge.hpp"
#include "../../runtime/frameworks/frameworks_core.hpp"
#include "../../runtime/loader/dyld_compat.hpp"
#include "../../runtime/loader/symbol_resolver.hpp"
#include "../../runtime/objc/objc_runtime.hpp"

int main(int argc, char** argv) {
    cyport::set_min_log_level(cyport::LogLevel::Info);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s [--audit-cp2077] <binary>\n", argv[0]);
        return 2;
    }

    bool audit_only = (std::strcmp(argv[1], "--audit-cp2077") == 0);
    const char* target = audit_only ? argv[2] : argv[1];

    cyport::loader::SymbolResolver resolver;
    cyport::loader::DyldRuntime dyld(resolver);

    cyport::darwin::register_darwin_symbols(resolver, &dyld, target);
    cyport::darwin::register_libcxx_symbols(resolver);
    cyport::objc::register_objc_runtime(resolver);
    cyport::frameworks::register_framework_shims(resolver);

    if (audit_only) {
        resolver.set_unresolved_handler([](const std::string&, const std::string&) -> void* {
            return reinterpret_cast<void*>(0xDEAD0001ULL);
        });
    }

    std::string err;
    auto* img = dyld.load_image(target, err, !audit_only);
    if (!img) {
        std::fprintf(stderr, "FAIL load_image: %s\n", err.c_str());
        return 1;
    }

    if (audit_only) {
        std::set<std::string> unique_unres(resolver.unresolved_log().begin(), resolver.unresolved_log().end());
        std::printf("CP2077 AUDIT: loaded %u images, unique unresolved symbols across all 5 images = %zu\n",
                    dyld.image_count(), unique_unres.size());
        int shown = 0;
        for (const auto& u : unique_unres) {
            if (shown++ < 80) std::printf("  UNRES: %s\n", u.c_str());
        }
        return 0;
    }

    if (!resolver.unresolved_log().empty()) {
        std::fprintf(stderr, "FAIL unresolved (%zu):\n", resolver.unresolved_log().size());
        for (const auto& s : resolver.unresolved_log()) {
            std::fprintf(stderr, "  %s\n", s.c_str());
        }
        return 1;
    }

    cyport::objc::register_macho_objc_metadata(*img);
    auto* entry = reinterpret_cast<int (*)(int, char**)>(img->entry_point());
    int res = entry(1, argv);
    std::printf("objc_guest returned: %d (expected 2077)\n", res);
    if (res != 2077) return 1;
    std::printf("ALL STAGE 4 OBJC + LIBCXX + FRAMEWORKS TESTS PASSED!\n");
    return 0;
}
