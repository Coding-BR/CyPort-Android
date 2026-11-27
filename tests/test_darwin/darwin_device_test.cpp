#include <cstdio>
#include <string>

#include "../../runtime/core/logger.hpp"
#include "../../runtime/darwin/darwin_crt.hpp"
#include "../../runtime/loader/dyld_compat.hpp"
#include "../../runtime/loader/macho_mapper.hpp"
#include "../../runtime/loader/symbol_resolver.hpp"

int main(int argc, char** argv) {
    cyport::set_min_log_level(cyport::LogLevel::Info);
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <darwin_guest>\n", argv[0]);
        return 2;
    }

    cyport::loader::SymbolResolver resolver;
    cyport::loader::DyldRuntime dyld(resolver);
    cyport::darwin::register_darwin_symbols(resolver, &dyld, argv[1]);

    std::string err;
    auto* img = dyld.load_image(argv[1], err);
    if (!img) {
        std::fprintf(stderr, "FAIL load_image: %s\n", err.c_str());
        return 1;
    }
    if (!resolver.unresolved_log().empty()) {
        std::fprintf(stderr, "FAIL unresolved (%zu):\n", resolver.unresolved_log().size());
        for (const auto& s : resolver.unresolved_log()) {
            std::fprintf(stderr, "  %s\n", s.c_str());
        }
        return 1;
    }

    auto* entry = reinterpret_cast<int (*)(int, char**)>(img->entry_point());
    char* guest_argv[] = {argv[1], nullptr};
    int res = entry(1, guest_argv);
    std::printf("darwin_guest returned: %d (expected ncpu*1000 + 77)\n", res);
    if (res < 1077 || (res % 1000) != 77) {
        std::fprintf(stderr, "FAIL unexpected return value\n");
        return 1;
    }
    std::printf("ALL STAGE 4 DARWIN TESTS PASSED!\n");
    return 0;
}
