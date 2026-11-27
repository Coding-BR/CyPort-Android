#include "macho_mapper.hpp"
#include "macho_unwind.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "../core/logger.hpp"

namespace cyport::loader {
namespace {

constexpr const char* kTag = "CYP_MAP";

uintptr_t align_down(uintptr_t v, size_t a) {
    return v & ~(static_cast<uintptr_t>(a) - 1);
}

uintptr_t align_up(uintptr_t v, size_t a) {
    return (v + a - 1) & ~(static_cast<uintptr_t>(a) - 1);
}

int to_posix_prot(uint32_t mach_prot) {
    int p = 0;
    if (mach_prot & macho::kVmProtRead) p |= PROT_READ;
    if (mach_prot & macho::kVmProtWrite) p |= PROT_WRITE;
    if (mach_prot & macho::kVmProtExecute) p |= PROT_EXEC;
    return p;
}

std::string read_cstr_safe(const uint8_t* base, size_t max_len, uint32_t off) {
    if (off >= max_len) return "";
    const char* s = reinterpret_cast<const char*>(base + off);
    size_t len = 0;
    while (off + len < max_len && s[len] != '\0') {
        ++len;
    }
    return std::string(s, len);
}

struct ChainedImportEntry {
    std::string name;
    std::string lib_name;
    bool weak = false;
    int64_t addend = 0;
    void* resolved = nullptr;
};

int32_t sign_extend_ord8(uint8_t v) {
    return static_cast<int8_t>(v);
}

int32_t sign_extend_ord16(uint16_t v) {
    return static_cast<int16_t>(v);
}

std::string lib_name_from_ordinal(const ParsedImage& parsed, int32_t ord) {
    if (ord == macho::kOrdinalSelf) return "<SELF>";
    if (ord == macho::kOrdinalMainExecutable) return "<MAIN_EXECUTABLE>";
    if (ord == macho::kOrdinalFlatLookup) return "<FLAT_LOOKUP>";
    if (ord == macho::kOrdinalWeakLookup) return "<WEAK_LOOKUP>";
    if (ord >= 1 && static_cast<size_t>(ord) <= parsed.dylibs.size()) {
        return parsed.dylibs[ord - 1].name;
    }
    return "<UNKNOWN_ORDINAL>";
}

bool apply_chained_fixups(
    LoadedImage& img,
    SymbolResolver& resolver,
    std::string& out_error) {
    const auto& cf = img.parsed.chained_fixups;
    const uint8_t* slice = img.parsed.slice_data();
    if (static_cast<uint64_t>(cf.dataoff) + cf.datasize > img.parsed.slice_size ||
        cf.datasize < sizeof(macho::DyldChainedFixupsHeader)) {
        out_error = "Invalid LC_DYLD_CHAINED_FIXUPS bounds";
        return false;
    }

    const uint8_t* base = slice + cf.dataoff;
    macho::DyldChainedFixupsHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));

    // 1. Parse and resolve imports table
    std::vector<ChainedImportEntry> imports;
    imports.reserve(hdr.imports_count);
    const uint8_t* sym_pool = base + hdr.symbols_offset;
    size_t sym_pool_len = (cf.datasize > hdr.symbols_offset) ? (cf.datasize - hdr.symbols_offset) : 0;
    const uint8_t* imp_ptr = base + hdr.imports_offset;

    for (uint32_t i = 0; i < hdr.imports_count; ++i) {
        ChainedImportEntry entry;
        int32_t ord = 0;
        uint32_t name_off = 0;

        if (hdr.imports_format == macho::kDyldChainedImport) {
            uint32_t raw = 0;
            std::memcpy(&raw, imp_ptr, 4);
            imp_ptr += 4;
            ord = sign_extend_ord8(static_cast<uint8_t>(raw & 0xFFu));
            entry.weak = ((raw >> 8) & 1u) != 0;
            name_off = (raw >> 9) & 0x7FFFFFu;
        } else if (hdr.imports_format == macho::kDyldChainedImportAddend) {
            uint32_t raw = 0;
            int32_t addend = 0;
            std::memcpy(&raw, imp_ptr, 4);
            std::memcpy(&addend, imp_ptr + 4, 4);
            imp_ptr += 8;
            ord = sign_extend_ord8(static_cast<uint8_t>(raw & 0xFFu));
            entry.weak = ((raw >> 8) & 1u) != 0;
            name_off = (raw >> 9) & 0x7FFFFFu;
            entry.addend = addend;
        } else if (hdr.imports_format == macho::kDyldChainedImportAddend64) {
            uint64_t raw = 0;
            int64_t addend = 0;
            std::memcpy(&raw, imp_ptr, 8);
            std::memcpy(&addend, imp_ptr + 8, 8);
            imp_ptr += 16;
            ord = sign_extend_ord16(static_cast<uint16_t>(raw & 0xFFFFu));
            entry.weak = ((raw >> 16) & 1u) != 0;
            name_off = static_cast<uint32_t>((raw >> 32) & 0xFFFFFFFFu);
            entry.addend = addend;
        } else {
            out_error = "Unsupported dyld chained imports format";
            return false;
        }

        entry.name = read_cstr_safe(sym_pool, sym_pool_len, name_off);
        entry.lib_name = lib_name_from_ordinal(img.parsed, ord);
        entry.resolved = resolver.resolve(entry.lib_name, entry.name, entry.weak);
        imports.push_back(std::move(entry));
    }

    // 2. Walk starts_in_image -> starts_in_segment -> pages
    const uint8_t* starts_base = base + hdr.starts_offset;
    uint32_t seg_count = 0;
    std::memcpy(&seg_count, starts_base, 4);

    size_t rebased = 0;
    size_t bound = 0;

    for (uint32_t s = 0; s < seg_count; ++s) {
        uint32_t seg_info_off = 0;
        std::memcpy(&seg_info_off, starts_base + 4 + s * 4, 4);
        if (seg_info_off == 0) continue;

        const uint8_t* seg_info_ptr = starts_base + seg_info_off;
        macho::DyldChainedStartsInSegment seg_starts{};
        std::memcpy(&seg_starts, seg_info_ptr, sizeof(seg_starts));

        const uint16_t* page_starts =
            reinterpret_cast<const uint16_t*>(seg_info_ptr + sizeof(macho::DyldChainedStartsInSegment));
        const uint16_t* chain_starts = page_starts + seg_starts.page_count;

        for (uint16_t p = 0; p < seg_starts.page_count; ++p) {
            uint16_t ps_val = page_starts[p];
            if (ps_val == macho::kDyldChainedPtrStartNone) continue;

            std::vector<uint16_t> offsets_in_page;
            if (ps_val & macho::kDyldChainedPtrStartMulti) {
                uint32_t idx = ps_val & 0x7FFFu;
                while (true) {
                    uint16_t sub = chain_starts[idx++];
                    offsets_in_page.push_back(sub & 0x7FFFu);
                    if (sub & 0x8000u) break;
                }
            } else {
                offsets_in_page.push_back(ps_val);
            }

            for (uint16_t off_in_page : offsets_in_page) {
                uintptr_t chain_addr = img.base + static_cast<uintptr_t>(seg_starts.segment_offset) +
                                       static_cast<uintptr_t>(p) * seg_starts.page_size + off_in_page;

                while (true) {
                    uint64_t raw = *reinterpret_cast<const uint64_t*>(chain_addr);
                    uint64_t next = 0;

                    if (seg_starts.pointer_format == macho::kDyldChainedPtr64 ||
                        seg_starts.pointer_format == macho::kDyldChainedPtr64Offset) {
                        bool is_bind = ((raw >> 63) & 1ULL) != 0;
                        next = (raw >> 51) & 0xFFFULL;
                        if (is_bind) {
                            uint32_t ordinal = static_cast<uint32_t>(raw & 0xFFFFFFULL);
                            uint64_t inline_addend = (raw >> 24) & 0xFFULL;
                            if (ordinal < imports.size()) {
                                const auto& imp = imports[ordinal];
                                uintptr_t target = reinterpret_cast<uintptr_t>(imp.resolved);
                                uint64_t val = (target == 0)
                                                   ? 0
                                                   : static_cast<uint64_t>(static_cast<int64_t>(target) +
                                                                           static_cast<int64_t>(inline_addend) +
                                                                           imp.addend);
                                *reinterpret_cast<uint64_t*>(chain_addr) = val;
                                ++bound;
                            }
                        } else {
                            uint64_t target = raw & 0xFFFFFFFFFULL;
                            if (seg_starts.pointer_format == macho::kDyldChainedPtr64Offset) {
                                *reinterpret_cast<uint64_t*>(chain_addr) = img.base + target;
                            } else {
                                *reinterpret_cast<uint64_t*>(chain_addr) =
                                    static_cast<uint64_t>(static_cast<int64_t>(target) + img.slide);
                            }
                            ++rebased;
                        }
                    } else {
                        out_error = "Unsupported chained pointer_format: " + std::to_string(seg_starts.pointer_format);
                        return false;
                    }

                    if (next == 0) break;
                    chain_addr += next * 4;
                }
            }
        }
    }

    CYP_LOGI(kTag, "Applied chained fixups: %zu rebased, %zu bound (%zu imports)",
             rebased, bound, imports.size());
    return true;
}

bool apply_dyld_info_rebase(LoadedImage& img) {
    const auto& di = img.parsed.dyld_info;
    if (di.rebase_off == 0 || di.rebase_size == 0) return true;

    const uint8_t* slice = img.parsed.slice_data();
    const uint8_t* p = slice + di.rebase_off;
    const uint8_t* end = p + di.rebase_size;

    uint8_t type = 0;
    int seg_idx = 0;
    uint64_t seg_offset = 0;
    size_t count = 0;

    auto do_rebase_at = [&](uint64_t off) {
        if (seg_idx < 0 || static_cast<size_t>(seg_idx) >= img.parsed.segments.size()) return;
        uint64_t vm = img.parsed.segments[seg_idx].vmaddr + off;
        if (void* ptr = img.vm_to_host(vm)) {
            if (type == 1 /* REBASE_TYPE_POINTER */) {
                uint64_t val = *reinterpret_cast<uint64_t*>(ptr);
                *reinterpret_cast<uint64_t*>(ptr) = static_cast<uint64_t>(static_cast<int64_t>(val) + img.slide);
                ++count;
            }
        }
    };

    while (p < end) {
        uint8_t opcode = *p & macho::kRebaseOpcodeMask;
        uint8_t imm = *p & macho::kRebaseImmediateMask;
        ++p;

        switch (opcode) {
            case macho::kRebaseOpcodeDone:
                p = end;
                break;
            case macho::kRebaseOpcodeSetTypeImm:
                type = imm;
                break;
            case macho::kRebaseOpcodeSetSegmentAndOffsetUleb:
                seg_idx = imm;
                seg_offset = read_uleb128(p, end);
                break;
            case macho::kRebaseOpcodeAddAddrUleb:
                seg_offset += read_uleb128(p, end);
                break;
            case macho::kRebaseOpcodeAddAddrImmScaled:
                seg_offset += static_cast<uint64_t>(imm) * 8;
                break;
            case macho::kRebaseOpcodeDoRebaseImmTimes:
                for (uint8_t i = 0; i < imm; ++i) {
                    do_rebase_at(seg_offset);
                    seg_offset += 8;
                }
                break;
            case macho::kRebaseOpcodeDoRebaseUlebTimes: {
                uint64_t times = read_uleb128(p, end);
                for (uint64_t i = 0; i < times; ++i) {
                    do_rebase_at(seg_offset);
                    seg_offset += 8;
                }
                break;
            }
            case macho::kRebaseOpcodeDoRebaseAddAddrUleb:
                do_rebase_at(seg_offset);
                seg_offset += 8 + read_uleb128(p, end);
                break;
            case macho::kRebaseOpcodeDoRebaseUlebTimesSkippingUleb: {
                uint64_t times = read_uleb128(p, end);
                uint64_t skip = read_uleb128(p, end);
                for (uint64_t i = 0; i < times; ++i) {
                    do_rebase_at(seg_offset);
                    seg_offset += 8 + skip;
                }
                break;
            }
            default:
                break;
        }
    }
    CYP_LOGI(kTag, "Applied classic rebase: %zu pointers", count);
    return true;
}

bool apply_dyld_info_bind_region(
    LoadedImage& img,
    SymbolResolver& resolver,
    uint32_t off,
    uint32_t size,
    bool is_lazy,
    bool force_weak) {
    if (off == 0 || size == 0) return true;
    const uint8_t* slice = img.parsed.slice_data();
    const uint8_t* p = slice + off;
    const uint8_t* end = p + size;

    int32_t lib_ord = 0;
    std::string sym_name;
    bool weak_sym = force_weak;
    int64_t addend = 0;
    int seg_idx = 0;
    uint64_t seg_offset = 0;
    size_t bound = 0;

    auto do_bind = [&]() {
        if (seg_idx < 0 || static_cast<size_t>(seg_idx) >= img.parsed.segments.size()) return;
        std::string lib_name = lib_name_from_ordinal(img.parsed, lib_ord);
        void* resolved = resolver.resolve(lib_name, sym_name, weak_sym);
        uint64_t vm = img.parsed.segments[seg_idx].vmaddr + seg_offset;
        if (void* ptr = img.vm_to_host(vm)) {
            uint64_t val = (resolved == nullptr)
                               ? 0
                               : static_cast<uint64_t>(reinterpret_cast<intptr_t>(resolved) + addend);
            *reinterpret_cast<uint64_t*>(ptr) = val;
            ++bound;
        }
    };

    while (p < end) {
        uint8_t opcode = *p & macho::kBindOpcodeMask;
        uint8_t imm = *p & macho::kBindImmediateMask;
        ++p;

        switch (opcode) {
            case macho::kBindOpcodeDone:
                if (!is_lazy) p = end;
                break;
            case macho::kBindOpcodeSetDylibOrdinalImm:
                lib_ord = imm;
                break;
            case macho::kBindOpcodeSetDylibOrdinalUleb:
                lib_ord = static_cast<int32_t>(read_uleb128(p, end));
                break;
            case macho::kBindOpcodeSetDylibSpecialImm:
                lib_ord = (imm == 0) ? 0 : sign_extend_ord8(static_cast<uint8_t>(imm | 0xF0u));
                break;
            case macho::kBindOpcodeSetSymbolTrailingFlagsImm: {
                weak_sym = force_weak || ((imm & 0x1u) != 0);
                const char* s = reinterpret_cast<const char*>(p);
                size_t len = 0;
                while (p + len < end && s[len] != '\0') ++len;
                sym_name.assign(s, len);
                p += len + (p + len < end ? 1 : 0);
                break;
            }
            case macho::kBindOpcodeSetTypeImm:
                break;
            case macho::kBindOpcodeSetAddendSleb:
                addend = read_sleb128(p, end);
                break;
            case macho::kBindOpcodeSetSegmentAndOffsetUleb:
                seg_idx = imm;
                seg_offset = read_uleb128(p, end);
                break;
            case macho::kBindOpcodeAddAddrUleb:
                seg_offset += read_uleb128(p, end);
                break;
            case macho::kBindOpcodeDoBind:
                do_bind();
                seg_offset += 8;
                break;
            case macho::kBindOpcodeDoBindAddAddrUleb:
                do_bind();
                seg_offset += 8 + read_uleb128(p, end);
                break;
            case macho::kBindOpcodeDoBindAddAddrImmScaled:
                do_bind();
                seg_offset += 8 + static_cast<uint64_t>(imm) * 8;
                break;
            case macho::kBindOpcodeDoBindUlebTimesSkippingUleb: {
                uint64_t times = read_uleb128(p, end);
                uint64_t skip = read_uleb128(p, end);
                for (uint64_t i = 0; i < times; ++i) {
                    do_bind();
                    seg_offset += 8 + skip;
                }
                break;
            }
            default:
                break;
        }
    }
    CYP_LOGI(kTag, "Applied classic bind (%s): %zu slots", is_lazy ? "lazy" : "eager", bound);
    return true;
}

void register_all_exports(const LoadedImage& img, SymbolResolver& resolver) {
    std::string img_base = dylib_basename(img.parsed.path);
    const auto& p = img.parsed;
    // No image links against the main executable by library ordinal (imports from it come through <SELF>, flat or
    // weak lookup, which use the global tables), so its ~73k exports are not copied into a per-library table too.
    const bool by_lib = p.header.filetype != macho::kMhExecute;
    resolver.reserve_macho_exports(p.has_symtab ? p.symtab.nsyms : 0);

    // Register defined external symbols from LC_SYMTAB
    if (p.has_symtab && p.symtab.nsyms > 0) {
        const uint8_t* slice = p.slice_data();
        const auto* syms = reinterpret_cast<const macho::Nlist64*>(slice + p.symtab.symoff);
        const char* strs = reinterpret_cast<const char*>(slice + p.symtab.stroff);
        for (uint32_t i = 0; i < p.symtab.nsyms; ++i) {
            const auto& sym = syms[i];
            if ((sym.n_type & macho::kNStab) != 0) continue;
            if ((sym.n_type & macho::kNType) != macho::kNSect) continue;
            if ((sym.n_type & macho::kNExt) == 0) continue;
            if (sym.n_strx >= p.symtab.strsize) continue;
            std::string name(strs + sym.n_strx);
            void* addr = img.vm_to_host(sym.n_value);
            if (addr) {
                bool is_weak = (sym.n_desc & macho::kNWeakDef) != 0;
                resolver.register_macho_export(img_base, name, addr, is_weak, by_lib);
            }
        }
    }

    // Register stripped/hidden-symtab exports from dyld exports trie (e.g. libBink2MacArm64.dylib)
    size_t trie_count = 0;
    p.for_each_trie_export([&](const std::string& name, uint64_t vm_off, bool is_weak) {
        void* addr = img.vm_to_host(p.preferred_base + vm_off);
        if (addr) {
            resolver.register_macho_export(img_base, name, addr, is_weak, by_lib);
            ++trie_count;
        }
    });
    if (trie_count > 0) {
        CYP_LOGI(kTag, "Registered %zu trie exports for %s", trie_count, img_base.c_str());
    }
}

}  // namespace

LoadedImage::~LoadedImage() {
    if (span_start != 0 && span_size > 0) {
        munmap(reinterpret_cast<void*>(span_start), span_size);
    }
}

void* LoadedImage::entry_point() const {
    if (!parsed.has_main) return nullptr;
    return reinterpret_cast<void*>(base + parsed.main_entryoff);
}

void* LoadedImage::vm_to_host(uint64_t vmaddr) const {
    if (vmaddr < min_vm) return nullptr;
    uint64_t rel = vmaddr - min_vm;
    if (rel >= span_size) return nullptr;
    return reinterpret_cast<void*>(span_start + rel);
}

void LoadedImage::run_initializers() {
    if (initialized) return;
    initialized = true;

    using InitFn = void (*)(int argc, const char** argv, const char** envp, const char** apple);

    // 1. __mod_init_func (64-bit pointers)
    for (const char* seg_name : {"__DATA_CONST", "__DATA"}) {
        if (const auto* sec = parsed.find_section(seg_name, "__mod_init_func")) {
            auto* fns = reinterpret_cast<uintptr_t*>(vm_to_host(sec->addr));
            size_t count = sec->size / sizeof(uintptr_t);
            for (size_t i = 0; i < count; ++i) {
                if (fns[i] != 0) {
                    const char* empty_args[] = {parsed.path.c_str(), nullptr};
                    const char* empty_env[] = {nullptr};
                    reinterpret_cast<InitFn>(fns[i])(1, empty_args, empty_env, empty_env);
                }
            }
        }
    }

    // 2. __init_offsets (32-bit offsets from image base, used on modern ARM64 macOS)
    if (const auto* sec = parsed.find_section("__TEXT", "__init_offsets")) {
        auto* offs = reinterpret_cast<const uint32_t*>(vm_to_host(sec->addr));
        size_t count = sec->size / sizeof(uint32_t);
        for (size_t i = 0; i < count; ++i) {
            if (offs[i] != 0) {
                const char* empty_args[] = {parsed.path.c_str(), nullptr};
                const char* empty_env[] = {nullptr};
                reinterpret_cast<InitFn>(base + offs[i])(1, empty_args, empty_env, empty_env);
            }
        }
    }
}

std::unique_ptr<LoadedImage> map_macho_image(
    uint64_t image_id,
    ParsedImage parsed,
    SymbolResolver& resolver,
    std::string& out_error) {
    const size_t ps = static_cast<size_t>(getpagesize());

    uint64_t min_vm = UINT64_MAX;
    uint64_t max_vm = 0;
    uint64_t text_vm = 0;
    for (const auto& s : parsed.segments) {
        if (s.segname == "__PAGEZERO" || s.vmsize == 0) continue;
        min_vm = std::min(min_vm, s.vmaddr);
        max_vm = std::max(max_vm, s.vmaddr + s.vmsize);
        if (s.segname == "__TEXT") text_vm = s.vmaddr;
    }
    if (min_vm == UINT64_MAX || max_vm <= min_vm) {
        out_error = "No mappable segments in Mach-O";
        return nullptr;
    }

    min_vm = align_down(min_vm, ps);
    max_vm = align_up(max_vm, ps);
    size_t span = static_cast<size_t>(max_vm - min_vm);

    // Try hinted address for non-PIE or preferred base; OS may relocate if PIE/occupied
    void* hint = reinterpret_cast<void*>(min_vm);
    void* reserved = mmap(hint, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reserved == MAP_FAILED) {
        reserved = mmap(nullptr, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    if (reserved == MAP_FAILED) {
        out_error = "mmap reserve failed";
        return nullptr;
    }

    auto img = std::make_unique<LoadedImage>();
    img->id = image_id;
    img->parsed = std::move(parsed);
    img->span_start = reinterpret_cast<uintptr_t>(reserved);
    img->span_size = span;
    img->min_vm = min_vm;
    img->base = img->span_start + static_cast<uintptr_t>(text_vm - min_vm);
    img->slide = static_cast<intptr_t>(img->span_start) - static_cast<intptr_t>(min_vm);

    const uint8_t* slice = img->parsed.slice_data();
    for (const auto& s : img->parsed.segments) {
        if (s.segname == "__PAGEZERO" || s.vmsize == 0) continue;
        uintptr_t seg_start = img->span_start + static_cast<uintptr_t>(align_down(s.vmaddr - min_vm, ps));
        uintptr_t seg_end = img->span_start + static_cast<uintptr_t>(align_up((s.vmaddr - min_vm) + s.vmsize, ps));
        size_t seg_len = seg_end - seg_start;

        if (mprotect(reinterpret_cast<void*>(seg_start), seg_len, PROT_READ | PROT_WRITE) != 0) {
            out_error = "mprotect RW failed for segment " + s.segname;
            return nullptr;
        }
        // No memset: the reservation is a fresh anonymous mapping, which reads as zeros. Writing zeros made every
        // zero-fill page (__DATA bss, segment padding) resident for the whole run.
        if (s.filesize > 0 && s.fileoff + s.filesize <= img->parsed.slice_size) {
            std::memcpy(
                reinterpret_cast<void*>(img->span_start + static_cast<uintptr_t>(s.vmaddr - min_vm)),
                slice + s.fileoff,
                static_cast<size_t>(s.filesize));
        }
        img->mapped_segments.push_back({s.segname, seg_start, seg_len, s.initprot});
    }

    // Register exports before resolving fixups (supports self-imports / weak coalescing)
    register_all_exports(*img, resolver);

    // Apply fixups / bindings while segments are still RW
    if (img->parsed.has_chained_fixups) {
        if (!apply_chained_fixups(*img, resolver, out_error)) {
            return nullptr;
        }
    } else if (img->parsed.has_dyld_info) {
        apply_dyld_info_rebase(*img);
        const auto& di = img->parsed.dyld_info;
        apply_dyld_info_bind_region(*img, resolver, di.bind_off, di.bind_size, false, false);
        apply_dyld_info_bind_region(*img, resolver, di.weak_bind_off, di.weak_bind_size, false, true);
        apply_dyld_info_bind_region(*img, resolver, di.lazy_bind_off, di.lazy_bind_size, true, false);
    }

    // Initialize Darwin TLS descriptors (__thread_vars)
    register_image_tls(img->id, img->parsed, img->span_start, min_vm, img->tls_template);

    // Enforce final W^X segment protections
    for (const auto& ms : img->mapped_segments) {
        int prot = to_posix_prot(ms.initprot);
        if (mprotect(reinterpret_cast<void*>(ms.start), ms.size, prot) != 0) {
            out_error = "mprotect final failed for segment " + ms.segname;
            return nullptr;
        }
        if (prot & PROT_EXEC) {
            __builtin___clear_cache(reinterpret_cast<char*>(ms.start), reinterpret_cast<char*>(ms.start + ms.size));
        }
    }

    // The file copy (157 MiB for the game executable) was only needed for mapping and fixups: what is read later
    // (exports trie, symbol table: dlsym) lives in __LINKEDIT, which is mapped.
    size_t file_copy = img->parsed.raw_bytes.size();
    const uint8_t* mapped_linkedit = nullptr;
    for (const auto& s : img->parsed.segments) {
        if (s.segname == "__LINKEDIT" && s.filesize > 0 && s.vmsize >= s.filesize &&
            s.fileoff + s.filesize <= img->parsed.slice_size) {
            mapped_linkedit = reinterpret_cast<const uint8_t*>(img->span_start + static_cast<uintptr_t>(s.vmaddr - min_vm));
        }
    }
    const bool released = img->parsed.release_file_bytes(mapped_linkedit);
    if (!released) file_copy = 0;

    CYP_LOGI(kTag, "Mapped %s at 0x%llx (slide=0x%llx, span=%zu, file copy %s: %zu KiB)",
             img->parsed.path.c_str(),
             static_cast<unsigned long long>(img->base),
             static_cast<unsigned long long>(img->slide),
             img->span_size, released ? "released" : "KEPT (tables outside __LINKEDIT)",
             (released ? file_copy : img->parsed.raw_bytes.size()) / 1024);
    register_image_unwind(*img);
    return img;
}

}  // namespace cyport::loader
