#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "macho_types.hpp"

namespace cyport::loader {

struct ParsedSection {
    std::string segname;
    std::string sectname;
    uint64_t addr = 0;
    uint64_t size = 0;
    uint32_t offset = 0;
    uint32_t align = 0;
    uint32_t flags = 0;
    uint32_t reserved1 = 0;
    uint32_t reserved2 = 0;
};

struct ParsedSegment {
    std::string segname;
    uint64_t vmaddr = 0;
    uint64_t vmsize = 0;
    uint64_t fileoff = 0;
    uint64_t filesize = 0;
    uint32_t maxprot = 0;
    uint32_t initprot = 0;
    uint32_t flags = 0;
    std::vector<ParsedSection> sections;
};

struct ParsedDylib {
    uint32_t cmd = 0;
    std::string name;
    bool weak = false;
    bool reexport = false;
};

struct ParsedImage {
    std::string path;
    std::vector<uint8_t> raw_bytes;
    uint64_t slice_offset = 0;
    uint64_t slice_size = 0;

    macho::MachHeader64 header{};
    uint64_t preferred_base = 0;  // __TEXT vmaddr
    bool has_main = false;
    uint64_t main_entryoff = 0;
    uint64_t main_stacksize = 0;

    std::vector<ParsedSegment> segments;
    std::vector<ParsedDylib> dylibs;
    std::vector<std::string> rpaths;

    bool has_symtab = false;
    macho::SymtabCommand symtab{};
    bool has_dysymtab = false;
    macho::DysymtabCommand dysymtab{};
    bool has_dyld_info = false;
    macho::DyldInfoCommand dyld_info{};
    bool has_chained_fixups = false;
    macho::LinkeditDataCommand chained_fixups{};
    bool has_exports_trie = false;
    macho::LinkeditDataCommand exports_trie{};

    // After the image is mapped the file copy is dropped (release_file_bytes): from then on only file offsets inside
    // __LINKEDIT may be read through slice_data() (exports trie, symbol and string tables), and they come from the
    // mapped segment. linkedit_bias = mapped __LINKEDIT start - its file offset.
    const uint8_t* linkedit_bias = nullptr;

    const uint8_t* slice_data() const { return linkedit_bias ? linkedit_bias : raw_bytes.data() + slice_offset; }
    bool file_bytes_released() const { return linkedit_bias != nullptr; }
    // Frees raw_bytes. `mapped_linkedit` is the host address the __LINKEDIT segment was copied to. Returns false (and
    // keeps the file copy) when the tables read after mapping are not all inside __LINKEDIT.
    bool release_file_bytes(const uint8_t* mapped_linkedit);
    const ParsedSection* find_section(const char* seg, const char* sect) const;

    // Looks up an exported symbol offset (relative to preferred_base) in export trie or symtab.
    bool find_export(const std::string& symbol_name, uint64_t& out_vm_offset, bool& out_is_weak) const;
    // Enumerates all non-reexport symbols in the dyld exports trie (relative to preferred_base).
    void for_each_trie_export(const std::function<void(const std::string& name, uint64_t vm_offset, bool is_weak)>& cb) const;
};

bool parse_macho_file(const std::string& path, ParsedImage& out_image, std::string& out_error);
bool parse_macho_bytes(const std::string& name, std::vector<uint8_t> bytes, ParsedImage& out_image, std::string& out_error);

uint64_t read_uleb128(const uint8_t*& p, const uint8_t* end);
int64_t read_sleb128(const uint8_t*& p, const uint8_t* end);

}  // namespace cyport::loader
