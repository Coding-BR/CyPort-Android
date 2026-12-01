// Offline check for the AIR aggregate layout used by the translator's byte-addressed GEPs (docs: audit C1).
//
// Decodes every function of a metallib cache file with the translator's own decoder (air_module.hpp, linked with
// the translator sources by run_gep_layout_diff.py) and computes, for every GEP instruction and constant-
// expression GEP, the byte offset / index strides twice: with the layout rules of translator versions up to shader
// cache v43 (field alignment = field size capped at 16) and with the LLVM DataLayout rules of the AIR target
// ("e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-
// v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32").
// Prints how many GEPs differ, split by the address space of the base pointer (1 device, 2 constant: byte-addressed
// through PhysicalStorageBuffer; others are lowered to access chains, where the layout does not matter), and the
// distinct source element types that differ. With --check, also compares the "new" rules with the translator's
// air_type_byte_size / air_struct_field_offset (expected: identical once the fix is in).
//
// Build + run: python tests/test_shaders/run_gep_layout_diff.py <metallib cache file> [--check]

#include "core/logger.hpp"
#include "graphics/metal/air_module.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace cyport {
void log_msg(LogLevel, const char*, const char*, ...) {}
}  // namespace cyport

namespace cyport::gfx::metal::air {
namespace {

// Layout of shader cache v43 and earlier (copied from the translator, then air_to_spirv.cpp, before the fix).
uint64_t old_size(const AirModule& mod, uint32_t tid) {
    if (tid >= mod.types.size()) return 4;
    const auto& t = mod.types[tid];
    switch (t.kind) {
        case AirType::Bool: return 1;
        case AirType::Int: return std::max<uint64_t>(1, (t.bits + 7) / 8);
        case AirType::Half: return 2;
        case AirType::Float: return 4;
        case AirType::Double: return 8;
        case AirType::Pointer: return 8;
        case AirType::Vector: {
            uint64_t es = old_size(mod, t.elems.empty() ? 0 : t.elems[0]);
            uint32_t n = t.count == 3 ? 4 : t.count;
            return es * n;
        }
        case AirType::Array: {
            uint64_t es = old_size(mod, t.elems.empty() ? 0 : t.elems[0]);
            return es * t.count;
        }
        case AirType::Struct: {
            uint64_t off = 0;
            uint64_t max_align = 1;
            for (uint32_t f : t.elems) {
                uint64_t fsz = old_size(mod, f);
                uint64_t fa = t.packed ? 1 : std::min<uint64_t>(16, std::max<uint64_t>(1, fsz));
                if (!t.packed && f < mod.types.size() && mod.types[f].kind == AirType::Pointer) fa = 8;
                max_align = std::max(max_align, fa);
                off = (off + fa - 1) & ~(fa - 1);
                off += fsz;
            }
            return (off + max_align - 1) & ~(max_align - 1);
        }
        default: return 8;
    }
}

uint64_t old_field(const AirModule& mod, uint32_t tid, uint32_t field_idx) {
    if (tid >= mod.types.size()) return 0;
    const auto& t = mod.types[tid];
    if (t.kind != AirType::Struct) return 0;
    uint64_t off = 0;
    for (uint32_t i = 0; i < t.elems.size() && i <= field_idx; ++i) {
        uint32_t f = t.elems[i];
        uint64_t fsz = old_size(mod, f);
        uint64_t fa = t.packed ? 1 : std::min<uint64_t>(16, std::max<uint64_t>(1, fsz));
        if (!t.packed && f < mod.types.size() && mod.types[f].kind == AirType::Pointer) fa = 8;
        off = (off + fa - 1) & ~(fa - 1);
        if (i == field_idx) return off;
        off += fsz;
    }
    return off;
}

// LLVM DataLayout rules for the AIR target (independent re-implementation, checked against the translator's).
uint64_t pow2_ceil(uint64_t v) {
    uint64_t p = 1;
    while (p < v) p <<= 1;
    return p;
}
uint64_t dl_align(const AirModule& mod, uint32_t tid);
uint64_t dl_store_bits(const AirModule& mod, uint32_t tid) {
    const auto& t = mod.types[tid];
    switch (t.kind) {
        case AirType::Bool: return 1;
        case AirType::Int: return t.bits;
        case AirType::Half: return 16;
        case AirType::Float: return 32;
        case AirType::Double: return 64;
        case AirType::Pointer: return 64;
        default: return 0;
    }
}
uint64_t dl_size(const AirModule& mod, uint32_t tid) {  // alloc size
    if (tid >= mod.types.size()) return 4;
    const auto& t = mod.types[tid];
    switch (t.kind) {
        case AirType::Bool:
        case AirType::Int:
        case AirType::Half:
        case AirType::Float:
        case AirType::Double:
        case AirType::Pointer: {
            const uint64_t store = (dl_store_bits(mod, tid) + 7) / 8;
            const uint64_t a = dl_align(mod, tid);
            return (store + a - 1) / a * a;
        }
        case AirType::Vector: {
            const uint32_t et = t.elems.empty() ? 0 : t.elems[0];
            const uint64_t bits = (et < mod.types.size() ? dl_store_bits(mod, et) : 32) * t.count;
            const uint64_t store = (bits + 7) / 8;
            const uint64_t a = dl_align(mod, tid);
            return (store + a - 1) / a * a;
        }
        case AirType::Array: return dl_size(mod, t.elems.empty() ? 0 : t.elems[0]) * t.count;
        case AirType::Struct: {
            uint64_t off = 0;
            for (uint32_t f : t.elems) {
                const uint64_t a = t.packed ? 1 : dl_align(mod, f);
                off = (off + a - 1) / a * a + dl_size(mod, f);
            }
            const uint64_t a = dl_align(mod, tid);
            return (off + a - 1) / a * a;
        }
        default: return 8;
    }
}
uint64_t dl_align(const AirModule& mod, uint32_t tid) {
    if (tid >= mod.types.size()) return 4;
    const auto& t = mod.types[tid];
    switch (t.kind) {
        case AirType::Bool: return 1;
        case AirType::Int: return pow2_ceil(std::max<uint64_t>(1, (t.bits + 7) / 8));
        case AirType::Half: return 2;
        case AirType::Float: return 4;
        case AirType::Double: return 8;
        case AirType::Pointer: return 8;
        case AirType::Vector: {
            const uint32_t et = t.elems.empty() ? 0 : t.elems[0];
            const uint64_t bits = (et < mod.types.size() ? dl_store_bits(mod, et) : 32) * t.count;
            return pow2_ceil(std::max<uint64_t>(1, (bits + 7) / 8));
        }
        case AirType::Array: return dl_align(mod, t.elems.empty() ? 0 : t.elems[0]);
        case AirType::Struct: {
            if (t.packed) return 1;
            uint64_t a = 1;
            for (uint32_t f : t.elems) a = std::max(a, dl_align(mod, f));
            return a;
        }
        default: return 8;
    }
}
uint64_t dl_field(const AirModule& mod, uint32_t tid, uint32_t field_idx) {
    const auto& t = mod.types[tid];
    uint64_t off = 0;
    for (uint32_t i = 0; i < t.elems.size(); ++i) {
        const uint64_t a = t.packed ? 1 : dl_align(mod, t.elems[i]);
        off = (off + a - 1) / a * a;
        if (i == field_idx) return off;
        off += dl_size(mod, t.elems[i]);
    }
    return off;
}

std::string type_str(const AirModule& mod, uint32_t tid, int depth = 0) {
    if (tid >= mod.types.size() || depth > 6) return "?";
    const auto& t = mod.types[tid];
    switch (t.kind) {
        case AirType::Bool: return "i1";
        case AirType::Int: return "i" + std::to_string(t.bits);
        case AirType::Half: return "half";
        case AirType::Float: return "float";
        case AirType::Double: return "double";
        case AirType::Pointer: return "ptr";
        case AirType::Vector: return "<" + std::to_string(t.count) + " x " + type_str(mod, t.elems.empty() ? 0 : t.elems[0], depth + 1) + ">";
        case AirType::Array: return "[" + std::to_string(t.count) + " x " + type_str(mod, t.elems.empty() ? 0 : t.elems[0], depth + 1) + "]";
        case AirType::Struct: {
            std::string s = t.packed ? "<{" : "{";
            for (size_t i = 0; i < t.elems.size(); ++i) s += (i ? ", " : "") + type_str(mod, t.elems[i], depth + 1);
            return s + (t.packed ? "}>" : "}");
        }
        default: return "k" + std::to_string(static_cast<int>(t.kind));
    }
}

struct Totals {
    uint64_t geps = 0;
    std::map<int, uint64_t> by_as, diff_by_as;
    std::map<std::string, uint64_t> diff_types;
    uint64_t functions = 0, fns_with_diff = 0, check_mismatch = 0, decode_fail = 0;
};

// Walks one GEP (source element type `src_ty`, operands = value ids, operand 0 the base). Returns true when the
// old and the new layout give a different constant offset or a different stride for a runtime index.
bool gep_differs(const AirModule& mod, uint32_t src_ty, const std::vector<uint32_t>& ops, bool check, Totals& tot) {
    uint32_t cur = src_ty;
    int64_t off_old = 0, off_new = 0;
    bool stride_diff = false;
    for (size_t k = 1; k < ops.size(); ++k) {
        if (ops[k] >= mod.values.size()) return false;
        const AirValue& iv = mod.values[ops[k]];
        const bool is_const = iv.kind == AirValue::Const && iv.ce_rec_code == 0 && !iv.is_undef;
        if (k == 1) {
            const uint64_t so = old_size(mod, cur), sn = dl_size(mod, cur);
            if (check && sn != air_type_byte_size(mod, cur)) ++tot.check_mismatch;
            if (is_const) {
                off_old += iv.i_val * static_cast<int64_t>(so);
                off_new += iv.i_val * static_cast<int64_t>(sn);
            } else if (so != sn) {
                stride_diff = true;
            }
            continue;
        }
        if (cur >= mod.types.size()) break;
        const AirType& ct = mod.types[cur];
        if (ct.kind == AirType::Struct) {
            const uint32_t f = static_cast<uint32_t>(iv.u_val);
            if (f >= ct.elems.size()) break;
            const uint64_t fo = old_field(mod, cur, f), fn = dl_field(mod, cur, f);
            if (check && fn != air_struct_field_offset(mod, cur, f)) ++tot.check_mismatch;
            off_old += static_cast<int64_t>(fo);
            off_new += static_cast<int64_t>(fn);
            cur = ct.elems[f];
        } else if ((ct.kind == AirType::Array || ct.kind == AirType::Vector) && !ct.elems.empty()) {
            const uint64_t so = old_size(mod, ct.elems[0]), sn = dl_size(mod, ct.elems[0]);
            if (check && sn != air_type_byte_size(mod, ct.elems[0])) ++tot.check_mismatch;
            if (is_const) {
                off_old += iv.i_val * static_cast<int64_t>(so);
                off_new += iv.i_val * static_cast<int64_t>(sn);
            } else if (so != sn) {
                stride_diff = true;
            }
            cur = ct.elems[0];
        } else {
            break;
        }
    }
    return stride_diff || off_old != off_new;
}

int base_addrspace(const AirModule& mod, uint32_t vid) {
    // Look through GEPs / pointer casts to the root, then report the pointer type's address space (-1 unknown).
    for (int depth = 0; depth < 32 && vid < mod.values.size(); ++depth) {
        const AirValue& v = mod.values[vid];
        if (v.kind == AirValue::Global) return 100 + static_cast<int>(v.addrspace);  // module-level variable
        if (v.kind == AirValue::Const && (v.ce_rec_code == 12 || v.ce_rec_code == 20) && !v.elems.empty()) {
            vid = v.elems[0];
            continue;
        }
        const uint32_t t = v.type_id;
        if (t < mod.types.size() && mod.types[t].kind == AirType::Pointer) return static_cast<int>(mod.types[t].addrspace);
        return -1;
    }
    return -1;
}

}  // namespace
}  // namespace cyport::gfx::metal::air

int main(int argc, char** argv) {
    using namespace cyport::gfx::metal;
    using namespace cyport::gfx::metal::air;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <metallib cache file> [--check]\n", argv[0]);
        return 2;
    }
    const bool check = argc > 2 && std::strcmp(argv[2], "--check") == 0;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Totals tot;
    std::map<std::string, std::string> diff_example;
    for (size_t off = 0; off + 4 <= blob.size(); ++off) {
        if (std::memcmp(blob.data() + off, "MTLB", 4) != 0) continue;
        ParsedMetallib lib;
        std::string perr;
        if (!parse_metallib(blob.data() + off, blob.size() - off, lib, perr)) continue;
        for (const auto& fn : lib.functions) {
            if (fn.stage != ShaderStage::Vertex && fn.stage != ShaderStage::Fragment && fn.stage != ShaderStage::Compute) continue;
            AirModule mod;
            std::string err;
            if (!decode_air_module(fn, mod, err)) {
                ++tot.decode_fail;
                continue;
            }
            ++tot.functions;
            bool any = false;
            auto one = [&](uint32_t src_ty, const std::vector<uint32_t>& ops) {
                if (ops.empty()) return;
                ++tot.geps;
                const int as = base_addrspace(mod, ops[0]);
                ++tot.by_as[as];
                if (gep_differs(mod, src_ty, ops, check, tot)) {
                    ++tot.diff_by_as[as];
                    const std::string ts = type_str(mod, src_ty);
                    ++tot.diff_types[ts];
                    diff_example.emplace(ts, fn.name + " " + shader_hash_hex(fn, 6));
                    if (as == 1 || as == 2) any = true;
                }
            };
            for (const AirInst& in : mod.insts) {
                if (in.rec_code == 43 /* GEP */) one(in.explicit_type, in.args);
            }
            for (const AirValue& v : mod.values) {
                if ((v.ce_rec_code == 12 || v.ce_rec_code == 20) && v.ce_src_elem_ty != UINT32_MAX) one(v.ce_src_elem_ty, v.elems);
            }
            if (any) ++tot.fns_with_diff;
        }
    }
    std::printf("functions decoded: %llu (decode failures %llu)\n", static_cast<unsigned long long>(tot.functions),
                static_cast<unsigned long long>(tot.decode_fail));
    std::printf("GEPs: %llu; functions with a differing device/constant GEP: %llu\n",
                static_cast<unsigned long long>(tot.geps), static_cast<unsigned long long>(tot.fns_with_diff));
    std::printf("by base address space (1 device, 2 constant, 3 threadgroup, 0 private/alloca, 10x global in AS x, -1 unknown):\n");
    for (const auto& [as, n] : tot.by_as) {
        std::printf("  as %4d: %10llu GEPs, %8llu differ\n", as, static_cast<unsigned long long>(n),
                    static_cast<unsigned long long>(tot.diff_by_as[as]));
    }
    std::printf("differing source element types:\n");
    for (const auto& [ts, n] : tot.diff_types) {
        std::printf("  %8llu  %s   e.g. %s\n", static_cast<unsigned long long>(n), ts.substr(0, 160).c_str(),
                    diff_example[ts].c_str());
    }
    if (check) std::printf("translator layout vs DataLayout rules: %llu mismatches\n", static_cast<unsigned long long>(tot.check_mismatch));
    return 0;
}
