#include "metal_shaders.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../../core/logger.hpp"
#include "spirv_relaxed.hpp"

namespace cyport::gfx::metal {
namespace {

constexpr const char* kTag = "CYP_SHDR";
constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kBitcodeWrapperMagic = 0x0B17C0DEu;

size_t stage_index(ShaderStage stage) {
    switch (stage) {
        case ShaderStage::Vertex: return 0;
        case ShaderStage::Fragment: return 1;
        case ShaderStage::Compute: return 2;
        default: return 3;
    }
}

struct TranslationCounters {
    std::atomic<uint64_t> translated[4]{};
    std::atomic<uint64_t> fallback[4]{};
    std::atomic<uint64_t> passthrough{0};
    std::atomic<uint64_t> total{0};
    std::mutex reasons_mtx;
    std::unordered_map<std::string, uint64_t> reasons;
};

TranslationCounters& counters() {
    static TranslationCounters c;
    return c;
}

uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}
uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t read_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

// --- Minimal LLVM Bitcode Bitstream Reader ---
struct BitReader {
    const uint8_t* data = nullptr;
    size_t byte_len = 0;
    size_t bit_pos = 0;

    bool at_end() const { return bit_pos >= byte_len * 8; }

    uint64_t read_bits(uint32_t n) {
        if (n == 0) return 0;
        uint64_t out = 0;
        uint32_t shift = 0;
        while (n > 0) {
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = static_cast<uint32_t>(bit_pos & 7u);
            if (byte_idx >= byte_len) return out;
            uint32_t take = std::min(n, 8u - bit_off);
            uint32_t mask = (1u << take) - 1u;
            uint64_t chunk = (static_cast<uint64_t>(data[byte_idx]) >> bit_off) & mask;
            out |= (chunk << shift);
            bit_pos += take;
            shift += take;
            n -= take;
        }
        return out;
    }

    uint64_t read_vbr(uint32_t width) {
        uint64_t result = 0;
        uint32_t shift = 0;
        while (true) {
            uint64_t piece = read_bits(width);
            uint64_t cont = 1ULL << (width - 1);
            result |= (piece & (cont - 1)) << shift;
            if ((piece & cont) == 0) break;
            shift += (width - 1);
            if (shift >= 64) break;
        }
        return result;
    }

    void align32() {
        bit_pos = (bit_pos + 31u) & ~size_t{31u};
    }
};

struct AbbrevOp {
    enum Kind { Literal, Fixed, VBR, Array, Char6, Blob };
    Kind kind = Fixed;
    uint64_t data = 0;
};

using AbbrevDef = std::vector<AbbrevOp>;

char decode_char6(uint64_t v) {
    if (v < 26) return static_cast<char>('a' + v);
    if (v < 52) return static_cast<char>('A' + (v - 26));
    if (v < 62) return static_cast<char>('0' + (v - 52));
    if (v == 62) return '.';
    return '_';
}

uint64_t read_abbrev_scalar(BitReader& r, const AbbrevOp& op) {
    switch (op.kind) {
        case AbbrevOp::Literal: return op.data;
        case AbbrevOp::Fixed: return r.read_bits(static_cast<uint32_t>(op.data));
        case AbbrevOp::VBR: return r.read_vbr(static_cast<uint32_t>(op.data));
        case AbbrevOp::Char6: return static_cast<uint64_t>(decode_char6(r.read_bits(6)));
        default: return 0;
    }
}

void decode_abbrev_record(
    BitReader& r,
    const AbbrevDef& def,
    uint32_t& out_code,
    std::vector<uint64_t>& out_ops,
    std::vector<uint8_t>& out_blob) {
    out_ops.clear();
    out_blob.clear();
    std::vector<uint64_t> all;
    for (size_t i = 0; i < def.size(); ++i) {
        const auto& op = def[i];
        if (op.kind == AbbrevOp::Array && i + 1 < def.size()) {
            uint64_t len = r.read_vbr(6);
            const auto& elem_op = def[i + 1];
            for (uint64_t j = 0; j < len; ++j) {
                all.push_back(read_abbrev_scalar(r, elem_op));
            }
            break;
        } else if (op.kind == AbbrevOp::Blob) {
            uint64_t len = r.read_vbr(6);
            r.align32();
            out_blob.resize(static_cast<size_t>(len));
            for (uint64_t j = 0; j < len; ++j) {
                out_blob[static_cast<size_t>(j)] = static_cast<uint8_t>(r.read_bits(8));
            }
            r.align32();
            break;
        } else {
            all.push_back(read_abbrev_scalar(r, op));
        }
    }
    if (!all.empty()) {
        out_code = static_cast<uint32_t>(all[0]);
        out_ops.assign(all.begin() + 1, all.end());
    }
}

AbbrevDef read_define_abbrev(BitReader& r) {
    uint64_t num_ops = r.read_vbr(5);
    AbbrevDef def;
    def.reserve(static_cast<size_t>(num_ops));
    for (uint64_t i = 0; i < num_ops; ++i) {
        bool is_lit = r.read_bits(1) != 0;
        if (is_lit) {
            def.push_back({AbbrevOp::Literal, r.read_vbr(8)});
        } else {
            uint64_t enc = r.read_bits(3);
            if (enc == 1) def.push_back({AbbrevOp::Fixed, r.read_vbr(5)});
            else if (enc == 2) def.push_back({AbbrevOp::VBR, r.read_vbr(5)});
            else if (enc == 3) def.push_back({AbbrevOp::Array, 0});
            else if (enc == 4) def.push_back({AbbrevOp::Char6, 0});
            else if (enc == 5) def.push_back({AbbrevOp::Blob, 0});
        }
    }
    return def;
}

}  // namespace

bool parse_metallib(const uint8_t* data, size_t size, ParsedMetallib& out, std::string& out_error) {
    out.functions.clear();
    if (!data || size < 88 || std::memcmp(data, "MTLB", 4) != 0) {
        out_error = "Invalid MTLB magic or truncated header";
        return false;
    }

    uint64_t fn_list_off = read_u64(data + 24);
    uint64_t fn_list_sz = read_u64(data + 32);
    uint64_t bc_base_off = read_u64(data + 72);
    uint64_t bc_total_sz = read_u64(data + 80);

    if (fn_list_off + fn_list_sz > size || bc_base_off + bc_total_sz > size) {
        out_error = "MTLB section offsets out of bounds";
        return false;
    }

    const uint8_t* fn_ptr = data + fn_list_off;
    size_t fn_bytes = std::min<size_t>(static_cast<size_t>(fn_list_sz) + 4, size - static_cast<size_t>(fn_list_off));
    uint32_t fn_count = read_u32(fn_ptr);
    size_t pos = 4;

    for (uint32_t i = 0; i < fn_count && pos + 4 <= fn_bytes; ++i) {
        uint32_t entry_size = read_u32(fn_ptr + pos);
        if (entry_size < 4 || pos + entry_size > fn_bytes) break;
        const uint8_t* rec = fn_ptr + pos + 4;
        size_t rpos = 0;
        size_t rlen = entry_size - 4;

        MetallibFunction fn;
        uint64_t sub_bc_off = 0;
        uint64_t sub_bc_sz = 0;

        while (rpos + 4 <= rlen) {
            const char* tag = reinterpret_cast<const char*>(rec + rpos);
            rpos += 4;
            if (std::memcmp(tag, "ENDT", 4) == 0) break;
            if (rpos + 2 > rlen) break;
            uint16_t plen = read_u16(rec + rpos);
            rpos += 2;
            if (rpos + plen > rlen) break;
            const uint8_t* pdata = rec + rpos;

            if (std::memcmp(tag, "NAME", 4) == 0 && plen > 0) {
                size_t slen = plen;
                while (slen > 0 && pdata[slen - 1] == 0) --slen;
                fn.name.assign(reinterpret_cast<const char*>(pdata), slen);
            } else if (std::memcmp(tag, "TYPE", 4) == 0 && plen >= 1) {
                fn.stage = static_cast<ShaderStage>(pdata[0]);
            } else if (std::memcmp(tag, "HASH", 4) == 0 && plen >= 32) {
                std::memcpy(fn.hash.data(), pdata, 32);
            } else if (std::memcmp(tag, "MDSZ", 4) == 0 && plen >= 8) {
                sub_bc_sz = read_u64(pdata);
            } else if (std::memcmp(tag, "OFFT", 4) == 0 && plen >= 24) {
                sub_bc_off = read_u64(pdata + 16);
            }
            rpos += plen;
        }

        if (sub_bc_sz == 0 && fn_count == 1) {
            sub_bc_sz = bc_total_sz - sub_bc_off;
        }
        if (bc_base_off + sub_bc_off + sub_bc_sz <= size && sub_bc_sz > 0) {
            const uint8_t* bc_start = data + bc_base_off + sub_bc_off;
            fn.bitcode.assign(bc_start, bc_start + sub_bc_sz);
        }
        out.functions.push_back(std::move(fn));
        pos += entry_size;
    }
    return !out.functions.empty();
}

bool walk_llvm_bitcode(
    const uint8_t* data,
    size_t size,
    const std::function<void(const BitcodeRecord&)>& visitor,
    std::string& out_error) {
    if (!data || size < 8) {
        out_error = "Bitcode buffer too small";
        return false;
    }

    size_t stream_off = 0;
    size_t stream_len = size;
    if (read_u32(data) == kBitcodeWrapperMagic && size >= 20) {
        stream_off = read_u32(data + 8);
        stream_len = read_u32(data + 12);
        if (stream_off + stream_len > size) {
            out_error = "Bitcode wrapper bounds invalid";
            return false;
        }
    }

    const uint8_t* stream = data + stream_off;
    if (stream_len < 4 || stream[0] != 'B' || stream[1] != 'C' || stream[2] != 0xC0 || stream[3] != 0xDE) {
        out_error = "Missing BC\\xc0\\xde bitstream magic";
        return false;
    }

    struct BlockScope {
        uint32_t block_id = 0;
        uint32_t abbrev_len = 2;
        std::vector<AbbrevDef> local_abbrevs;
    };

    std::unordered_map<uint32_t, std::vector<AbbrevDef>> blockinfo_abbrevs;
    std::vector<BlockScope> stack;
    stack.push_back({0, 2, {}});

    BitReader r{stream + 4, stream_len - 4, 0};
    uint32_t active_blockinfo_target = 0;
    std::vector<uint64_t> ops;
    std::vector<uint8_t> blob;

    while (!r.at_end() && !stack.empty()) {
        uint32_t abbrev_id = static_cast<uint32_t>(r.read_bits(stack.back().abbrev_len));
        if (abbrev_id == 0) {
            r.align32();
            if (visitor) {
                BitcodeRecord ev;
                ev.kind = BitcodeRecord::Kind::EndBlock;
                ev.block_id = stack.back().block_id;
                visitor(ev);
            }
            if (stack.size() <= 1) break;
            stack.pop_back();
        } else if (abbrev_id == 1) {
            uint32_t sub_id = static_cast<uint32_t>(r.read_vbr(8));
            uint32_t new_abbrev_len = static_cast<uint32_t>(r.read_vbr(4));
            r.align32();
            uint32_t num_words = static_cast<uint32_t>(r.read_bits(32));
            (void)num_words;
            BlockScope sub{sub_id, new_abbrev_len, {}};
            if (auto it = blockinfo_abbrevs.find(sub_id); it != blockinfo_abbrevs.end()) {
                sub.local_abbrevs = it->second;
            }
            stack.push_back(std::move(sub));
            if (visitor) {
                BitcodeRecord ev;
                ev.kind = BitcodeRecord::Kind::EnterSubblock;
                ev.block_id = sub_id;
                visitor(ev);
            }
        } else if (abbrev_id == 2) {
            AbbrevDef def = read_define_abbrev(r);
            if (stack.back().block_id == 0 /* BLOCKINFO */) {
                blockinfo_abbrevs[active_blockinfo_target].push_back(std::move(def));
            } else {
                stack.back().local_abbrevs.push_back(std::move(def));
            }
        } else {
            uint32_t rec_code = 0;
            ops.clear();
            blob.clear();
            if (abbrev_id == 3) {
                rec_code = static_cast<uint32_t>(r.read_vbr(6));
                uint64_t nops = r.read_vbr(6);
                ops.reserve(static_cast<size_t>(nops));
                for (uint64_t i = 0; i < nops; ++i) {
                    ops.push_back(r.read_vbr(6));
                }
            } else {
                uint32_t idx = abbrev_id - 4;
                if (idx >= stack.back().local_abbrevs.size()) {
                    out_error = "Invalid bitcode abbrev id";
                    return false;
                }
                decode_abbrev_record(r, stack.back().local_abbrevs[idx], rec_code, ops, blob);
            }
            uint32_t bid = stack.back().block_id;
            if (bid == 0 && rec_code == 1 && !ops.empty()) {
                active_blockinfo_target = static_cast<uint32_t>(ops[0]);
            }
            if (visitor) {
                BitcodeRecord ev;
                ev.kind = BitcodeRecord::Kind::Record;
                ev.block_id = bid;
                ev.rec_code = rec_code;
                ev.ops = &ops;
                ev.blob = &blob;
                visitor(ev);
            }
        }
    }
    return true;
}

bool inspect_llvm_bitcode(const uint8_t* data, size_t size, BitcodeSummary& out, std::string& out_error) {
    out = BitcodeSummary{};
    bool ok = walk_llvm_bitcode(
        data, size,
        [&](const BitcodeRecord& ev) {
            if (ev.kind == BitcodeRecord::Kind::EnterSubblock) {
                ++out.block_count;
                if (ev.block_id == 12 /* FUNCTION_BLOCK_ID */) ++out.function_blocks;
            } else if (ev.kind == BitcodeRecord::Kind::Record) {
                ++out.record_count;
                if (ev.block_id == 8 /* MODULE_BLOCK */ && ev.rec_code == 2 /* MODULE_CODE_TRIPLE */ && ev.ops) {
                    out.target_triple.reserve(ev.ops->size());
                    for (uint64_t c : *ev.ops) out.target_triple.push_back(static_cast<char>(c));
                } else if (ev.block_id == 14 /* VALUE_SYMTAB_BLOCK */ && ev.rec_code == 1 /* VST_CODE_ENTRY */ &&
                           ev.ops && ev.ops->size() >= 2) {
                    std::string s;
                    s.reserve(ev.ops->size() - 1);
                    for (size_t i = 1; i < ev.ops->size(); ++i) s.push_back(static_cast<char>((*ev.ops)[i]));
                    out.symbol_names.push_back(std::move(s));
                }
            }
        },
        out_error);
    return ok && out.block_count > 0;
}

const char* shader_stage_tag(ShaderStage stage) {
    switch (stage) {
        case ShaderStage::Vertex: return "vs";
        case ShaderStage::Fragment: return "fs";
        case ShaderStage::Compute: return "cs";
        default: return "other";
    }
}

std::string shader_hash_hex(const MetallibFunction& fn, size_t bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    bytes = std::min(bytes, fn.hash.size());
    std::string out;
    out.reserve(bytes * 2);
    for (size_t i = 0; i < bytes; ++i) {
        out.push_back(kHex[fn.hash[i] >> 4]);
        out.push_back(kHex[fn.hash[i] & 0xF]);
    }
    return out;
}

void get_shader_translation_stats(ShaderTranslationStats& out, size_t max_reasons) {
    auto& c = counters();
    out = ShaderTranslationStats{};
    for (size_t i = 0; i < 4; ++i) {
        out.translated[i] = c.translated[i].load(std::memory_order_relaxed);
        out.fallback[i] = c.fallback[i].load(std::memory_order_relaxed);
    }
    out.passthrough = c.passthrough.load(std::memory_order_relaxed);
    {
        std::lock_guard lock(c.reasons_mtx);
        out.top_reasons.assign(c.reasons.begin(), c.reasons.end());
    }
    std::sort(out.top_reasons.begin(), out.top_reasons.end(),
              [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    if (out.top_reasons.size() > max_reasons) out.top_reasons.resize(max_reasons);
}

uint64_t shader_translation_total() {
    return counters().total.load(std::memory_order_relaxed);
}

std::vector<uint32_t> build_debug_fullscreen_vs_spirv() {
    // pos = vec4(float((vid << 1) & 2) * 2 - 1, float(vid & 2) * 2 - 1, 0, 1)
    SpirvBuilder spv;
    spv.add_capability(1 /* Shader */);
    spv.set_memory_model(0 /* Logical */, 1 /* GLSL450 */);

    uint32_t t_void = spv.type_void();
    uint32_t t_i32 = spv.type_int(32, 1);
    uint32_t t_f32 = spv.type_float(32);
    uint32_t t_v4f32 = spv.type_vector(t_f32, 4);
    uint32_t t_fn = spv.type_function(t_void, {});
    uint32_t main_id = spv.alloc_id();

    uint32_t t_ptr_in_i32 = spv.type_pointer(1 /* Input */, t_i32);
    uint32_t var_vid = spv.add_variable(t_ptr_in_i32, 1);
    spv.add_decorate(var_vid, 11 /* BuiltIn */, {42 /* VertexIndex */});
    uint32_t t_ptr_out_v4 = spv.type_pointer(3 /* Output */, t_v4f32);
    uint32_t var_pos = spv.add_variable(t_ptr_out_v4, 3);
    spv.add_decorate(var_pos, 11 /* BuiltIn */, {0 /* Position */});
    spv.add_entry_point(0 /* Vertex */, main_id, "main", {var_vid, var_pos});

    uint32_t ci1 = spv.const_i32(1);
    uint32_t ci2 = spv.const_i32(2);
    uint32_t cf0 = spv.const_f32(0.0f);
    uint32_t cf1 = spv.const_f32(1.0f);
    uint32_t cf2 = spv.const_f32(2.0f);

    spv.begin_function(t_void, main_id, t_fn);
    spv.add_label();
    uint32_t vid = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_i32, vid, var_vid});
    uint32_t shl = spv.alloc_id();
    spv.emit_op(196 /* OpShiftLeftLogical */, {t_i32, shl, vid, ci1});
    uint32_t ix = spv.alloc_id();
    spv.emit_op(199 /* OpBitwiseAnd */, {t_i32, ix, shl, ci2});
    uint32_t iy = spv.alloc_id();
    spv.emit_op(199 /* OpBitwiseAnd */, {t_i32, iy, vid, ci2});
    uint32_t fx = spv.alloc_id();
    spv.emit_op(111 /* OpConvertSToF */, {t_f32, fx, ix});
    uint32_t fy = spv.alloc_id();
    spv.emit_op(111 /* OpConvertSToF */, {t_f32, fy, iy});
    uint32_t x2 = spv.alloc_id();
    spv.emit_op(133 /* OpFMul */, {t_f32, x2, fx, cf2});
    uint32_t x = spv.alloc_id();
    spv.emit_op(131 /* OpFSub */, {t_f32, x, x2, cf1});
    uint32_t y2 = spv.alloc_id();
    spv.emit_op(133 /* OpFMul */, {t_f32, y2, fy, cf2});
    uint32_t y = spv.alloc_id();
    spv.emit_op(131 /* OpFSub */, {t_f32, y, y2, cf1});
    uint32_t pos = spv.alloc_id();
    spv.emit_op(80 /* OpCompositeConstruct */, {t_v4f32, pos, x, y, cf0, cf1});
    spv.emit_op(62 /* OpStore */, {var_pos, pos});
    spv.emit_op(253 /* OpReturn */, {});
    spv.end_function();
    return spv.finalize();
}

namespace {

bool translate_air_to_spirv_uncached(
    const MetallibFunction& fn,
    std::vector<uint32_t>& out_spirv,
    std::string& out_error,
    ShaderTranslateInfo& info) {
    auto& ctr = counters();
    const size_t si = stage_index(fn.stage);

    // Allow direct SPIR-V passthrough (magic 0x07230203) for pipeline validation tests
    if (fn.bitcode.size() >= 20 && (fn.bitcode.size() % 4) == 0 &&
        read_u32(fn.bitcode.data()) == kSpirvMagic) {
        out_spirv.resize(fn.bitcode.size() / 4);
        std::memcpy(out_spirv.data(), fn.bitcode.data(), fn.bitcode.size());
        info.passthrough = true;
        ctr.passthrough.fetch_add(1, std::memory_order_relaxed);
        ctr.total.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    BitcodeSummary summary;
    if (!inspect_llvm_bitcode(fn.bitcode.data(), fn.bitcode.size(), summary, out_error)) {
        return false;
    }

    CYP_LOGI(kTag, "AIR bitcode '%s' decoded: triple=%s, blocks=%u, recs=%u, fns=%u",
             fn.name.c_str(), summary.target_triple.c_str(),
             summary.block_count, summary.record_count, summary.function_blocks);

    std::string lower_err;
    if (lower_air_bitcode_to_spirv(fn, out_spirv, lower_err) && !out_spirv.empty()) {
        ctr.translated[si].fetch_add(1, std::memory_order_relaxed);
        ctr.total.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (lower_err.empty()) lower_err = "lowering produced empty module";
    info.fallback = true;
    info.reason = lower_err;
    uint64_t fb_n = ctr.fallback[si].fetch_add(1, std::memory_order_relaxed) + 1;
    ctr.total.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard lock(ctr.reasons_mtx);
        ++ctr.reasons[lower_err];
    }
    // One line per fallback function: name, stage, metallib hash and reason, so stubs can be
    // matched to dumped AIR/SPIR-V files and to PSO / swapchain draw logs.
    CYP_LOGW(kTag, "AIR->SPIR-V fallback %s#%llu (%s hash=%s recs=%u): %s",
             shader_stage_tag(fn.stage), static_cast<unsigned long long>(fb_n),
             fn.name.c_str(), shader_hash_hex(fn).c_str(), summary.record_count, lower_err.c_str());

    out_spirv = build_stub_spirv(fn.stage);
    return true;
}

}  // namespace

// Valid minimal stage SPIR-V used when a function cannot (or must not) run translated:
// vertex = degenerate position, fragment = magenta, compute = empty.
std::vector<uint32_t> build_stub_spirv(ShaderStage stage) {
    SpirvBuilder spv;
    spv.add_capability(1 /* Shader */);
    spv.import_ext_inst("GLSL.std.450");
    spv.set_memory_model(0 /* Logical */, 1 /* GLSL450 */);

    uint32_t t_void = spv.type_void();
    uint32_t t_f32 = spv.type_float(32);
    uint32_t t_v4f32 = spv.type_vector(t_f32, 4);
    uint32_t t_fn = spv.type_function(t_void, {});
    uint32_t main_id = spv.alloc_id();

    if (stage == ShaderStage::Vertex) {
        uint32_t t_ptr_out = spv.type_pointer(3 /* Output */, t_v4f32);
        uint32_t out_pos = spv.add_variable(t_ptr_out, 3);
        spv.add_decorate(out_pos, 11 /* BuiltIn */, {0 /* Position */});
        spv.add_entry_point(0 /* Vertex */, main_id, "main", {out_pos});
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        uint32_t c0 = spv.const_f32(0.0f);
        uint32_t c1 = spv.const_f32(1.0f);
        uint32_t pos_val = spv.const_composite(t_v4f32, {c0, c0, c0, c1});
        spv.emit_op(62 /* OpStore */, {out_pos, pos_val});
        spv.emit_op(253 /* OpReturn */, {});
        spv.end_function();
    } else if (stage == ShaderStage::Fragment) {
        uint32_t t_ptr_out = spv.type_pointer(3 /* Output */, t_v4f32);
        uint32_t out_col = spv.add_variable(t_ptr_out, 3);
        spv.add_decorate(out_col, 30 /* Location */, {0});
        spv.add_entry_point(4 /* Fragment */, main_id, "main", {out_col});
        spv.add_execution_mode(main_id, 7 /* OriginUpperLeft */);
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        uint32_t c1 = spv.const_f32(1.0f);
        uint32_t c0 = spv.const_f32(0.0f);
        uint32_t col_val = spv.const_composite(t_v4f32, {c1, c0, c1, c1});
        spv.emit_op(62 /* OpStore */, {out_col, col_val});
        spv.emit_op(253 /* OpReturn */, {});
        spv.end_function();
    } else {
        spv.add_entry_point(5 /* GLCompute */, main_id, "main", {});
        spv.add_execution_mode(main_id, 17 /* LocalSize */, {1, 1, 1});
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        spv.emit_op(253 /* OpReturn */, {});
        spv.end_function();
    }
    return spv.finalize();
}

// The engine's runtime-compiled buffer helpers (newLibraryWithSource, Metal source embedded in the game
// binary). Byte-granular, one thread / vertex per byte:
//   ClearBufferCompute(device uchar* Buffer [[buffer(30)]], constant uint* Infos [[buffer(29)]], tid):
//       if (tid < Infos[0]) Buffer[tid] = Infos[1];
//   ClearBufferRender (vertex, constant uchar* Infos): same with Infos[0] / Infos[1] read as bytes.
//   CopyBufferCompute / CopyBufferRender(device uchar* Src [[buffer(30)]], device uchar* Dst [[buffer(29)]],
//       constant uint* Size [[buffer(28)]], tid): if (tid < Size[0]) Dst[tid] = Src[tid];
// Buffers arrive as BDA addresses in StageArgs.buffers[] (push-constant member 0 = vertex, 2 = compute).
// Byte writes are word atomics (AND-clear + OR-set) so neighbouring bytes written by other invocations
// are never lost and no 8-bit storage feature is needed.
std::vector<uint32_t> build_buffer_util_spirv(const std::string& name) {
    const bool is_copy = name == "CopyBufferCompute" || name == "CopyBufferRender";
    const bool is_clear = name == "ClearBufferCompute" || name == "ClearBufferRender";
    if (!is_copy && !is_clear) return {};
    const bool is_vs = name.find("Render") != std::string::npos;

    SpirvBuilder spv(5348 /* PhysicalStorageBuffer64 */, 0x00010500u);
    spv.add_capability(1 /* Shader */);
    spv.add_capability(11 /* Int64 */);
    spv.add_capability(5347 /* PhysicalStorageBufferAddresses */);
    spv.set_memory_model(5348 /* PhysicalStorageBuffer64 */, 1 /* GLSL450 */);

    const uint32_t t_void = spv.type_void();
    const uint32_t t_bool = spv.type_bool();
    const uint32_t t_u32 = spv.type_int(32, 0);
    const uint32_t t_u64 = spv.type_int(64, 0);
    const uint32_t t_v3u32 = spv.type_vector(t_u32, 3);
    const uint32_t t_f32 = spv.type_float(32);
    const uint32_t t_v4f32 = spv.type_vector(t_f32, 4);
    const uint32_t t_fn = spv.type_function(t_void, {});
    const uint32_t t_pc = spv.type_struct({t_u64, t_u64, t_u64, t_u64, t_u64});
    spv.add_decorate(t_pc, 2 /* Block */);
    for (uint32_t m = 0; m < 5; ++m) spv.add_member_decorate(t_pc, m, 35 /* Offset */, {m * 8});
    const uint32_t var_pc = spv.add_variable(spv.type_pointer(9 /* PushConstant */, t_pc), 9);
    const uint32_t p_u32 = spv.type_pointer(5349 /* PhysicalStorageBuffer */, t_u32);
    const uint32_t p_u64 = spv.type_pointer(5349, t_u64);

    std::vector<uint32_t> iface{var_pc};
    uint32_t in_id = 0, out_pos = 0;
    if (is_vs) {
        in_id = spv.add_variable(spv.type_pointer(1 /* Input */, t_u32), 1);
        spv.add_decorate(in_id, 11 /* BuiltIn */, {42 /* VertexIndex */});
        out_pos = spv.add_variable(spv.type_pointer(3 /* Output */, t_v4f32), 3);
        spv.add_decorate(out_pos, 11 /* BuiltIn */, {0 /* Position */});
        iface.push_back(in_id);
        iface.push_back(out_pos);
    } else {
        in_id = spv.add_variable(spv.type_pointer(1 /* Input */, t_v3u32), 1);
        spv.add_decorate(in_id, 11 /* BuiltIn */, {28 /* GlobalInvocationId */});
        iface.push_back(in_id);
        // Workgroup size from SpecIds 0..2 (the runtime specializes per threadsPerThreadgroup).
        const uint32_t sx = spv.spec_const_u32(t_u32, 64, 0);
        const uint32_t sy = spv.spec_const_u32(t_u32, 1, 1);
        const uint32_t sz = spv.spec_const_u32(t_u32, 1, 2);
        const uint32_t wg = spv.spec_const_composite(t_v3u32, {sx, sy, sz});
        spv.add_decorate(wg, 11 /* BuiltIn */, {25 /* WorkgroupSize */});
    }
    const uint32_t main_id = spv.alloc_id();
    spv.add_entry_point(is_vs ? 0u : 5u, main_id, "main", iface);
    spv.begin_function(t_void, main_id, t_fn);
    spv.add_label();

    auto op2 = [&](uint16_t opc, uint32_t ty, uint32_t a, uint32_t b) {
        const uint32_t r = spv.alloc_id();
        spv.emit_op(opc, {ty, r, a, b});
        return r;
    };
    auto load_at = [&](uint32_t ty, uint32_t ptr_ty, uint32_t align, uint32_t addr) {
        const uint32_t p = spv.alloc_id();
        spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, p, addr});
        const uint32_t r = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {ty, r, p, 0x2 /* Aligned */, align});
        return r;
    };
    if (is_vs) {
        const uint32_t c0 = spv.const_f32(0.0f), c1 = spv.const_f32(1.0f);
        spv.emit_op(62 /* OpStore */, {out_pos, spv.const_composite(t_v4f32, {c0, c0, c0, c1})});
    }
    const uint32_t pcp = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(9, t_u64), pcp, var_pc, spv.const_u32(is_vs ? 0u : 2u)});
    const uint32_t args = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u64, args, pcp});
    uint32_t tid = 0;
    if (is_vs) {
        tid = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_u32, tid, in_id});
    } else {
        const uint32_t gid = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_v3u32, gid, in_id});
        tid = spv.alloc_id();
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, tid, gid, 0});
    }
    auto buf_addr = [&](uint32_t idx) {
        return load_at(t_u64, p_u64, 8, op2(128 /* OpIAdd */, t_u64, args, spv.const_u64(8ull * idx)));
    };
    const uint32_t b30 = buf_addr(30), b29 = buf_addr(29);
    uint32_t src = 0, dst = 0, count = 0, value = 0, ok = 0;
    auto nonzero = [&](uint32_t a) { return op2(171 /* OpINotEqual */, t_bool, a, spv.const_u64(0)); };
    if (is_copy) {
        const uint32_t b28 = buf_addr(28);
        src = b30;
        dst = b29;
        ok = op2(167 /* OpLogicalAnd */, t_bool, op2(167, t_bool, nonzero(src), nonzero(dst)), nonzero(b28));
        // Reading the size only when its buffer is bound: select a harmless address otherwise.
        const uint32_t size_addr = spv.alloc_id();
        spv.emit_op(169 /* OpSelect */, {t_u64, size_addr, nonzero(b28), b28, args});
        const uint32_t sz = load_at(t_u32, p_u32, 4, size_addr);
        count = sz;
    } else {
        dst = b30;
        ok = op2(167, t_bool, nonzero(dst), nonzero(b29));
        const uint32_t info_addr = spv.alloc_id();
        spv.emit_op(169 /* OpSelect */, {t_u64, info_addr, nonzero(b29), b29, args});
        if (is_vs) {
            // constant uchar* Infos: the binding offset need not be 4-aligned, so read each byte from
            // its containing aligned word.
            auto read_byte = [&](uint32_t addr) {
                const uint32_t wa = op2(199 /* OpBitwiseAnd */, t_u64, addr, spv.const_u64(~3ull));
                const uint32_t a32 = spv.alloc_id();
                spv.emit_op(113 /* OpUConvert */, {t_u32, a32, addr});
                const uint32_t sh = op2(132 /* OpIMul */, t_u32, op2(199, t_u32, a32, spv.const_u32(3)), spv.const_u32(8));
                const uint32_t w = load_at(t_u32, p_u32, 4, wa);
                return op2(199, t_u32, op2(194 /* OpShiftRightLogical */, t_u32, w, sh), spv.const_u32(0xFF));
            };
            count = read_byte(info_addr);
            value = read_byte(op2(128 /* OpIAdd */, t_u64, info_addr, spv.const_u64(1)));
        } else {
            const uint32_t w0 = load_at(t_u32, p_u32, 4, info_addr);
            count = w0;
            const uint32_t w1 = load_at(t_u32, p_u32, 4, op2(128, t_u64, info_addr, spv.const_u64(4)));
            value = op2(199, t_u32, w1, spv.const_u32(0xFF));
        }
    }
    const uint32_t run = op2(167, t_bool, ok, op2(176 /* OpULessThan */, t_bool, tid, count));
    const uint32_t body = spv.alloc_id(), done = spv.alloc_id();
    spv.emit_op(247 /* OpSelectionMerge */, {done, 0});
    spv.emit_op(250 /* OpBranchConditional */, {run, body, done});
    spv.add_label_id(body);
    const uint32_t tid64 = spv.alloc_id();
    spv.emit_op(113 /* OpUConvert */, {t_u64, tid64, tid});
    auto word_and_shift = [&](uint32_t base, uint32_t& word_addr, uint32_t& shift) {
        const uint32_t a = op2(128, t_u64, base, tid64);
        word_addr = op2(199, t_u64, a, spv.const_u64(~3ull));
        const uint32_t a32 = spv.alloc_id();
        spv.emit_op(113 /* OpUConvert */, {t_u32, a32, a});
        shift = op2(132 /* OpIMul */, t_u32, op2(199, t_u32, a32, spv.const_u32(3)), spv.const_u32(8));
    };
    uint32_t byte = value;
    if (is_copy) {
        uint32_t sw_addr = 0, ssh = 0;
        word_and_shift(src, sw_addr, ssh);
        const uint32_t sw = load_at(t_u32, p_u32, 4, sw_addr);
        byte = op2(199, t_u32, op2(194, t_u32, sw, ssh), spv.const_u32(0xFF));
    }
    uint32_t dw_addr = 0, dsh = 0;
    word_and_shift(dst, dw_addr, dsh);
    const uint32_t dptr = spv.alloc_id();
    spv.emit_op(120 /* OpConvertUToPtr */, {p_u32, dptr, dw_addr});
    const uint32_t mask = op2(196 /* OpShiftLeftLogical */, t_u32, spv.const_u32(0xFF), dsh);
    const uint32_t keep = spv.alloc_id();
    spv.emit_op(200 /* OpNot */, {t_u32, keep, mask});
    const uint32_t bits = op2(196, t_u32, byte, dsh);
    const uint32_t r1 = spv.alloc_id(), r2 = spv.alloc_id();
    spv.emit_op(240 /* OpAtomicAnd */, {t_u32, r1, dptr, spv.const_u32(1 /* Device */), spv.const_u32(0), keep});
    spv.emit_op(241 /* OpAtomicOr */, {t_u32, r2, dptr, spv.const_u32(1 /* Device */), spv.const_u32(0), bits});
    spv.emit_op(249 /* OpBranch */, {done});
    spv.add_label_id(done);
    spv.emit_op(253 /* OpReturn */, {});
    spv.end_function();
    return spv.finalize();
}

namespace {

// --- Versioned on-disk SPIR-V cache ---------------------------------------------------------
// File layout: DiskCacheHeader, reason bytes, SPIR-V words. File name = FNV-1a(stage,name,bitcode);
// the header carries a second, differently seeded hash + bitcode size to reject collisions.
constexpr uint32_t kDiskCacheMagic = 0x4353324Du;  // "M2SC"

struct DiskCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t key_check;
    uint64_t spirv_hash;
    uint32_t bitcode_size;
    uint32_t flags;  // bit0 = fallback
    uint32_t reason_len;
    uint32_t spirv_words;
};

std::mutex g_disk_cache_mtx;
std::string g_disk_cache_dir;
std::atomic<uint64_t> g_disk_cache_hits{0};
std::atomic<uint64_t> g_disk_cache_stores{0};
std::atomic<uint32_t> g_disk_cache_tmp_seq{0};

// Shaders identified (GPU breadcrumbs) as the work that hit DEVICE_LOST. Kept in <dir>/gpu_faults.txt (carried across
// cache versions), one "<stage>:<12 hex hash> e<epoch> d=<driver> <context>" line per fault; a shader with
// kGpuFaultStrikes lines for this run's driver runs as a stub.
std::unordered_set<std::string> g_gpu_fault_deny;  // "<stage>:<hash12>", guarded by g_disk_cache_mtx
std::unordered_map<std::string, uint32_t> g_gpu_fault_strikes;  // faults per tag on this driver, g_disk_cache_mtx
std::unordered_set<std::string> g_gpu_fault_blamed_this_run;    // one line per shader and run, g_disk_cache_mtx
std::atomic<uint32_t> g_gpu_fault_stubs{0};
constexpr const char* kGpuFaultFile = "/gpu_faults.txt";
std::string g_gpu_fault_driver = "system";  // driver of this run, guarded by g_disk_cache_mtx

uint64_t fnv1a(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t function_key(const MetallibFunction& fn, uint64_t seed) {
    uint64_t h = seed;
    uint8_t st = static_cast<uint8_t>(fn.stage);
    h = fnv1a(h, &st, 1);
    h = fnv1a(h, fn.name.data(), fn.name.size());
    h = fnv1a(h, fn.bitcode.data(), fn.bitcode.size());
    return h;
}

std::string disk_cache_dir() {
    std::lock_guard lock(g_disk_cache_mtx);
    return g_disk_cache_dir;
}

// Device capability the translation depends on (set_subgroup_clustered_supported): the SPIR-V of a shader with SIMD-
// group reductions differs between the two settings, so the two variants have separate cache entries.
std::atomic<bool> g_subgroup_clustered{true};
std::atomic<bool> g_u64_bitcast_split{true};
std::atomic<bool> g_sg_inactive_unsafe{false};
std::atomic<bool> g_ubo_cbuffers{false};
std::atomic<bool> g_clip_emulated{false};

// The cache variant suffix of this run ("" for Turnip without developer switches), see disk_cache_file.
std::string disk_cache_variant_suffix() {
    // "_q<mask>": 1 = no clustered subgroup operations, 2 = no u64 -> uvec2 bitcast, 8 = broadcasts never name a
    // lane that is not running (4 was a withdrawn experiment of 0.1.121), 16 = constant buffers through UBOs (0.1.272,
    // EXP bit), 32 = clip distances emulated (driver without shaderClipDistance). No suffix = none of them (Turnip).
    // "_e<mask>": translator_env_switches() (developer environment switches; none in a normal run).
    const int quirks = (g_subgroup_clustered.load(std::memory_order_relaxed) ? 0 : 1) |
                       (g_u64_bitcast_split.load(std::memory_order_relaxed) ? 0 : 2) |
                       (g_sg_inactive_unsafe.load(std::memory_order_relaxed) ? 8 : 0) |
                       (g_ubo_cbuffers.load(std::memory_order_relaxed) ? 16 : 0) |
                       (g_clip_emulated.load(std::memory_order_relaxed) ? 32 : 0);
    const uint32_t env = translator_env_switches();
    char suffix[24] = "";
    int n = 0;
    if (quirks != 0) n = std::snprintf(suffix, sizeof(suffix), "_q%d", quirks);
    if (env != 0) std::snprintf(suffix + n, sizeof(suffix) - static_cast<size_t>(n), "_e%u", env);
    return suffix;
}

std::string disk_cache_file(const std::string& dir, const MetallibFunction& fn) {
    char name[80];
    std::snprintf(name, sizeof(name), "/%s_%016llx%s.spv", shader_stage_tag(fn.stage),
                  static_cast<unsigned long long>(function_key(fn, 0xcbf29ce484222325ULL)),
                  disk_cache_variant_suffix().c_str());
    return dir + name;
}

bool disk_cache_load(const std::string& path, const MetallibFunction& fn,
                     std::vector<uint32_t>& out_spirv, ShaderTranslateInfo& info) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    DiskCacheHeader h{};
    bool ok = std::fread(&h, sizeof(h), 1, f) == 1 && h.magic == kDiskCacheMagic &&
              h.version == kShaderCacheVersion &&
              h.key_check == function_key(fn, 0x84222325cbf29ce4ULL) &&
              h.bitcode_size == fn.bitcode.size() && h.spirv_words >= 5 && h.spirv_words < (64u << 20) &&
              h.reason_len < 4096;
    std::string reason;
    std::vector<uint32_t> words;
    if (ok) {
        reason.resize(h.reason_len);
        words.resize(h.spirv_words);
        ok = (h.reason_len == 0 || std::fread(reason.data(), 1, h.reason_len, f) == h.reason_len) &&
             std::fread(words.data(), 4, h.spirv_words, f) == h.spirv_words &&
             words[0] == kSpirvMagic &&
             fnv1a(0xcbf29ce484222325ULL, words.data(), words.size() * 4) == h.spirv_hash;
    }
    std::fclose(f);
    if (!ok) {
        CYP_LOGW(kTag, "Shader cache entry rejected (corrupt/mismatch): %s", path.c_str());
        std::remove(path.c_str());
        return false;
    }
    out_spirv = std::move(words);
    info.fallback = (h.flags & 1u) != 0;
    info.reason = std::move(reason);
    return true;
}

bool disk_cache_store(const std::string& path, const MetallibFunction& fn,
                      const std::vector<uint32_t>& spirv, const ShaderTranslateInfo& info) {
    if (spirv.empty()) return false;
    DiskCacheHeader h{};
    h.magic = kDiskCacheMagic;
    h.version = kShaderCacheVersion;
    h.key_check = function_key(fn, 0x84222325cbf29ce4ULL);
    h.spirv_hash = fnv1a(0xcbf29ce484222325ULL, spirv.data(), spirv.size() * 4);
    h.bitcode_size = static_cast<uint32_t>(fn.bitcode.size());
    h.flags = info.fallback ? 1u : 0u;
    h.reason_len = static_cast<uint32_t>(std::min<size_t>(info.reason.size(), 4095));
    h.spirv_words = static_cast<uint32_t>(spirv.size());
    std::string tmp = path + ".tmp" + std::to_string(g_disk_cache_tmp_seq.fetch_add(1));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 &&
              (h.reason_len == 0 || std::fwrite(info.reason.data(), 1, h.reason_len, f) == h.reason_len) &&
              std::fwrite(spirv.data(), 4, spirv.size(), f) == spirv.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    g_disk_cache_stores.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

bool read_cached_spirv(const std::string& path, std::vector<uint32_t>& out_spirv) {
    FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb");
    if (!f) return false;
    DiskCacheHeader h{};
    bool ok = std::fread(&h, sizeof(h), 1, f) == 1 && h.magic == kDiskCacheMagic &&
              h.version == kShaderCacheVersion && h.spirv_words >= 5 && h.spirv_words < (64u << 20) &&
              h.reason_len < 4096;
    std::vector<uint32_t> words;
    if (ok) {
        words.resize(h.spirv_words);
        ok = std::fseek(f, static_cast<long>(h.reason_len), SEEK_CUR) == 0 &&
             std::fread(words.data(), 4, h.spirv_words, f) == h.spirv_words && words[0] == kSpirvMagic &&
             fnv1a(0xcbf29ce484222325ULL, words.data(), words.size() * 4) == h.spirv_hash;
    }
    std::fclose(f);
    if (ok) out_spirv = std::move(words);
    return ok;
}

std::string init_shader_disk_cache(const std::string& root_dir, const std::string& driver_tag) {
    namespace fs = std::filesystem;
    if (root_dir.empty()) return {};
    std::error_code ec;
    const std::string cur_name = "v" + std::to_string(kShaderCacheVersion);
    const fs::path root(root_dir);
    fs::create_directories(root / cur_name, ec);
    if (ec) {
        CYP_LOGW(kTag, "Shader cache disabled: cannot create %s (%s)",
                 (root / cur_name).string().c_str(), ec.message().c_str());
        return {};
    }
    // Drop caches written by other translator versions.
    for (const auto& ent : fs::directory_iterator(root, ec)) {
        const std::string n = ent.path().filename().string();
        if (n == cur_name || n.size() < 2 || n[0] != 'v' ||
            !std::all_of(n.begin() + 1, n.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            continue;
        }
        // Keep the GPU-fault deny list of the previous version: shaders that faulted because of bad game
        // data (wild pointers), not because of the translator, would otherwise crash the next run again.
        // Delete <root>/v<N>/gpu_faults.txt by hand to retry them.
        const fs::path old_faults = ent.path() / std::string(kGpuFaultFile).substr(1);
        const fs::path new_faults = root / cur_name / std::string(kGpuFaultFile).substr(1);
        std::error_code cp_ec;
        const uint32_t old_ver = static_cast<uint32_t>(std::strtoul(n.c_str() + 1, nullptr, 10));
        if (old_ver >= kGpuFaultCarryFromVersion && fs::exists(old_faults, cp_ec) && !fs::exists(new_faults, cp_ec)) {
            fs::copy_file(old_faults, new_faults, cp_ec);
            CYP_LOGI(kTag, "Shader cache: kept GPU-fault list from %s%s", n.c_str(), cp_ec ? " [copy failed]" : "");
        }
        std::error_code rm_ec;
        auto removed = fs::remove_all(ent.path(), rm_ec);
        CYP_LOGI(kTag, "Shader cache: removed stale version dir %s (%llu files)%s", n.c_str(),
                 static_cast<unsigned long long>(removed == static_cast<std::uintmax_t>(-1) ? 0 : removed),
                 rm_ec ? " [error]" : "");
    }
    size_t existing = 0;
    for (const auto& ent : fs::directory_iterator(root / cur_name, ec)) {
        if (ent.path().extension() == ".spv") ++existing;
    }
    const std::string dir = (root / cur_name).string();
    std::unordered_set<std::string> deny;
    std::unordered_map<std::string, uint32_t> strikes;
    std::unordered_map<std::string, std::string> last_context;
    if (FILE* f = std::fopen((dir + kGpuFaultFile).c_str(), "r")) {
        char line[512];
        std::vector<std::string> kept;
        size_t dropped = 0;
        while (std::fgets(line, sizeof(line), f)) {
            std::string tag(line, std::strcspn(line, " \r\n"));
            if (tag.size() != 15 || tag[2] != ':') continue;
            // "<tag> e<epoch> <context>": entries from an older retry epoch are given another chance.
            uint32_t epoch = 0;
            const char* rest = line + tag.size();
            if (rest[0] == ' ' && rest[1] == 'e') epoch = static_cast<uint32_t>(std::strtoul(rest + 2, nullptr, 10));
            if (epoch < kGpuFaultRetryEpoch) {
                CYP_LOGW(kTag, "Shader %s: GPU-fault entry from retry epoch %u (< %u) dropped, it runs for real again",
                         tag.c_str(), epoch, kGpuFaultRetryEpoch);
                ++dropped;
                continue;
            }
            // "d=<driver>": the entry counts only on the driver it was recorded on. A shader that faulted on one
            // driver because of that driver's defect ran as a stub on every other driver too (0.1.120: the light-
            // list shader blamed on Qualcomm's driver was a stub on Turnip). Entries without the field are older
            // than this and of unknown origin: dropped.
            const char* drv = std::strstr(rest, " d=");
            if (!drv) {
                CYP_LOGW(kTag, "Shader %s: GPU-fault entry without a driver dropped, it runs for real again",
                         tag.c_str());
                ++dropped;
                continue;
            }
            kept.emplace_back(line);
            const size_t drv_len = std::strcspn(drv + 3, " \r\n");
            if (std::string(drv + 3, drv_len) != driver_tag) continue;
            const char* ctx = drv + 3 + drv_len;
            while (*ctx == ' ') ++ctx;
            last_context[tag] = std::string(ctx, std::strcspn(ctx, "\r\n"));
            ++strikes[tag];
        }
        std::fclose(f);
        if (dropped) {
            if (FILE* w = std::fopen((dir + kGpuFaultFile).c_str(), "w")) {
                for (const std::string& l : kept) std::fputs(l.c_str(), w);
                std::fclose(w);
            }
        }
    }
    for (const auto& [tag, n] : strikes) {
        if (n >= kGpuFaultStrikes) {
            CYP_LOGW(kTag, "Shader %s runs as a STUB: %u GPU faults were blamed on it with this driver -- the picture "
                     "is incomplete; the launcher lists and resets %s%s (last fault: %s)", tag.c_str(), n,
                     dir.c_str(), kGpuFaultFile, last_context[tag].c_str());
            deny.insert(tag);
        } else {
            CYP_LOGW(kTag, "Shader %s was blamed for %u GPU fault(s) with this driver: it runs for real, a stub only "
                     "after %u (last fault: %s)", tag.c_str(), n, kGpuFaultStrikes, last_context[tag].c_str());
        }
    }
    g_gpu_fault_stubs.store(static_cast<uint32_t>(deny.size()), std::memory_order_relaxed);
    {
        std::lock_guard lock(g_disk_cache_mtx);
        g_disk_cache_dir = dir;
        g_gpu_fault_deny = std::move(deny);
        g_gpu_fault_strikes = std::move(strikes);
        g_gpu_fault_driver = driver_tag;
    }
    CYP_LOGI(kTag, "Shader cache v%u at %s (%zu cached modules)", kShaderCacheVersion, dir.c_str(), existing);
    return dir;
}

uint32_t record_gpu_fault_shader(const std::string& tag, const std::string& context) {
    if (tag.size() != 15 || tag[2] != ':') return 0;
    std::lock_guard lock(g_disk_cache_mtx);
    if (g_disk_cache_dir.empty() || g_gpu_fault_deny.count(tag) != 0 ||
        !g_gpu_fault_blamed_this_run.insert(tag).second) {
        return 0;
    }
    FILE* f = std::fopen((g_disk_cache_dir + kGpuFaultFile).c_str(), "a");
    if (!f) return 0;
    std::fprintf(f, "%s e%u d=%s %s\n", tag.c_str(), kGpuFaultRetryEpoch, g_gpu_fault_driver.c_str(), context.c_str());
    std::fclose(f);
    return ++g_gpu_fault_strikes[tag];
}

uint32_t gpu_fault_stub_count() { return g_gpu_fault_stubs.load(std::memory_order_relaxed); }

void get_shader_disk_cache_stats(uint64_t& hits, uint64_t& stores) {
    hits = g_disk_cache_hits.load(std::memory_order_relaxed);
    stores = g_disk_cache_stores.load(std::memory_order_relaxed);
}

void set_subgroup_clustered_supported(bool supported) {
    g_subgroup_clustered.store(supported, std::memory_order_relaxed);
}

bool subgroup_clustered_supported() { return g_subgroup_clustered.load(std::memory_order_relaxed); }

void set_u64_split_by_bitcast_ok(bool ok) { g_u64_bitcast_split.store(ok, std::memory_order_relaxed); }

bool u64_split_by_bitcast_ok() { return g_u64_bitcast_split.load(std::memory_order_relaxed); }

void set_subgroup_inactive_source_unsafe(bool unsafe) {
    g_sg_inactive_unsafe.store(unsafe, std::memory_order_relaxed);
}

bool subgroup_inactive_source_unsafe() { return g_sg_inactive_unsafe.load(std::memory_order_relaxed); }

void set_ubo_cbuffers(bool on) { g_ubo_cbuffers.store(on, std::memory_order_relaxed); }

bool ubo_cbuffers() { return g_ubo_cbuffers.load(std::memory_order_relaxed); }

void set_clip_distance_emulated(bool on) { g_clip_emulated.store(on, std::memory_order_relaxed); }

bool clip_distance_emulated() { return g_clip_emulated.load(std::memory_order_relaxed); }

uint32_t spirv_ubo_binding_mask(const std::vector<uint32_t>& words) {
    // OpDecorate <id> DescriptorSet kUboSet, then OpDecorate <id> Binding b of the same id.
    if (words.size() < 5) return 0;
    std::unordered_set<uint32_t> in_set;
    std::vector<std::pair<uint32_t, uint32_t>> bindings;
    for (size_t i = 5; i < words.size();) {
        const uint32_t wc = words[i] >> 16, op = words[i] & 0xFFFFu;
        if (wc == 0 || i + wc > words.size()) break;
        if (op == 71 /* OpDecorate */ && wc >= 4) {
            if (words[i + 2] == 34 /* DescriptorSet */ && words[i + 3] == kUboSet) in_set.insert(words[i + 1]);
            if (words[i + 2] == 33 /* Binding */) bindings.emplace_back(words[i + 1], words[i + 3]);
        }
        if (op == 54 /* OpFunction */) break;  // decorations come before the functions
        i += wc;
    }
    uint32_t mask = 0;
    for (const auto& [id, b] : bindings) {
        if (in_set.count(id) && b < 32) mask |= 1u << b;
    }
    return mask;
}

uint32_t translator_env_switches() {
    static const uint32_t mask = [] {
        auto on = [](const char* name) {
            const char* e = std::getenv(name);
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        };
        return on("CYP_NO_CONST_HOIST") ? 1u : 0u;
    }();
    return mask;
}

bool translate_air_to_spirv(
    const MetallibFunction& fn,
    std::vector<uint32_t>& out_spirv,
    std::string& out_error,
    ShaderTranslateInfo* out_info) {
    ShaderTranslateInfo local_info;
    ShaderTranslateInfo& info = out_info ? *out_info : local_info;
    info = ShaderTranslateInfo{};

    const bool is_spirv = fn.bitcode.size() >= 20 && read_u32(fn.bitcode.data()) == kSpirvMagic;
    if (!is_spirv) {
        const std::string tag = std::string(shader_stage_tag(fn.stage)) + ":" + shader_hash_hex(fn, 6);
        bool denied = false;
        {
            std::lock_guard lock(g_disk_cache_mtx);
            denied = g_gpu_fault_deny.count(tag) != 0;
        }
        if (denied) {
            auto& ctr = counters();
            const size_t si = stage_index(fn.stage);
            info.fallback = true;
            info.reason = "disabled: blamed for GPU faults (DEVICE_LOST) on previous runs (gpu_faults.txt)";
            ctr.fallback[si].fetch_add(1, std::memory_order_relaxed);
            ctr.total.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard lock(ctr.reasons_mtx);
                ++ctr.reasons[info.reason];
            }
            CYP_LOGW(kTag, "AIR->SPIR-V %s (%s): stub, %s", tag.c_str(), fn.name.c_str(), info.reason.c_str());
            out_spirv = build_stub_spirv(fn.stage);
            return true;
        }
    }
    const std::string dir = is_spirv ? std::string() : disk_cache_dir();
    std::string path;
    if (!dir.empty()) {
        path = disk_cache_file(dir, fn);
        if (disk_cache_load(path, fn, out_spirv, info)) {
            info.cache_path = path;
            auto& ctr = counters();
            const size_t si = stage_index(fn.stage);
            g_disk_cache_hits.fetch_add(1, std::memory_order_relaxed);
            ctr.total.fetch_add(1, std::memory_order_relaxed);
            if (info.fallback) {
                uint64_t fb_n = ctr.fallback[si].fetch_add(1, std::memory_order_relaxed) + 1;
                {
                    std::lock_guard lock(ctr.reasons_mtx);
                    ++ctr.reasons[info.reason];
                }
                CYP_LOGW(kTag, "AIR->SPIR-V fallback %s#%llu (%s hash=%s, cached): %s",
                         shader_stage_tag(fn.stage), static_cast<unsigned long long>(fb_n),
                         fn.name.c_str(), shader_hash_hex(fn).c_str(), info.reason.c_str());
            } else {
                ctr.translated[si].fetch_add(1, std::memory_order_relaxed);
                const size_t words_before = out_spirv.size();
                maybe_relax_precision(fn, out_spirv);  // P3 experiment; the cache keeps the unrelaxed module
                info.post_processed = out_spirv.size() != words_before;  // every relaxed result adds an OpDecorate
            }
            return true;
        }
    }
    if (!translate_air_to_spirv_uncached(fn, out_spirv, out_error, info)) return false;
    if (!path.empty() && !info.passthrough && disk_cache_store(path, fn, out_spirv, info)) info.cache_path = path;
    if (!info.fallback && !info.passthrough) {
        const size_t words_before = out_spirv.size();
        maybe_relax_precision(fn, out_spirv);
        info.post_processed = out_spirv.size() != words_before;
    }
    return true;
}

// --- Ahead-of-time translation of the game's shader cache files ---------------------------------------------
namespace {

// A read-only view of a whole file: mmap on the device, a heap copy on the host (corpus tools).
struct FileView {
    const uint8_t* data = nullptr;
    size_t size = 0;
#if defined(_WIN32)
    std::vector<uint8_t> buf;
    bool open(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        buf.resize(n > 0 ? static_cast<size_t>(n) : 0);
        const bool ok = n > 0 && std::fread(buf.data(), 1, buf.size(), f) == buf.size();
        std::fclose(f);
        data = buf.data();
        size = buf.size();
        return ok;
    }
#else
    void* map = nullptr;
    bool open(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return false;
        }
        void* m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        ::madvise(m, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
        map = m;
        data = static_cast<const uint8_t*>(m);
        size = static_cast<size_t>(st.st_size);
        return true;
    }
    ~FileView() {
        if (map) ::munmap(map, size);
    }
#endif
};

// "<size> <mtime>" of a file, "" when it cannot be read.
std::string file_identity(const std::string& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) return {};
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) return {};
    return std::to_string(size) + " " + std::to_string(static_cast<long long>(mtime.time_since_epoch().count()));
}

}  // namespace

PretranslateStats pretranslate_metallib_files(const std::vector<std::string>& files, const std::atomic<bool>* stop) {
    PretranslateStats st;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string dir = disk_cache_dir();
    if (dir.empty()) return st;
    const std::string done_path = dir + "/pretranslated.txt";
    std::unordered_set<std::string> done;
    if (FILE* f = std::fopen(done_path.c_str(), "r")) {
        char line[1024];
        while (std::fgets(line, sizeof(line), f)) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (!s.empty()) done.insert(s);
        }
        std::fclose(f);
    }
    const std::string variant = disk_cache_variant_suffix();
    auto stopped = [stop] { return stop && stop->load(std::memory_order_relaxed); };
    for (const std::string& path : files) {
        if (stopped()) break;
        const std::string id = file_identity(path);
        if (id.empty()) continue;  // the game does not have this file
        const std::string done_line = path + " " + id + " v" + std::to_string(kShaderCacheVersion) + variant;
        if (done.count(done_line)) {
            ++st.files_skipped;
            continue;
        }
        FileView view;
        if (!view.open(path)) {
            CYP_LOGW(kTag, "Shader pre-translation: cannot read %s", path.c_str());
            continue;
        }
        bool complete = true;
        uint64_t file_fns = 0;
        for (size_t off = 0; off + 4 <= view.size;) {
            if (stopped()) {
                complete = false;
                break;
            }
            const void* hit = std::memchr(view.data + off, 'M', view.size - off - 3);
            if (!hit) break;
            off = static_cast<size_t>(static_cast<const uint8_t*>(hit) - view.data);
            if (std::memcmp(view.data + off, "MTLB", 4) != 0) {
                ++off;
                continue;
            }
            ParsedMetallib lib;
            std::string perr;
            if (!parse_metallib(view.data + off, view.size - off, lib, perr)) {
                off += 4;
                continue;
            }
            ++st.libs;
            for (const MetallibFunction& fn : lib.functions) {
                ++st.functions;
                ++file_fns;
                if (fn.stage != ShaderStage::Vertex && fn.stage != ShaderStage::Fragment &&
                    fn.stage != ShaderStage::Compute) {
                    ++st.other_stages;  // ray tracing parts: translated inside the kernels that link them
                    continue;
                }
                std::error_code ec;
                if (std::filesystem::exists(disk_cache_file(dir, fn), ec)) {
                    ++st.cached;
                    continue;
                }
                std::vector<uint32_t> words;
                std::string err;
                ShaderTranslateInfo info;
                bool ok = false;
                try {
                    ok = translate_air_to_spirv(fn, words, err, &info);
                } catch (const std::exception& ex) {
                    err = ex.what();
                }
                if (!ok) {
                    ++st.failed;
                    CYP_LOGW(kTag, "Shader pre-translation: %s:%s (%s) failed: %s", shader_stage_tag(fn.stage),
                             shader_hash_hex(fn, 6).c_str(), fn.name.c_str(), err.c_str());
                } else {
                    ++(info.fallback ? st.fallbacks : st.translated);
                    st.spirv_bytes += words.size() * 4;
                }
            }
            off += 4;
        }
        if (complete) {
            ++st.files_done;
            if (FILE* f = std::fopen(done_path.c_str(), "a")) {
                std::fprintf(f, "%s\n", done_line.c_str());
                std::fclose(f);
            }
        }
        CYP_LOGI(kTag, "Shader pre-translation: %s %s (%llu functions)", path.c_str(),
                 complete ? "done" : "stopped", static_cast<unsigned long long>(file_fns));
    }
    st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

// --- SpirvBuilder ---
SpirvBuilder::SpirvBuilder(uint32_t addressing_model, uint32_t version)
    : version_(version), addr_model_(addressing_model) {}

void SpirvBuilder::push_word(std::vector<uint32_t>& out, uint16_t opcode, const std::vector<uint32_t>& words) {
    uint32_t wc = static_cast<uint32_t>(1 + words.size());
    out.push_back((wc << 16) | opcode);
    out.insert(out.end(), words.begin(), words.end());
}

void SpirvBuilder::push_str(std::vector<uint32_t>& out, const char* s) {
    size_t len = s ? std::strlen(s) : 0;
    size_t words = (len + 4) / 4;
    for (size_t w = 0; w < words; ++w) {
        uint32_t v = 0;
        for (size_t b = 0; b < 4; ++b) {
            size_t idx = w * 4 + b;
            uint8_t ch = (idx < len) ? static_cast<uint8_t>(s[idx]) : 0;
            v |= (static_cast<uint32_t>(ch) << (b * 8));
        }
        out.push_back(v);
    }
}

void SpirvBuilder::add_capability(uint32_t cap) {
    if (cap_set_.insert(cap).second) {
        push_word(caps_, 17 /* OpCapability */, {cap});
    }
}

void SpirvBuilder::add_extension(const char* ext) {
    if (ext && ext_set_.insert(ext).second) {
        std::vector<uint32_t> w;
        push_str(w, ext);
        push_word(exts_, 10 /* OpExtension */, w);
    }
}

uint32_t SpirvBuilder::import_ext_inst(const char* name) {
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{id};
    push_str(w, name);
    push_word(ext_imports_, 11 /* OpExtInstImport */, w);
    return id;
}

void SpirvBuilder::set_memory_model(uint32_t addr_model, uint32_t mem_model) {
    addr_model_ = addr_model;
    mem_model_ = mem_model;
}

void SpirvBuilder::add_entry_point(uint32_t exec_model, uint32_t fn_id, const char* name, const std::vector<uint32_t>& iface) {
    std::vector<uint32_t> w{exec_model, fn_id};
    push_str(w, name);
    w.insert(w.end(), iface.begin(), iface.end());
    push_word(entry_points_, 15 /* OpEntryPoint */, w);
}

void SpirvBuilder::add_execution_mode(uint32_t fn_id, uint32_t mode, const std::vector<uint32_t>& params) {
    std::vector<uint32_t> w{fn_id, mode};
    w.insert(w.end(), params.begin(), params.end());
    push_word(exec_modes_, 16 /* OpExecutionMode */, w);
}

void SpirvBuilder::add_decorate(uint32_t target, uint32_t decoration, const std::vector<uint32_t>& params) {
    std::vector<uint32_t> w{target, decoration};
    w.insert(w.end(), params.begin(), params.end());
    push_word(annotations_, 71 /* OpDecorate */, w);
}

void SpirvBuilder::add_member_decorate(uint32_t struct_type, uint32_t member, uint32_t decoration, const std::vector<uint32_t>& params) {
    std::vector<uint32_t> w{struct_type, member, decoration};
    w.insert(w.end(), params.begin(), params.end());
    push_word(annotations_, 72 /* OpMemberDecorate */, w);
}

uint32_t SpirvBuilder::type_void() {
    if (t_void_) return t_void_;
    t_void_ = alloc_id();
    push_word(types_consts_, 19 /* OpTypeVoid */, {t_void_});
    return t_void_;
}

uint32_t SpirvBuilder::type_bool() {
    if (t_bool_) return t_bool_;
    t_bool_ = alloc_id();
    push_word(types_consts_, 20 /* OpTypeBool */, {t_bool_});
    return t_bool_;
}

uint32_t SpirvBuilder::type_int(uint32_t width, uint32_t signedness) {
    uint64_t key = (static_cast<uint64_t>(width) << 1) | (signedness & 1u);
    if (auto it = t_ints_.find(key); it != t_ints_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 21 /* OpTypeInt */, {id, width, signedness});
    t_ints_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_float(uint32_t width) {
    if (auto it = t_floats_.find(width); it != t_floats_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 22 /* OpTypeFloat */, {id, width});
    t_floats_[width] = id;
    return id;
}

uint32_t SpirvBuilder::type_vector(uint32_t comp_type, uint32_t count) {
    uint64_t key = (static_cast<uint64_t>(comp_type) << 8) | count;
    if (auto it = t_vecs_.find(key); it != t_vecs_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 23 /* OpTypeVector */, {id, comp_type, count});
    t_vecs_[key] = id;
    return id;
}

uint32_t SpirvBuilder::numeric_type_bits(uint32_t type_id) const {
    for (const auto& [key, id] : t_ints_) {
        if (id == type_id) return static_cast<uint32_t>(key >> 1);
    }
    for (const auto& [width, id] : t_floats_) {
        if (id == type_id) return width;
    }
    for (const auto& [key, id] : t_vecs_) {
        if (id == type_id) return numeric_type_bits(static_cast<uint32_t>(key >> 8)) * static_cast<uint32_t>(key & 0xFF);
    }
    return 0;
}

uint32_t SpirvBuilder::type_array(uint32_t elem_type, uint32_t len_const_id) {
    uint64_t key = (static_cast<uint64_t>(elem_type) << 32) | len_const_id;
    if (auto it = t_arrays_.find(key); it != t_arrays_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 28 /* OpTypeArray */, {id, elem_type, len_const_id});
    t_arrays_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_runtime_array(uint32_t elem_type) {
    if (auto it = t_rarrays_.find(elem_type); it != t_rarrays_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 29 /* OpTypeRuntimeArray */, {id, elem_type});
    t_rarrays_[elem_type] = id;
    return id;
}

uint32_t SpirvBuilder::type_struct(const std::vector<uint32_t>& members) {
    std::string key;
    for (uint32_t m : members) {
        key.append(reinterpret_cast<const char*>(&m), sizeof(m));
    }
    if (auto it = t_structs_.find(key); it != t_structs_.end()) return it->second;
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{id};
    w.insert(w.end(), members.begin(), members.end());
    push_word(types_consts_, 30 /* OpTypeStruct */, w);
    t_structs_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_struct_unique(const std::vector<uint32_t>& members) {
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{id};
    w.insert(w.end(), members.begin(), members.end());
    push_word(types_consts_, 30 /* OpTypeStruct */, w);
    return id;
}

uint32_t SpirvBuilder::type_pointer(uint32_t storage_class, uint32_t pointee) {
    uint64_t key = (static_cast<uint64_t>(storage_class) << 32) | pointee;
    if (auto it = t_ptrs_.find(key); it != t_ptrs_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 32 /* OpTypePointer */, {id, storage_class, pointee});
    t_ptrs_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_function(uint32_t ret_type, const std::vector<uint32_t>& params) {
    std::string key(reinterpret_cast<const char*>(&ret_type), sizeof(ret_type));
    for (uint32_t p : params) key.append(reinterpret_cast<const char*>(&p), sizeof(p));
    if (auto it = t_funcs_.find(key); it != t_funcs_.end()) return it->second;
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{id, ret_type};
    w.insert(w.end(), params.begin(), params.end());
    push_word(types_consts_, 33 /* OpTypeFunction */, w);
    t_funcs_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_image(uint32_t sampled_type, uint32_t dim, uint32_t depth, uint32_t arrayed, uint32_t ms, uint32_t sampled, uint32_t format) {
    uint32_t vals[7] = {sampled_type, dim, depth, arrayed, ms, sampled, format};
    std::string key(reinterpret_cast<const char*>(vals), sizeof(vals));
    if (auto it = t_imgs_.find(key); it != t_imgs_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 25 /* OpTypeImage */, {id, sampled_type, dim, depth, arrayed, ms, sampled, format});
    t_imgs_[key] = id;
    return id;
}

uint32_t SpirvBuilder::type_sampler() {
    if (t_sampler_) return t_sampler_;
    t_sampler_ = alloc_id();
    push_word(types_consts_, 26 /* OpTypeSampler */, {t_sampler_});
    return t_sampler_;
}

uint32_t SpirvBuilder::type_plain(uint16_t opcode) {
    if (auto it = t_plain_.find(opcode); it != t_plain_.end()) return it->second;
    const uint32_t id = alloc_id();
    push_word(types_consts_, opcode, {id});
    t_plain_[opcode] = id;
    return id;
}

uint32_t SpirvBuilder::type_sampled_image(uint32_t img_type) {
    if (auto it = t_sampled_imgs_.find(img_type); it != t_sampled_imgs_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 27 /* OpTypeSampledImage */, {id, img_type});
    t_sampled_imgs_[img_type] = id;
    return id;
}

uint32_t SpirvBuilder::const_bool(bool v) {
    if (v) {
        if (c_true_) return c_true_;
        c_true_ = alloc_id();
        push_word(types_consts_, 41 /* OpConstantTrue */, {type_bool(), c_true_});
        return c_true_;
    }
    if (c_false_) return c_false_;
    c_false_ = alloc_id();
    push_word(types_consts_, 42 /* OpConstantFalse */, {type_bool(), c_false_});
    return c_false_;
}

uint32_t SpirvBuilder::const_u8(uint8_t v) {
    uint32_t t = type_int(8, 0);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(v)});
    return id;
}

uint32_t SpirvBuilder::const_u16(uint16_t v) {
    uint32_t t = type_int(16, 0);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(v)});
    return id;
}

uint32_t SpirvBuilder::const_u32(uint32_t v) {
    if (auto it = c_u32_.find(v); it != c_u32_.end()) return it->second;
    uint32_t t = type_int(32, 0);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, v});
    c_u32_[v] = id;
    return id;
}

uint32_t SpirvBuilder::const_i32(int32_t v) {
    if (auto it = c_i32_.find(v); it != c_i32_.end()) return it->second;
    uint32_t t = type_int(32, 1);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(v)});
    c_i32_[v] = id;
    return id;
}

uint32_t SpirvBuilder::const_u64(uint64_t v) {
    if (auto it = c_u64_.find(v); it != c_u64_.end()) return it->second;
    uint32_t t = type_int(64, 0);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(v & 0xFFFFFFFFULL), static_cast<uint32_t>(v >> 32)});
    c_u64_[v] = id;
    return id;
}

uint32_t SpirvBuilder::const_i64(int64_t v) {
    uint32_t t = type_int(64, 1);
    uint32_t id = alloc_id();
    uint64_t u = static_cast<uint64_t>(v);
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(u & 0xFFFFFFFFULL), static_cast<uint32_t>(u >> 32)});
    return id;
}

uint32_t SpirvBuilder::const_f32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    if (auto it = c_f32_.find(bits); it != c_f32_.end()) return it->second;
    uint32_t t = type_float(32);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, bits});
    c_f32_[bits] = id;
    return id;
}

uint32_t SpirvBuilder::const_f16_bits(uint16_t bits) {
    if (auto it = c_f16_.find(bits); it != c_f16_.end()) return it->second;
    uint32_t t = type_float(16);
    uint32_t id = alloc_id();
    push_word(types_consts_, 43 /* OpConstant */, {t, id, static_cast<uint32_t>(bits)});
    c_f16_[bits] = id;
    return id;
}

uint32_t SpirvBuilder::const_null(uint32_t type_id) {
    if (auto it = c_null_.find(type_id); it != c_null_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 46 /* OpConstantNull */, {type_id, id});
    c_null_[type_id] = id;
    return id;
}

uint32_t SpirvBuilder::const_undef(uint32_t type_id) {
    if (auto it = c_undef_.find(type_id); it != c_undef_.end()) return it->second;
    uint32_t id = alloc_id();
    push_word(types_consts_, 1 /* OpUndef */, {type_id, id});
    c_undef_[type_id] = id;
    return id;
}

uint32_t SpirvBuilder::const_composite(uint32_t type_id, const std::vector<uint32_t>& constituents) {
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{type_id, id};
    w.insert(w.end(), constituents.begin(), constituents.end());
    push_word(types_consts_, 44 /* OpConstantComposite */, w);
    return id;
}

uint32_t SpirvBuilder::spec_const_u32(uint32_t type_id, uint32_t default_value, uint32_t spec_id) {
    uint32_t id = alloc_id();
    push_word(types_consts_, 50 /* OpSpecConstant */, {type_id, id, default_value});
    add_decorate(id, 1 /* SpecId */, {spec_id});
    return id;
}

uint32_t SpirvBuilder::spec_const_composite(uint32_t type_id, const std::vector<uint32_t>& constituents) {
    uint32_t id = alloc_id();
    std::vector<uint32_t> w{type_id, id};
    w.insert(w.end(), constituents.begin(), constituents.end());
    push_word(types_consts_, 51 /* OpSpecConstantComposite */, w);
    return id;
}

uint32_t SpirvBuilder::add_variable(uint32_t ptr_type_id, uint32_t storage_class, uint32_t initializer) {
    uint32_t id = alloc_id();
    if (initializer != 0) {
        push_word(types_consts_, 59 /* OpVariable */, {ptr_type_id, id, storage_class, initializer});
    } else {
        push_word(types_consts_, 59 /* OpVariable */, {ptr_type_id, id, storage_class});
    }
    return id;
}

void SpirvBuilder::begin_function(uint32_t ret_type_id, uint32_t fn_id, uint32_t fn_type_id) {
    push_word(functions_, 54 /* OpFunction */, {ret_type_id, fn_id, 0, fn_type_id});
}

uint32_t SpirvBuilder::add_label() {
    uint32_t id = alloc_id();
    push_word(functions_, 248 /* OpLabel */, {id});
    return id;
}

void SpirvBuilder::add_label_id(uint32_t id) {
    push_word(functions_, 248 /* OpLabel */, {id});
}

namespace {
// Function-body opcodes that do NOT start with <result type, result id>.
bool op_lacks_result_type(uint16_t op) {
    switch (op) {
        case 0: case 8: case 56: case 57: case 62: case 63: case 64: case 99: case 218: case 219:
        case 224: case 225: case 228: case 246: case 247: case 248: case 249: case 250: case 251:
        case 252: case 253: case 254: case 255: case 256: case 257: case 317: case 4416:
        case 4473: case 4474: case 4475: case 4476:  // OpRayQuery Initialize / Terminate / Generate / Confirm
        case 5364: case 5365: case 5380:
            return true;
        default:
            return false;
    }
}
}  // namespace

void SpirvBuilder::emit_op(uint16_t opcode, const std::vector<uint32_t>& operands) {
    if (operands.size() >= 2 && !op_lacks_result_type(opcode)) fn_result_types_[operands[1]] = operands[0];
    push_word(functions_, opcode, operands);
}

void SpirvBuilder::insert_function_words(size_t pos, const std::vector<uint32_t>& words) {
    if (pos > functions_.size()) pos = functions_.size();
    functions_.insert(functions_.begin() + static_cast<std::ptrdiff_t>(pos), words.begin(), words.end());
}

uint32_t SpirvBuilder::result_type_of(uint32_t id) const {
    auto it = fn_result_types_.find(id);
    return it == fn_result_types_.end() ? 0u : it->second;
}

size_t SpirvBuilder::emit_placeholder_op(uint16_t opcode, size_t operand_count) {
    uint32_t wc = static_cast<uint32_t>(1 + operand_count);
    functions_.push_back((wc << 16) | opcode);
    size_t start = functions_.size();
    functions_.resize(start + operand_count, 0u);
    return start;
}

void SpirvBuilder::patch_function_word(size_t idx, uint32_t val) {
    if (idx < functions_.size()) functions_[idx] = val;
}

void SpirvBuilder::end_function() {
    push_word(functions_, 56 /* OpFunctionEnd */, {});
}

std::vector<uint32_t> SpirvBuilder::finalize() const {
    std::vector<uint32_t> out;
    out.push_back(kSpirvMagic);
    out.push_back(version_);
    out.push_back(0u);           // generator
    out.push_back(next_id_);
    out.push_back(0u);           // reserved

    out.insert(out.end(), caps_.begin(), caps_.end());
    out.insert(out.end(), exts_.begin(), exts_.end());
    out.insert(out.end(), ext_imports_.begin(), ext_imports_.end());
    push_word(out, 14 /* OpMemoryModel */, {addr_model_, mem_model_});
    out.insert(out.end(), entry_points_.begin(), entry_points_.end());
    out.insert(out.end(), exec_modes_.begin(), exec_modes_.end());
    out.insert(out.end(), annotations_.begin(), annotations_.end());
    out.insert(out.end(), types_consts_.begin(), types_consts_.end());
    out.insert(out.end(), functions_.begin(), functions_.end());
    return out;
}

}  // namespace cyport::gfx::metal
