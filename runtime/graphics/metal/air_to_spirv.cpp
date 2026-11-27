#include "metal_shaders.hpp"

#include <limits>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../core/logger.hpp"
#include "air_cfg_struct.hpp"

namespace cyport::gfx::metal {
namespace {

// SPIR-V constants (SPIR-V 1.5 / Vulkan 1.2)
constexpr uint32_t kSpvCapShader = 1;
constexpr uint32_t kSpvCapFloat16 = 9;
constexpr uint32_t kSpvCapInt64 = 11;
constexpr uint32_t kSpvCapInt16 = 22;
constexpr uint32_t kSpvCapInt8 = 39;
constexpr uint32_t kSpvCapRuntimeDescriptorArray = 5302;
constexpr uint32_t kSpvCapSampledImageArrayNonUniformIndexing = 5307;
constexpr uint32_t kSpvCapPhysicalStorageBufferAddresses = 5347;

constexpr uint32_t kSpvAddrPhysicalStorageBuffer64 = 5348;
constexpr uint32_t kSpvMemGLSL450 = 1;

constexpr uint32_t kSpvStorageUniformConstant = 0;
constexpr uint32_t kSpvStorageInput = 1;
constexpr uint32_t kSpvStorageOutput = 3;
constexpr uint32_t kSpvStoragePrivate = 6;
constexpr uint32_t kSpvStorageFunction = 7;
constexpr uint32_t kSpvStoragePushConstant = 9;
constexpr uint32_t kSpvStoragePhysicalStorageBuffer = 5349;

constexpr uint32_t kSpvDecBlock = 2;
constexpr uint32_t kSpvDecBuiltIn = 11;
constexpr uint32_t kSpvDecLocation = 30;
constexpr uint32_t kSpvDecBinding = 33;
constexpr uint32_t kSpvDecDescriptorSet = 34;
constexpr uint32_t kSpvDecOffset = 35;
constexpr uint32_t kSpvDecNonUniform = 5300;

constexpr uint32_t kSpvBuiltInPosition = 0;
constexpr uint32_t kSpvBuiltInFragCoord = 15;
constexpr uint32_t kSpvBuiltInWorkgroupId = 26;
constexpr uint32_t kSpvBuiltInLocalInvocationId = 27;
constexpr uint32_t kSpvBuiltInGlobalInvocationId = 28;
constexpr uint32_t kSpvBuiltInVertexIndex = 42;
constexpr uint32_t kSpvBuiltInInstanceIndex = 43;

constexpr uint64_t kTexGpuIdBase = 0x10000001ULL;
constexpr uint64_t kSmpGpuIdBase = 0x20000001ULL;
// Must match kMaxBindlessTextures / kMaxBindlessSamplers in metal_runtime.cpp (powers of two).
constexpr uint64_t kBindlessTextureSlots = 65536;
constexpr uint64_t kBindlessSamplerSlots = 1024;
// StageArgs layout shared with metal_runtime.cpp: buffers[32] (u64) @0, textures[64] (u32) @256,
// samplers[16] (u32) @512, grid_size[4] (u32, dispatchThreads clip; 0 = none) @576.
constexpr uint64_t kStageArgsGridOffset = 576;
constexpr uint32_t kSpvStorageWorkgroup = 4;

// LLVM IR Type model decoded from TYPE_BLOCK_ID (17)
struct AirType {
    enum Kind {
        Void,
        Bool,
        Int,
        Half,
        Float,
        Double,
        Pointer,
        Array,
        Vector,
        Struct,
        Function,
        Metadata,
        Opaque,
    };
    Kind kind = Void;
    uint32_t bits = 0;
    uint32_t count = 0;
    uint32_t pointee = 0;
    uint32_t addrspace = 0;
    bool is_opaque_ptr = false;
    bool packed = false;
    std::string name;
    std::vector<uint32_t> elems;  // struct fields, or function [ret, params...]
};

struct AirValue {
    enum Kind { Const, Global, Param, Inst };
    Kind kind = Const;
    uint32_t type_id = 0;
    bool is_null = false;
    bool is_undef = false;
    int64_t i_val = 0;
    uint64_t u_val = 0;
    double f_val = 0.0;
    std::vector<uint64_t> data_words;
    std::vector<uint32_t> elems;
    std::string name;
    uint64_t strtab_off = 0;
    uint64_t strtab_len = 0;
    uint32_t addrspace = 0;
    uint32_t init_id = 0;   // 1-based into value list for globals
    uint32_t param_idx = 0;
    uint32_t spv_id = 0;
    uint32_t spv_type = 0;  // actual SPIR-V type (e.g. u64 for PhysicalStorageBuffer ptrs)
    uint32_t guarded_spv_id = 0;  // guard_addr()-validated BDA base pointer SSA id (0 = not pre-guarded)
    uint32_t guarded_off = 0;     // accumulated non-negative byte offset from guarded root (<= kMaxGuardedOffset)
    uint32_t guarded_root = 0;    // the guard_addr() result guarded_spv_id derives from (guarded_spv_id = root + guarded_off)
    // Dynamic part of a guarded pointer: u32 word index (already masked by guard_mask), 0 = none. Then
    // guarded_spv_id = guarded_root + 4 * guarded_dyn + guarded_off.
    uint32_t guarded_dyn = 0;
    // guarded_dyn may hold a negative (two's complement) word index: some GEP index was not provably non-negative.
    // Then guarded_dyn_base = guarded_root + sext64(4 * guarded_dyn) (u64 id) and loads use it as their base
    // (Turnip zero-extends the 32-bit offset of a root-relative access).
    bool guarded_dyn_signed = false;
    uint32_t guarded_dyn_base = 0;
    // u32 mask of the root's dynamic word offsets: ~0 when the root is a real address, kDynNullWordMask when it was
    // redirected into the null buffer (keeps root + offset inside its zero region). 0 = unknown (no dynamic path).
    uint32_t guard_mask = 0;
    bool is_physical_ptr = false;
    uint32_t local_alloca_elem_air_type = 0;
    uint32_t ce_rec_code = 0;            // Non-zero for CONSTANTS_BLOCK_ID ConstantExprs (CE_BINOP/CE_CAST/CE_GEP)
    uint32_t ce_opcode = 0;              // CE_BINOP / CE_CAST sub-opcode
    uint32_t ce_src_elem_ty = UINT32_MAX;  // CE_GEP source element type or CE_CAST source type
};

// A value that is the same pointer as `s` (freeze, pointer bitcast) shares its guard.
static void copy_guard(AirValue& d, const AirValue& s) {
    d.guarded_spv_id = s.guarded_spv_id;
    d.guarded_off = s.guarded_off;
    d.guarded_root = s.guarded_root;
    d.guarded_dyn = s.guarded_dyn;
    d.guarded_dyn_signed = s.guarded_dyn_signed;
    d.guarded_dyn_base = s.guarded_dyn_base;
    d.guard_mask = s.guard_mask;
}

struct AirInst {
    uint32_t bb_idx = 0;
    uint32_t val_idx = 0;  // ~0u if void
    uint32_t rec_code = 0;
    uint32_t op_kind = 0;  // binop/cast/cmp sub-opcode
    uint32_t explicit_type = 0;
    uint32_t callee_val_idx = ~0u;
    std::vector<uint32_t> args;
    std::vector<uint32_t> indices;  // extractval/insertval
    std::vector<std::pair<int64_t, uint32_t>> phi_incoming;  // (signed val/rel, bb)
    std::vector<std::pair<uint64_t, uint32_t>> switch_cases;
};

struct AirParamMeta {
    uint32_t arg_idx = 0;
    std::string semantic;     // "air.position", "air.vertex_id", "air.buffer", "air.indirect_buffer", etc.
    std::string unknown;      // first "air.*" attribute when it is not a semantic we materialize (logged)
    uint32_t location_idx = UINT32_MAX;
    bool unused = false;
    std::string type_name;    // air.arg_type_name ("float4", "uint2", "int", ...): signedness of vertex inputs
    // [[stage_in]] fragment inputs: the [[user(name)]] they link by and their interpolation qualifiers.
    std::string user_name;
    bool interp_flat = false;
    bool interp_no_perspective = false;
    bool interp_centroid = false;
    bool interp_sample = false;
};

struct AirOutputMeta {
    uint32_t field_idx = 0;
    std::string semantic;     // "air.position", "air.render_target"
    uint32_t render_target = 0;
    uint32_t rt_index = 0;    // [[color(n), index(i)]]: 1 = second source of dual-source blending
    std::string arg_name;
    std::string type_name;        // air.arg_type_name ("float4", "uint", "int2", ...)
    std::string depth_qualifier;  // air.depth: "air.depth_any" / "air.depth_greater" / "air.depth_less"
    std::string user_name;        // air.vertex_output: the [[user(name)]] the fragment stage links by
    uint32_t clip_array_size = 0; // air.clip_distance: air.clip_distance_array_size
};

// Metal links vertex outputs to fragment inputs by their [[user(name)]] string, not by position: a fragment shader
// may read any subset of what the vertex shader writes (fs:e914 reads texcoord0..4 and texcoord6, the static
// library pairs sys_texcoord0 with texcoord1..3). Vulkan links by Location, so both stages derive the Location
// from the name alone. Before that both stages counted positionally, so every fragment shader that skips
// a name (138 in the main cache, 47 in the static one) read its later inputs from the wrong vertex output
// (fixed in shader cache v32).
// Names in the game's shaders (vertex-output / fragment-input survey of both metallib corpora): texcoord0..12,
// sys_texcoord0, sys_texoord0 (sic) and the vertex-only copy sv_clipdistance0. Locations stay at or below 30
// (Adreno 825 / Turnip: maxFragmentInputComponents = 124). Unknown names return UINT32_MAX (the caller logs them).
static uint32_t varying_location(const std::string& name) {
    struct Prefix {
        const char* prefix;
        uint32_t base, count;
    };
    static const Prefix kPrefixes[] = {
        {"texcoord", 0, 20}, {"sys_texcoord", 20, 2}, {"sys_texoord", 22, 2}, {"sv_clipdistance", 24, 2}};
    size_t d = name.size();
    while (d > 0 && name[d - 1] >= '0' && name[d - 1] <= '9') --d;
    if (d == name.size() || name.size() - d > 3) return UINT32_MAX;
    const uint32_t n = static_cast<uint32_t>(std::stoul(name.substr(d)));
    for (const auto& p : kPrefixes) {
        if (name.compare(0, d, p.prefix) == 0 && std::strlen(p.prefix) == d && n < p.count) return p.base + n;
    }
    return UINT32_MAX;
}
// First free Location for a varying whose name varying_location() does not know (logged by the caller).
static constexpr uint32_t kVaryingFallbackBase = 26;
static constexpr uint32_t kVaryingMaxLocation = 30;

// Integer varyings (air.arg_type_name "uint", "int2", "bool", "ushort4", ...) travel as flat uvec4 in both stages;
// the 32-bit lanes carry the AIR value's bits. "float*" / "half*" travel as vec4.
static bool varying_is_int(const std::string& type_name) {
    return !type_name.empty() && type_name.rfind("float", 0) != 0 && type_name.rfind("half", 0) != 0;
}

struct AirMdNode {
    bool is_str = false;
    bool is_val = false;
    std::string str;
    uint32_t val_type = 0;
    uint32_t val_idx = 0;
    std::vector<uint32_t> elems;  // 1-based indices into md_nodes
};

struct AirModule {
    uint32_t version = 2;
    std::string strtab;
    std::vector<AirType> types;
    std::vector<AirValue> values;
    std::vector<AirMdNode> md_nodes;
    std::unordered_map<std::string, std::vector<uint32_t>> named_md;

    uint32_t entry_fn_val_idx = ~0u;
    uint32_t first_local_value = 0;  // values below it are module-level; the entry function's parameters start here
    ShaderStage stage = ShaderStage::Unknown;
    std::vector<AirParamMeta> param_meta;
    std::vector<AirOutputMeta> output_meta;
    // [[early_fragment_tests]] on the fragment function (a string after the inputs node of !air.fragment).
    bool early_fragment_tests = false;

    uint32_t num_bbs = 0;
    std::vector<AirInst> insts;
    // insts[0 .. entry_uniform_prefix) are the uniform constant-load chain members hoist_uniform_constant_loads put at
    // the top of the entry block (pure, read-only, the same value in every invocation).
    uint32_t entry_uniform_prefix = 0;
    // Forward references (an operand defined later in bitcode order; legal when its block dominates the use
    // but is laid out after it): the record carries the operand's type, kept here until the value exists.
    std::unordered_map<uint32_t, uint32_t> fwd_ref_types;
    bool has_fwd_ref = false;  // a non-phi operand references a later value: emit in dominator order
};

uint64_t decode_signed_vbr(uint64_t v) {
    if (v & 1ULL) {
        uint64_t mag = v >> 1;
        return (mag == 0) ? (1ULL << 63) : static_cast<uint64_t>(-static_cast<int64_t>(mag));
    }
    return v >> 1;
}

std::string read_strtab(const std::string& st, uint64_t off, uint64_t len) {
    if (off + len > st.size()) return {};
    return st.substr(static_cast<size_t>(off), static_cast<size_t>(len));
}

// Computes size in bytes of an AIR type for GEP offset calculation & PhysicalStorageBuffer alignment.
uint64_t air_type_byte_size(const AirModule& mod, uint32_t tid) {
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
            uint64_t es = air_type_byte_size(mod, t.elems.empty() ? 0 : t.elems[0]);
            uint32_t n = t.count == 3 ? 4 : t.count;
            return es * n;
        }
        case AirType::Array: {
            uint64_t es = air_type_byte_size(mod, t.elems.empty() ? 0 : t.elems[0]);
            return es * t.count;
        }
        case AirType::Struct: {
            uint64_t off = 0;
            uint64_t max_align = 1;
            for (uint32_t f : t.elems) {
                uint64_t fsz = air_type_byte_size(mod, f);
                uint64_t fa = t.packed ? 1 : std::min<uint64_t>(16, std::max<uint64_t>(1, fsz));
                // vector/pointer align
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

uint64_t air_struct_field_offset(const AirModule& mod, uint32_t tid, uint32_t field_idx) {
    if (tid >= mod.types.size()) return 0;
    const auto& t = mod.types[tid];
    if (t.kind != AirType::Struct) return 0;
    uint64_t off = 0;
    for (uint32_t i = 0; i < t.elems.size() && i <= field_idx; ++i) {
        uint32_t f = t.elems[i];
        uint64_t fsz = air_type_byte_size(mod, f);
        uint64_t fa = t.packed ? 1 : std::min<uint64_t>(16, std::max<uint64_t>(1, fsz));
        if (!t.packed && f < mod.types.size() && mod.types[f].kind == AirType::Pointer) fa = 8;
        off = (off + fa - 1) & ~(fa - 1);
        if (i == field_idx) return off;
        off += fsz;
    }
    return off;
}

// Relative operand id as LLVM's writer emits it: (InstID - ValID) in 32-bit unsigned arithmetic, so a forward
// reference (ValID >= InstID) wraps around (BitcodeReader: ValNo = InstNum - (unsigned)Record[Slot]).
uint32_t resolve_rel_id(uint32_t cur_id, uint64_t rel_op) {
    return cur_id - static_cast<uint32_t>(rel_op);
}

bool decode_air_module(const MetallibFunction& fn, AirModule& mod, std::string& out_error) {
    mod = AirModule{};
    mod.stage = fn.stage;
    std::string pending_struct_name;
    uint32_t cur_const_type = 0;
    bool in_func = false;
    bool entry_func_decoded = false;
    uint32_t func_def_seen = 0;
    uint32_t func_inst_bb = 0;
    uint32_t func_start_val_idx = 0;
    uint32_t cur_fn_idx = 0;

    // Tail-call splice. Metal Shader Converter emits every ray-generation kernel (rgs_*, 84 in the static cache) as
    // a wrapper that loads four pointers from its argument and ends in
    //     call fastcc void @<name>.internal(...) ; ret void
    // with the whole shader in <name>.internal. The module model holds one function body, so the callee's body is
    // decoded in place of that call: its entry block continues the caller's last block, its other blocks follow.
    // A function numbers its own values from the module's value count again, so the callee's ids are translated
    // (xl below): module-level ids stay, a parameter becomes the call's argument, the rest are appended.
    std::vector<uint32_t> defined_fns;  // values of the defined functions; the k-th FUNCTION_BLOCK is the k-th's body
    uint32_t func_blocks_seen = 0;
    uint32_t inline_callee = ~0u;       // function the entry function ends in a tail call to (until its body comes)
    std::vector<uint32_t> inline_args;  // that call's arguments
    uint32_t inline_bb = 0;             // block the call was in
    uint32_t inline_bb_base = 0;        // callee block j > 0 becomes block inline_bb_base + j - 1
    uint32_t inline_value_base = 0;     // mod.values index of the callee's first own value
    bool inlining = false;

    std::vector<uint32_t> block_stack;

    bool ok = walk_llvm_bitcode(
        fn.bitcode.data(), fn.bitcode.size(),
        [&](const BitcodeRecord& ev) {
            if (ev.kind == BitcodeRecord::Kind::EnterSubblock) {
                block_stack.push_back(ev.block_id);
                if (ev.block_id == 12 /* FUNCTION_BLOCK_ID */) {
                    const uint32_t this_fn =
                        func_blocks_seen < defined_fns.size() ? defined_fns[func_blocks_seen] : ~0u;
                    ++func_blocks_seen;
                    in_func = !entry_func_decoded;
                    if (entry_func_decoded && inline_callee != ~0u && this_fn == inline_callee) {
                        in_func = inlining = true;
                        inline_callee = ~0u;
                        func_inst_bb = 0;
                        inline_value_base = static_cast<uint32_t>(mod.values.size());
                    } else if (in_func) {
                        func_inst_bb = 0;
                        func_start_val_idx = static_cast<uint32_t>(mod.values.size());
                        mod.first_local_value = func_start_val_idx;
                        // Find the matching function definition value (params belong right at func_start_val_idx)
                        while (cur_fn_idx < mod.values.size()) {
                            const auto& v = mod.values[cur_fn_idx];
                            if (v.kind == AirValue::Global && v.type_id < mod.types.size() &&
                                mod.types[v.type_id].kind == AirType::Function && v.init_id == 0 /* def */) {
                                // Add parameters as AirValues!
                                const auto& ft = mod.types[v.type_id];
                                for (size_t p = 1; p < ft.elems.size(); ++p) {
                                    AirValue pv;
                                    pv.kind = AirValue::Param;
                                    pv.type_id = ft.elems[p];
                                    pv.param_idx = static_cast<uint32_t>(p - 1);
                                    mod.values.push_back(std::move(pv));
                                }
                                mod.entry_fn_val_idx = cur_fn_idx;
                                ++cur_fn_idx;
                                break;
                            }
                            ++cur_fn_idx;
                        }
                    }
                }
                return;
            }
            if (ev.kind == BitcodeRecord::Kind::EndBlock) {
                if (!block_stack.empty()) {
                    if (block_stack.back() == 12 && in_func) {
                        in_func = false;
                        const size_t n = mod.insts.size();
                        if (inlining) {
                            inlining = false;
                        } else if (!entry_func_decoded && n >= 2 && mod.insts[n - 1].rec_code == 10 /* RET */ &&
                                   mod.insts[n - 1].args.empty() && mod.insts[n - 2].rec_code == 34 /* CALL */ &&
                                   mod.insts[n - 2].val_idx == ~0u &&
                                   mod.insts[n - 2].bb_idx == mod.insts[n - 1].bb_idx) {
                            const AirInst& call = mod.insts[n - 2];
                            const uint32_t callee = call.callee_val_idx;
                            // Only the converter's own pair <name> / <name>.internal: a fragment shader may end
                            // in a tail call to its internal irconverter_discard just as well (222 in the main
                            // cache), and that call has its own lowering. Names live in the string table at
                            // the end of the module, so it is fetched early for the few modules that get here.
                            bool is_internal_twin = false;
                            if (callee != mod.entry_fn_val_idx &&
                                std::find(defined_fns.begin(), defined_fns.end(), callee) != defined_fns.end() &&
                                mod.types[mod.values[callee].type_id].elems.size() == call.args.size() + 1) {
                                std::string strtab = mod.strtab, ignored;
                                if (strtab.empty()) {
                                    walk_llvm_bitcode(
                                        fn.bitcode.data(), fn.bitcode.size(),
                                        [&](const BitcodeRecord& r) {
                                            if (r.kind == BitcodeRecord::Kind::Record && r.ops &&
                                                r.block_id == 23 /* STRTAB_BLOCK_ID */ && r.rec_code == 1 &&
                                                r.blob && !r.blob->empty()) {
                                                strtab.assign(reinterpret_cast<const char*>(r.blob->data()),
                                                              r.blob->size());
                                            }
                                        },
                                        ignored);
                                }
                                const AirValue& ev_fn = mod.values[mod.entry_fn_val_idx];
                                const AirValue& cv_fn = mod.values[callee];
                                const std::string entry_name = read_strtab(strtab, ev_fn.strtab_off, ev_fn.strtab_len);
                                is_internal_twin = !entry_name.empty() &&
                                                   read_strtab(strtab, cv_fn.strtab_off, cv_fn.strtab_len) ==
                                                       entry_name + ".internal";
                            }
                            if (is_internal_twin) {
                                inline_callee = callee;
                                inline_args = call.args;
                                inline_bb = call.bb_idx;
                                inline_bb_base = mod.num_bbs;
                                mod.insts.pop_back();
                                mod.insts.pop_back();
                            }
                        }
                        entry_func_decoded = true;
                    }
                    block_stack.pop_back();
                }
                return;
            }
            if (!ev.ops || block_stack.empty()) return;
            uint32_t bid = ev.block_id;
            const auto& ops = *ev.ops;
            uint32_t rc = ev.rec_code;
            // Ids and blocks of the spliced callee in the merged function (identity outside the splice).
            auto xl = [&](uint32_t id) -> uint32_t {
                if (!inlining || id < func_start_val_idx) return id;
                const uint32_t local = id - func_start_val_idx;
                if (local < inline_args.size()) return inline_args[local];
                return inline_value_base + (local - static_cast<uint32_t>(inline_args.size()));
            };
            auto xbb = [&](uint32_t b) -> uint32_t {
                return !inlining ? b : (b == 0 ? inline_bb : inline_bb_base + b - 1);
            };

            if (bid == 23 /* STRTAB_BLOCK_ID */ && rc == 1 && ev.blob && !ev.blob->empty()) {
                mod.strtab.assign(reinterpret_cast<const char*>(ev.blob->data()), ev.blob->size());
            } else if (bid == 8 /* MODULE_BLOCK_ID */) {
                if (rc == 1 && !ops.empty()) {
                    mod.version = static_cast<uint32_t>(ops[0]);
                } else if (rc == 7 /* GLOBALVAR */ && ops.size() >= 5) {
                    AirValue gv;
                    gv.kind = AirValue::Global;
                    gv.strtab_off = ops[0];
                    gv.strtab_len = ops[1];
                    gv.name = read_strtab(mod.strtab, ops[0], ops[1]);
                    uint32_t raw_ty = static_cast<uint32_t>(ops[2]);
                    // ops[3] = addrspace << 2 | explicit_type << 1 | is_constant
                    uint32_t explicit_flag = static_cast<uint32_t>(ops[3]);
                    gv.type_id = raw_ty;
                    if (!(explicit_flag & 2u) && raw_ty < mod.types.size() &&
                        mod.types[raw_ty].kind == AirType::Pointer) {
                        gv.type_id = mod.types[raw_ty].pointee;
                    }
                    gv.addrspace = (explicit_flag & 2u) ? ((explicit_flag >> 2) & 0xFFFFFFu)
                                                        : (raw_ty < mod.types.size() ? mod.types[raw_ty].addrspace : 0u);
                    gv.init_id = static_cast<uint32_t>(ops[4]);
                    mod.values.push_back(std::move(gv));
                } else if (rc == 8 /* FUNCTION */ && ops.size() >= 5) {
                    AirValue fv;
                    fv.kind = AirValue::Global;
                    fv.strtab_off = ops[0];
                    fv.strtab_len = ops[1];
                    fv.name = read_strtab(mod.strtab, ops[0], ops[1]);
                    fv.type_id = static_cast<uint32_t>(ops[2]);
                    bool is_proto = (ops[4] != 0);
                    fv.init_id = is_proto ? 1u : 0u;  // 0 == defined, 1 == proto
                    if (!is_proto) {
                        ++func_def_seen;
                        defined_fns.push_back(static_cast<uint32_t>(mod.values.size()));
                    }
                    mod.values.push_back(std::move(fv));
                }
            } else if (bid == 17 /* TYPE_BLOCK_ID */) {
                AirType t;
                switch (rc) {
                    case 1: return;  // NUMENTRY
                    case 2: t.kind = AirType::Void; break;
                    case 3: t.kind = AirType::Float; t.bits = 32; break;
                    case 4: t.kind = AirType::Double; t.bits = 64; break;
                    case 5: t.kind = AirType::Metadata; break;  // LABEL
                    case 6: t.kind = AirType::Opaque; break;
                    case 7: t.kind = AirType::Int; t.bits = ops.empty() ? 32 : static_cast<uint32_t>(ops[0]); break;
                    case 8:
                        t.kind = AirType::Pointer;
                        t.pointee = ops.empty() ? 0 : static_cast<uint32_t>(ops[0]);
                        t.addrspace = ops.size() > 1 ? static_cast<uint32_t>(ops[1]) : 0;
                        break;
                    case 10: t.kind = AirType::Half; t.bits = 16; break;
                    case 11:
                        t.kind = AirType::Array;
                        t.count = ops.empty() ? 0 : static_cast<uint32_t>(ops[0]);
                        if (ops.size() > 1) t.elems.push_back(static_cast<uint32_t>(ops[1]));
                        break;
                    case 12:
                        t.kind = AirType::Vector;
                        t.count = ops.empty() ? 0 : static_cast<uint32_t>(ops[0]);
                        if (ops.size() > 1) t.elems.push_back(static_cast<uint32_t>(ops[1]));
                        break;
                    case 16: t.kind = AirType::Metadata; break;
                    case 18:
                        t.kind = AirType::Struct;
                        t.packed = !ops.empty() && ops[0] != 0;
                        for (size_t i = 1; i < ops.size(); ++i) t.elems.push_back(static_cast<uint32_t>(ops[i]));
                        break;
                    case 19:
                        pending_struct_name.clear();
                        for (uint64_t c : ops) pending_struct_name.push_back(static_cast<char>(c));
                        return;
                    case 20:
                        t.kind = AirType::Struct;
                        t.name = std::move(pending_struct_name);
                        pending_struct_name.clear();
                        t.packed = !ops.empty() && ops[0] != 0;
                        for (size_t i = 1; i < ops.size(); ++i) t.elems.push_back(static_cast<uint32_t>(ops[i]));
                        break;
                    case 21:
                        t.kind = AirType::Function;
                        for (size_t i = 1; i < ops.size(); ++i) t.elems.push_back(static_cast<uint32_t>(ops[i]));
                        break;
                    case 25:
                        t.kind = AirType::Pointer;
                        t.is_opaque_ptr = true;
                        t.addrspace = ops.empty() ? 0 : static_cast<uint32_t>(ops[0]);
                        break;
                    default:
                        t.kind = AirType::Opaque;
                        break;
                }
                mod.types.push_back(std::move(t));
            } else if (bid == 11 /* CONSTANTS_BLOCK_ID */ && (!entry_func_decoded || in_func)) {
                if (rc == 1 && !ops.empty()) {
                    cur_const_type = static_cast<uint32_t>(ops[0]);
                    return;
                }
                AirValue cv;
                cv.kind = AirValue::Const;
                cv.type_id = cur_const_type;
                if (rc == 2) {
                    cv.is_null = true;
                } else if (rc == 3 || rc == 26 /* UNDEF / POISON */) {
                    cv.is_undef = true;
                } else if (rc == 4 && !ops.empty()) {
                    uint64_t sv = decode_signed_vbr(ops[0]);
                    cv.u_val = sv;
                    cv.i_val = static_cast<int64_t>(sv);
                } else if (rc == 6 && !ops.empty()) {
                    uint32_t bits = static_cast<uint32_t>(ops[0]);
                    if (cur_const_type < mod.types.size() && mod.types[cur_const_type].kind == AirType::Half) {
                        cv.u_val = bits;
                    } else if (cur_const_type < mod.types.size() && mod.types[cur_const_type].kind == AirType::Double) {
                        double d = 0.0;
                        std::memcpy(&d, &ops[0], 8);
                        cv.f_val = d;
                    } else {
                        float f = 0.0f;
                        std::memcpy(&f, &bits, 4);
                        cv.f_val = f;
                    }
                } else if (rc == 7) {
                    for (uint64_t e : ops) cv.elems.push_back(static_cast<uint32_t>(e));
                } else if (rc == 10 /* CE_BINOP: [opcode, lhs, rhs] */ && ops.size() >= 3) {
                    cv.ce_rec_code = rc;
                    cv.ce_opcode = static_cast<uint32_t>(ops[0]);
                    cv.elems = {static_cast<uint32_t>(ops[1]), static_cast<uint32_t>(ops[2])};
                } else if (rc == 11 /* CE_CAST: [opcode, opty, opval] */ && ops.size() >= 3) {
                    cv.ce_rec_code = rc;
                    cv.ce_opcode = static_cast<uint32_t>(ops[0]);
                    cv.ce_src_elem_ty = static_cast<uint32_t>(ops[1]);
                    cv.elems = {static_cast<uint32_t>(ops[2])};
                } else if ((rc == 12 /* CE_GEP */ || rc == 20 /* CE_INBOUNDS_GEP */) && ops.size() >= 2) {
                    cv.ce_rec_code = rc;
                    size_t i = 0;
                    if (ops.size() % 2 == 1) {
                        cv.ce_src_elem_ty = static_cast<uint32_t>(ops[i++]);
                    } else if (ops[0] < mod.types.size() && mod.types[ops[0]].kind == AirType::Pointer) {
                        cv.ce_src_elem_ty = mod.types[ops[0]].pointee;
                    }
                    for (; i + 1 < ops.size(); i += 2) {
                        cv.elems.push_back(static_cast<uint32_t>(ops[i + 1]));
                    }
                } else if (rc == 22) {
                    cv.data_words = ops;
                } else if ((rc == 8 || rc == 9)) {
                    for (uint64_t e : ops) cv.data_words.push_back(e);
                } else {
                    CYP_LOGW("AIR2SPV", "%s: unhandled CONSTANTS_BLOCK_ID rc=%u (%zu ops)",
                             fn.name.c_str(), rc, ops.size());
                }
                if (inlining && rc != 22 && rc != 8 && rc != 9) {  // operands of the callee's own constants
                    for (uint32_t& e : cv.elems) e = xl(e);
                }
                mod.values.push_back(std::move(cv));
            } else if (bid == 15 /* METADATA_BLOCK_ID */) {
                if (rc == 35 /* STRINGS */ && ops.size() >= 2 && ev.blob && ops[1] <= ev.blob->size()) {
                    const uint8_t* bdata = ev.blob->data();
                    size_t str_pos = static_cast<size_t>(ops[1]);
                    size_t bit_pos = 0;
                    auto read_bits = [&](uint32_t n) -> uint64_t {
                        uint64_t out = 0;
                        for (uint32_t i = 0; i < n; ++i) {
                            size_t by = bit_pos >> 3;
                            if (by >= ops[1]) return out;
                            out |= static_cast<uint64_t>((bdata[by] >> (bit_pos & 7)) & 1) << i;
                            ++bit_pos;
                        }
                        return out;
                    };
                    auto read_vbr6 = [&]() -> uint64_t {
                        uint64_t res = 0, sh = 0;
                        while (true) {
                            uint64_t p = read_bits(6);
                            res |= (p & 31ULL) << sh;
                            if (!(p & 32ULL)) return res;
                            sh += 5;
                        }
                    };
                    for (uint64_t s = 0; s < ops[0]; ++s) {
                        uint64_t L = read_vbr6();
                        AirMdNode mn;
                        mn.is_str = true;
                        if (str_pos + L <= ev.blob->size()) {
                            mn.str.assign(reinterpret_cast<const char*>(bdata + str_pos), static_cast<size_t>(L));
                        }
                        str_pos += static_cast<size_t>(L);
                        mod.md_nodes.push_back(std::move(mn));
                    }
                } else if (rc == 1 /* OLD STRING */) {
                    AirMdNode mn;
                    mn.is_str = true;
                    for (uint64_t c : ops) mn.str.push_back(static_cast<char>(c));
                    mod.md_nodes.push_back(std::move(mn));
                } else if (rc == 2 /* VALUE */ && ops.size() >= 2) {
                    AirMdNode mn;
                    mn.is_val = true;
                    mn.val_type = static_cast<uint32_t>(ops[0]);
                    mn.val_idx = static_cast<uint32_t>(ops[1]);
                    mod.md_nodes.push_back(std::move(mn));
                } else if (rc == 3 /* NODE */ || rc == 12 /* DISTINCT_NODE */) {
                    AirMdNode mn;
                    for (uint64_t e : ops) mn.elems.push_back(static_cast<uint32_t>(e));
                    mod.md_nodes.push_back(std::move(mn));
                } else if (rc == 4 /* NAME */) {
                    pending_struct_name.clear();
                    for (uint64_t c : ops) pending_struct_name.push_back(static_cast<char>(c));
                } else if (rc == 10 /* NAMED_NODE */ && !pending_struct_name.empty()) {
                    auto& dst = mod.named_md[pending_struct_name];
                    for (uint64_t e : ops) dst.push_back(static_cast<uint32_t>(e));
                    pending_struct_name.clear();
                }
            } else if (bid == 12 /* FUNCTION_BLOCK_ID */ && in_func) {
                if (rc == 1 /* DECLAREBLOCKS */ && !ops.empty()) {
                    mod.num_bbs = inlining ? inline_bb_base + static_cast<uint32_t>(ops[0]) - 1
                                           : static_cast<uint32_t>(ops[0]);
                    return;
                }
                // real_id: where this instruction's value lands. cur_id: its number in the function being read
                // (the same thing, except in a spliced callee), which relative operands count back from.
                const uint32_t real_id = static_cast<uint32_t>(mod.values.size());
                const uint32_t cur_id =
                    inlining ? func_start_val_idx + static_cast<uint32_t>(inline_args.size()) +
                                   (real_id - inline_value_base)
                             : real_id;
                AirInst inst;
                inst.bb_idx = xbb(func_inst_bb);
                inst.rec_code = rc;
                bool produces_val = true;

                // Operand readers mirroring LLVM's writer. pushValueAndType operands (vt) carry the operand's
                // type after the id when they are forward references; pushValue operands (v) never do (their
                // type follows from another operand). Reading a forward vt operand as a plain id shifts every
                // later field of the record.
                size_t pos = 0;
                auto vt = [&]() -> uint32_t {
                    if (pos >= ops.size()) return UINT32_MAX;
                    const uint32_t id = resolve_rel_id(cur_id, ops[pos++]);
                    if (id >= cur_id) {
                        if (pos < ops.size()) mod.fwd_ref_types[xl(id)] = static_cast<uint32_t>(ops[pos++]);
                        mod.has_fwd_ref = true;
                    }
                    return xl(id);
                };
                auto v = [&]() -> uint32_t {
                    if (pos >= ops.size()) return UINT32_MAX;
                    const uint32_t id = resolve_rel_id(cur_id, ops[pos++]);
                    if (id >= cur_id) mod.has_fwd_ref = true;
                    return xl(id);
                };
                auto lit = [&]() -> uint32_t { return pos < ops.size() ? static_cast<uint32_t>(ops[pos++]) : 0u; };
                auto type_of = [&](uint32_t id) -> uint32_t {
                    if (id < mod.values.size()) return mod.values[id].type_id;
                    auto it = mod.fwd_ref_types.find(id);
                    return it != mod.fwd_ref_types.end() ? it->second : 0u;
                };

                switch (rc) {
                    case 2: /* BINOP: [opval(vt), opval(v), opcode, (flags)] */ {
                        if (ops.size() < 3) break;
                        inst.args.push_back(vt());
                        inst.args.push_back(v());
                        inst.op_kind = lit();
                        inst.explicit_type = type_of(inst.args[0]);
                        break;
                    }
                    case 3: /* CAST: [opval(vt), destty, castopc] */ {
                        if (ops.size() < 3) break;
                        inst.args.push_back(vt());
                        inst.explicit_type = lit();
                        inst.op_kind = lit();
                        break;
                    }
                    case 5: /* SELECT */
                    case 29: /* VSELECT: [true(vt), false(v), cond(vt)] */ {
                        if (ops.size() < 3) break;
                        inst.args.push_back(vt());  // true
                        inst.args.push_back(v());   // false
                        inst.args.push_back(vt());  // cond
                        inst.explicit_type = type_of(inst.args[0]);
                        break;
                    }
                    case 6: /* EXTRACTELT: [vec(vt), idx(vt)] */ {
                        if (ops.size() < 2) break;
                        inst.args.push_back(vt());  // vec
                        inst.args.push_back(vt());  // idx
                        uint32_t vty = type_of(inst.args[0]);
                        if (vty < mod.types.size() && !mod.types[vty].elems.empty()) {
                            inst.explicit_type = mod.types[vty].elems[0];
                        }
                        break;
                    }
                    case 7: /* INSERTELT: [vec(vt), elt(v), idx(vt)] */ {
                        if (ops.size() < 3) break;
                        inst.args.push_back(vt());  // vec
                        inst.args.push_back(v());   // elt
                        inst.args.push_back(vt());  // idx
                        inst.explicit_type = type_of(inst.args[0]);
                        break;
                    }
                    case 8: /* SHUFFLEVEC: [v0(vt), v1(v), mask(vt)] */ {
                        if (ops.size() < 3) break;
                        inst.args.push_back(vt());
                        inst.args.push_back(v());
                        inst.args.push_back(vt());
                        // Result type: <mask_len x elem(v0)>; find it in the module type table.
                        uint32_t v0t = type_of(inst.args[0]);
                        uint32_t mt = type_of(inst.args[2]);
                        inst.explicit_type = v0t;
                        if (v0t < mod.types.size() && mt < mod.types.size() && !mod.types[v0t].elems.empty()) {
                            uint32_t elem = mod.types[v0t].elems[0];
                            uint32_t n = mod.types[mt].count;
                            for (uint32_t ti = 0; ti < mod.types.size(); ++ti) {
                                const auto& tt = mod.types[ti];
                                if (tt.kind == AirType::Vector && tt.count == n && !tt.elems.empty() && tt.elems[0] == elem) {
                                    inst.explicit_type = ti;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                    case 10: /* RET */ {
                        produces_val = false;
                        if (!ops.empty()) inst.args.push_back(vt());
                        ++func_inst_bb;
                        break;
                    }
                    case 11: /* BR */ {
                        produces_val = false;
                        if (ops.size() == 1) {
                            inst.args.push_back(xbb(static_cast<uint32_t>(ops[0])));  // target BB
                        } else if (ops.size() >= 3) {
                            inst.args.push_back(xbb(static_cast<uint32_t>(ops[0])));  // true BB
                            inst.args.push_back(xbb(static_cast<uint32_t>(ops[1])));  // false BB
                            pos = 2;
                            inst.args.push_back(v());  // cond
                        }
                        ++func_inst_bb;
                        break;
                    }
                    case 12: /* SWITCH */ {
                        produces_val = false;
                        // LLVM writer: [opty, cond(rel), default_bb, (case_value_id(abs), case_bb)*]
                        if (ops.size() >= 3) {
                            inst.explicit_type = static_cast<uint32_t>(ops[0]);
                            pos = 1;
                            inst.args.push_back(v());  // cond
                            inst.args.push_back(xbb(static_cast<uint32_t>(ops[2])));  // default BB
                            for (size_t i = 3; i + 1 < ops.size(); i += 2) {
                                uint64_t case_val = 0;
                                uint32_t cvid = xl(static_cast<uint32_t>(ops[i]));
                                if (cvid < mod.values.size()) case_val = mod.values[cvid].u_val;
                                inst.switch_cases.emplace_back(case_val, xbb(static_cast<uint32_t>(ops[i + 1])));
                            }
                        }
                        ++func_inst_bb;
                        break;
                    }
                    case 16: /* PHI */ {
                        if (!ops.empty()) {
                            inst.explicit_type = static_cast<uint32_t>(ops[0]);
                            for (size_t i = 1; i + 1 < ops.size(); i += 2) {
                                int64_t rel = static_cast<int64_t>(decode_signed_vbr(ops[i]));
                                int64_t target = static_cast<int64_t>(cur_id) - rel;
                                if (inlining && target >= 0) target = xl(static_cast<uint32_t>(target));
                                inst.phi_incoming.emplace_back(target, xbb(static_cast<uint32_t>(ops[i + 1])));
                            }
                        }
                        break;
                    }
                    case 19: /* ALLOCA */ {
                        if (ops.size() >= 4) {
                            inst.explicit_type = static_cast<uint32_t>(ops[1]);  // pointer type or elem type
                            uint32_t flags = static_cast<uint32_t>(ops[3]);
                            if (flags & (1u << 6)) {
                                // Explicit elem type stored in ops[0]
                                inst.op_kind = static_cast<uint32_t>(ops[0]);
                            }
                        }
                        break;
                    }
                    case 20: /* LOAD */ {
                        // [ptr(vt), ty, align, vol]
                        if (ops.size() >= 4) {
                            inst.args.push_back(vt());
                            inst.explicit_type = lit();
                        }
                        break;
                    }
                    case 24: /* OLD STORE: [ptr(vt), val(v), align, vol] */ {
                        produces_val = false;
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());  // ptr
                            inst.args.push_back(v());   // val
                        }
                        break;
                    }
                    case 44: /* STORE: [ptr(vt), val(vt), align, vol] */ {
                        produces_val = false;
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());  // ptr
                            inst.args.push_back(vt());  // val
                        }
                        break;
                    }
                    case 26: /* EXTRACTVAL: [agg(vt), indices...] */ {
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());
                            for (size_t i = pos; i < ops.size(); ++i) inst.indices.push_back(static_cast<uint32_t>(ops[i]));
                            uint32_t agg_t = type_of(inst.args[0]);
                            for (uint32_t idx : inst.indices) {
                                if (agg_t < mod.types.size() && idx < mod.types[agg_t].elems.size()) {
                                    agg_t = mod.types[agg_t].elems[idx];
                                }
                            }
                            inst.explicit_type = agg_t;
                        }
                        break;
                    }
                    case 27: /* INSERTVAL: [agg(vt), val(vt), indices...] */ {
                        if (ops.size() >= 3) {
                            inst.args.push_back(vt());  // agg
                            inst.args.push_back(vt());  // val
                            for (size_t i = pos; i < ops.size(); ++i) inst.indices.push_back(static_cast<uint32_t>(ops[i]));
                            inst.explicit_type = type_of(inst.args[0]);
                        }
                        break;
                    }
                    case 28: /* CMP2: [lhs(vt), rhs(v), pred, (flags)] */ {
                        if (ops.size() >= 3) {
                            inst.args.push_back(vt());
                            inst.args.push_back(v());
                            inst.op_kind = lit();  // predicate
                            // Type is bool or vector<N x bool>
                            inst.explicit_type = type_of(inst.args[0]);
                        }
                        break;
                    }
                    case 34: /* CALL */ {
                        // CALL: [attr, ccinfo, (fmf if bit 17), (explicit fn_type if bit 15), callee(vt), fixed args(v)...]
                        if (ops.size() >= 3) {
                            uint64_t ccinfo = ops[1];
                            pos = 2;
                            if (ccinfo & (1ULL << 17)) {
                                if (pos < ops.size()) ++pos;  // FastMathFlags
                            }
                            uint32_t fn_ty_id = UINT32_MAX;
                            if (ccinfo & (1ULL << 15)) {
                                if (pos < ops.size()) fn_ty_id = static_cast<uint32_t>(ops[pos++]);
                            }
                            if (pos < ops.size()) {
                                inst.callee_val_idx = vt();
                                while (pos < ops.size()) inst.args.push_back(v());  // AIR calls are never varargs
                            }
                            if (fn_ty_id == UINT32_MAX && inst.callee_val_idx < mod.values.size()) {
                                fn_ty_id = mod.values[inst.callee_val_idx].type_id;
                            }
                            if (fn_ty_id < mod.types.size() && mod.types[fn_ty_id].kind == AirType::Function &&
                                !mod.types[fn_ty_id].elems.empty()) {
                                inst.explicit_type = mod.types[fn_ty_id].elems[0];
                                if (mod.types[inst.explicit_type].kind == AirType::Void) produces_val = false;
                            }
                        }
                        break;
                    }
                    case 43: /* GEP: [inbounds, source elem ty, operands(vt)...] */ {
                        if (ops.size() >= 3) {
                            inst.op_kind = lit();        // inbounds
                            inst.explicit_type = lit();  // source element type
                            while (pos < ops.size()) inst.args.push_back(vt());
                        }
                        break;
                    }
                    case 56: /* UNOP: [opval(vt), opcode, (fmf)] */ {
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());
                            inst.op_kind = lit();  // 0 == fneg
                            inst.explicit_type = type_of(inst.args[0]);
                        }
                        break;
                    }
                    case 58: /* FREEZE: [opval(vt)] -> value passthrough */ {
                        if (!ops.empty()) {
                            inst.args.push_back(vt());
                            inst.explicit_type = type_of(inst.args[0]);
                        }
                        break;
                    }
                    case 59: /* ATOMICRMW: [ptr(vt), val(vt), op, volatile, ordering, ssid, align] */ {
                        if (ops.size() >= 3) {
                            inst.args.push_back(vt());  // ptr
                            inst.args.push_back(vt());  // val
                            inst.op_kind = lit();
                            inst.explicit_type = type_of(inst.args[1]);
                        }
                        break;
                    }
                    case 15: /* UNREACHABLE */ {
                        produces_val = false;
                        ++func_inst_bb;
                        break;
                    }
                    default:
                        CYP_LOGD("AIR2SPV", "unhandled func rec %u nops=%zu", rc, ops.size());
                        produces_val = false;
                        break;
                }

                if (produces_val) {
                    inst.val_idx = real_id;
                    AirValue iv;
                    iv.kind = AirValue::Inst;
                    iv.type_id = (rc == 19 /* ALLOCA */) ? inst.explicit_type : inst.explicit_type;
                    if (rc == 19) iv.local_alloca_elem_air_type = inst.op_kind ? inst.op_kind : inst.explicit_type;
                    if (rc == 28 /* CMP2 */) {
                        // explicit_type holds the operand type; the value itself is i1 / <N x i1>.
                        uint32_t n = 0;
                        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Vector) {
                            n = mod.types[inst.explicit_type].count;
                        }
                        for (uint32_t ti = 0; ti < mod.types.size(); ++ti) {
                            const auto& tt = mod.types[ti];
                            bool is_i1 = tt.kind == AirType::Int && tt.bits == 1;
                            if (n == 0 && is_i1) { iv.type_id = ti; break; }
                            if (n != 0 && tt.kind == AirType::Vector && tt.count == n && !tt.elems.empty() &&
                                tt.elems[0] < mod.types.size() && mod.types[tt.elems[0]].kind == AirType::Int &&
                                mod.types[tt.elems[0]].bits == 1) {
                                iv.type_id = ti;
                                break;
                            }
                        }
                    }
                    mod.values.push_back(std::move(iv));
                } else {
                    inst.val_idx = ~0u;  // void instruction (AirInst defaults to 0, which is a real value id)
                }
                mod.insts.push_back(std::move(inst));
            }
        },
        out_error);

    if (!ok || mod.entry_fn_val_idx == ~0u) {
        if (out_error.empty()) out_error = "No entry function body decoded";
        return false;
    }
    if (inline_callee != ~0u) {  // the call and the ret are already gone: the module has no end
        out_error = "The body of the function the entry function tail-calls does not follow it in the module";
        return false;
    }

    // Resolve symbol names from STRTAB_BLOCK (which typically appears at the end of the module).
    if (!mod.strtab.empty()) {
        for (auto& v : mod.values) {
            if (v.kind == AirValue::Global && v.name.empty() && v.strtab_len > 0) {
                v.name = read_strtab(mod.strtab, v.strtab_off, v.strtab_len);
            }
        }
    }

    // Parse AIR metadata (!air.vertex / !air.fragment / !air.kernel)
    auto get_md_str = [&](uint32_t one_based_id) -> const std::string& {
        static const std::string empty;
        if (one_based_id == 0 || one_based_id > mod.md_nodes.size()) return empty;
        return mod.md_nodes[one_based_id - 1].str;
    };
    const char* stage_md_name =
        (mod.stage == ShaderStage::Vertex) ? "air.vertex" :
        (mod.stage == ShaderStage::Fragment) ? "air.fragment" : "air.kernel";
    auto mit = mod.named_md.find(stage_md_name);
    if (mit != mod.named_md.end() && !mit->second.empty()) {
        uint32_t root_idx = mit->second[0];  // NAMED_NODE stores 0-based metadata node indices
        if (root_idx < mod.md_nodes.size()) {
            const auto& root = mod.md_nodes[root_idx];
            // root.elems: [entry_fn_md, outputs_node, inputs_node, function attributes...]
            // Attributes are strings (kernels carry a metadata node there instead, which reads as an empty string).
            // The only one in the game's shaders is "early_fragment_tests" (439 times in shadermetal_final.cache):
            // Metal then runs the depth / stencil tests and their writes before the fragment function, so the
            // function's buffer and texture writes happen only for fragments that pass. Without the execution mode
            // Vulkan runs them after it, and a function with side effects has to run for hidden fragments too.
            for (size_t k = 3; k < root.elems.size(); ++k) {
                const std::string& attr = get_md_str(root.elems[k]);
                if (attr.empty()) continue;
                if (attr == "early_fragment_tests" && mod.stage == ShaderStage::Fragment) {
                    mod.early_fragment_tests = true;
                } else {
                    CYP_LOGW("AIR2SPV", "%s: function attribute '%s' of !%s is not handled", fn.name.c_str(),
                             attr.c_str(), stage_md_name);
                }
            }
            if (root.elems.size() >= 2 && root.elems[1] > 0 && root.elems[1] <= mod.md_nodes.size()) {
                const auto& outs = mod.md_nodes[root.elems[1] - 1];
                for (uint32_t fidx = 0; fidx < outs.elems.size(); ++fidx) {
                    uint32_t oid = outs.elems[fidx];
                    if (oid == 0 || oid > mod.md_nodes.size()) continue;
                    const auto& onode = mod.md_nodes[oid - 1];
                    AirOutputMeta om;
                    om.field_idx = fidx;
                    for (size_t k = 0; k < onode.elems.size(); ++k) {
                        const std::string& s = get_md_str(onode.elems[k]);
                        if (s == "air.position" || s == "air.depth" || s == "air.sample_mask" || s == "air.stencil" ||
                            s == "air.clip_distance") {
                            om.semantic = s;
                        } else if (s == "air.vertex_output" && k + 1 < onode.elems.size()) {
                            om.semantic = s;
                            const std::string& u = get_md_str(onode.elems[k + 1]);  // "user(texcoord3)"
                            if (u.size() > 6 && u.rfind("user(", 0) == 0 && u.back() == ')') {
                                om.user_name = u.substr(5, u.size() - 6);
                            }
                        } else if (s == "air.clip_distance_array_size" && k + 1 < onode.elems.size()) {
                            uint32_t mid = onode.elems[k + 1];
                            if (mid > 0 && mid <= mod.md_nodes.size() && mod.md_nodes[mid - 1].is_val) {
                                uint32_t vid = mod.md_nodes[mid - 1].val_idx;
                                if (vid < mod.values.size()) om.clip_array_size = static_cast<uint32_t>(mod.values[vid].u_val);
                            }
                        } else if (s == "air.depth_qualifier" && k + 1 < onode.elems.size()) {
                            om.depth_qualifier = get_md_str(onode.elems[k + 1]);
                        } else if (s == "air.arg_type_name" && k + 1 < onode.elems.size()) {
                            om.type_name = get_md_str(onode.elems[k + 1]);
                        } else if (s == "air.render_target") {
                            om.semantic = s;
                            if (k + 1 < onode.elems.size() && onode.elems[k + 1] > 0 &&
                                onode.elems[k + 1] <= mod.md_nodes.size()) {
                                uint32_t rtid = mod.md_nodes[onode.elems[k + 1] - 1].val_idx;
                                if (rtid < mod.values.size()) om.render_target = static_cast<uint32_t>(mod.values[rtid].u_val);
                            }
                            // !{!"air.render_target", i32 <color>, i32 <index>, ...}
                            if (k + 2 < onode.elems.size() && onode.elems[k + 2] > 0 &&
                                onode.elems[k + 2] <= mod.md_nodes.size()) {
                                uint32_t ixid = mod.md_nodes[onode.elems[k + 2] - 1].val_idx;
                                if (ixid < mod.values.size()) om.rt_index = static_cast<uint32_t>(mod.values[ixid].u_val);
                            }
                        } else if (s == "air.arg_name" && k + 1 < onode.elems.size()) {
                            om.arg_name = get_md_str(onode.elems[k + 1]);
                        }
                    }
                    mod.output_meta.push_back(std::move(om));
                }
            }
            size_t inp_slot = (root.elems.size() >= 3) ? root.elems[2] : 0;
            if (inp_slot > 0 && inp_slot <= mod.md_nodes.size()) {
                const auto& inps = mod.md_nodes[inp_slot - 1];
                for (uint32_t iid : inps.elems) {
                    if (iid == 0 || iid > mod.md_nodes.size()) continue;
                    const auto& inode = mod.md_nodes[iid - 1];
                    if (inode.elems.empty()) continue;
                    AirParamMeta pm;
                    uint32_t a0 = inode.elems[0];
                    if (a0 > 0 && a0 <= mod.md_nodes.size() && mod.md_nodes[a0 - 1].is_val) {
                        uint32_t vid = mod.md_nodes[a0 - 1].val_idx;
                        if (vid < mod.values.size()) pm.arg_idx = static_cast<uint32_t>(mod.values[vid].u_val);
                    }
                    // Every semantic the parameter materializer understands. Anything else used to be dropped
                    // here and the parameter silently became 0 -- e.g. air.thread_index_in_threadgroup in 309
                    // compute shaders, so "if (tindex == 0)" ran in every thread (cs:9e8b appended each tile
                    // 64x, overran its list into the indirect-args buffer -> giant dispatch -> DEVICE_LOST).
                    static const char* const kKnownSemantics[] = {
                        "air.vertex_id", "air.instance_id", "air.position", "air.buffer", "air.indirect_buffer",
                        "air.texture", "air.sampler", "air.fragment_input",
                        "air.thread_position_in_grid", "air.thread_position_in_threadgroup",
                        "air.threadgroup_position_in_grid", "air.thread_index_in_threadgroup",
                        "air.threads_per_threadgroup", "air.threadgroups_per_grid", "air.threads_per_grid",
                        "air.thread_index_in_simdgroup", "air.simdgroup_index_in_threadgroup",
                        "air.thread_index_in_quadgroup", "air.threads_per_simdgroup",
                        // [[attribute(n)]] stage-in (location_index = n; Metal Shader Converter starts at 11)
                        // and [[front_facing]]: read as 0 until 0.1.15 -- every stage-in vertex position was 0.
                        "air.vertex_input", "air.front_facing"};
                    auto known = [](const std::string& s) {
                        for (const char* n : kKnownSemantics) {
                            if (s == n) return true;
                        }
                        return false;
                    };
                    for (size_t k = 1; k < inode.elems.size(); ++k) {
                        const std::string& s = get_md_str(inode.elems[k]);
                        if (known(s)) {
                            pm.semantic = s;
                        } else if (k == 1 && s.rfind("air.", 0) == 0) {
                            pm.unknown = s;
                        } else if (s == "air.location_index" && k + 1 < inode.elems.size()) {
                            uint32_t mid = inode.elems[k + 1];
                            if (mid > 0 && mid <= mod.md_nodes.size() && mod.md_nodes[mid - 1].is_val) {
                                uint32_t vid = mod.md_nodes[mid - 1].val_idx;
                                if (vid < mod.values.size()) pm.location_idx = static_cast<uint32_t>(mod.values[vid].u_val);
                            }
                        } else if (s == "air.arg_unused") {
                            pm.unused = true;
                        } else if (s == "air.arg_type_name" && k + 1 < inode.elems.size()) {
                            pm.type_name = get_md_str(inode.elems[k + 1]);
                        } else if (s.size() > 6 && s.rfind("user(", 0) == 0 && s.back() == ')') {
                            pm.user_name = s.substr(5, s.size() - 6);
                        } else if (s == "air.flat") {
                            pm.interp_flat = true;
                        } else if (s == "air.no_perspective") {
                            pm.interp_no_perspective = true;
                        } else if (s == "air.centroid") {
                            pm.interp_centroid = true;
                        } else if (s == "air.sample") {
                            pm.interp_sample = true;
                        }
                    }
                    mod.param_meta.push_back(std::move(pm));
                }
            }
        }
    }

    return true;
}

// Uniform constant-buffer loads hoisted into the entry block.
//
// A `constant` (addrspace 2) load at a constant offset from a uniform root (a buffer parameter, or a pointer
// loaded from constant memory at a uniform address, e.g. a cbuffer pointer out of the top-level argument buffer)
// reads the same value in every invocation. ir3 keeps such values in the constant file only when nir_opt_preamble
// can move them into the preamble, and it moves a load out of non-uniform control flow (or out of any loop) only
// when the load is ACCESS_CAN_SPECULATE, which spirv_to_nir never sets for PhysicalStorageBuffer loads. So the
// cbuffer reads inside per-pixel branches stayed in the main shader: a 64-bit root copied into a register pair, a
// round trip to memory, and the result in full per-fiber registers (fs:7249, the 1080p lighting pass: 128 such
// scalar loads in 24 blocks, 48 registers / 4 waves, log 125910).
//
// Executing them unconditionally is safe: constant memory is read-only for the whole draw / dispatch, the root is
// guarded (nil / wild roots read the null buffer's zero region, whose size covers every offset allowed here), and
// the offsets stay inside 64 KiB, the cbuffer size limit of the D3D-style code these shaders come from. Moving them
// to the end of the entry block (it dominates every block) puts them in uniform control flow, where Turnip's
// preamble pass picks them up. kHoistBudgetWords bounds the constant-file space they can claim; a load the
// preamble does not take would stay live from the top of the shader.
//
// Since v37 the pass also orders every uniform constant-load chain of the entry block (hoisted or not, also in
// single-block shaders) by load level at the top of the entry block; see the comment above kLevelBudgetWords.
void hoist_uniform_constant_loads(AirModule& mod, const std::string& fn_name) {
    static const bool disabled = [] {
        const char* e = std::getenv("CYP_NO_CONST_HOIST");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (disabled) return;
    // 64 vec4 of constant file. The a7xx FS / CS constant file holds ~448-512 vec4; fs:7249 used 16 vec4 of push
    // constants + preamble and ~31 vec4 of immediates (log 125910), so the preamble takes all of them.
    constexpr uint32_t kHoistBudgetWords = 256;
    constexpr int64_t kMaxCbufferBytes = 0x10000;
    const size_t nv = mod.values.size();
    const size_t ni = mod.insts.size();
    std::vector<int32_t> def(nv, -1);
    for (size_t i = 0; i < ni; ++i) {
        const uint32_t vi = mod.insts[i].val_idx;
        if (vi < nv) def[vi] = static_cast<int32_t>(i);
    }
    auto inst_of = [&](uint32_t vid) -> const AirInst* {
        return (vid < nv && def[vid] >= 0) ? &mod.insts[static_cast<size_t>(def[vid])] : nullptr;
    };
    auto is_plain_const = [&](uint32_t vid) {
        if (vid >= nv) return false;
        const AirValue& v = mod.values[vid];
        return v.kind == AirValue::Const && v.ce_rec_code == 0 && !v.is_undef && v.elems.empty() &&
               v.data_words.empty();
    };
    auto type_kind = [&](uint32_t tid) { return tid < mod.types.size() ? mod.types[tid].kind : AirType::Void; };
    // Address space of a pointer value (GEP values carry their source element type, so look through to the base).
    auto ptr_as = [&](auto& self, uint32_t vid, int depth) -> int {
        if (vid >= nv || depth > 16) return -1;
        if (const AirInst* d = inst_of(vid); d != nullptr && d->rec_code == 43 /* GEP */ && !d->args.empty()) {
            return self(self, d->args[0], depth + 1);
        }
        const uint32_t t = mod.values[vid].type_id;
        return type_kind(t) == AirType::Pointer ? static_cast<int>(mod.types[t].addrspace) : -1;
    };
    // Byte offset of a constant-index GEP from its base (false when an index is not a constant).
    auto gep_const_offset = [&](const AirInst& g, int64_t& off) -> bool {
        uint32_t cur = g.explicit_type;
        for (size_t k = 1; k < g.args.size(); ++k) {
            if (!is_plain_const(g.args[k])) return false;
            const AirValue& iv = mod.values[g.args[k]];
            if (k == 1) {
                off += iv.i_val * static_cast<int64_t>(air_type_byte_size(mod, cur));
                continue;
            }
            if (cur >= mod.types.size()) return false;
            const AirType& ct = mod.types[cur];
            if (ct.kind == AirType::Struct) {
                const uint32_t f = static_cast<uint32_t>(iv.u_val);
                if (f >= ct.elems.size()) return false;
                off += static_cast<int64_t>(air_struct_field_offset(mod, cur, f));
                cur = ct.elems[f];
            } else if ((ct.kind == AirType::Array || ct.kind == AirType::Vector) && !ct.elems.empty()) {
                off += iv.i_val * static_cast<int64_t>(air_type_byte_size(mod, ct.elems[0]));
                cur = ct.elems[0];
            } else {
                return false;
            }
        }
        return true;
    };
    // Uniform constant-memory address: (root, byte offset from root). Roots are buffer parameters and pointers
    // loaded from constant memory at a uniform address.
    std::vector<uint8_t> memo(nv, 0);  // 0 unknown, 1 uniform, 2 not
    std::vector<int64_t> memo_off(nv, 0);
    auto uniform_addr = [&](auto& self, uint32_t vid, int depth) -> bool {
        if (vid >= nv || depth > 32) return false;
        if (memo[vid] != 0) return memo[vid] == 1;
        bool ok = false;
        int64_t off = 0;
        const AirValue& v = mod.values[vid];
        if (v.kind == AirValue::Param) {
            ok = type_kind(v.type_id) == AirType::Pointer && mod.types[v.type_id].addrspace == 2;
        } else if (const AirInst* d = inst_of(vid); d != nullptr && !d->args.empty()) {
            if (d->rec_code == 43 /* GEP */) {
                ok = self(self, d->args[0], depth + 1) && gep_const_offset(*d, off);
                if (ok) off += memo_off[d->args[0]];
            } else if (d->rec_code == 3 /* CAST */ && d->op_kind == 11 /* BITCAST */ &&
                       type_kind(d->explicit_type) == AirType::Pointer) {
                ok = self(self, d->args[0], depth + 1);
                if (ok) off = memo_off[d->args[0]];
            } else if (d->rec_code == 20 /* LOAD */ && type_kind(d->explicit_type) == AirType::Pointer &&
                       ptr_as(ptr_as, d->args[0], 0) == 2) {
                // A pointer read from constant memory at a uniform address is a new root.
                ok = self(self, d->args[0], depth + 1) && memo_off[d->args[0]] >= 0 &&
                     memo_off[d->args[0]] + 8 <= kMaxCbufferBytes;
            }
        }
        memo[vid] = ok ? 1 : 2;
        memo_off[vid] = off;
        return ok;
    };
    // Words of a hoistable load result (0: not a scalar / small vector / pointer).
    auto load_words = [&](uint32_t tid) -> uint32_t {
        if (tid >= mod.types.size()) return 0;
        const AirType& t = mod.types[tid];
        switch (t.kind) {
            case AirType::Int:
            case AirType::Float:
            case AirType::Half:
            case AirType::Double:
                return t.bits > 32 || t.kind == AirType::Double ? 2u : 1u;
            case AirType::Pointer:
                return 2;
            case AirType::Vector: {
                const uint64_t bytes = air_type_byte_size(mod, tid);
                if (t.elems.empty() || bytes > 16) return 0;
                const AirType::Kind ek = type_kind(t.elems[0]);
                if (ek != AirType::Int && ek != AirType::Float && ek != AirType::Half) return 0;
                return static_cast<uint32_t>((bytes + 3) / 4);
            }
            default:
                return 0;
        }
    };

    // A load of `w` words from constant memory at a uniform address within the cbuffer limit (scalar, small vector or
    // pointer result).
    auto uniform_const_load = [&](const AirInst& in) -> bool {
        if (in.rec_code != 20 /* LOAD */ || in.args.empty() || in.val_idx >= nv) return false;
        const uint32_t w = load_words(in.explicit_type);
        if (w == 0 || ptr_as(ptr_as, in.args[0], 0) != 2 || !uniform_addr(uniform_addr, in.args[0], 0)) return false;
        const int64_t off = memo_off[in.args[0]];
        return off >= 0 && off + 4 * static_cast<int64_t>(w) <= kMaxCbufferBytes;
    };

    std::vector<uint8_t> hoist(ni, 0);
    uint32_t budget = kHoistBudgetWords, n_loads = 0, n_words = 0;
    // Marks the not-yet-hoisted address chain of `vid` (outside the entry block); returns the load words it adds.
    auto chain_words = [&](auto& self, uint32_t vid, std::vector<int32_t>& out, int depth) -> uint32_t {
        if (depth > 32) return 0;
        const AirInst* d = inst_of(vid);
        if (d == nullptr || d->bb_idx == 0) return 0;
        const int32_t ii = def[vid];
        if (hoist[static_cast<size_t>(ii)] || std::find(out.begin(), out.end(), ii) != out.end()) return 0;
        uint32_t w = d->rec_code == 20 /* LOAD */ ? load_words(d->explicit_type) : 0;
        if (!d->args.empty()) w += self(self, d->args[0], out, depth + 1);
        out.push_back(ii);
        return w;
    };
    if (mod.num_bbs > 1) {
        for (size_t i = 0; i < ni; ++i) {
            const AirInst& in = mod.insts[i];
            if (in.bb_idx == 0 || hoist[i] || !uniform_const_load(in)) continue;
            std::vector<int32_t> chain;
            const uint32_t cw = chain_words(chain_words, in.val_idx, chain, 0);
            if (cw > budget) continue;
            budget -= cw;
            n_words += cw;
            for (int32_t c : chain) {
                hoist[static_cast<size_t>(c)] = 1;
                if (mod.insts[static_cast<size_t>(c)].rec_code == 20 /* LOAD */) ++n_loads;
            }
        }
    }

    // Entry-block terminator (the entry block is the leading run of bb_idx 0 instructions).
    int32_t term = -1;
    for (size_t i = 0; i < ni && mod.insts[i].bb_idx == 0; ++i) {
        const uint32_t rc = mod.insts[i].rec_code;
        if (rc == 10 /* RET */ || rc == 11 /* BR */ || rc == 12 /* SWITCH */ || rc == 15 /* UNREACHABLE */) {
            term = static_cast<int32_t>(i);
        }
    }
    if (term < 0) return;

    // Level ordering of the uniform constant-load chains (0.1.92). Argument-buffer code chases pointers
    // (buffer -> argument buffer -> nested argument buffer -> cbuffer), and the AIR interleaves the levels: load a
    // pointer from A, dereference it, load the next field of A, dereference that, ... Turnip moves these uniform loads
    // into the preamble, which one fiber runs per draw before any wave of the draw, and ir3 issues them in that
    // program order with a (sy) wait before each dependent use. Fields of A that were ready after the first round
    // were requested in rounds 3, 4 and 5 (fs:ebb0b26502a1: A+0, A+88, A+64), so the preamble waited 9-14 memory
    // round trips per FS and 6-11 per VS (IR3 dumps of 15 pipelines). That chain is the fixed per-draw cost of the
    // G-buffer: 5.7 us per draw on top of 1.4 ns per vertex (log 185457; shadow draws without FS: 2 us). Placing
    // every chain member right after the chain members it depends on, level by level (all loads whose address
    // needs k loaded pointers before those needing k + 1), makes each preamble round issue every load that is
    // already addressable, so the number of rounds becomes the real pointer depth.
    //
    // Chain members: entry-block instructions whose value is a uniform constant address (GEP / pointer bitcast /
    // pointer loaded from constant memory) or a uniform constant load, plus the hoisted instructions. They depend
    // only on parameters, constants and each other, and constant memory is read-only for the draw, so moving them to
    // the top of the entry block keeps the semantics. Their values become live from the top of the shader; the
    // preamble normally takes them, and kLevelBudgetWords bounds the data loads moved (pointer loads are always
    // moved: they set the depth).
    constexpr uint32_t kLevelBudgetWords = 256;
    std::vector<uint8_t> in_c(ni, 0);
    auto is_ptr_value_inst = [&](const AirInst& in) {
        if (in.val_idx >= nv) return false;
        // GEP values carry their source element type, not a pointer type: uniform_addr checks the base and the
        // constant offsets (GEP) or the pointer result type (bitcast).
        if (in.rec_code == 43 /* GEP */ || (in.rec_code == 3 /* CAST */ && in.op_kind == 11 /* BITCAST */)) {
            return uniform_addr(uniform_addr, in.val_idx, 0);
        }
        return false;
    };
    uint32_t leaf_words = 0;
    for (int32_t i = 0; i < term; ++i) {
        const AirInst& in = mod.insts[static_cast<size_t>(i)];
        if (uniform_const_load(in)) {
            in_c[static_cast<size_t>(i)] = 1;
            if (type_kind(in.explicit_type) != AirType::Pointer) leaf_words += load_words(in.explicit_type);
        } else if (is_ptr_value_inst(in)) {
            in_c[static_cast<size_t>(i)] = 1;
        }
    }
    if (leaf_words + n_words > kLevelBudgetWords) {
        // Too much data to keep live from the top: move only the pointer skeleton (pointer loads and addresses).
        for (int32_t i = 0; i < term; ++i) {
            const AirInst& in = mod.insts[static_cast<size_t>(i)];
            if (in_c[static_cast<size_t>(i)] && in.rec_code == 20 /* LOAD */ && type_kind(in.explicit_type) != AirType::Pointer) {
                in_c[static_cast<size_t>(i)] = 0;
            }
        }
    }
    for (size_t i = 0; i < ni; ++i) {
        if (hoist[i]) in_c[i] = 1;
    }
    // Closure: a member whose operand is an instruction outside the set stays where it is (fixpoint).
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < ni; ++i) {
            if (!in_c[i]) continue;
            for (uint32_t a : mod.insts[i].args) {
                if (a < nv && def[a] >= 0 && !in_c[static_cast<size_t>(def[a])]) {
                    in_c[i] = 0;
                    hoist[i] = 0;
                    changed = true;
                    break;
                }
            }
        }
    }
    // Level = number of loads on the longest operand path (a load is one level above its address).
    std::vector<int32_t> level(ni, -1);
    auto level_of = [&](auto& self, size_t ii, int depth) -> int32_t {
        if (level[ii] >= 0 || depth > 64) return std::max<int32_t>(level[ii], 0);
        int32_t lv = 0;
        for (uint32_t a : mod.insts[ii].args) {
            if (a < nv && def[a] >= 0 && in_c[static_cast<size_t>(def[a])]) {
                lv = std::max(lv, self(self, static_cast<size_t>(def[a]), depth + 1));
            }
        }
        if (mod.insts[ii].rec_code == 20 /* LOAD */) ++lv;
        level[ii] = lv;
        return lv;
    };
    int32_t max_level = 0;
    size_t n_c = 0;
    for (size_t i = 0; i < ni; ++i) {
        if (!in_c[i]) continue;
        max_level = std::max(max_level, level_of(level_of, i, 0));
        ++n_c;
    }
    if (n_c == 0) return;

    // New order: chain members by level (operands first, original order within a level), the rest of the entry
    // block, the entry terminator, the other blocks without the hoisted instructions.
    std::vector<uint32_t> order;
    order.reserve(ni);
    std::vector<uint8_t> placed(ni, 0);
    auto place = [&](auto& self, uint32_t ii) -> void {
        if (placed[ii]) return;
        placed[ii] = 1;
        for (uint32_t a : mod.insts[ii].args) {
            if (a < nv && def[a] >= 0 && in_c[static_cast<size_t>(def[a])]) self(self, static_cast<uint32_t>(def[a]));
        }
        order.push_back(ii);
    };
    for (int32_t lv = 0; lv <= max_level; ++lv) {
        for (size_t i = 0; i < ni; ++i) {
            if (in_c[i] && level[i] == lv) place(place, static_cast<uint32_t>(i));
        }
    }
    for (int32_t i = 0; i < term; ++i) {
        if (!in_c[static_cast<size_t>(i)]) order.push_back(static_cast<uint32_t>(i));
    }
    order.push_back(static_cast<uint32_t>(term));
    for (size_t i = static_cast<size_t>(term) + 1; i < ni; ++i) {
        if (!in_c[i]) order.push_back(static_cast<uint32_t>(i));
    }
    if (order.size() != ni) return;  // defensive: never drop or duplicate an instruction
    std::vector<AirInst> insts;
    insts.reserve(ni);
    for (uint32_t ii : order) {
        insts.push_back(std::move(mod.insts[ii]));
        if (in_c[ii]) insts.back().bb_idx = 0;
    }
    mod.insts = std::move(insts);
    mod.entry_uniform_prefix = static_cast<uint32_t>(n_c);  // `order` starts with exactly the n_c chain members
    CYP_LOGD("AIR2SPV", "%s: hoisted %u uniform constant loads (%u words) into the entry block; %zu chain members in %d "
             "load levels moved to its top", fn_name.c_str(), n_loads, n_words, n_c, max_level);
}

#include "air_rt_link.inl"

}  // namespace

bool lower_air_bitcode_to_spirv(
    const MetallibFunction& fn,
    std::vector<uint32_t>& out_spirv,
    std::string& out_error,
    const std::vector<const MetallibFunction*>* linked,
    std::vector<uint32_t>* linked_uses) {
    if (fn.stage != ShaderStage::Vertex && fn.stage != ShaderStage::Fragment && fn.stage != ShaderStage::Compute) {
        out_error = "Unsupported shader stage";
        return false;
    }

    AirModule mod;
    if (!decode_air_module(fn, mod, out_error)) {
        return false;
    }
    if (fn.stage == ShaderStage::Compute) {
        static const std::vector<const MetallibFunction*> kNoLinked;
        if (!rt_link(mod, linked ? *linked : kNoLinked, out_error, linked_uses)) return false;
    }
    hoist_uniform_constant_loads(mod, fn.name);

    // For multi-BB shaders, check if only simple unconditional/conditional forward branches exist.
    SpirvBuilder spv(kSpvAddrPhysicalStorageBuffer64, 0x00010500u);
    spv.add_capability(kSpvCapShader);
    spv.add_capability(kSpvCapInt64);
    spv.add_capability(kSpvCapInt16);
    spv.add_capability(kSpvCapInt8);
    spv.add_capability(kSpvCapPhysicalStorageBufferAddresses);
    spv.add_capability(kSpvCapRuntimeDescriptorArray);
    spv.add_capability(kSpvCapSampledImageArrayNonUniformIndexing);
    spv.add_extension("SPV_KHR_physical_storage_buffer");
    spv.add_extension("SPV_EXT_descriptor_indexing");
    uint32_t glsl_ext = spv.import_ext_inst("GLSL.std.450");
    spv.set_memory_model(kSpvAddrPhysicalStorageBuffer64, kSpvMemGLSL450);

    uint32_t t_void = spv.type_void();
    uint32_t t_bool = spv.type_bool();
    uint32_t t_i16 = spv.type_int(16, 0);
    uint32_t t_u32 = spv.type_int(32, 0);
    uint32_t t_i32 = spv.type_int(32, 1);
    uint32_t t_u64 = spv.type_int(64, 0);
    uint32_t t_f32 = spv.type_float(32);
    uint32_t t_v3u32 = spv.type_vector(t_u32, 3);
    uint32_t t_v3f32 = spv.type_vector(t_f32, 3);
    uint32_t t_v4f32 = spv.type_vector(t_f32, 4);
    uint32_t t_v4u32 = spv.type_vector(t_u32, 4);

    // Map AIR type ID -> SPIR-V type ID (pointers map to u64 for PhysicalStorageBuffer unless alloca)
    auto map_type = [&](auto& self, uint32_t tid) -> uint32_t {
        if (tid >= mod.types.size()) return t_u32;
        const auto& t = mod.types[tid];
        switch (t.kind) {
            case AirType::Void: return t_void;
            case AirType::Bool: return t_bool;
            case AirType::Int:
                if (t.bits == 1) return t_bool;
                if (t.bits <= 8) return spv.type_int(8, 0);
                if (t.bits <= 16) return t_i16;
                if (t.bits <= 32) return t_u32;
                return t_u64;
            case AirType::Half:
                spv.add_capability(kSpvCapFloat16);
                return spv.type_float(16);
            case AirType::Float: return t_f32;
            case AirType::Pointer: return t_u64;
            case AirType::Vector: {
                uint32_t et = t.elems.empty() ? t_f32 : self(self, t.elems[0]);
                return spv.type_vector(et, std::max(2u, t.count));
            }
            case AirType::Array: {
                uint32_t et = t.elems.empty() ? t_f32 : self(self, t.elems[0]);
                return spv.type_array(et, spv.const_u32(std::max(1u, t.count)));
            }
            case AirType::Struct: {
                if (t.elems.empty()) return t_u32;
                std::vector<uint32_t> ms;
                for (uint32_t f : t.elems) ms.push_back(self(self, f));
                return spv.type_struct(ms);
            }
            default: return t_u32;
        }
    };

    // Push Constants (metal_runtime PushConstantsData): { u64 vs_args_bda; u64 fs_args_bda; u64 cs_args_bda;
    // u64 null_bda; u64 tbuf_table_bda; u64 bufs_a[kPcInlineBufs]; u64 bufs_b[kPcInlineBufs]; } as 5 + 16 u64
    // members. bufs_a = [[buffer(0..7)]] of the vertex / compute stage, bufs_b = those of the fragment stage: the
    // preamble reads them from the constant file instead of loading them from the StageArgs table, one memory round
    // less per draw on the argument-buffer pointer chain.
    std::vector<uint32_t> pc_members(kPcFirstInlineBuf + 2 * kPcInlineBufs, t_u64);
    uint32_t t_pc_struct = spv.type_struct(pc_members);
    spv.add_decorate(t_pc_struct, kSpvDecBlock);
    for (uint32_t m = 0; m < pc_members.size(); ++m) spv.add_member_decorate(t_pc_struct, m, kSpvDecOffset, {m * 8});
    uint32_t var_pc = spv.add_variable(spv.type_pointer(kSpvStoragePushConstant, t_pc_struct), kSpvStoragePushConstant);

    // Bindless Texture2DArray & Sampler descriptor arrays (set = 0)
    uint32_t t_img2d_arr = spv.type_image(t_f32, 1 /* Dim2D */, 0, 1 /* arrayed */, 0, 1 /* sampled */, 0 /* Unknown */);
    uint32_t t_img_rarray = spv.type_runtime_array(t_img2d_arr);
    uint32_t var_textures = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, t_img_rarray), kSpvStorageUniformConstant);
    spv.add_decorate(var_textures, kSpvDecDescriptorSet, {0});
    spv.add_decorate(var_textures, kSpvDecBinding, {0});

    uint32_t t_sampler = spv.type_sampler();
    uint32_t t_smp_rarray = spv.type_runtime_array(t_sampler);
    uint32_t var_samplers = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, t_smp_rarray), kSpvStorageUniformConstant);
    spv.add_decorate(var_samplers, kSpvDecDescriptorSet, {0});
    spv.add_decorate(var_samplers, kSpvDecBinding, {1});

    uint32_t t_sampled_img = spv.type_sampled_image(t_img2d_arr);

    // Bindless slot = (handle - base) & (table size - 1). The mask keeps nil (0) or stale handles inside
    // the descriptor arrays (every slot holds at least a fallback descriptor), instead of indexing far
    // out of bounds, which faults the GPU (VK_ERROR_DEVICE_LOST) on Adreno.
    auto emit_slot64 = [&](uint32_t dst, uint32_t handle, uint64_t base) {
        uint32_t diff = spv.alloc_id();
        spv.emit_op(130 /* OpISub */, {t_u64, diff, handle, spv.const_u64(base)});
        const uint64_t mask = base == kSmpGpuIdBase ? kBindlessSamplerSlots - 1 : kBindlessTextureSlots - 1;
        spv.emit_op(199 /* OpBitwiseAnd */, {t_u64, dst, diff, spv.const_u64(mask)});
    };
    // Same slot in 32-bit arithmetic: the table sizes are far below 2^32, so only the low word of the handle
    // matters ((h - base) mod 2^32 has the same low bits). Adreno has no native 64-bit integer ALU; this
    // turns a 64-bit sub/and/convert chain (в‰€5 ALU ops) into convert + 2 ops on every texture/sampler access.
    auto emit_slot32 = [&](uint32_t handle, uint64_t base) -> uint32_t {
        uint32_t lo = spv.alloc_id();
        spv.emit_op(113 /* OpUConvert */, {t_u32, lo, handle});
        uint32_t diff = spv.alloc_id();
        spv.emit_op(130 /* OpISub */, {t_u32, diff, lo, spv.const_u32(static_cast<uint32_t>(base))});
        const uint64_t mask = base == kSmpGpuIdBase ? kBindlessSamplerSlots - 1 : kBindlessTextureSlots - 1;
        uint32_t dst = spv.alloc_id();
        spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, dst, diff, spv.const_u32(static_cast<uint32_t>(mask))});
        return dst;  // callers add NonUniform where the index feeds a descriptor access chain
    };

    std::vector<uint32_t> iface_vars = {var_pc, var_textures, var_samplers};

    // Built-ins & Stage I/O variables
    uint32_t in_vid = 0, in_iid = 0, in_frag_coord = 0, in_gid = 0, in_lid = 0, in_wgid = 0;
    uint32_t in_lidx = 0, in_nwg = 0, in_sg_lane = 0, in_sg_id = 0, in_sg_size = 0, wg_size_const = 0;
    uint32_t out_pos = 0;
    std::vector<uint32_t> out_targets;  // indexed by render_target or struct field
    enum class FragOut : uint8_t { None, Float, UInt, SInt, Depth, SampleMask };
    std::vector<FragOut> frag_out_kind;  // fragment stage: per struct field (parallel to out_targets)
    bool frag_writes_depth = false;
    uint32_t frag_depth_mode = 0;  // DepthGreater / DepthLess execution mode (0 = any)
    enum class VsOut : uint8_t { Float, UInt, Clip };
    std::vector<VsOut> vs_out_kind;  // vertex stage: per struct field (parallel to out_targets)
    uint32_t out_clip = 0;           // BuiltIn ClipDistance array
    uint32_t out_clip_count = 0;
    struct FragInputVar {
        uint32_t var = 0;
        bool is_int = false;  // flat uvec4 carrying the AIR value's bits
    };
    std::unordered_map<uint32_t, FragInputVar> frag_in_locs;  // arg_idx -> [[stage_in]] fragment input
    struct VertexInputVar {
        uint32_t var = 0;
        uint32_t type = 0;  // v4f32 / v4u32 / v4i32
        bool is_int = false;
        bool is_signed = false;
    };
    std::unordered_map<uint32_t, VertexInputVar> vertex_inputs;  // arg_idx -> [[attribute(n)]] input
    uint32_t in_front_facing = 0;

    if (fn.stage == ShaderStage::Vertex) {
        in_vid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
        spv.add_decorate(in_vid, kSpvDecBuiltIn, {kSpvBuiltInVertexIndex});
        in_iid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
        spv.add_decorate(in_iid, kSpvDecBuiltIn, {kSpvBuiltInInstanceIndex});
        out_pos = spv.add_variable(spv.type_pointer(kSpvStorageOutput, t_v4f32), kSpvStorageOutput);
        spv.add_decorate(out_pos, kSpvDecBuiltIn, {kSpvBuiltInPosition});
        iface_vars.push_back(in_vid);
        iface_vars.push_back(in_iid);
        iface_vars.push_back(out_pos);

        // [[user(name)]] outputs -> Location from the name (see varying_location); integer ones as uvec4 so the
        // fragment side can read them flat and bit-exact. [[clip_distance]] -> BuiltIn ClipDistance: until v32 it
        // was a vec4 at the next Location (written as 0), so the game's clip planes never clipped anything.
        uint32_t used_locs = 0;
        uint32_t next_fallback = kVaryingFallbackBase;
        for (const auto& om : mod.output_meta) {
            if (om.semantic == "air.position") continue;
            if (out_targets.size() <= om.field_idx) {
                out_targets.resize(om.field_idx + 1, 0);
                vs_out_kind.resize(om.field_idx + 1, VsOut::Float);
            }
            if (om.semantic == "air.clip_distance") {
                const uint32_t n = std::clamp<uint32_t>(om.clip_array_size, 1, 8);
                if (out_clip == 0) {
                    spv.add_capability(32 /* ClipDistance */);
                    out_clip_count = n;
                    uint32_t arr_t = spv.type_array(t_f32, spv.const_u32(n));
                    out_clip = spv.add_variable(spv.type_pointer(kSpvStorageOutput, arr_t), kSpvStorageOutput);
                    spv.add_decorate(out_clip, kSpvDecBuiltIn, {3 /* ClipDistance */});
                    iface_vars.push_back(out_clip);
                }
                out_targets[om.field_idx] = out_clip;
                vs_out_kind[om.field_idx] = VsOut::Clip;
                continue;
            }
            if (om.semantic != "air.vertex_output") {
                CYP_LOGW("AIR2SPV", "%s: vertex output field %u semantic '%s' not supported: dropped", fn.name.c_str(),
                         om.field_idx, om.semantic.empty() ? "?" : om.semantic.c_str());
                continue;
            }
            uint32_t loc = varying_location(om.user_name);
            if (loc > kVaryingMaxLocation || (used_locs & (1u << loc))) {
                while (next_fallback <= kVaryingMaxLocation && (used_locs & (1u << next_fallback))) ++next_fallback;
                CYP_LOGW("AIR2SPV", "%s: vertex output user(%s) has no known Location: using %u (fragment side may differ)",
                         fn.name.c_str(), om.user_name.c_str(), next_fallback);
                if (next_fallback > kVaryingMaxLocation) continue;
                loc = next_fallback;
            }
            used_locs |= 1u << loc;
            const bool is_int = varying_is_int(om.type_name);
            uint32_t loc_var = spv.add_variable(spv.type_pointer(kSpvStorageOutput, is_int ? t_v4u32 : t_v4f32),
                                                kSpvStorageOutput);
            spv.add_decorate(loc_var, kSpvDecLocation, {loc});
            iface_vars.push_back(loc_var);
            out_targets[om.field_idx] = loc_var;
            vs_out_kind[om.field_idx] = is_int ? VsOut::UInt : VsOut::Float;
        }

        // Stage-in attributes ([[attribute(n)]]) -> Input variables at Location n; the pipeline's vertex input
        // state (from the game's MTLVertexDescriptor) feeds them. Always 4-wide, 32-bit: Vulkan fills missing
        // components with (0,0,0,1) like Metal; the numeric class must match the format (float / uint / sint).
        for (const auto& pm : mod.param_meta) {
            if (pm.semantic != "air.vertex_input" || pm.unused) continue;
            if (pm.location_idx >= 32) {
                CYP_LOGW("AIR2SPV", "%s: vertex input attribute(%u) beyond 31: reads as 0", fn.name.c_str(),
                         pm.location_idx);
                continue;
            }
            uint32_t ty = UINT32_MAX;
            for (const auto& pv : mod.values) {
                if (pv.kind == AirValue::Param && pv.param_idx == pm.arg_idx) {
                    ty = pv.type_id;
                    break;
                }
            }
            uint32_t et = ty;
            if (ty < mod.types.size() && mod.types[ty].kind == AirType::Vector && !mod.types[ty].elems.empty()) {
                et = mod.types[ty].elems[0];
            }
            const bool is_int = et < mod.types.size() && mod.types[et].kind == AirType::Int;
            // "uint4"/"ushort2"/"uchar" are unsigned, "int4"/"short"/"char2" signed.
            const bool is_signed = is_int && !pm.type_name.empty() && pm.type_name[0] != 'u';
            VertexInputVar vin;
            vin.type = is_int ? spv.type_vector(is_signed ? t_i32 : t_u32, 4) : t_v4f32;
            vin.is_int = is_int;
            vin.is_signed = is_signed;
            vin.var = spv.add_variable(spv.type_pointer(kSpvStorageInput, vin.type), kSpvStorageInput);
            spv.add_decorate(vin.var, kSpvDecLocation, {pm.location_idx});
            iface_vars.push_back(vin.var);
            vertex_inputs[pm.arg_idx] = vin;
        }
    } else if (fn.stage == ShaderStage::Fragment) {
        in_frag_coord = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v4f32), kSpvStorageInput);
        spv.add_decorate(in_frag_coord, kSpvDecBuiltIn, {kSpvBuiltInFragCoord});
        iface_vars.push_back(in_frag_coord);

        // Fragment outputs by semantic: [[color(n)]] -> Location n (typed like the attachment: float / uint / int,
        // Vulkan leaves mismatched numeric types undefined), [[depth(...)]] -> FragDepth, [[sample_mask]] ->
        // SampleMask. Until 0.1.23 every field was a float4 at Location = field index, so MRT outputs after a
        // depth field shifted and integer targets got bit-cast floats.
        uint32_t ret_air_t = ~0u;
        if (mod.entry_fn_val_idx < mod.values.size()) {
            const uint32_t ft = mod.values[mod.entry_fn_val_idx].type_id;
            if (ft < mod.types.size() && mod.types[ft].kind == AirType::Function && !mod.types[ft].elems.empty()) {
                ret_air_t = mod.types[ft].elems[0];
            }
        }
        auto field_air_type = [&](uint32_t fi) -> uint32_t {
            if (ret_air_t >= mod.types.size()) return ~0u;
            const auto& rt = mod.types[ret_air_t];
            if (rt.kind == AirType::Struct) return fi < rt.elems.size() ? rt.elems[fi] : ~0u;
            return fi == 0 ? ret_air_t : ~0u;
        };
        auto scalar_kind = [&](uint32_t air_t) -> AirType::Kind {
            if (air_t >= mod.types.size()) return AirType::Float;
            const auto& t = mod.types[air_t];
            if (t.kind == AirType::Vector && !t.elems.empty() && t.elems[0] < mod.types.size()) return mod.types[t.elems[0]].kind;
            return t.kind;
        };
        std::vector<AirOutputMeta> fouts = mod.output_meta;
        if (fouts.empty()) {
            AirOutputMeta def;
            def.semantic = "air.render_target";
            fouts.push_back(def);
        }
        uint32_t used_rt_locs = 0;
        for (const auto& om : fouts) {
            if (out_targets.size() <= om.field_idx) {
                out_targets.resize(om.field_idx + 1, 0);
                frag_out_kind.resize(om.field_idx + 1, FragOut::None);
            }
            if (om.semantic == "air.depth") {
                uint32_t ov = spv.add_variable(spv.type_pointer(kSpvStorageOutput, t_f32), kSpvStorageOutput);
                spv.add_decorate(ov, kSpvDecBuiltIn, {22 /* FragDepth */});
                iface_vars.push_back(ov);
                out_targets[om.field_idx] = ov;
                frag_out_kind[om.field_idx] = FragOut::Depth;
                frag_depth_mode = om.depth_qualifier == "air.depth_greater" ? 14u /* DepthGreater */
                                  : om.depth_qualifier == "air.depth_less" ? 15u /* DepthLess */ : 0u;
                frag_writes_depth = true;
                continue;
            }
            if (om.semantic == "air.sample_mask") {
                uint32_t arr_t = spv.type_array(t_u32, spv.const_u32(1));
                uint32_t ov = spv.add_variable(spv.type_pointer(kSpvStorageOutput, arr_t), kSpvStorageOutput);
                spv.add_decorate(ov, kSpvDecBuiltIn, {20 /* SampleMask */});
                iface_vars.push_back(ov);
                out_targets[om.field_idx] = ov;
                frag_out_kind[om.field_idx] = FragOut::SampleMask;
                continue;
            }
            if (om.semantic != "air.render_target") {
                // [[stencil]] needs SPV_EXT_shader_stencil_export (not wired up): the value is dropped, loudly.
                CYP_LOGW("AIR2SPV", "Fragment output field %u semantic '%s' not supported: dropped",
                         om.field_idx, om.semantic.empty() ? "?" : om.semantic.c_str());
                continue;
            }
            const AirType::Kind sk = scalar_kind(field_air_type(om.field_idx));
            const bool is_int = sk == AirType::Int;
            const bool is_signed = is_int && (om.type_name.rfind("int", 0) == 0 || om.type_name.rfind("short", 0) == 0 ||
                                              om.type_name.rfind("char", 0) == 0 || om.type_name.rfind("long", 0) == 0);
            const uint32_t vt = !is_int ? t_v4f32 : spv.type_vector(is_signed ? t_i32 : t_u32, 4);
            uint32_t loc = om.render_target;
            const uint32_t rt_index = om.rt_index;
            // Index 1 = dual-source blending's second color (Metal allows it on color(0) only, like Vulkan's
            // maxFragmentDualSrcAttachments = 1). Bits 8..15 of the mask track index-1 locations.
            const uint32_t used_bit = (rt_index == 1 ? 1u << 8 : 1u) << (loc & 7);
            bool dual_src = false;
            if (loc >= 8 || rt_index > 1 || (rt_index == 1 && loc != 0) || (used_rt_locs & used_bit)) {
                CYP_LOGW("AIR2SPV",
                         "Fragment output field %u: render_target %u index %u invalid or duplicate, using field index",
                         om.field_idx, loc, rt_index);
                loc = om.field_idx;
                used_rt_locs |= 1u << (loc & 7);
            } else {
                used_rt_locs |= used_bit;
                dual_src = rt_index == 1;
            }
            uint32_t ov = spv.add_variable(spv.type_pointer(kSpvStorageOutput, vt), kSpvStorageOutput);
            spv.add_decorate(ov, kSpvDecLocation, {loc});
            if (dual_src) spv.add_decorate(ov, 32 /* Index */, {1});
            iface_vars.push_back(ov);
            out_targets[om.field_idx] = ov;
            frag_out_kind[om.field_idx] = !is_int ? FragOut::Float : (is_signed ? FragOut::SInt : FragOut::UInt);
        }
        // [[stage_in]] inputs: Location from the [[user(name)]] (matches the vertex side, see varying_location) and
        // the declared interpolation. Until v32 every input was a perspective-interpolated vec4 at its positional
        // index: inputs after a skipped name read the wrong output, [[flat]] values were interpolated, [[centroid]]
        // ones sampled at the pixel center, and integer inputs (bit-cast to float by the vertex side) came out
        // as interpolated denormals or 0 -- scalar uint/bool inputs were even replaced by a constant 0.
        uint32_t used_in_locs = 0;
        uint32_t next_in_fallback = kVaryingFallbackBase;
        for (const auto& pm : mod.param_meta) {
            if (pm.semantic == "air.fragment_input") {
                uint32_t loc = varying_location(pm.user_name);
                if (loc > kVaryingMaxLocation || (used_in_locs & (1u << loc))) {
                    while (next_in_fallback <= kVaryingMaxLocation && (used_in_locs & (1u << next_in_fallback))) {
                        ++next_in_fallback;
                    }
                    CYP_LOGW("AIR2SPV", "%s: fragment input user(%s) has no known Location: using %u (vertex side may differ)",
                             fn.name.c_str(), pm.user_name.c_str(), next_in_fallback);
                    if (next_in_fallback > kVaryingMaxLocation) continue;  // param falls back to 0 below
                    loc = next_in_fallback;
                }
                used_in_locs |= 1u << loc;
                const bool is_int = varying_is_int(pm.type_name);
                uint32_t iv = spv.add_variable(spv.type_pointer(kSpvStorageInput, is_int ? t_v4u32 : t_v4f32),
                                               kSpvStorageInput);
                spv.add_decorate(iv, kSpvDecLocation, {loc});
                if (is_int || pm.interp_flat) {
                    spv.add_decorate(iv, 14 /* Flat */);
                } else {
                    if (pm.interp_no_perspective) spv.add_decorate(iv, 13 /* NoPerspective */);
                    if (pm.interp_sample) {
                        spv.add_capability(35 /* SampleRateShading */);
                        spv.add_decorate(iv, 17 /* Sample */);
                    } else if (pm.interp_centroid) {
                        spv.add_decorate(iv, 16 /* Centroid */);
                    }
                }
                iface_vars.push_back(iv);
                frag_in_locs[pm.arg_idx] = FragInputVar{iv, is_int};
            } else if (pm.semantic == "air.front_facing" && !pm.unused && in_front_facing == 0) {
                in_front_facing = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_bool), kSpvStorageInput);
                spv.add_decorate(in_front_facing, kSpvDecBuiltIn, {17 /* FrontFacing */});
                iface_vars.push_back(in_front_facing);
            }
        }
    } else {
        in_gid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v3u32), kSpvStorageInput);
        spv.add_decorate(in_gid, kSpvDecBuiltIn, {kSpvBuiltInGlobalInvocationId});
        in_lid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v3u32), kSpvStorageInput);
        spv.add_decorate(in_lid, kSpvDecBuiltIn, {kSpvBuiltInLocalInvocationId});
        in_wgid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v3u32), kSpvStorageInput);
        spv.add_decorate(in_wgid, kSpvDecBuiltIn, {kSpvBuiltInWorkgroupId});
        iface_vars.push_back(in_gid);
        iface_vars.push_back(in_lid);
        iface_vars.push_back(in_wgid);
        in_lidx = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
        spv.add_decorate(in_lidx, kSpvDecBuiltIn, {29 /* LocalInvocationIndex */});
        in_nwg = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v3u32), kSpvStorageInput);
        spv.add_decorate(in_nwg, kSpvDecBuiltIn, {24 /* NumWorkgroups */});
        iface_vars.push_back(in_lidx);
        iface_vars.push_back(in_nwg);
        bool needs_subgroup = false;
        for (const auto& pm : mod.param_meta) {
            if (pm.unused) continue;  // e.g. the converter's ubiquitous unused tid_in_quad
            if (pm.semantic.find("simdgroup") != std::string::npos || pm.semantic.find("quadgroup") != std::string::npos) {
                needs_subgroup = true;
            }
        }
        if (needs_subgroup) {
            spv.add_capability(61 /* GroupNonUniform */);
            in_sg_lane = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
            spv.add_decorate(in_sg_lane, kSpvDecBuiltIn, {41 /* SubgroupLocalInvocationId */});
            in_sg_id = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
            spv.add_decorate(in_sg_id, kSpvDecBuiltIn, {40 /* SubgroupId */});
            in_sg_size = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
            spv.add_decorate(in_sg_size, kSpvDecBuiltIn, {36 /* SubgroupSize */});
            iface_vars.push_back(in_sg_lane);
            iface_vars.push_back(in_sg_id);
            iface_vars.push_back(in_sg_size);
        }
        // Workgroup size = specialization constants (SpecId 0/1/2), set per dispatch by the runtime
        // from threadsPerThreadgroup (Metal picks the threadgroup size at dispatch time).
        uint32_t sx = spv.spec_const_u32(t_u32, 8, 0);
        uint32_t sy = spv.spec_const_u32(t_u32, 8, 1);
        uint32_t sz = spv.spec_const_u32(t_u32, 1, 2);
        wg_size_const = spv.spec_const_composite(t_v3u32, {sx, sy, sz});
        spv.add_decorate(wg_size_const, kSpvDecBuiltIn, {25 /* WorkgroupSize */});
    }

    // CST_CODE_DATA (ConstantDataVector / ConstantDataArray: `<4 x i32> <i32 0, i32 1, i32 1, i32 0>`,
    // `<4 x float> <...>`, `[N x float] [...]`) and CST_CODE_(C)STRING constants carry their elements as raw words
    // (integers zero-extended, FP as bit patterns). Returns the composite constant, 0 when the element type is not
    // a plain scalar (or the type is not a vector/array).
    auto const_from_data_words = [&](uint32_t type_id, const std::vector<uint64_t>& words) -> uint32_t {
        if (type_id >= mod.types.size() || words.empty()) return 0;
        const AirType& ct = mod.types[type_id];
        if ((ct.kind != AirType::Vector && ct.kind != AirType::Array) || ct.elems.empty() ||
            ct.elems[0] >= mod.types.size()) {
            return 0;
        }
        const AirType& et = mod.types[ct.elems[0]];
        std::vector<uint32_t> cs;
        cs.reserve(words.size());
        for (uint64_t w : words) {
            if (et.kind == AirType::Float) {
                float f = 0.0f;
                const uint32_t bits = static_cast<uint32_t>(w);
                std::memcpy(&f, &bits, 4);
                cs.push_back(spv.const_f32(f));
            } else if (et.kind == AirType::Half) {
                cs.push_back(spv.const_f16_bits(static_cast<uint16_t>(w)));
            } else if (et.kind == AirType::Int && et.bits > 1) {
                if (et.bits <= 8) cs.push_back(spv.const_u8(static_cast<uint8_t>(w)));
                else if (et.bits <= 16) cs.push_back(spv.const_u16(static_cast<uint16_t>(w)));
                else if (et.bits <= 32) cs.push_back(spv.const_u32(static_cast<uint32_t>(w)));
                else cs.push_back(spv.const_u64(w));
            } else {
                return 0;  // i1 / double / pointer elements: not produced by CST_CODE_DATA in the corpus
            }
        }
        return spv.const_composite(map_type(map_type, type_id), cs);
    };

    // Materialize global constant arrays (like @air_pos_xy.0.hca) as Private SPIR-V variables!
    std::unordered_map<uint32_t, uint32_t> global_priv_vars;  // Private (or Workgroup, see below)
    std::unordered_set<uint32_t> global_wg_vars;                // globals placed in Workgroup storage
    for (uint32_t gidx = 0; gidx < mod.values.size(); ++gidx) {
        const auto& gv = mod.values[gidx];
        if (gv.kind != AirValue::Global) continue;
        if (gv.type_id >= mod.types.size() || mod.types[gv.type_id].kind == AirType::Function) continue;
        if (gv.init_id == 0 || gv.init_id - 1 >= mod.values.size()) continue;
        const auto& init_v = mod.values[gv.init_id - 1];
        uint32_t spv_elem_ty = map_type(map_type, gv.type_id);
        uint32_t spv_init = 0;
        if (!init_v.data_words.empty()) {
            spv_init = const_from_data_words(gv.type_id, init_v.data_words);
            if (spv_init == 0) {
                CYP_LOGW("AIR2SPV", "%s: global %u initializer (data, type kind %d) not materialized: left uninitialized",
                         fn.name.c_str(), gidx, gv.type_id < mod.types.size() ? static_cast<int>(mod.types[gv.type_id].kind) : -1);
            }
        } else if (init_v.is_null) {
            spv_init = spv.const_null(spv_elem_ty);
        }
        if (gv.addrspace == 3 /* threadgroup */ && fn.stage == ShaderStage::Compute) {
            // Threadgroup memory is shared by the workgroup: Workgroup storage, no initializer.
            uint32_t wvar = spv.add_variable(spv.type_pointer(kSpvStorageWorkgroup, spv_elem_ty), kSpvStorageWorkgroup);
            global_priv_vars[gidx] = wvar;
            global_wg_vars.insert(gidx);
            iface_vars.push_back(wvar);
            continue;
        }
        uint32_t pvar = spv.add_variable(
            spv.type_pointer(kSpvStoragePrivate, spv_elem_ty),
            kSpvStoragePrivate, spv_init);
        global_priv_vars[gidx] = pvar;
        iface_vars.push_back(pvar);
    }

    // Bindless storage images (set 0, binding 2), aliased as float, uint and sint element types.
    // Declared when the shader writes textures (StorageImageWriteWithoutFormat) or reads a read_write
    // UAV texture (StorageImageReadWithoutFormat: keeps RWTexture2D/SPD/RMW reads in UCHE instead of
    // Adreno's non-coherent TP L1 sampled-image cache).
    uint32_t t_simg_f = 0, t_simg_u = 0, t_simg_s = 0, var_simg_f = 0, var_simg_u = 0, var_simg_s = 0;
    // 3D storage images (set 0, binding 5), same slot numbering.
    uint32_t t_simg3d_f = 0, t_simg3d_u = 0, t_simg3d_s = 0, var_simg3d_f = 0, var_simg3d_u = 0, var_simg3d_s = 0;
    // R32ui-typed alias of binding 2 for image atomics (Vulkan requires an R32ui/R32i image format on
    // OpImageTexelPointer images; Metal atomic textures are R32Uint/R32Sint).
    uint32_t t_simg_r32u = 0, var_simg_r32u = 0;
    std::unordered_set<uint32_t> rw_tex_vals;
    bool has_tex_fence = false;
    for (const auto& ins : mod.insts) {
        if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size() || ins.args.empty()) continue;
        const std::string& n = mod.values[ins.callee_val_idx].name;
        if (n.rfind("air.fence_texture", 0) == 0) {
            has_tex_fence = true;
            rw_tex_vals.insert(ins.args[0]);
        } else if (n.rfind("air.write_texture_2d", 0) == 0 || n.rfind("air.write_texture_3d", 0) == 0 ||
                   (n.rfind("air.atomic_", 0) == 0 && n.find("_explicit_texture_2d") != std::string::npos)) {
            rw_tex_vals.insert(ins.args[0]);
        }
    }
    auto is_const_zero = [&](uint32_t v_idx) -> bool {
        if (v_idx >= mod.values.size()) return false;
        const auto& v = mod.values[v_idx];
        return v.kind == AirValue::Const && (v.is_null || (v.elems.empty() && v.data_words.empty() && v.u_val == 0));
    };
    auto is_const_u32 = [&](uint32_t v_idx, uint64_t want) -> bool {
        if (v_idx >= mod.values.size()) return false;
        const auto& v = mod.values[v_idx];
        return v.kind == AirValue::Const && !v.is_null && v.elems.empty() && v.data_words.empty() && v.u_val == want;
    };
    auto is_rw_tex_read_2d = [&](const AirInst& ins, const std::string& n) -> bool {
        if (n.find("air.read_texture_2d") == std::string::npos || ins.args.size() < 2) return false;
        const bool is_arr = n.find("array") != std::string::npos;
        const uint32_t lod_arg = is_arr ? 3u : 2u;
        const uint32_t acc_arg = is_arr ? 4u : 3u;
        if (ins.args.size() > lod_arg && !is_const_zero(ins.args[lod_arg])) return false;
        return (ins.args.size() > acc_arg && is_const_u32(ins.args[acc_arg], 3 /* access::read_write */)) ||
               rw_tex_vals.count(ins.args[0]) != 0;
    };
    auto is_rw_tex_read_3d = [&](const AirInst& ins, const std::string& n) -> bool {
        if (n.rfind("air.read_texture_3d", 0) != 0 || ins.args.size() < 2) return false;
        if (ins.args.size() > 2u && !is_const_zero(ins.args[2u])) return false;
        return (ins.args.size() > 3u && is_const_u32(ins.args[3u], 3 /* access::read_write */)) ||
               rw_tex_vals.count(ins.args[0]) != 0;
    };
    {
        bool want_f = false, want_u = false, want_s = false;
        bool want3_f = false, want3_u = false, want3_s = false;
        bool want_w = false, want_r = false, want_atom = false;
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            const std::string& n = mod.values[ins.callee_val_idx].name;
            const bool is_uint = n.find(".u.") != std::string::npos;
            const bool is_sint = n.find(".s.") != std::string::npos;
            const bool is_int = is_uint || is_sint;
            if (n.rfind("air.atomic_", 0) == 0 && n.find("_explicit_texture_2d") != std::string::npos) {
                want_atom = true;
                continue;
            }
            if (n.rfind("air.write_texture_3d", 0) == 0) {
                want_w = true;
                (is_int ? want3_u : want3_f) = true;
                continue;
            }
            if (n.rfind("air.write_texture_2d", 0) == 0) {
                want_w = true;
                (is_int ? want_u : want_f) = true;
                continue;
            }
            if (is_rw_tex_read_3d(ins, n)) {
                want_r = true;
                (is_sint ? want3_s : (is_uint ? want3_u : want3_f)) = true;
                continue;
            }
            if (is_rw_tex_read_2d(ins, n)) {
                want_r = true;
                (is_sint ? want_s : (is_uint ? want_u : want_f)) = true;
            }
        }
        const bool want_coherent = has_tex_fence || (want_r && (want_w || want_atom));
        auto declare_storage = [&](uint32_t sampled_t, uint32_t dim, uint32_t arrayed, uint32_t binding,
                                   uint32_t& out_t, uint32_t& out_var) {
            out_t = spv.type_image(sampled_t, dim, 0, arrayed, 0, 2 /* storage */, 0 /* Unknown */);
            out_var = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(out_t)),
                                       kSpvStorageUniformConstant);
            spv.add_decorate(out_var, kSpvDecDescriptorSet, {0});
            spv.add_decorate(out_var, kSpvDecBinding, {binding});
            if (want_coherent) spv.add_decorate(out_var, 23 /* Coherent */);
            iface_vars.push_back(out_var);
        };
        if (want3_f) declare_storage(t_f32, 2 /* Dim3D */, 0, 5, t_simg3d_f, var_simg3d_f);
        if (want3_u) declare_storage(t_u32, 2 /* Dim3D */, 0, 5, t_simg3d_u, var_simg3d_u);
        if (want3_s) declare_storage(t_i32, 2 /* Dim3D */, 0, 5, t_simg3d_s, var_simg3d_s);
        if (want_w) spv.add_capability(56 /* StorageImageWriteWithoutFormat */);
        if (want_r) spv.add_capability(55 /* StorageImageReadWithoutFormat */);
        if (want_w || want_r || want_atom) {
            spv.add_capability(5309 /* StorageImageArrayNonUniformIndexing */);
        }
        if (want_atom) {
            t_simg_r32u = spv.type_image(t_u32, 1 /* 2D */, 0, 1 /* arrayed */, 0, 2 /* storage */, 33 /* R32ui */);
            var_simg_r32u = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(t_simg_r32u)),
                                             kSpvStorageUniformConstant);
            spv.add_decorate(var_simg_r32u, kSpvDecDescriptorSet, {0});
            spv.add_decorate(var_simg_r32u, kSpvDecBinding, {2});
            if (want_coherent) spv.add_decorate(var_simg_r32u, 23 /* Coherent */);
            iface_vars.push_back(var_simg_r32u);
        }
        if (want_f) declare_storage(t_f32, 1 /* 2D */, 1 /* arrayed */, 2, t_simg_f, var_simg_f);
        if (want_u) declare_storage(t_u32, 1 /* 2D */, 1 /* arrayed */, 2, t_simg_u, var_simg_u);
        if (want_s) declare_storage(t_i32, 1 /* 2D */, 1 /* arrayed */, 2, t_simg_s, var_simg_s);
    }

    // Bindless 3D textures (binding 3) and cube-array textures (binding 4) share the slot numbering of
    // binding 0. Declared only when the shader samples/reads such textures.
    uint32_t t_img3d = 0, var_tex3d = 0, t_sampled_img3d = 0;
    uint32_t t_imgcube = 0, var_texcube = 0, t_sampled_imgcube = 0;
    {
        bool want_3d = false, want_cube = false;
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            const std::string& n = mod.values[ins.callee_val_idx].name;
            if (n.rfind("air.sample_texture_3d", 0) == 0 ||
                (n.rfind("air.read_texture_3d", 0) == 0 && !is_rw_tex_read_3d(ins, n)) ||
                n.rfind("air.get_num_mip_levels_texture_3d", 0) == 0 || n.rfind("air.get_width_texture_3d", 0) == 0 ||
                n.rfind("air.get_height_texture_3d", 0) == 0 || n.rfind("air.get_depth_texture_3d", 0) == 0) {
                want_3d = true;
            }
            if (n.rfind("air.sample_texture_cube", 0) == 0) want_cube = true;
        }
        if (want_3d) {
            t_img3d = spv.type_image(t_f32, 2 /* Dim3D */, 0, 0, 0, 1 /* sampled */, 0 /* Unknown */);
            var_tex3d = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(t_img3d)),
                                         kSpvStorageUniformConstant);
            spv.add_decorate(var_tex3d, kSpvDecDescriptorSet, {0});
            spv.add_decorate(var_tex3d, kSpvDecBinding, {3});
            t_sampled_img3d = spv.type_sampled_image(t_img3d);
            iface_vars.push_back(var_tex3d);
        }
        if (want_cube) {
            spv.add_capability(45 /* SampledCubeArray */);
            t_imgcube = spv.type_image(t_f32, 3 /* DimCube */, 0, 1 /* arrayed */, 0, 1 /* sampled */, 0 /* Unknown */);
            var_texcube = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(t_imgcube)),
                                           kSpvStorageUniformConstant);
            spv.add_decorate(var_texcube, kSpvDecDescriptorSet, {0});
            spv.add_decorate(var_texcube, kSpvDecBinding, {4});
            t_sampled_imgcube = spv.type_sampled_image(t_imgcube);
            iface_vars.push_back(var_texcube);
        }
    }

    // Depth-compare sampling (air.sample_compare_depth_2d*): its own tables, same slot numbering.
    // Binding 6 holds only views whose format supports SAMPLED_IMAGE_DEPTH_COMPARISON (other slots: a 1x1
    // D32 fallback), binding 7 holds compareEnable=VK_TRUE variants of every sampler (others: a compare
    // fallback). Dref sampling of a color view (the binding-0 RGBA8 fallback) or through a sampler without
    // compareEnable is undefined and faulted the Adreno TP (SMMU read-invalid, DEVICE_LOST in cs:53f4e96f7f11).
    uint32_t t_img2d_arr_depth = 0, var_tex_depth = 0, t_sampled_img_depth = 0, var_cmp_samplers = 0;
    {
        bool want_cmp = false;
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            if (mod.values[ins.callee_val_idx].name.rfind("air.sample_compare_depth_2d", 0) == 0) {
                want_cmp = true;
                break;
            }
        }
        if (want_cmp) {
            t_img2d_arr_depth = spv.type_image(t_f32, 1 /* Dim2D */, 1 /* depth */, 1 /* arrayed */, 0, 1 /* sampled */,
                                               0 /* Unknown */);
            var_tex_depth = spv.add_variable(
                spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(t_img2d_arr_depth)),
                kSpvStorageUniformConstant);
            spv.add_decorate(var_tex_depth, kSpvDecDescriptorSet, {0});
            spv.add_decorate(var_tex_depth, kSpvDecBinding, {6});
            t_sampled_img_depth = spv.type_sampled_image(t_img2d_arr_depth);
            var_cmp_samplers = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, t_smp_rarray),
                                                kSpvStorageUniformConstant);
            spv.add_decorate(var_cmp_samplers, kSpvDecDescriptorSet, {0});
            spv.add_decorate(var_cmp_samplers, kSpvDecBinding, {7});
            iface_vars.push_back(var_tex_depth);
            iface_vars.push_back(var_cmp_samplers);
        }
    }

    // Integer views of binding 0 (aliased descriptors, same slot numbering). Reading an R32_UINT / RG16_SINT
    // texture through the float-typed image is undefined in Vulkan (format numeric type must match the
    // OpTypeImage Sampled Type), so .u./.s. reads and gathers use these aliases instead.
    uint32_t t_img2d_arr_u = 0, var_tex_u = 0, t_img2d_arr_s = 0, var_tex_s = 0;
    {
        bool want_u = false, want_s = false;
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            const std::string& n = mod.values[ins.callee_val_idx].name;
            if (n.rfind("air.read_texture_2d", 0) != 0 && n.rfind("air.gather_texture_2d", 0) != 0) continue;
            if (is_rw_tex_read_2d(ins, n)) continue;
            if (n.find(".u.") != std::string::npos) want_u = true;
            if (n.find(".s.") != std::string::npos) want_s = true;
        }
        auto declare_int_view = [&](uint32_t elem_t, uint32_t& out_t, uint32_t& out_var) {
            out_t = spv.type_image(elem_t, 1 /* Dim2D */, 0, 1 /* arrayed */, 0, 1 /* sampled */, 0 /* Unknown */);
            out_var = spv.add_variable(spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(out_t)),
                                       kSpvStorageUniformConstant);
            spv.add_decorate(out_var, kSpvDecDescriptorSet, {0});
            spv.add_decorate(out_var, kSpvDecBinding, {0});
            iface_vars.push_back(out_var);
        };
        if (want_u) declare_int_view(t_u32, t_img2d_arr_u, var_tex_u);
        if (want_s) declare_int_view(t_i32, t_img2d_arr_s, var_tex_s);
    }
    // Picks the binding-0 view matching the AIR call's element type: {image type, variable, texel type}.
    struct Tex2DView {
        uint32_t img_t, var, texel_t;
        bool is_int;
    };
    auto tex2d_view_for = [&](const std::string& callee) -> Tex2DView {
        if (var_tex_u && callee.find(".u.") != std::string::npos) {
            return {t_img2d_arr_u, var_tex_u, spv.type_vector(t_u32, 4), true};
        }
        if (var_tex_s && callee.find(".s.") != std::string::npos) {
            return {t_img2d_arr_s, var_tex_s, spv.type_vector(t_i32, 4), true};
        }
        return {t_img2d_arr, var_textures, 0, false};
    };

    // Metal SIMD-groups are 32 lanes wide; Adreno waves are 64 or 128. Every air.simd_* / air.quad_* operation of a
    // fragment or compute shader runs on a 32-lane cluster of the wave (cluster = SubgroupLocalInvocationId >> 5,
    // lane = SubgroupLocalInvocationId & 31), and the simdgroup built-ins report that model. Without it a 32-bit
    // simd_ballot only covered lanes 0-31: the converter's read-first-lane pattern
    // `simd_shuffle(x, ctz(simd_ballot(!simd_is_helper_thread())))` (all 4273 ballots of the game) then read lane 32
    // of a wave whose first half was empty, i.e. an inactive lane (garbage per pixel on small/edge geometry).
    uint32_t var_sg_lane = in_sg_lane;
    bool fs_helper_query = false;  // air.simd_is_helper_thread -> OpIsHelperInvocationEXT
    if (fn.stage != ShaderStage::Vertex) {
        bool uses_simd = false, uses_helper = false;
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            const std::string& n = mod.values[ins.callee_val_idx].name;
            if (n.rfind("air.simd_", 0) == 0 || n.rfind("air.quad_", 0) == 0) uses_simd = true;
            if (n == "air.simd_is_helper_thread") uses_helper = true;
        }
        if (uses_simd && var_sg_lane == 0) {
            spv.add_capability(61 /* GroupNonUniform */);
            var_sg_lane = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
            spv.add_decorate(var_sg_lane, kSpvDecBuiltIn, {41 /* SubgroupLocalInvocationId */});
            if (fn.stage == ShaderStage::Fragment) spv.add_decorate(var_sg_lane, 14 /* Flat */);
            iface_vars.push_back(var_sg_lane);
        }
        fs_helper_query = uses_helper && fn.stage == ShaderStage::Fragment;
    }

    // Fragment discard (irconverter_discard(cond) -> air.discard_fragment) = demote to helper invocation
    // (SPV_EXT_demote_to_helper_invocation, Vulkan 1.3 core): the fragment's outputs and its later buffer/texture
    // writes and atomics are dropped, while it keeps running as a helper so the quad's derivatives stay valid, as on
    // Apple GPUs. Until v32 the discard was a flag turned into OpKill at return, so writes made after the discard
    // point (722 UAV flag writes, light/tile atomics) still happened for discarded fragments. The conditional demote
    // lives in its own function: a call does not split the AIR block (OpPhi predecessors are block start labels).
    uint32_t demote_fn = 0, demote_fn_t = 0;
    if (fn.stage == ShaderStage::Fragment) {
        for (const auto& ins : mod.insts) {
            if (ins.rec_code == 34 /* CALL */ && ins.callee_val_idx < mod.values.size() &&
                mod.values[ins.callee_val_idx].name == "irconverter_discard") {
                demote_fn = spv.alloc_id();
                demote_fn_t = spv.type_function(t_void, {t_bool});
                break;
            }
        }
    }
    if (demote_fn != 0 || fs_helper_query) {
        spv.add_extension("SPV_EXT_demote_to_helper_invocation");
        spv.add_capability(5379 /* DemoteToHelperInvocationEXT */);
    }
    // Appends `void demote_if(bool c) { if (c) demote; }` after the entry function.
    auto emit_aux_functions = [&]() {
        if (demote_fn == 0) return;
        spv.begin_function(t_void, demote_fn, demote_fn_t);
        const uint32_t cond = spv.alloc_id();
        spv.emit_op(55 /* OpFunctionParameter */, {t_bool, cond});
        const uint32_t l_entry = spv.alloc_id(), l_demote = spv.alloc_id(), l_merge = spv.alloc_id();
        spv.add_label_id(l_entry);
        spv.emit_op(247 /* OpSelectionMerge */, {l_merge, 0});
        spv.emit_op(250 /* OpBranchConditional */, {cond, l_demote, l_merge});
        spv.add_label_id(l_demote);
        spv.emit_op(5380 /* OpDemoteToHelperInvocationEXT */, {});
        spv.emit_op(249 /* OpBranch */, {l_merge});
        spv.add_label_id(l_merge);
        spv.emit_op(253 /* OpReturn */, {});
        spv.end_function();
    };

    // Compute shaders with threadgroup / simdgroup barriers need barrier-safe control flow (grid clip
    // without early return, workgroup-scheduled flattened CFG): see thread_inactive and flat_sched.
    bool cs_has_barrier = false;
    uint32_t var_flat_sched = 0;  // Workgroup uint[3]: per-iteration min state of the flattened CFG
    if (fn.stage == ShaderStage::Compute) {
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size()) continue;
            const std::string& n = mod.values[ins.callee_val_idx].name;
            if (n.rfind("air.wg.barrier", 0) == 0) {  // simdgroup barriers lower to memory barriers
                cs_has_barrier = true;
                break;
            }
        }
        if (cs_has_barrier) {
            uint32_t arr_t = spv.type_array(t_u32, spv.const_u32(3));
            var_flat_sched = spv.add_variable(spv.type_pointer(kSpvStorageWorkgroup, arr_t), kSpvStorageWorkgroup);
            iface_vars.push_back(var_flat_sched);
        }
    }

    // Ray queries (rt_link turned air.intersect into cyp.rq.* calls): the top-level structures are an array of
    // descriptors, and one query object serves every trace of the function (they never overlap).
    uint32_t var_rt_accel = 0, t_rt_accel = 0, t_rt_query = 0;
    for (const auto& ins : mod.insts) {
        if (ins.rec_code == 34 /* CALL */ && ins.callee_val_idx < mod.values.size() &&
            mod.values[ins.callee_val_idx].name == "cyp.rq.init") {
            spv.add_capability(4472 /* RayQueryKHR */);
            spv.add_extension("SPV_KHR_ray_query");
            t_rt_accel = spv.type_plain(5341 /* OpTypeAccelerationStructureKHR */);
            t_rt_query = spv.type_plain(4472 /* OpTypeRayQueryKHR */);
            var_rt_accel = spv.add_variable(
                spv.type_pointer(kSpvStorageUniformConstant, spv.type_runtime_array(t_rt_accel)),
                kSpvStorageUniformConstant);
            spv.add_decorate(var_rt_accel, kSpvDecDescriptorSet, {kRtAccelSet});
            spv.add_decorate(var_rt_accel, kSpvDecBinding, {kRtAccelBinding});
            iface_vars.push_back(var_rt_accel);
            break;
        }
    }

    uint32_t main_id = spv.alloc_id();
    uint32_t exec_model = (fn.stage == ShaderStage::Vertex) ? 0u : (fn.stage == ShaderStage::Fragment ? 4u : 5u);
    spv.add_entry_point(exec_model, main_id, "main", iface_vars);
    if (fn.stage == ShaderStage::Fragment) spv.add_execution_mode(main_id, 7 /* OriginUpperLeft */);
    if (fn.stage == ShaderStage::Fragment && frag_writes_depth) {
        spv.add_execution_mode(main_id, 12 /* DepthReplacing */);
        if (frag_depth_mode) spv.add_execution_mode(main_id, frag_depth_mode);
    }
    if (fn.stage == ShaderStage::Fragment && mod.early_fragment_tests) {
        if (!frag_writes_depth) {
            spv.add_execution_mode(main_id, 9 /* EarlyFragmentTests */);
        } else {
            // Metal rejects a depth output on an early_fragment_tests function; Vulkan would silently drop the
            // written depth. Not seen in the game's shaders: keep the late tests and say so.
            CYP_LOGW("AIR2SPV", "%s: [[early_fragment_tests]] on a function that writes depth: tests stay late",
                     fn.name.c_str());
        }
    }
    if (fn.stage == ShaderStage::Compute) spv.add_execution_mode(main_id, 17 /* LocalSize */, {8, 8, 1});

    uint32_t t_fn = spv.type_function(t_void, {});
    spv.begin_function(t_void, main_id, t_fn);
    uint32_t entry_lbl = spv.add_label();
    (void)entry_lbl;

    // Emit local alloca variables upfront in the entry block (SPIR-V rule!)
    std::unordered_map<uint32_t, uint32_t> alloca_vars;
    for (const auto& inst : mod.insts) {
        if (inst.rec_code == 19 /* ALLOCA */ && inst.val_idx != ~0u) {
            uint32_t air_et = mod.values[inst.val_idx].local_alloca_elem_air_type;
            uint32_t spv_et = map_type(map_type, air_et);
            uint32_t var_id = spv.alloc_id();
            spv.emit_op(59 /* OpVariable */, {spv.type_pointer(kSpvStorageFunction, spv_et), var_id, kSpvStorageFunction});
            alloca_vars[inst.val_idx] = var_id;
            mod.values[inst.val_idx].spv_id = var_id;
            mod.values[inst.val_idx].spv_type = spv.type_pointer(kSpvStorageFunction, spv_et);
        }
    }
    uint32_t var_rt_query = 0;
    if (t_rt_query != 0) {
        var_rt_query = spv.alloc_id();
        spv.emit_op(59 /* OpVariable */,
                    {spv.type_pointer(kSpvStorageFunction, t_rt_query), var_rt_query, kSpvStorageFunction});
    }
    // Late Function variables (flattened CFG) are inserted here, right after the alloca variables.
    const size_t entry_var_pos = spv.function_words();

    // Load StageArgs base BDA from Push Constants
    uint32_t pc_member = (fn.stage == ShaderStage::Vertex) ? 0u : (fn.stage == ShaderStage::Fragment ? 1u : 2u);
    uint32_t pc_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStoragePushConstant, t_u64), pc_ptr, var_pc, spv.const_u32(pc_member)});
    uint32_t stage_args_bda = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u64, stage_args_bda, pc_ptr});

    // Null-page guard: Metal code dereferences nil buffers / argument-buffer pointers (address 0 +
    // offset), which faults the GPU on Vulkan (VK_EXT_device_fault reported reads at 0x0). Addresses
    // below kNullGuardLimit are redirected into the runtime's zero-filled scratch buffer, whose address
    // arrives in push-constant member 3 (metal_runtime kNullBufBytes must be >= 2 * kNullGuardLimit).
    constexpr uint64_t kNullGuardLimit = 0x80000;
    uint32_t null_pc_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStoragePushConstant, t_u64), null_pc_ptr, var_pc, spv.const_u32(3)});
    uint32_t null_bda = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u64, null_bda, null_pc_ptr});
    // Compute shaders with threadgroup barriers and a dispatchThreads grid clip: Metal does not launch the
    // threads outside the grid (edge threadgroups are smaller), Vulkan does. Those threads may not return
    // early (a barrier that not every invocation of the workgroup reaches hangs Adreno -> DEVICE_LOST), so
    // they run the whole body with thread_inactive = true and their memory writes are neutralised:
    // buffer stores/atomics go to a sink inside the null buffer (offset kWriteSinkOffset, above everything
    // the null guard can read), image writes/atomics get an out-of-range coordinate (robustImageAccess
    // discards them). Threadgroup memory is still shared with them.
    constexpr uint64_t kWriteSinkOffset = 0xC0000;  // < metal_runtime kNullBufBytes (1 MiB) - 64
    uint32_t thread_inactive = 0;  // bool id, 0 = every launched thread is real
    uint32_t write_sink = 0;       // u64 id: null_bda + kWriteSinkOffset
    // Wild pointers: game data read as a pointer (e.g. 0x492492490000 from fs:7249 / cs:704) faults just like
    // nil. Valid addresses are [kNullGuardLimit, kWildAddrLimit) (one unsigned compare after the subtract);
    // anything else reads the null buffer at (addr & (kNullGuardLimit - 1)). The runtime warns if Vulkan
    // ever hands out a buffer address at or above kWildAddrLimit (metal_runtime kMaxGuardedBda).
    constexpr uint64_t kWildAddrLimit = 1ULL << 40;
    // The guard works on the two 32-bit halves of the address: Adreno has no 64-bit integer ALU, so 64-bit
    // sub / compare / add / select each lower to several instructions (~17 per guard); this form is ~9.
    //   valid      = hi < 2^(40-32) && (hi != 0 || lo >= kNullGuardLimit)   <=>  kNullGuardLimit <= addr < 2^40
    //   redirected = {null_lo + (lo & (kNullGuardLimit - 1)), null_hi}
    // The runtime aligns null_bda to 1 MiB (metal_runtime kNullBufAlign), so the low-word add never carries and
    // the redirected address equals null_bda + (addr & (kNullGuardLimit - 1)) exactly.
    static_assert(kWildAddrLimit == (1ULL << 40) && kNullGuardLimit <= (1u << 20), "32-bit guard form assumptions");
    const uint32_t t_v2u32 = spv.type_vector(t_u32, 2);
    // The two 32-bit words of a u64. One OpBitcast to uvec2 where the driver gets that right; Qualcomm's compiler
    // returns only 16 bits of the low word for a value loaded from a push constant or from memory (metal_runtime's
    // driver self-test sets u64_split_by_bitcast_ok), so there it is a truncating convert and a shift.
    const bool split_by_bitcast = u64_split_by_bitcast_ok();
    auto split_u64 = [&](uint32_t v64, uint32_t& lo, uint32_t& hi) {
        lo = spv.alloc_id();
        hi = spv.alloc_id();
        if (split_by_bitcast) {
            const uint32_t v2 = spv.alloc_id();
            spv.emit_op(124 /* OpBitcast */, {t_v2u32, v2, v64});
            spv.emit_op(81 /* OpCompositeExtract */, {t_u32, lo, v2, 0});
            spv.emit_op(81 /* OpCompositeExtract */, {t_u32, hi, v2, 1});
        } else {
            const uint32_t sh = spv.alloc_id();
            spv.emit_op(113 /* OpUConvert */, {t_u32, lo, v64});
            spv.emit_op(194 /* OpShiftRightLogical */, {t_u64, sh, v64, spv.const_u32(32)});
            spv.emit_op(113 /* OpUConvert */, {t_u32, hi, sh});
        }
    };
    uint32_t null_lo = 0, null_hi = 0;
    split_u64(null_bda, null_lo, null_hi);
    // Dynamic offsets from a guarded root (GEP with a runtime index) are added as a 32-bit word index masked by the
    // root's guard_mask instead of a second full guard on the 64-bit sum: a redirected root keeps at most
    // 4 * kDynNullWordMask bytes of dynamic offset, so root + dyn + const stays below kWriteSinkOffset.
    constexpr uint32_t kDynNullWordMask = 0x3FFFu;  // 64 KiB - 4
    auto guard_addr = [&](uint32_t addr_u64, uint32_t* mask_out = nullptr) -> uint32_t {
        auto op = [&](uint32_t opcode, uint32_t type, std::initializer_list<uint32_t> args) {
            uint32_t id = spv.alloc_id();
            std::vector<uint32_t> w{type, id};
            w.insert(w.end(), args.begin(), args.end());
            spv.emit_op(opcode, w);
            return id;
        };
        uint32_t lo = 0, hi = 0;
        split_u64(addr_u64, lo, hi);
        const uint32_t below_limit = op(176 /* OpULessThan */, t_bool,
                                        {hi, spv.const_u32(static_cast<uint32_t>(kWildAddrLimit >> 32))});
        const uint32_t hi_nz = op(171 /* OpINotEqual */, t_bool, {hi, spv.const_u32(0)});
        const uint32_t lo_ok = op(174 /* OpUGreaterThanEqual */, t_bool,
                                  {lo, spv.const_u32(static_cast<uint32_t>(kNullGuardLimit))});
        const uint32_t above_null = op(166 /* OpLogicalOr */, t_bool, {hi_nz, lo_ok});
        const uint32_t valid = op(167 /* OpLogicalAnd */, t_bool, {below_limit, above_null});
        const uint32_t low = op(199 /* OpBitwiseAnd */, t_u32, {lo, spv.const_u32(static_cast<uint32_t>(kNullGuardLimit - 1))});
        const uint32_t red_lo = op(128 /* OpIAdd */, t_u32, {null_lo, low});
        const uint32_t g_lo = op(169 /* OpSelect */, t_u32, {valid, lo, red_lo});
        const uint32_t g_hi = op(169 /* OpSelect */, t_u32, {valid, hi, null_hi});
        if (mask_out) {
            *mask_out = op(169 /* OpSelect */, t_u32, {valid, spv.const_u32(0xFFFFFFFFu), spv.const_u32(kDynNullWordMask)});
        }
        const uint32_t gv = op(80 /* OpCompositeConstruct */, t_v2u32, {g_lo, g_hi});
        return op(124 /* OpBitcast */, t_u64, {gv});
    };
    // Address for a device-memory WRITE (store / atomic). Goes to the write sink (null_bda + kWriteSinkOffset)
    // instead of memory when the address is one the read guard would redirect (nil, wild), when it already points
    // into the null buffer's zero region [null_bda, null_bda + kWriteSinkOffset) (a pointer derived from a redirected
    // root: its guard ran at the root, not here), and for inactive threads. A write through nil must never make
    // later nil reads return non-zero data.
    auto store_addr = [&](uint32_t addr_u64) -> uint32_t {
        auto op = [&](uint32_t opcode, uint32_t type, std::initializer_list<uint32_t> args) {
            uint32_t id = spv.alloc_id();
            std::vector<uint32_t> w{type, id};
            w.insert(w.end(), args.begin(), args.end());
            spv.emit_op(opcode, w);
            return id;
        };
        uint32_t lo = 0, hi = 0;
        split_u64(addr_u64, lo, hi);
        const uint32_t below_limit = op(176 /* OpULessThan */, t_bool,
                                        {hi, spv.const_u32(static_cast<uint32_t>(kWildAddrLimit >> 32))});
        const uint32_t hi_nz = op(171 /* OpINotEqual */, t_bool, {hi, spv.const_u32(0)});
        const uint32_t lo_ok = op(174 /* OpUGreaterThanEqual */, t_bool,
                                  {lo, spv.const_u32(static_cast<uint32_t>(kNullGuardLimit))});
        const uint32_t above_null = op(166 /* OpLogicalOr */, t_bool, {hi_nz, lo_ok});
        const uint32_t valid = op(167 /* OpLogicalAnd */, t_bool, {below_limit, above_null});
        // null_bda is 1 MiB-aligned: addr in [null_bda, null_bda + kWriteSinkOffset) <=> same high word and
        // lo - null_lo < kWriteSinkOffset (unsigned).
        const uint32_t same_hi = op(170 /* OpIEqual */, t_bool, {hi, null_hi});
        const uint32_t rel = op(130 /* OpISub */, t_u32, {lo, null_lo});
        const uint32_t rel_low = op(176 /* OpULessThan */, t_bool,
                                    {rel, spv.const_u32(static_cast<uint32_t>(kWriteSinkOffset))});
        const uint32_t in_null = op(167 /* OpLogicalAnd */, t_bool, {same_hi, rel_low});
        uint32_t sink = op(166 /* OpLogicalOr */, t_bool, {op(168 /* OpLogicalNot */, t_bool, {valid}), in_null});
        if (thread_inactive != 0) sink = op(166 /* OpLogicalOr */, t_bool, {sink, thread_inactive});
        const uint32_t sink_lo = op(128 /* OpIAdd */, t_u32, {null_lo, spv.const_u32(static_cast<uint32_t>(kWriteSinkOffset))});
        const uint32_t g_lo = op(169 /* OpSelect */, t_u32, {sink, sink_lo, lo});
        const uint32_t g_hi = op(169 /* OpSelect */, t_u32, {sink, null_hi, hi});
        const uint32_t gv = op(80 /* OpCompositeConstruct */, t_v2u32, {g_lo, g_hi});
        return op(124 /* OpBitcast */, t_u64, {gv});
    };
    // uint3 image coordinate for a write / image atomic: out of range for inactive threads.
    auto write_coord = [&](uint32_t xyz_v3u32) -> uint32_t {
        if (thread_inactive == 0) return xyz_v3u32;
        uint32_t t_v3b = spv.type_vector(t_bool, 3);
        uint32_t cond = spv.alloc_id();
        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3b, cond, thread_inactive, thread_inactive, thread_inactive});
        const uint32_t oob = spv.const_u32(0xFFFFFFFFu);
        uint32_t r = spv.alloc_id();
        spv.emit_op(169 /* OpSelect */, {t_v3u32, r, cond, spv.const_composite(t_v3u32, {oob, oob, oob}), xyz_v3u32});
        return r;
    };

    // Any guarded base pointer + non-negative constant offset <= kMaxGuardedOffset (256 KiB - 16 B) stays
    // strictly inside the read-only zero region [0, kWriteSinkOffset) of the 1 MiB null buffer when the base
    // was redirected to null_bda + (raw & 0x7FFFF), allowing contiguous scalar loads from the same guarded
    // base to omit per-load OpSelect guards and vectorize in Mesa Turnip (nir_opt_load_store_vectorize).
    constexpr uint32_t kMaxGuardedOffset = 0x3FFF0u;
    // With a dynamic part (<= 4 * kDynNullWordMask = 0xFFFC bytes when redirected) the constant part gets 64 KiB less.
    constexpr uint32_t kMaxGuardedOffsetDyn = kMaxGuardedOffset - 0x10000u;
    static_assert(0x7FFFFu + 4u * kDynNullWordMask + kMaxGuardedOffsetDyn < kWriteSinkOffset,
                  "dynamic guarded offsets must stay in the null buffer's zero region");
    // Loads from Metal `constant` memory (addrspace 2) are read-only for the whole draw / dispatch (the language has
    // no stores to it, and the guarded nil root reads the null buffer's zero region, which nothing writes). They go
    // through a PhysicalStorageBuffer pointer to a Block { NonWritable member }: spirv_to_nir then gives the load
    // ACCESS_NON_WRITEABLE, nir_opt_access adds ACCESS_CAN_REORDER, and nir_opt_preamble may move it into the
    // preamble. Without it, CAN_REORDER is only inferred for global loads of shaders that write no buffer or image,
    // so in a writing compute shader the constant loads hoisted by hoist_uniform_constant_loads stayed in per-fiber
    // registers from the top of the shader: cs:9e8b (light list, writes a 3D texture) went from 32 registers / 6
    // waves / no spills (0.1.74) to 48 / 4 / ~230 spill instructions in 0.1.75 (v30 hoist), 36 ms per 1080p frame.
    std::unordered_map<uint32_t, uint32_t> t_ro_block_ptr;  // value type -> PSB pointer to Block { NonWritable T }
    auto ro_block_ptr_type = [&](uint32_t member_t) -> uint32_t {
        if (auto it = t_ro_block_ptr.find(member_t); it != t_ro_block_ptr.end()) return it->second;
        const uint32_t blk = spv.type_struct_unique({member_t});
        spv.add_decorate(blk, 2 /* Block */);
        spv.add_member_decorate(blk, 0, 35 /* Offset */, {0});
        spv.add_member_decorate(blk, 0, 24 /* NonWritable */);
        const uint32_t p = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, blk);
        t_ro_block_ptr[member_t] = p;
        return p;
    };
    // Read-only Block { member_t } pointer at `addr_u64` (index it with OpAccessChain 0, ...).
    auto ro_member_ptr = [&](uint32_t member_t, uint32_t addr_u64) -> uint32_t {
        const uint32_t blk_ptr = spv.alloc_id();
        spv.emit_op(120 /* OpConvertUToPtr */, {ro_block_ptr_type(member_t), blk_ptr, addr_u64});
        return blk_ptr;
    };
    auto emit_phys_load = [&](uint32_t spv_val_type, uint64_t align, uint32_t addr_u64,
                              bool already_guarded = false, bool read_only = false) -> uint32_t {
        uint32_t eff_addr = already_guarded ? addr_u64 : guard_addr(addr_u64);
        uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, spv_val_type);
        uint32_t ptr_id = spv.alloc_id();
        if (read_only && spv.numeric_type_bits(spv_val_type) != 0) {
            const uint32_t blk_ptr = ro_member_ptr(spv_val_type, eff_addr);
            spv.emit_op(65 /* OpAccessChain */, {ptr_ty, ptr_id, blk_ptr, spv.const_u32(0)});
        } else {
            spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, eff_addr});
        }
        uint32_t out_id = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {spv_val_type, out_id, ptr_id, 0x2 /* Aligned */, static_cast<uint32_t>(std::max<uint64_t>(1, align))});
        return out_id;
    };
    // Reads of our own StageArgs table: the runtime guarantees stage_args_bda is a live ring address (it falls
    // back to the zero-filled null buffer, never 0), so the per-load null guard (64-bit compare + add +
    // select) is skipped. Game-supplied pointers loaded from it still go through emit_phys_load.
    // Shaders never write the table (the CPU fills it before the draw / dispatch), so it is read through a read-only
    // Block like constant memory: the buffer-argument roots of the hoisted constant loads come from here, and the
    // preamble can only take those loads together with their root.
    auto emit_stage_args_load = [&](uint32_t spv_val_type, uint64_t align, uint32_t addr_u64) -> uint32_t {
        uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, spv_val_type);
        uint32_t ptr_id = spv.alloc_id();
        if (spv.numeric_type_bits(spv_val_type) != 0) {
            const uint32_t blk_ptr = ro_member_ptr(spv_val_type, addr_u64);
            spv.emit_op(65 /* OpAccessChain */, {ptr_ty, ptr_id, blk_ptr, spv.const_u32(0)});
        } else {
            spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, addr_u64});
        }
        uint32_t out_id = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {spv_val_type, out_id, ptr_id, 0x2 /* Aligned */, static_cast<uint32_t>(std::max<uint64_t>(1, align))});
        return out_id;
    };

    // Load of `air_t` at guarded root + `off` addressed as OpPtrAccessChain(root as uint*, off / 4), one 32-bit word
    // per component. Turnip lowers a deref chain off one cast to load_global_offset(base = root, offset = constant),
    // so every load from the same guarded base shares its 64-bit base: nir_opt_load_store_vectorize merges the
    // words back into vec2/3/4 ldg and nir_opt_offsets folds the offset into the instruction. The former
    // OpIAdd(u64) + OpConvertUToPtr per load gave each load its own 64-bit base (a 64-bit add with carry and a
    // live register pair per load, no vectorization): 48 registers and ~220 spill loads per vertex in the
    // skinning G-buffer VS (driver stats, log 110449). Returns 0 when the type / offset does not fit
    // (non-32-bit components, unaligned offset); the caller then uses emit_phys_load.
    uint32_t t_ptr_psb_u32_s4 = 0;
    uint32_t t_rarr_u32_s4 = 0;  // uint[] with ArrayStride 4, member of the read-only Block
    // `dyn` (u32 word index, 0 = none) is added to every word index: Turnip keeps the 64-bit root as the base and
    // the 32-bit dynamic offset as the offset of load_global_offset (ldg base + register offset, no 64-bit add).
    // `read_only` (constant memory): the words are addressed as OpAccessChain(Block { NonWritable uint[] }, 0, i)
    // instead (see ro_block_ptr_type); the deref chain is the same cast + array offset for Turnip.
    auto emit_root_load = [&](uint32_t air_t, uint32_t res_t, uint32_t root, uint32_t off,
                              uint32_t dyn = 0, bool read_only = false) -> uint32_t {
        if (root == 0 || (off & 3u) != 0 || air_t >= mod.types.size()) return 0;
        const AirType& at = mod.types[air_t];
        uint32_t words = 0;
        if ((at.kind == AirType::Float || at.kind == AirType::Int) && at.bits == 32) {
            words = 1;
        } else if ((at.kind == AirType::Int && at.bits == 64) || at.kind == AirType::Pointer) {
            words = 2;
        } else if (at.kind == AirType::Vector && at.count >= 2 && at.count <= 4 && !at.elems.empty() &&
                   at.elems[0] < mod.types.size()) {
            const AirType& et = mod.types[at.elems[0]];
            if ((et.kind == AirType::Float || et.kind == AirType::Int) && et.bits == 32) words = at.count;
        }
        if (words == 0 || spv.numeric_type_bits(res_t) != words * 32) return 0;
        if (t_ptr_psb_u32_s4 == 0) {
            t_ptr_psb_u32_s4 = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, t_u32);
            spv.add_decorate(t_ptr_psb_u32_s4, 6 /* ArrayStride */, {4});
        }
        uint32_t base_ptr = 0;
        if (read_only) {
            if (t_rarr_u32_s4 == 0) {
                t_rarr_u32_s4 = spv.type_runtime_array(t_u32);
                spv.add_decorate(t_rarr_u32_s4, 6 /* ArrayStride */, {4});
            }
            base_ptr = ro_member_ptr(t_rarr_u32_s4, root);
        } else {
            base_ptr = spv.alloc_id();
            spv.emit_op(120 /* OpConvertUToPtr */, {t_ptr_psb_u32_s4, base_ptr, root});
        }
        std::vector<uint32_t> w;
        for (uint32_t k = 0; k < words; ++k) {
            uint32_t idx = spv.const_u32(off / 4 + k);
            if (dyn != 0) {
                const uint32_t sum = spv.alloc_id();
                spv.emit_op(128 /* OpIAdd */, {t_u32, sum, dyn, idx});
                idx = sum;
            }
            const uint32_t elem_ptr = spv.alloc_id();
            if (read_only) {
                spv.emit_op(65 /* OpAccessChain */, {t_ptr_psb_u32_s4, elem_ptr, base_ptr, spv.const_u32(0), idx});
            } else {
                spv.emit_op(67 /* OpPtrAccessChain */, {t_ptr_psb_u32_s4, elem_ptr, base_ptr, idx});
            }
            const uint32_t v = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, v, elem_ptr, 0x2 /* Aligned */, 4});
            w.push_back(v);
        }
        uint32_t raw = w[0];
        uint32_t raw_t = t_u32;
        if (words > 1) {
            raw_t = spv.type_vector(t_u32, words);
            raw = spv.alloc_id();
            std::vector<uint32_t> ops{raw_t, raw};
            ops.insert(ops.end(), w.begin(), w.end());
            spv.emit_op(80 /* OpCompositeConstruct */, ops);
        }
        if (raw_t == res_t) return raw;
        const uint32_t out = spv.alloc_id();
        spv.emit_op(124 /* OpBitcast */, {res_t, out, raw});
        return out;
    };

    // Compute built-ins, all produced as uint3 then adapted to the declared parameter type.
    auto is_compute_builtin = [&](const std::string& s) {
        static const char* const kNames[] = {
            "air.thread_position_in_grid", "air.thread_position_in_threadgroup", "air.threadgroup_position_in_grid",
            "air.thread_index_in_threadgroup", "air.threads_per_threadgroup", "air.threadgroups_per_grid",
            "air.threads_per_grid", "air.thread_index_in_simdgroup", "air.simdgroup_index_in_threadgroup",
            "air.thread_index_in_quadgroup", "air.threads_per_simdgroup"};
        for (const char* n : kNames) {
            if (s == n) return true;
        }
        return false;
    };
    auto load_u32_builtin = [&](uint32_t var) -> uint32_t {
        uint32_t id = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_u32, id, var});
        return id;
    };
    auto splat_x = [&](uint32_t s) -> uint32_t {
        uint32_t id = spv.alloc_id();
        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, id, s, spv.const_u32(0), spv.const_u32(0)});
        return id;
    };
    auto load_compute_builtin_u3 = [&](const std::string& s) -> uint32_t {
        uint32_t id = 0;
        if (s == "air.thread_position_in_grid" || s == "air.thread_position_in_threadgroup" ||
            s == "air.threadgroup_position_in_grid" || s == "air.threadgroups_per_grid") {
            uint32_t var = s == "air.thread_position_in_grid" ? in_gid
                         : s == "air.thread_position_in_threadgroup" ? in_lid
                         : s == "air.threadgroup_position_in_grid" ? in_wgid : in_nwg;
            id = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_v3u32, id, var});
        } else if (s == "air.threads_per_threadgroup") {
            id = wg_size_const;
        } else if (s == "air.threads_per_grid") {
            uint32_t nwg = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_v3u32, nwg, in_nwg});
            id = spv.alloc_id();
            spv.emit_op(132 /* OpIMul */, {t_v3u32, id, nwg, wg_size_const});
        } else if (s == "air.thread_index_in_threadgroup") {
            id = splat_x(load_u32_builtin(in_lidx));
        } else if (s == "air.thread_index_in_simdgroup" && in_sg_lane) {
            // 32-lane SIMD-group model (see var_sg_lane): lane within the 32-lane cluster.
            uint32_t l = spv.alloc_id();
            spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, l, load_u32_builtin(in_sg_lane), spv.const_u32(31)});
            id = splat_x(l);
        } else if (s == "air.simdgroup_index_in_threadgroup" && in_sg_id && in_sg_size && in_sg_lane) {
            // SubgroupId * (SubgroupSize / 32) + lane / 32.
            uint32_t per = spv.alloc_id(), base = spv.alloc_id(), cl = spv.alloc_id(), r = spv.alloc_id();
            spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, per, load_u32_builtin(in_sg_size), spv.const_u32(5)});
            spv.emit_op(132 /* OpIMul */, {t_u32, base, load_u32_builtin(in_sg_id), per});
            spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, cl, load_u32_builtin(in_sg_lane), spv.const_u32(5)});
            spv.emit_op(128 /* OpIAdd */, {t_u32, r, base, cl});
            id = splat_x(r);
        } else if (s == "air.threads_per_simdgroup" && in_sg_size) {
            id = splat_x(spv.const_u32(32));
        } else if (s == "air.thread_index_in_quadgroup" && in_sg_lane) {
            uint32_t q = spv.alloc_id();
            spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, q, load_u32_builtin(in_sg_lane), spv.const_u32(3)});
            id = splat_x(q);
        } else {
            id = spv.const_null(t_v3u32);
        }
        return id;
    };
    // uint3 -> declared parameter type (uint/ushort scalar, 2- or 3-vectors).
    auto adapt_u3_to = [&](uint32_t u3, uint32_t spv_t, uint32_t air_t) -> uint32_t {
        if (spv_t == t_v3u32) return u3;
        const AirType* at = air_t < mod.types.size() ? &mod.types[air_t] : nullptr;
        uint32_t n = (at && at->kind == AirType::Vector) ? at->count : 1;
        uint32_t ebits = 32;
        if (at) {
            uint32_t et = (at->kind == AirType::Vector && !at->elems.empty()) ? at->elems[0] : air_t;
            if (et < mod.types.size() && mod.types[et].kind == AirType::Int) ebits = mod.types[et].bits;
        }
        uint32_t v32 = u3;
        if (n == 1) {
            v32 = spv.alloc_id();
            spv.emit_op(81 /* OpCompositeExtract */, {t_u32, v32, u3, 0});
        } else if (n == 2) {
            v32 = spv.alloc_id();
            spv.emit_op(79 /* OpVectorShuffle */, {spv.type_vector(t_u32, 2), v32, u3, u3, 0, 1});
        }
        if (ebits == 32) return v32;
        uint32_t r = spv.alloc_id();
        spv.emit_op(113 /* OpUConvert */, {spv_t, r, v32});
        return r;
    };

    // Materialize Entry Function Parameters
    for (uint32_t vi = 0; vi < mod.values.size(); ++vi) {
        auto& v = mod.values[vi];
        if (v.kind != AirValue::Param) continue;
        AirParamMeta pm;
        for (const auto& m : mod.param_meta) {
            if (m.arg_idx == v.param_idx) { pm = m; break; }
        }
        uint32_t spv_t = map_type(map_type, v.type_id);
        v.spv_type = spv_t;
        if (pm.semantic == "air.vertex_id") {
            uint32_t id = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, id, in_vid});
            v.spv_id = id;
        } else if (pm.semantic == "air.instance_id") {
            uint32_t id = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, id, in_iid});
            v.spv_id = id;
        } else if (pm.semantic == "air.position") {
            uint32_t id = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_v4f32, id, in_frag_coord});
            v.spv_id = id;
        } else if (pm.semantic == "air.fragment_input" && frag_in_locs.count(v.param_idx) &&
                   frag_in_locs[v.param_idx].is_int) {
            // Flat uvec4 lanes -> the AIR value (i1: != 0, narrower ints: truncate, float lanes: bit-cast).
            uint32_t raw = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_v4u32, raw, frag_in_locs[v.param_idx].var});
            auto lane_to_air = [&](uint32_t k, uint32_t etid) -> uint32_t {
                uint32_t c = spv.alloc_id();
                spv.emit_op(81 /* OpCompositeExtract */, {t_u32, c, raw, k});
                if (etid >= mod.types.size()) return spv.const_null(t_u32);
                const auto& et = mod.types[etid];
                const uint32_t et_spv = map_type(map_type, etid);
                uint32_t r = spv.alloc_id();
                if (et.kind == AirType::Int || et.kind == AirType::Bool) {
                    if (et_spv == t_u32) return c;
                    if (et_spv == t_bool) {
                        spv.emit_op(171 /* OpINotEqual */, {t_bool, r, c, spv.const_u32(0)});
                    } else {
                        spv.emit_op(113 /* OpUConvert */, {et_spv, r, c});
                    }
                    return r;
                }
                spv.emit_op(124 /* OpBitcast */, {t_f32, r, c});
                if (et.kind == AirType::Half) {
                    uint32_t h = spv.alloc_id();
                    spv.emit_op(115 /* OpFConvert */, {et_spv, h, r});
                    return h;
                }
                return et.kind == AirType::Float ? r : spv.const_null(et_spv);
            };
            const AirType* at = v.type_id < mod.types.size() ? &mod.types[v.type_id] : nullptr;
            if (at && at->kind == AirType::Vector && !at->elems.empty()) {
                std::vector<uint32_t> op{spv_t, spv.alloc_id()};
                for (uint32_t k = 0; k < std::clamp<uint32_t>(at->count, 2, 4); ++k) op.push_back(lane_to_air(k, at->elems[0]));
                spv.emit_op(80 /* OpCompositeConstruct */, op);
                v.spv_id = op[1];
            } else if (at && (at->kind == AirType::Int || at->kind == AirType::Bool || at->kind == AirType::Float ||
                              at->kind == AirType::Half)) {
                v.spv_id = lane_to_air(0, v.type_id);
            } else {
                v.spv_id = spv.const_null(spv_t);
            }
        } else if (pm.semantic == "air.fragment_input" && frag_in_locs.count(v.param_idx)) {
            uint32_t raw = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_v4f32, raw, frag_in_locs[v.param_idx].var});
            if (spv_t == t_v4f32) {
                v.spv_id = raw;
            } else if (v.type_id < mod.types.size()) {
                const auto& at = mod.types[v.type_id];
                auto extract_f = [&](uint32_t comp) -> uint32_t {
                    uint32_t c = spv.alloc_id();
                    spv.emit_op(81 /* OpCompositeExtract */, {t_f32, c, raw, comp});
                    return c;
                };
                if (at.kind == AirType::Float) {
                    v.spv_id = extract_f(0);
                } else if (at.kind == AirType::Half) {
                    uint32_t f = extract_f(0);
                    uint32_t h = spv.alloc_id();
                    spv.emit_op(115 /* OpFConvert */, {spv_t, h, f});
                    v.spv_id = h;
                } else if (at.kind == AirType::Vector) {
                    uint32_t cnt = std::clamp<uint32_t>(at.count, 2, 4);
                    uint32_t et_id = at.elems.empty() ? 0 : at.elems[0];
                    bool is_half = et_id < mod.types.size() && mod.types[et_id].kind == AirType::Half;
                    bool is_int = et_id < mod.types.size() && mod.types[et_id].kind == AirType::Int;
                    std::vector<uint32_t> cs;
                    for (uint32_t k = 0; k < cnt; ++k) cs.push_back(extract_f(k));
                    uint32_t fv = (cnt == 4) ? raw : spv.alloc_id();
                    if (cnt < 4) {
                        uint32_t fvt = spv.type_vector(t_f32, cnt);
                        std::vector<uint32_t> op{fvt, fv};
                        op.insert(op.end(), cs.begin(), cs.end());
                        spv.emit_op(80 /* OpCompositeConstruct */, op);
                    }
                    if (is_half) {
                        uint32_t hv = spv.alloc_id();
                        spv.emit_op(115 /* OpFConvert */, {spv_t, hv, fv});
                        v.spv_id = hv;
                    } else if (is_int) {
                        uint32_t iv = spv.alloc_id();
                        spv.emit_op(109 /* OpConvertFToU */, {spv_t, iv, fv});
                        v.spv_id = iv;
                    } else {
                        v.spv_id = fv;
                    }
                } else {
                    v.spv_id = spv.const_null(spv_t);
                }
            } else {
                v.spv_id = spv.const_null(spv_t);
            }
        } else if (pm.semantic == "air.vertex_input" && vertex_inputs.count(v.param_idx)) {
            const VertexInputVar& vin = vertex_inputs[v.param_idx];
            uint32_t raw = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {vin.type, raw, vin.var});
            const AirType* at = v.type_id < mod.types.size() ? &mod.types[v.type_id] : nullptr;
            const bool is_vec = at && at->kind == AirType::Vector;
            const uint32_t cnt = is_vec ? std::clamp<uint32_t>(at->count, 1, 4) : 1;
            uint32_t et = (is_vec && !at->elems.empty()) ? at->elems[0] : v.type_id;
            const bool half = et < mod.types.size() && mod.types[et].kind == AirType::Half;
            const uint32_t ebits = (et < mod.types.size() && mod.types[et].kind == AirType::Int) ? mod.types[et].bits : 32;
            // 32-bit view: floats stay float, ints become uint (AIR ints carry no signedness).
            uint32_t c32 = vin.is_int ? t_u32 : t_f32;
            uint32_t v4 = raw;
            if (vin.is_signed) {
                v4 = spv.alloc_id();
                spv.emit_op(124 /* OpBitcast */, {t_v4u32, v4, raw});
            }
            uint32_t shaped = v4;
            if (cnt == 1) {
                shaped = spv.alloc_id();
                spv.emit_op(81 /* OpCompositeExtract */, {c32, shaped, v4, 0});
            } else if (cnt < 4) {
                shaped = spv.alloc_id();
                std::vector<uint32_t> ops{spv.type_vector(c32, cnt), shaped, v4, v4};
                for (uint32_t k = 0; k < cnt; ++k) ops.push_back(k);
                spv.emit_op(79 /* OpVectorShuffle */, ops);
            }
            const uint32_t shaped_t = cnt == 1 ? c32 : spv.type_vector(c32, cnt);
            if (shaped_t == spv_t) {
                v.spv_id = shaped;
            } else if (!vin.is_int && half) {
                v.spv_id = spv.alloc_id();
                spv.emit_op(115 /* OpFConvert */, {spv_t, v.spv_id, shaped});
            } else if (vin.is_int && ebits != 32) {
                v.spv_id = spv.alloc_id();
                spv.emit_op(vin.is_signed ? 114 /* OpSConvert */ : 113 /* OpUConvert */, {spv_t, v.spv_id, shaped});
            } else {
                CYP_LOGW("AIR2SPV", "%s: vertex input attribute(%u) type '%s' not handled: reads as 0", fn.name.c_str(),
                         pm.location_idx, pm.type_name.c_str());
                v.spv_id = spv.const_null(spv_t);
            }
        } else if (pm.semantic == "air.front_facing" && in_front_facing != 0) {
            uint32_t b = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_bool, b, in_front_facing});
            if (spv_t == t_bool) {
                v.spv_id = b;
            } else if (spv_t == t_u32) {
                v.spv_id = spv.alloc_id();
                spv.emit_op(169 /* OpSelect */, {spv_t, v.spv_id, b, spv.const_u32(1), spv.const_u32(0)});
            } else {
                CYP_LOGW("AIR2SPV", "%s: front_facing parameter of unexpected type: reads as 0", fn.name.c_str());
                v.spv_id = spv.const_null(spv_t);
            }
        } else if (fn.stage == ShaderStage::Compute && is_compute_builtin(pm.semantic)) {
            v.spv_id = adapt_u3_to(load_compute_builtin_u3(pm.semantic), spv_t, v.type_id);
        } else if ((pm.semantic == "air.buffer" || pm.semantic == "air.indirect_buffer") && pm.location_idx < 32) {
            if (pm.location_idx < kPcInlineBufs) {
                // Push-constant copy of the table slot (see the Push Constants struct).
                const uint32_t member = kPcFirstInlineBuf + (fn.stage == ShaderStage::Fragment ? kPcInlineBufs : 0u) +
                                        static_cast<uint32_t>(pm.location_idx);
                uint32_t bp = spv.alloc_id();
                spv.emit_op(65 /* OpAccessChain */,
                            {spv.type_pointer(kSpvStoragePushConstant, t_u64), bp, var_pc, spv.const_u32(member)});
                v.spv_id = spv.alloc_id();
                spv.emit_op(61 /* OpLoad */, {t_u64, v.spv_id, bp});
            } else {
                uint32_t off_id = spv.const_u64(static_cast<uint64_t>(pm.location_idx) * 8ULL);
                uint32_t slot_addr = spv.alloc_id();
                spv.emit_op(128 /* OpIAdd */, {t_u64, slot_addr, stage_args_bda, off_id});
                v.spv_id = emit_stage_args_load(t_u64, 8, slot_addr);
            }
            v.guarded_spv_id = guard_addr(v.spv_id, &v.guard_mask);
            v.guarded_off = 0;
            v.guarded_root = v.guarded_spv_id;
            v.is_physical_ptr = true;
        } else if (pm.semantic == "air.texture" && pm.location_idx < 64) {
            uint32_t off_id = spv.const_u64(256ULL + static_cast<uint64_t>(pm.location_idx) * 4ULL);
            uint32_t slot_addr = spv.alloc_id();
            spv.emit_op(128 /* OpIAdd */, {t_u64, slot_addr, stage_args_bda, off_id});
            uint32_t idx32 = emit_stage_args_load(t_u32, 4, slot_addr);
            uint32_t idx64 = spv.alloc_id();
            spv.emit_op(113 /* OpUConvert */, {t_u64, idx64, idx32});
            uint32_t handle = spv.alloc_id();
            spv.emit_op(128 /* OpIAdd */, {t_u64, handle, idx64, spv.const_u64(kTexGpuIdBase)});
            v.spv_id = handle;
        } else if (pm.semantic == "air.sampler" && pm.location_idx < 16) {
            uint32_t off_id = spv.const_u64(512ULL + static_cast<uint64_t>(pm.location_idx) * 4ULL);
            uint32_t slot_addr = spv.alloc_id();
            spv.emit_op(128 /* OpIAdd */, {t_u64, slot_addr, stage_args_bda, off_id});
            uint32_t idx32 = emit_stage_args_load(t_u32, 4, slot_addr);
            uint32_t idx64 = spv.alloc_id();
            spv.emit_op(113 /* OpUConvert */, {t_u64, idx64, idx32});
            uint32_t handle = spv.alloc_id();
            spv.emit_op(128 /* OpIAdd */, {t_u64, handle, idx64, spv.const_u64(kSmpGpuIdBase)});
            v.spv_id = handle;
        } else {
            if (!pm.unused && (!pm.unknown.empty() || !pm.semantic.empty())) {
                CYP_LOGW("AIR2SPV", "%s: parameter %u semantic '%s' is not materialized for this stage: reads as 0",
                         fn.name.c_str(), v.param_idx, (pm.unknown.empty() ? pm.semantic : pm.unknown).c_str());
            }
            v.spv_id = spv.const_null(spv_t);
        }
    }

    // dispatchThreads: Metal never launches threads outside the grid, Vulkan launches whole
    // workgroups. The runtime stores the grid size at StageArgs+kStageArgsGridOffset (0 = no clip).
    //
    // The branch that returns for those threads is placed after the uniform constant-load chains at the top of the
    // entry block (mod.entry_uniform_prefix; emit_grid_clip in the emission loop), not before them. The return makes
    // the rest of the shader non-uniform control flow for nir_opt_preamble, which moves a load out of it only when
    // the load is ACCESS_CAN_SPECULATE (never set for PhysicalStorageBuffer loads): with the branch first, every
    // argument-buffer pointer chase of a compute shader, and the null / wild guard of each loaded pointer, ran in
    // every wave. IR3 of the hot pipelines (logs 091648, 155511, 162803): 14-16 guards per VS / FS, all in the
    // preamble; 3-19 per CS, all in the main body, with 11-66 ldg (cs:28ef893fab44: 57 ldg, ~200 of its 1221
    // instructions). Those chain members only read constant memory at uniform addresses, so threads outside the
    // grid may run them.
    uint32_t bb0_lbl = entry_lbl;
    uint32_t grid_clip_cond = 0;      // bool id: return before the body (0 = no clip pending)
    uint32_t grid_clip_body_lbl = 0;  // label of the body after the clip (= bb_labels[0], OpPhi predecessor of bb0)
    if (fn.stage == ShaderStage::Compute) {
        uint32_t gaddr = spv.alloc_id();
        spv.emit_op(128 /* OpIAdd */, {t_u64, gaddr, stage_args_bda, spv.const_u64(kStageArgsGridOffset)});
        uint32_t grid = emit_stage_args_load(t_v3u32, 4, gaddr);
        uint32_t gx = spv.alloc_id();
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, gx, grid, 0});
        uint32_t has_grid = spv.alloc_id();
        spv.emit_op(171 /* OpINotEqual */, {t_bool, has_grid, gx, spv.const_u32(0)});
        uint32_t gid = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_v3u32, gid, in_gid});
        uint32_t t_v3b = spv.type_vector(t_bool, 3);
        uint32_t ge = spv.alloc_id();
        spv.emit_op(174 /* OpUGreaterThanEqual */, {t_v3b, ge, gid, grid});
        uint32_t any_ge = spv.alloc_id();
        spv.emit_op(154 /* OpAny */, {t_bool, any_ge, ge});
        uint32_t outside_grid = spv.alloc_id();
        spv.emit_op(167 /* OpLogicalAnd */, {t_bool, outside_grid, has_grid, any_ge});
        // Dispatch-range guard: Adreno 8xx was observed to launch an extra row of workgroups for
        // some odd group counts (reported on Adreno 825/830 by the d2r-mobile port, issues #256/#261:
        // flickering light lists). Those workgroups would write past the game's tile buffers, so any
        // workgroup outside NumWorkgroups returns immediately.
        uint32_t wgid = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_v3u32, wgid, in_wgid});
        uint32_t nwg = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_v3u32, nwg, in_nwg});
        uint32_t wg_ge = spv.alloc_id();
        spv.emit_op(174 /* OpUGreaterThanEqual */, {t_v3b, wg_ge, wgid, nwg});
        uint32_t wg_out = spv.alloc_id();
        spv.emit_op(154 /* OpAny */, {t_bool, wg_out, wg_ge});
        uint32_t outside = wg_out;  // whole extra workgroups are uniform: returning is always safe
        if (cs_has_barrier) {
            thread_inactive = outside_grid;
            write_sink = spv.alloc_id();
            spv.emit_op(128 /* OpIAdd */, {t_u64, write_sink, null_bda, spv.const_u64(kWriteSinkOffset)});
        } else {
            outside = spv.alloc_id();
            spv.emit_op(166 /* OpLogicalOr */, {t_bool, outside, outside_grid, wg_out});
        }
        grid_clip_cond = outside;
        grid_clip_body_lbl = spv.alloc_id();
        bb0_lbl = grid_clip_body_lbl;
    }
    auto emit_grid_clip = [&]() {
        if (grid_clip_cond == 0) return;
        const uint32_t ret_lbl = spv.alloc_id();
        spv.emit_op(247 /* OpSelectionMerge */, {grid_clip_body_lbl, 0});
        spv.emit_op(250 /* OpBranchConditional */, {grid_clip_cond, ret_lbl, grid_clip_body_lbl});
        spv.add_label_id(ret_lbl);
        spv.emit_op(253 /* OpReturn */, {});
        spv.add_label_id(grid_clip_body_lbl);
        grid_clip_cond = 0;
    };

    // ---- Flattened-CFG ("dispatch loop") lowering state -------------------------------------------
    // Used when the AIR CFG cannot be mapped onto SPIR-V structured control flow directly (shared
    // merge blocks, switches). The function becomes:
    //   entry: <prologue> <bb0> state = next; br hdr
    //   hdr:   OpLoopMerge merge cont; br disp
    //   disp:  OpSelectionMerge swm; OpSwitch state swm [k -> bb_k]
    //   bb_k:  <body>; state = next (EXIT on return); br swm
    //   swm:   br cont
    //   cont:  br (state != EXIT) ? hdr : merge
    //   merge: OpReturn
    // SSA values crossing blocks (other than those defined in bb0, which dominates everything) live in
    // Function variables; phis become variables written on the incoming edge.
    bool flat_cfg = false;
    uint32_t flat_cur_bb = 0;
    uint32_t flat_epoch = 1;
    std::string flat_err;
    std::vector<uint32_t> flat_def_bb;        // def block of instruction values (UINT32_MAX = n/a)
    std::vector<uint8_t> flat_escapes;        // used outside the def block (def block != bb0)
    std::vector<uint8_t> flat_defined;        // def already emitted
    std::vector<uint32_t> flat_var;           // Function variable holding the value (0 = none)
    std::vector<uint32_t> flat_var_type;      // SPIR-V type stored in flat_var
    std::vector<uint32_t> flat_cache_id;      // per-block reload cache
    std::vector<uint32_t> flat_cache_epoch;
    std::vector<uint32_t> flat_var_words;     // late OpVariable declarations for the entry block
    // Structured CFG with blocks moved out of loops (cfg::PlanStats::relocated): values whose definition
    // block is not a placement ancestor of a use block no longer dominate that use in SPIR-V. They reuse
    // the flattened-CFG spill machinery (flat_escapes / flat_var, stored after the definition, loaded at
    // the use; flat_cur_bb tracks the AIR block being emitted), without the per-block reload cache: plan
    // items interleave blocks, so a cached load could sit in a sibling arm.
    bool struct_spill = false;

    // A constant whose whole element tree is plain constants (no constant expression, global address or
    // instruction), so it can be an OpConstantComposite operand.
    auto plain_const_tree = [&](auto& self, uint32_t vid, int depth) -> bool {
        if (vid >= mod.values.size() || depth > 16) return false;
        const AirValue& v = mod.values[vid];
        if (v.kind != AirValue::Const || v.ce_rec_code != 0) return false;
        for (uint32_t e : v.elems) {
            if (!self(self, e, depth + 1)) return false;
        }
        return true;
    };

    // Helper: materialize any AirValue (const or SSA inst/param) to a SPIR-V ID
    auto get_val = [&](auto& self, uint32_t vid) -> uint32_t {
        if (vid >= mod.values.size()) return spv.const_u32(0);
        auto& v = mod.values[vid];
        if ((flat_cfg || struct_spill) && vid < flat_escapes.size() && flat_escapes[vid] &&
            flat_def_bb[vid] != flat_cur_bb) {
            if (!flat_defined[vid]) {
                if (flat_err.empty()) flat_err = "Flattened CFG: value used before its definition is emitted";
            } else if (flat_var[vid] != 0) {
                if (struct_spill) {
                    uint32_t id = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {flat_var_type[vid], id, flat_var[vid]});
                    return id;
                }
                if (flat_cache_epoch[vid] == flat_epoch) return flat_cache_id[vid];
                uint32_t id = spv.alloc_id();
                spv.emit_op(61 /* OpLoad */, {flat_var_type[vid], id, flat_var[vid]});
                flat_cache_id[vid] = id;
                flat_cache_epoch[vid] = flat_epoch;
                return id;
            }
        }
        if (v.spv_id != 0) return v.spv_id;
        uint32_t st = map_type(map_type, v.type_id);
        v.spv_type = st;
        if (v.kind == AirValue::Const) {
            if (v.is_undef) {
                v.spv_id = spv.const_undef(st);
            } else if (v.is_null) {
                v.spv_id = spv.const_null(st);
            } else if (v.type_id < mod.types.size()) {
                const auto& at = mod.types[v.type_id];
                if (at.kind == AirType::Bool || (at.kind == AirType::Int && at.bits == 1)) {
                    v.spv_id = spv.const_bool(v.u_val != 0);
                } else if (at.kind == AirType::Int) {
                    if (at.bits <= 8) v.spv_id = spv.const_u8(static_cast<uint8_t>(v.u_val));
                    else if (at.bits <= 16) v.spv_id = spv.const_u16(static_cast<uint16_t>(v.u_val));
                    else if (at.bits <= 32) v.spv_id = spv.const_u32(static_cast<uint32_t>(v.u_val));
                    else v.spv_id = spv.const_u64(v.u_val);
                } else if (at.kind == AirType::Half) {
                    v.spv_id = spv.const_f16_bits(static_cast<uint16_t>(v.u_val));
                } else if (at.kind == AirType::Float) {
                    v.spv_id = spv.const_f32(static_cast<float>(v.f_val));
                } else if (at.kind == AirType::Vector && !v.elems.empty()) {
                    std::vector<uint32_t> cs;
                    for (uint32_t e : v.elems) cs.push_back(self(self, e));
                    v.spv_id = spv.const_composite(st, cs);
                } else if (!v.data_words.empty() && (v.spv_id = const_from_data_words(v.type_id, v.data_words)) != 0) {
                    // ConstantDataVector / ConstantDataArray (until 0.1.28 these all read as zero).
                } else if ((at.kind == AirType::Struct || at.kind == AirType::Array) && !v.elems.empty() &&
                           v.elems.size() == (at.kind == AirType::Struct ? at.elems.size() : at.count) &&
                           plain_const_tree(plain_const_tree, vid, 0)) {
                    // CST_CODE_AGGREGATE of a struct or array, e.g. the default verdict { i1 true, i1 true } the
                    // ray tracing intersection wrappers return: until 0.1.199 these read as zero (the wrapper then
                    // rejected every candidate and ended the search; 1335 constants in the static cache's rgs_*).
                    std::vector<uint32_t> cs;
                    cs.reserve(v.elems.size());
                    for (uint32_t e : v.elems) cs.push_back(self(self, e));
                    v.spv_id = spv.const_composite(st, cs);
                } else {
                    if (!v.data_words.empty() || (!v.elems.empty() && at.kind != AirType::Vector)) {
                        CYP_LOGW("AIR2SPV", "%s: constant %u (type kind %d, %zu data words, %zu elems) not materialized: "
                                 "reads as zero", fn.name.c_str(), vid, static_cast<int>(at.kind), v.data_words.size(),
                                 v.elems.size());
                    }
                    v.spv_id = spv.const_null(st);
                }
            } else {
                v.spv_id = spv.const_null(st);
            }
            return v.spv_id;
        }
        if (v.kind == AirValue::Inst) {
            // Instruction result not emitted yet: a definition after its use in emission order. Silently
            // substituting zero would hide a mistranslation, so the function fails instead.
            CYP_LOGD("AIR2SPV", "value %u read before its definition is emitted (%s)", vid, fn.name.c_str());
            if (flat_err.empty()) flat_err = "Value used before its definition is emitted";
            return spv.const_null(st);
        }
        v.spv_id = spv.const_null(st);
        return v.spv_id;
    };

    // Level-of-detail / offset operands of an air.sample_texture_* call. AIR layouts (every signature in the
    // shadermetal + staticshadermetal corpora, collected with tools/air_call_sigs.py):
    //   2d[_array]:    (tex, smp, float2, [layer,] i1, int2 offset, i1 is_level, float level_or_bias, float min_lod, i32)
    //   3d:            (tex, smp, float3,          i1, int3 offset, i1 is_level, float level_or_bias, float min_lod, i32)
    //   cube_array:    (tex, smp, float3, layer,                    i1 is_level, float level_or_bias, float min_lod, i32)
    //   2d_array_grad: (tex, smp, float2, layer, float2 dPdx, float2 dPdy, float min_lod, i1, int2 offset, i32)
    // is_level = true is level(x) (every vertex/compute call), false is bias(x) (implicit LOD, fragment only:
    // the game's global TAA mip bias). Offsets are compile-time constants (ConstOffset). Returns the opcode
    // (OpImageSampleImplicitLod / ExplicitLod) and the image-operand words (mask first, may be empty).
    struct SampleLod {
        uint32_t opcode = 88;
        std::vector<uint32_t> ops;
    };
    auto const_is_zero = [&](uint32_t vid) -> bool {
        if (vid >= mod.values.size()) return true;
        const auto& v = mod.values[vid];
        if (v.kind != AirValue::Const) return false;
        if (v.is_null || v.is_undef) return true;
        if (!v.elems.empty()) {
            for (uint32_t e : v.elems) {
                if (e == vid) return false;
                const auto& ev = mod.values[e];
                if (ev.kind != AirValue::Const || !(ev.is_null || (ev.u_val == 0 && ev.i_val == 0 && ev.f_val == 0.0))) {
                    return false;
                }
            }
            return true;
        }
        for (uint64_t w : v.data_words) {
            if (w != 0) return false;
        }
        return v.u_val == 0 && v.i_val == 0 && v.f_val == 0.0;
    };
    // 1 / 0 for a constant i1, -1 when not a constant.
    auto const_flag = [&](uint32_t vid) -> int {
        if (vid >= mod.values.size() || mod.values[vid].kind != AirValue::Const) return -1;
        const auto& v = mod.values[vid];
        if (v.is_null || v.is_undef) return 0;
        return (v.u_val != 0 || v.i_val != 0) ? 1 : 0;
    };
    auto as_f32 = [&](uint32_t vid) -> uint32_t {
        uint32_t v = get_val(get_val, vid);
        uint32_t vt = vid < mod.values.size() ? mod.values[vid].type_id : ~0u;
        if (vt < mod.types.size() && mod.types[vt].kind == AirType::Half) {
            uint32_t r = spv.alloc_id();
            spv.emit_op(115 /* OpFConvert */, {t_f32, r, v});
            return r;
        }
        return v;
    };
    // level_flag_arg / value_arg: is_level flag and level-or-bias value; grad_arg: dPdx (dPdy follows);
    // offset_arg: constant offset vector; min_lod_arg: min_lod_clamp. ~0u = absent.
    auto sample_lod = [&](const AirInst& in, const std::string& callee, uint32_t level_flag_arg, uint32_t value_arg,
                          uint32_t grad_arg, uint32_t offset_arg, uint32_t min_lod_arg) -> SampleLod {
        SampleLod r;
        auto has = [&](uint32_t a) { return a != ~0u && a < in.args.size(); };
        uint32_t mask = 0;
        std::vector<uint32_t> words;
        if (has(grad_arg) && has(grad_arg + 1)) {
            mask |= 0x4;  // Grad
            words.push_back(get_val(get_val, in.args[grad_arg]));
            words.push_back(get_val(get_val, in.args[grad_arg + 1]));
        } else {
            const int is_level = has(level_flag_arg) ? const_flag(in.args[level_flag_arg]) : 1;
            if (is_level < 0) {
                CYP_LOGW("AIR2SPV", "%s: %s with a non-constant level/bias selector: sampled at its value as a level",
                         fn.name.c_str(), callee.c_str());
            }
            const bool bias = is_level == 0;
            const bool zero = !has(value_arg) || const_is_zero(in.args[value_arg]);
            if (bias && fn.stage == ShaderStage::Fragment) {
                r.opcode = 87;  // OpImageSampleImplicitLod: hardware LOD from the quad's derivatives
                if (!zero) {
                    mask |= 0x1;  // Bias
                    words.push_back(as_f32(in.args[value_arg]));
                }
            } else {
                // Explicit level; bias(x) outside a fragment shader has no derivatives (Metal: LOD 0 + bias).
                mask |= 0x2;  // Lod
                words.push_back(zero ? spv.const_f32(0.0f) : as_f32(in.args[value_arg]));
            }
        }
        if (has(offset_arg) && !const_is_zero(in.args[offset_arg])) {
            if (mod.values[in.args[offset_arg]].kind == AirValue::Const) {
                mask |= 0x8;  // ConstOffset
                words.push_back(get_val(get_val, in.args[offset_arg]));
            } else {
                spv.add_capability(25 /* ImageGatherExtended */);
                mask |= 0x10;  // Offset
                words.push_back(get_val(get_val, in.args[offset_arg]));
            }
        }
        if (has(min_lod_arg) && !const_is_zero(in.args[min_lod_arg])) {
            // MinLod needs the MinLod capability (shaderResourceMinLod); no game shader passes one.
            CYP_LOGW("AIR2SPV", "%s: %s min_lod_clamp is not translated (ignored)", fn.name.c_str(), callee.c_str());
        }
        if (mask) {
            r.ops.push_back(mask);
            r.ops.insert(r.ops.end(), words.begin(), words.end());
        }
        return r;
    };

    // 32-lane SIMD-group model (var_sg_lane): wave lane, lane within the cluster, first wave lane of the cluster.
    auto sg_wave_lane = [&]() -> uint32_t {
        uint32_t id = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {t_u32, id, var_sg_lane});
        return id;
    };
    auto sg_and = [&](uint32_t a, uint32_t mask) -> uint32_t {
        uint32_t id = spv.alloc_id();
        spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, id, a, spv.const_u32(mask)});
        return id;
    };
    // Ballot of `pred` restricted to this lane's 32-lane cluster (bit i = cluster lane i). The wave is 64 lanes (Turnip
    // without double threadsize; sg_cluster_read relies on the same), so the word is x or y: a select of two constant
    // extracts. OpVectorExtractDynamic (index lane >> 5) became a 4-way select over the whole uvec4 in NIR and kept
    // all four ballot words live (cs:9e8b spills since v32).
    auto sg_ballot_word = [&](uint32_t pred) -> uint32_t {
        spv.add_capability(64 /* GroupNonUniformBallot */);
        const uint32_t t_v4u = spv.type_vector(t_u32, 4);
        uint32_t bal = spv.alloc_id();
        spv.emit_op(339 /* OpGroupNonUniformBallot */, {t_v4u, bal, spv.const_u32(3 /* Subgroup */), pred});
        uint32_t wx = spv.alloc_id(), wy = spv.alloc_id();
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, wx, bal, 0});
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, wy, bal, 1});
        uint32_t lo = spv.alloc_id();
        spv.emit_op(176 /* OpULessThan */, {t_bool, lo, sg_wave_lane(), spv.const_u32(32)});
        uint32_t w = spv.alloc_id();
        spv.emit_op(169 /* OpSelect */, {t_u32, w, lo, wx, wy});
        return w;
    };
    // Wave lane of the first active lane of this cluster.
    auto sg_first_lane = [&]() -> uint32_t {
        uint32_t w = sg_ballot_word(spv.const_bool(true));
        uint32_t lsb = spv.alloc_id();
        spv.emit_op(12 /* OpExtInst */, {t_u32, lsb, glsl_ext, 73 /* FindILsb */, w});
        uint32_t r = spv.alloc_id();
        spv.emit_op(197 /* OpBitwiseOr */, {t_u32, r, sg_and(sg_wave_lane(), ~31u), lsb});
        return r;
    };
    // Lane-transfer op `op` (OpGroupNonUniformShuffle 345 / Broadcast 337 / ShuffleUp 347 / ShuffleDown 348) of a
    // value of AIR type `air_t` (SPIR-V type `rt`) with lane / delta operand `src`. 8/16-bit and half operands are
    // widened to 32 bits and 64-bit ones split into two words (no shaderSubgroupExtendedTypes).
    // Also OpGroupNonUniformBroadcastFirst (338, `src` ignored: whole-wave first active lane).
    auto sg_xfer = [&](uint16_t op, uint32_t val, uint32_t rt, uint32_t air_t, uint32_t src) -> uint32_t {
        spv.add_capability((op == 337 || op == 338) ? 64u /* GroupNonUniformBallot */
                                     : (op == 345 ? 65u /* GroupNonUniformShuffle */ : 66u /* ...ShuffleRelative */));
        uint32_t elem_t = air_t, lanes = 1;
        if (elem_t < mod.types.size() && mod.types[elem_t].kind == AirType::Vector && !mod.types[elem_t].elems.empty()) {
            lanes = mod.types[elem_t].count;
            elem_t = mod.types[elem_t].elems[0];
        }
        const AirType* et = elem_t < mod.types.size() ? &mod.types[elem_t] : nullptr;
        const bool is_half = et && et->kind == AirType::Half;
        const bool narrow_int = et && et->kind == AirType::Int && et->bits > 1 && et->bits < 32;
        const bool wide64 = lanes == 1 && (rt == t_u64 || (et && et->kind == AirType::Int && et->bits == 64));
        uint32_t op_t = rt, op_val = val;
        if (is_half || narrow_int) {
            const uint32_t s32 = is_half ? t_f32 : t_u32;
            op_t = lanes > 1 ? spv.type_vector(s32, lanes) : s32;
            op_val = spv.alloc_id();
            spv.emit_op(is_half ? 115 /* OpFConvert */ : 113 /* OpUConvert */, {op_t, op_val, val});
        } else if (wide64) {
            op_t = spv.type_vector(t_u32, 2);
            op_val = spv.alloc_id();
            if (split_by_bitcast) {
                spv.emit_op(124 /* OpBitcast */, {op_t, op_val, val});
            } else {
                uint32_t lo = 0, hi = 0;
                split_u64(val, lo, hi);
                spv.emit_op(80 /* OpCompositeConstruct */, {op_t, op_val, lo, hi});
            }
        }
        uint32_t res = spv.alloc_id();
        if (op == 338) {
            spv.emit_op(op, {op_t, res, spv.const_u32(3 /* Subgroup */), op_val});
        } else {
            spv.emit_op(op, {op_t, res, spv.const_u32(3 /* Subgroup */), op_val, src});
        }
        if (op_t != rt) {
            uint32_t back = spv.alloc_id();
            spv.emit_op(wide64 ? 124 /* OpBitcast */ : (is_half ? 115 /* OpFConvert */ : 113 /* OpUConvert */),
                        {rt, back, res});
            res = back;
        }
        return res;
    };
    auto sg_shuffle = [&](uint32_t val, uint32_t rt, uint32_t air_t, uint32_t src) -> uint32_t {
        return sg_xfer(345, val, rt, air_t, src);
    };
    auto sg_ballot_vec = [&](uint32_t pred) -> uint32_t {
        spv.add_capability(64 /* GroupNonUniformBallot */);
        uint32_t bal = spv.alloc_id();
        spv.emit_op(339 /* OpGroupNonUniformBallot */, {spv.type_vector(t_u32, 4), bal, spv.const_u32(3), pred});
        return bal;
    };
    // Read `val` from cluster lane c0 (wave lane c0 & 31) in cluster 0 and from c1 (wave lane 32 | (c1 & 31)) in
    // cluster 1, where c0 / c1 are wave-uniform. Turnip's shfl needs a wave-uniform index (ir3_nir_lower_shuffle):
    // a per-cluster absolute index such as (lane & ~31) | first differs between the two clusters of a 64-wide wave,
    // so the driver wraps it in a read-invocation loop. With that loop simd_broadcast_first cost cs:9e8b
    // (waterfall loops over its light lists) 31-40 ms per frame in 0.1.76 instead of ~3 ms. Two broadcasts with
    // uniform ids and a select stay loop-free.
    auto sg_cluster_read = [&](uint32_t val, uint32_t rt, uint32_t air_t, uint32_t c0, uint32_t c1) -> uint32_t {
        uint32_t id1 = spv.alloc_id();
        spv.emit_op(197 /* OpBitwiseOr */, {t_u32, id1, sg_and(c1, 31u), spv.const_u32(32)});
        const uint32_t v0 = sg_xfer(337 /* OpGroupNonUniformBroadcast */, val, rt, air_t, sg_and(c0, 31u));
        const uint32_t v1 = sg_xfer(337 /* OpGroupNonUniformBroadcast */, val, rt, air_t, id1);
        uint32_t in0 = spv.alloc_id();
        spv.emit_op(176 /* OpULessThan */, {t_bool, in0, sg_wave_lane(), spv.const_u32(32)});
        uint32_t r = spv.alloc_id();
        spv.emit_op(169 /* OpSelect */, {rt, r, in0, v0, v1});
        return r;
    };
    // Value of `val` in the first lane of each cluster whose bit is set in the wave ballot `bal` (uvec4).
    auto sg_read_first_of = [&](uint32_t val, uint32_t rt, uint32_t air_t, uint32_t bal) -> uint32_t {
        uint32_t w0 = spv.alloc_id(), w1 = spv.alloc_id(), f0 = spv.alloc_id(), f1 = spv.alloc_id();
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, w0, bal, 0});
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, w1, bal, 1});
        spv.emit_op(12 /* OpExtInst */, {t_u32, f0, glsl_ext, 73 /* FindILsb */, w0});
        spv.emit_op(12 /* OpExtInst */, {t_u32, f1, glsl_ext, 73 /* FindILsb */, w1});
        if (!subgroup_inactive_source_unsafe()) return sg_cluster_read(val, rt, air_t, f0, f1);
        // A cluster with no bit set gives FindILsb = -1, i.e. lane 31 / 63: a lane that is not running (it left the
        // loop). The value read from it is never used (no lane of that cluster is left to use it), and Turnip is
        // fine with that; Qualcomm's driver never finishes the dispatch (tools/qgl_probe wftest2: no thread reaches
        // the end; cs:cb1171c82ba1 lost the device on its first dispatch). There an empty cluster reads the other
        // cluster's first lane instead, which is running.
        const uint32_t a0 = sg_and(f0, 31u);
        uint32_t a1 = spv.alloc_id();
        spv.emit_op(197 /* OpBitwiseOr */, {t_u32, a1, sg_and(f1, 31u), spv.const_u32(32)});
        uint32_t e0 = spv.alloc_id(), e1 = spv.alloc_id(), id0 = spv.alloc_id(), id1 = spv.alloc_id();
        spv.emit_op(170 /* OpIEqual */, {t_bool, e0, w0, spv.const_u32(0)});
        spv.emit_op(170 /* OpIEqual */, {t_bool, e1, w1, spv.const_u32(0)});
        spv.emit_op(169 /* OpSelect */, {t_u32, id0, e0, a1, a0});
        spv.emit_op(169 /* OpSelect */, {t_u32, id1, e1, a0, a1});
        const uint32_t v0 = sg_xfer(337 /* OpGroupNonUniformBroadcast */, val, rt, air_t, id0);
        const uint32_t v1 = sg_xfer(337 /* OpGroupNonUniformBroadcast */, val, rt, air_t, id1);
        uint32_t in0 = spv.alloc_id(), r = spv.alloc_id();
        spv.emit_op(176 /* OpULessThan */, {t_bool, in0, sg_wave_lane(), spv.const_u32(32)});
        spv.emit_op(169 /* OpSelect */, {rt, r, in0, v0, v1});
        return r;
    };

    // Multi-BB pre-allocated labels + CFG merge/loop analysis + PendingPhi patching
    std::vector<uint32_t> bb_labels;
    uint32_t dummy_exit_lbl = 0;
    bool need_dummy_exit = false;
    std::vector<uint32_t> sel_merge_bb(std::max<uint32_t>(1, mod.num_bbs), UINT32_MAX);
    std::vector<std::pair<uint32_t, uint32_t>> loop_hdr_merge_cont(std::max<uint32_t>(1, mod.num_bbs), {UINT32_MAX, UINT32_MAX});

    bool shared_merge_conflict = false;
    if (mod.num_bbs > 1) {
        bb_labels.resize(mod.num_bbs, 0);
        bb_labels[0] = bb0_lbl;
        for (uint32_t b = 1; b < mod.num_bbs; ++b) bb_labels[b] = spv.alloc_id();
        dummy_exit_lbl = spv.alloc_id();

        std::vector<std::vector<uint32_t>> succs(mod.num_bbs);
        for (const auto& ins : mod.insts) {
            if (ins.bb_idx >= mod.num_bbs) continue;
            if (ins.rec_code == 11 /* BR */) {
                if (ins.args.size() == 1 && ins.args[0] < mod.num_bbs) {
                    succs[ins.bb_idx].push_back(ins.args[0]);
                } else if (ins.args.size() >= 3) {
                    if (ins.args[0] < mod.num_bbs) succs[ins.bb_idx].push_back(ins.args[0]);
                    if (ins.args[1] < mod.num_bbs) succs[ins.bb_idx].push_back(ins.args[1]);
                }
            } else if (ins.rec_code == 12 /* SWITCH */) {
                if (!ins.args.empty() && ins.args[1] < mod.num_bbs) succs[ins.bb_idx].push_back(ins.args[1]);
                for (const auto& c : ins.switch_cases) {
                    if (c.second < mod.num_bbs) succs[ins.bb_idx].push_back(c.second);
                }
            }
        }

        auto fwd_reach = [&](uint32_t start) {
            std::vector<uint8_t> vis(mod.num_bbs, 0);
            std::vector<uint32_t> q{start};
            if (start < mod.num_bbs) vis[start] = 1;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                uint32_t u = q[qi];
                for (uint32_t v : succs[u]) {
                    if (v > u && v < mod.num_bbs && !vis[v]) {
                        vis[v] = 1;
                        q.push_back(v);
                    }
                }
            }
            return vis;
        };

        std::vector<uint8_t> merge_claimed(mod.num_bbs + 1, 0);

        // Loops via backedges u -> v (v <= u)
        for (uint32_t u = 0; u < mod.num_bbs; ++u) {
            for (uint32_t v : succs[u]) {
                if (v <= u) {
                    if (loop_hdr_merge_cont[v].second == UINT32_MAX || u > loop_hdr_merge_cont[v].second) {
                        loop_hdr_merge_cont[v].second = u;
                    }
                }
            }
        }
        for (uint32_t v = 0; v < mod.num_bbs; ++v) {
            uint32_t cont = loop_hdr_merge_cont[v].second;
            if (cont == UINT32_MAX) continue;
            uint32_t m = UINT32_MAX;
            for (uint32_t b = v; b <= cont && b < mod.num_bbs; ++b) {
                for (uint32_t s : succs[b]) {
                    if (s > cont && s < m) m = s;
                }
            }
            if (m == UINT32_MAX) {
                need_dummy_exit = true;
                m = mod.num_bbs;  // sentinel for dummy_exit_lbl
            }
            if (merge_claimed[m]) shared_merge_conflict = true;
            merge_claimed[m] = 1;
            loop_hdr_merge_cont[v].first = m;
        }

        // Selection merges for forward conditional branches (never on loop latches / backedges)
        for (uint32_t b = 0; b < mod.num_bbs; ++b) {
            if (succs[b].size() < 2 || loop_hdr_merge_cont[b].first != UINT32_MAX) continue;
            bool has_backedge = false;
            for (uint32_t s : succs[b]) {
                if (s <= b) { has_backedge = true; break; }
            }
            if (has_backedge) continue;
            std::vector<uint8_t> common = fwd_reach(succs[b][0]);
            for (size_t k = 1; k < succs[b].size(); ++k) {
                auto rk = fwd_reach(succs[b][k]);
                for (uint32_t i = 0; i < mod.num_bbs; ++i) common[i] = common[i] & rk[i];
            }
            uint32_t m = UINT32_MAX;
            for (uint32_t i = b + 1; i < mod.num_bbs; ++i) {
                if (common[i]) { m = i; break; }
            }
            if (m == UINT32_MAX) {
                need_dummy_exit = true;
                m = mod.num_bbs;
            }
            if (merge_claimed[m]) shared_merge_conflict = true;
            merge_claimed[m] = 1;
            sel_merge_bb[b] = m;
        }

        // Verify strict structured nesting: inner headers inside loop [v..cont] cannot merge at or past loop cont/merge.
        for (uint32_t v = 0; v < mod.num_bbs; ++v) {
            uint32_t m_loop = loop_hdr_merge_cont[v].first;
            uint32_t cont = loop_hdr_merge_cont[v].second;
            if (m_loop == UINT32_MAX) continue;
            if (m_loop <= cont) shared_merge_conflict = true;
            for (uint32_t b = v + 1; b <= cont && b < mod.num_bbs; ++b) {
                uint32_t m_in_loop = loop_hdr_merge_cont[b].first;
                if (m_in_loop != UINT32_MAX && m_in_loop >= cont) shared_merge_conflict = true;
                uint32_t m_in_sel = sel_merge_bb[b];
                if (m_in_sel != UINT32_MAX && (m_in_sel > m_loop || m_in_sel == cont)) shared_merge_conflict = true;
            }
        }
    }

    bool has_switch = false;
    for (const auto& ins : mod.insts) {
        if (ins.rec_code == 12 /* SWITCH */) has_switch = true;
    }
    // Forward references: some value is used in a block laid out before its (dominating) definition block, so
    // block-order emission would read it before it exists; the structured plan emits in dominator order.
    flat_cfg = mod.num_bbs > 1 && (shared_merge_conflict || has_switch || mod.has_fwd_ref);

    auto flat_new_var = [&](uint32_t ty) -> uint32_t {
        uint32_t id = spv.alloc_id();
        uint32_t pty = spv.type_pointer(kSpvStorageFunction, ty);
        flat_var_words.push_back((4u << 16) | 59u /* OpVariable */);
        flat_var_words.push_back(pty);
        flat_var_words.push_back(id);
        flat_var_words.push_back(kSpvStorageFunction);
        return id;
    };

    // ---- Structured lowering (air_cfg_struct.hpp) ---------------------------------------------------
    // CFGs the block-order analysis above cannot map (shared merges, switches) are first given to the
    // structurizer; only irreducible ones stay flattened. Blocks are then emitted in plan order (dominator
    // tree), SSA values stay SSA, phis become Function variables written on the incoming edge.
    bool struct_cfg = false;
    std::vector<cfg::PlanItem> struct_plan;
    std::vector<std::vector<uint32_t>> struct_block_insts;  // per block: inst indices except BR / SWITCH
    std::vector<int32_t> struct_term_inst;                  // per block: BR / SWITCH inst index (-1: none)
    std::vector<std::vector<uint32_t>> struct_phis_of_bb;   // per block: PHI inst indices
    std::vector<uint32_t> struct_phi_var;                   // value idx -> Function variable (0: none)
    std::vector<uint32_t> struct_phi_type;
    std::vector<uint32_t> struct_place_parent;              // per block: cfg place_parent
    if (flat_cfg) {
        static const bool struct_disabled = [] {
            const char* e = std::getenv("CYP_NO_CFG_STRUCT");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const uint32_t nb = mod.num_bbs;
        std::vector<cfg::BlockTerm> terms(nb);
        struct_block_insts.assign(nb, {});
        struct_term_inst.assign(nb, -1);
        struct_phis_of_bb.assign(nb, {});
        bool ok = !struct_disabled;
        std::string serr = struct_disabled ? "disabled by CYP_NO_CFG_STRUCT" : "";
        for (size_t ii = 0; ii < mod.insts.size() && ok; ++ii) {
            const auto& ins = mod.insts[ii];
            if (ins.bb_idx >= nb) {
                ok = false;
                serr = "instruction outside the block range";
                break;
            }
            cfg::BlockTerm& t = terms[ins.bb_idx];
            const uint32_t idx = static_cast<uint32_t>(ii);
            if (ins.rec_code == 11 /* BR */ || ins.rec_code == 12 /* SWITCH */) {
                if (struct_term_inst[ins.bb_idx] >= 0 || t.kind == cfg::TermKind::Ret) {
                    ok = false;
                    serr = "block with two terminators";
                    break;
                }
                struct_term_inst[ins.bb_idx] = static_cast<int32_t>(ii);
                if (ins.rec_code == 11) {
                    if (ins.args.size() == 1) {
                        t.kind = cfg::TermKind::Br;
                        t.succ = {static_cast<uint32_t>(ins.args[0])};
                    } else if (ins.args.size() >= 3) {
                        t.kind = cfg::TermKind::CondBr;
                        t.succ = {static_cast<uint32_t>(ins.args[0]), static_cast<uint32_t>(ins.args[1])};
                    } else {
                        ok = false;
                        serr = "malformed br";
                    }
                } else {
                    if (ins.args.size() < 2) {
                        ok = false;
                        serr = "malformed switch";
                        break;
                    }
                    t.kind = cfg::TermKind::Switch;
                    t.succ = {static_cast<uint32_t>(ins.args[1])};
                    for (const auto& c : ins.switch_cases) t.succ.push_back(static_cast<uint32_t>(c.second));
                }
                continue;
            }
            if (ins.rec_code == 10 /* RET */) t.kind = cfg::TermKind::Ret;
            if (ins.rec_code == 16 /* PHI */) struct_phis_of_bb[ins.bb_idx].push_back(idx);
            struct_block_insts[ins.bb_idx].push_back(idx);
        }
        cfg::PlanStats sst;
        if (ok) ok = cfg::build_structured_plan(terms, struct_plan, sst, serr, &struct_place_parent);
        if (ok) {
            struct_cfg = true;
            flat_cfg = false;
            struct_spill = sst.relocated > 0;
            const size_t nv = mod.values.size();
            struct_phi_var.assign(nv, 0);
            struct_phi_type.assign(nv, 0);
            for (const auto& ins : mod.insts) {
                if (ins.rec_code != 16 /* PHI */ || ins.val_idx == ~0u || ins.val_idx >= nv) continue;
                const uint32_t ty = map_type(map_type, ins.explicit_type);
                struct_phi_var[ins.val_idx] = flat_new_var(ty);
                struct_phi_type[ins.val_idx] = ty;
            }
            CYP_LOGD("AIR2SPV",
                     "CFG structured: %s blocks=%u reachable=%u merges=%u (selection %u) loops=%u loop_exits_moved=%u "
                     "switch=%d",
                     fn.name.c_str(), nb, sst.blocks, sst.merges, sst.sel_merges, sst.loops, sst.relocated,
                     has_switch ? 1 : 0);
        } else {
            struct_plan.clear();
            CYP_LOGD("AIR2SPV", "CFG flattened: %s blocks=%u switch=%d shared_merge=%d (structurizer: %s)",
                     fn.name.c_str(), mod.num_bbs, has_switch ? 1 : 0, shared_merge_conflict ? 1 : 0, serr.c_str());
        }
    }
    constexpr uint32_t kFlatExit = 0xFFFFFFFFu;
    uint32_t flat_state_var = 0, flat_hdr = 0, flat_disp = 0, flat_swm = 0, flat_cont = 0, flat_merge = 0;
    bool flat_loop_emitted = false;
    bool flat_chain = false;                  // chain form instead of dispatch loop (see below)
    std::vector<uint8_t> chain_selfloop;      // block branches to itself
    std::vector<uint32_t> chain_chk, chain_post, chain_cont;  // per-block labels (chain form)
    std::vector<std::vector<uint32_t>> flat_phis_of_bb;  // inst indices of PHIs per block
    std::vector<int32_t> flat_inst_of_val;               // value idx -> inst idx
    // Workgroup-scheduled dispatch loop (compute shaders with barriers). A plain dispatch loop runs every
    // invocation's own block each iteration, so invocations that diverged reach the same barrier in
    // DIFFERENT iterations: barriers pair up wrongly (Adreno hang / DEVICE_LOST) and threadgroup memory
    // is read before the other invocations wrote it. Here invocations run blocks without barriers freely,
    // but PARK at a block that contains a barrier; each iteration the workgroup votes (atomic min in
    // threadgroup memory + one workgroup barrier): while anybody is still busy, the busy ones run; once
    // every live invocation is parked (or done), the parked ones run their barrier block together, as on
    // Apple GPUs (lowest state first if they disagree, which barrier-valid Metal code never does). States
    // are block ranks: forward edges go up and each loop's blocks precede the blocks after the loop.
    bool flat_sched = false;
    std::vector<uint32_t> flat_rank;       // AIR block -> state value (identity unless scheduling)
    std::vector<uint32_t> flat_bar_ranks;  // states of blocks that contain a barrier
    uint32_t flat_iter_var = 0, flat_sched_min = 0;
    auto st_const = [&](uint32_t bb) -> uint32_t {
        return spv.const_u32(bb < flat_rank.size() ? flat_rank[bb] : bb);
    };
    if (struct_spill) {
        const size_t nv = mod.values.size();
        flat_def_bb.assign(nv, UINT32_MAX);
        flat_escapes.assign(nv, 0);
        flat_defined.assign(nv, 0);
        flat_var.assign(nv, 0);
        flat_var_type.assign(nv, 0);
        flat_cache_id.assign(nv, 0);
        flat_cache_epoch.assign(nv, 0);
        flat_inst_of_val.assign(nv, -1);
        for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
            const auto& ins = mod.insts[ii];
            if (ins.val_idx != ~0u && ins.val_idx < nv) {
                flat_def_bb[ins.val_idx] = ins.bb_idx;
                flat_inst_of_val[ins.val_idx] = static_cast<int32_t>(ii);
            }
        }
        // d dominates u in the lowered SPIR-V iff d is u or a placement ancestor of u.
        auto place_dominates = [&](uint32_t d, uint32_t u) {
            for (uint32_t x = u, guard = 0; x < struct_place_parent.size() && guard <= mod.num_bbs; ++guard) {
                if (x == d) return true;
                x = struct_place_parent[x];
            }
            return false;
        };
        uint32_t spilled = 0;
        auto note_use = [&](int64_t v, uint32_t use_bb) {
            if (v < 0 || static_cast<size_t>(v) >= nv || flat_escapes[v]) return;
            const uint32_t d = flat_def_bb[v];
            if (d == UINT32_MAX || d == 0 || d == use_bb || place_dominates(d, use_bb)) return;
            flat_escapes[v] = 1;
            ++spilled;
        };
        for (const auto& ins : mod.insts) {
            switch (ins.rec_code) {
                case 11: /* BR */
                    if (ins.args.size() >= 3) note_use(ins.args[2], ins.bb_idx);
                    break;
                case 12: /* SWITCH */
                    if (!ins.args.empty()) note_use(ins.args[0], ins.bb_idx);
                    break;
                case 16: /* PHI */
                    for (const auto& inc : ins.phi_incoming) note_use(inc.first, inc.second);
                    break;
                default:
                    for (uint32_t a : ins.args) note_use(a, ins.bb_idx);
                    break;
            }
        }
        // Escaping local-pointer GEPs are re-emitted in the using block (logical pointers cannot be stored),
        // so their operands must be readable there as well.
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto& ins : mod.insts) {
                if (ins.rec_code != 43 /* GEP */ || ins.val_idx == ~0u || ins.val_idx >= nv) continue;
                if (!flat_escapes[ins.val_idx]) continue;
                for (uint32_t a : ins.args) {
                    if (a < nv && !flat_escapes[a] && flat_def_bb[a] != UINT32_MAX && flat_def_bb[a] != 0) {
                        flat_escapes[a] = 1;
                        changed = true;
                    }
                }
            }
        }
        CYP_LOGD("AIR2SPV", "CFG structured: %s spills %u value(s) used after a loop they are defined in",
                 fn.name.c_str(), spilled);
    }
    if (flat_cfg) {
        const size_t nv = mod.values.size();
        flat_def_bb.assign(nv, UINT32_MAX);
        flat_escapes.assign(nv, 0);
        flat_defined.assign(nv, 0);
        flat_var.assign(nv, 0);
        flat_var_type.assign(nv, 0);
        flat_cache_id.assign(nv, 0);
        flat_cache_epoch.assign(nv, 0);
        flat_inst_of_val.assign(nv, -1);
        flat_phis_of_bb.assign(mod.num_bbs, {});
        for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
            const auto& ins = mod.insts[ii];
            if (ins.val_idx != ~0u && ins.val_idx < nv) {
                flat_def_bb[ins.val_idx] = ins.bb_idx;
                flat_inst_of_val[ins.val_idx] = static_cast<int32_t>(ii);
            }
            if (ins.rec_code == 16 /* PHI */ && ins.bb_idx < mod.num_bbs) {
                flat_phis_of_bb[ins.bb_idx].push_back(static_cast<uint32_t>(ii));
            }
        }
        auto note_use = [&](int64_t v, uint32_t use_bb) {
            if (v < 0 || static_cast<size_t>(v) >= nv) return;
            uint32_t d = flat_def_bb[v];
            if (d == UINT32_MAX || d == 0 || d == use_bb) return;
            flat_escapes[v] = 1;
        };
        for (const auto& ins : mod.insts) {
            switch (ins.rec_code) {
                case 11: /* BR */
                    if (ins.args.size() >= 3) note_use(ins.args[2], ins.bb_idx);
                    break;
                case 12: /* SWITCH */
                    if (!ins.args.empty()) note_use(ins.args[0], ins.bb_idx);
                    break;
                case 16: /* PHI */
                    for (const auto& inc : ins.phi_incoming) note_use(inc.first, inc.second);
                    break;
                default:
                    for (uint32_t a : ins.args) note_use(a, ins.bb_idx);
                    break;
            }
        }
        // Local-pointer GEPs are re-materialized in the block that uses them, so their index operands
        // must be readable there too: propagate escapes from GEP results to their operands.
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto& ins : mod.insts) {
                if (ins.rec_code != 43 /* GEP */ || ins.val_idx == ~0u || ins.val_idx >= nv) continue;
                if (!flat_escapes[ins.val_idx]) continue;
                for (uint32_t a : ins.args) {
                    if (a < nv && !flat_escapes[a] && flat_def_bb[a] != UINT32_MAX && flat_def_bb[a] != 0) {
                        flat_escapes[a] = 1;
                        changed = true;
                    }
                }
            }
        }
        // Phi values always live in their edge variable (also used for cross-block reads).
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 16 || ins.val_idx == ~0u || ins.val_idx >= nv) continue;
            uint32_t ty = map_type(map_type, ins.explicit_type);
            flat_var[ins.val_idx] = flat_new_var(ty);
            flat_var_type[ins.val_idx] = ty;
            if (ins.bb_idx != 0) flat_escapes[ins.val_idx] = 1;
        }
        flat_state_var = flat_new_var(t_u32);
        flat_hdr = spv.alloc_id();
        flat_disp = spv.alloc_id();
        flat_swm = spv.alloc_id();
        flat_cont = spv.alloc_id();
        flat_merge = spv.alloc_id();

        // Chain form: when every CFG edge goes forward (target > source) apart from self-loops, and the
        // blocks appear in index order, the dispatch loop + OpSwitch is replaced by a straight sequence
        //   chk_b: if (state == b) { bb_b; state = next }   (self-loop blocks: while (state == b) {...})
        // Big switch-in-loop state machines are a pattern Adreno's compiler handles badly (one such
        // compute shader hung the GPU, VK_EXT_device_fault reporting no faulting address).
        bool chain_ok = mod.num_bbs > 1;
        uint32_t prev_bb = 0;
        chain_selfloop.assign(mod.num_bbs, 0);
        for (const auto& ins : mod.insts) {
            if (!chain_ok) break;
            if (ins.bb_idx != prev_bb) {
                if (ins.bb_idx != prev_bb + 1) chain_ok = false;
                prev_bb = ins.bb_idx;
            }
            auto check_target = [&](uint32_t t) {
                if (t >= mod.num_bbs || t < ins.bb_idx) chain_ok = false;
                else if (t == ins.bb_idx) chain_selfloop[t] = 1;
            };
            if (ins.rec_code == 11 /* BR */) {
                if (ins.args.size() == 1) check_target(ins.args[0]);
                else if (ins.args.size() >= 3) {
                    check_target(ins.args[0]);
                    check_target(ins.args[1]);
                }
            } else if (ins.rec_code == 12 /* SWITCH */) {
                if (ins.args.size() >= 2) check_target(ins.args[1]);
                for (const auto& c : ins.switch_cases) check_target(c.second);
            }
        }
        if (chain_ok && prev_bb + 1 == mod.num_bbs && !chain_selfloop[0]) {
            flat_chain = true;
            chain_chk.assign(mod.num_bbs, 0);
            chain_post.assign(mod.num_bbs, 0);
            chain_cont.assign(mod.num_bbs, 0);
            for (uint32_t b = 1; b < mod.num_bbs; ++b) {
                chain_chk[b] = spv.alloc_id();
                chain_post[b] = spv.alloc_id();
                if (chain_selfloop[b]) chain_cont[b] = spv.alloc_id();
            }
        }

        // Chain form runs blocks in index order (forward edges only), which already keeps barriers
        // uniform; only the dispatch loop needs workgroup scheduling.
        if (!flat_chain && cs_has_barrier && var_flat_sched != 0) {
            const uint32_t nb = mod.num_bbs;
            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            for (const auto& ins : mod.insts) {
                if (ins.bb_idx >= nb) continue;
                auto add = [&](uint64_t t) {
                    if (t < nb) succ[ins.bb_idx].push_back(static_cast<uint32_t>(t));
                };
                if (ins.rec_code == 11 /* BR */) {
                    if (ins.args.size() == 1) add(ins.args[0]);
                    else if (ins.args.size() >= 3) {
                        add(ins.args[0]);
                        add(ins.args[1]);
                    }
                } else if (ins.rec_code == 12 /* SWITCH */) {
                    if (ins.args.size() >= 2) add(ins.args[1]);
                    for (const auto& c : ins.switch_cases) add(c.second);
                }
            }
            for (uint32_t b = 0; b < nb; ++b) {
                std::sort(succ[b].begin(), succ[b].end());
                succ[b].erase(std::unique(succ[b].begin(), succ[b].end()), succ[b].end());
                for (uint32_t s : succ[b]) pred[s].push_back(b);
            }
            // DFS from the entry: back edges (target on the DFS stack) and reachability.
            std::vector<uint8_t> color(nb, 0);  // 0 new, 1 on stack, 2 done
            std::set<std::pair<uint32_t, uint32_t>> back;
            std::vector<std::pair<uint32_t, size_t>> stk{{0u, 0u}};
            color[0] = 1;
            while (!stk.empty()) {
                auto& [b, i] = stk.back();
                if (i < succ[b].size()) {
                    uint32_t s = succ[b][i++];
                    if (color[s] == 1) back.insert({b, s});
                    else if (color[s] == 0) {
                        color[s] = 1;
                        stk.push_back({s, 0});
                    }
                } else {
                    color[b] = 2;
                    stk.pop_back();
                }
            }
            // Natural loop bodies per header.
            std::vector<std::vector<uint8_t>> body(nb);
            for (const auto& [u, h] : back) {
                if (body[h].empty()) body[h].assign(nb, 0);
                std::vector<uint32_t> work{u};
                body[h][h] = 1;
                while (!work.empty()) {
                    uint32_t x = work.back();
                    work.pop_back();
                    if (body[h][x]) continue;
                    body[h][x] = 1;
                    for (uint32_t p : pred[x]) {
                        if (color[p] != 0 && !body[h][p]) work.push_back(p);
                    }
                }
            }
            // Topological order over forward edges, finishing the innermost open loop first.
            std::vector<uint32_t> indeg(nb, 0);
            uint32_t reachable = 0;
            for (uint32_t b = 0; b < nb; ++b) {
                if (color[b] == 0) continue;
                ++reachable;
                for (uint32_t s : succ[b]) {
                    if (!back.count({b, s})) ++indeg[s];
                }
            }
            std::vector<uint8_t> placed(nb, 0), ready(nb, 0);
            std::vector<uint32_t> order, open_loops;
            ready[0] = 1;
            bool ok = true;
            while (order.size() < reachable) {
                auto loop_pending = [&](uint32_t h) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        if (body[h][b] && !placed[b]) return true;
                    }
                    return false;
                };
                while (!open_loops.empty() && !loop_pending(open_loops.back())) open_loops.pop_back();
                uint32_t pick = UINT32_MAX;
                for (uint32_t b = 0; b < nb && pick == UINT32_MAX; ++b) {
                    if (ready[b] && !placed[b] && (open_loops.empty() || body[open_loops.back()][b])) pick = b;
                }
                if (pick == UINT32_MAX) {
                    ok = false;  // innermost loop waits on a block outside it: irreducible CFG
                    break;
                }
                placed[pick] = 1;
                order.push_back(pick);
                if (!body[pick].empty()) open_loops.push_back(pick);
                for (uint32_t s : succ[pick]) {
                    if (back.count({pick, s})) continue;
                    if (--indeg[s] == 0) ready[s] = 1;
                }
            }
            if (ok && !order.empty() && order[0] == 0) {
                flat_rank.assign(nb, UINT32_MAX);
                uint32_t r = 0;
                for (uint32_t b : order) flat_rank[b] = r++;
                for (uint32_t b = 0; b < nb; ++b) {
                    if (flat_rank[b] == UINT32_MAX) flat_rank[b] = r++;  // unreachable: never scheduled
                }
                for (const auto& ins : mod.insts) {
                    if (ins.rec_code != 34 /* CALL */ || ins.callee_val_idx >= mod.values.size() || ins.bb_idx == 0 ||
                        ins.bb_idx >= nb) {
                        continue;
                    }
                    const std::string& n = mod.values[ins.callee_val_idx].name;
                    if (n.rfind("air.wg.barrier", 0) == 0) {  // simdgroup barriers lower to memory barriers
                        if (std::find(flat_bar_ranks.begin(), flat_bar_ranks.end(), flat_rank[ins.bb_idx]) == flat_bar_ranks.end()) {
                            flat_bar_ranks.push_back(flat_rank[ins.bb_idx]);
                        }
                    }
                }
                // Barriers only in the entry block run before the loop, uniformly: nothing to schedule.
                flat_sched = !flat_bar_ranks.empty();
                if (flat_sched) flat_iter_var = flat_new_var(t_u32);
            } else {
                flat_err = "Flattened CFG with barriers: irreducible control flow, cannot schedule barriers safely";
            }
        }
    }

    struct PendingPhi {
        size_t op_start = 0;
        std::vector<std::pair<int64_t, uint32_t>> incoming;
    };
    std::vector<PendingPhi> pending_phis;

    // Track Private/Function access-chain chains
    struct LocalPtrRef {
        uint32_t spv_ptr = 0;
        uint32_t elem_spv_type = 0;
        uint32_t storage = kSpvStorageFunction;
        uint32_t elem_air_type = UINT32_MAX;  // AIR pointee type (UINT32_MAX = unknown)
    };
    std::unordered_map<uint32_t, LocalPtrRef> local_ptrs;
    // Root variable and access-chain indices behind every local pointer. A pointer that picks one of
    // several locals at run time (LLVM `phi`/`select` of two allocas' GEPs, e.g. fs:6da953332021) cannot
    // stay a SPIR-V pointer: logical Function/Private pointers may not be phi'd or selected (VariablePointers
    // covers StorageBuffer/Workgroup only). Such a value becomes a MultiLocalPtr: a candidate index plus a
    // shared index list, and every load/store through it expands to one access chain per root.
    struct LocalPtrPath {
        uint32_t root = 0;       // OpVariable id
        uint32_t root_type = 0;  // its pointee spv type
        std::vector<uint32_t> idxs;
        std::vector<uint32_t> idx_types;  // spv type of each index id
    };
    std::unordered_map<uint32_t, LocalPtrPath> local_paths;
    struct MultiLocalPtr {
        uint32_t sel = 0;  // u32 candidate index; 0 when every candidate has the same root
        std::vector<uint32_t> roots;
        uint32_t root_type = 0;
        std::vector<uint32_t> idxs;
        std::vector<uint32_t> idx_types;
        uint32_t storage = kSpvStorageFunction;
        uint32_t elem_spv_type = 0;
        uint32_t elem_air_type = UINT32_MAX;
    };
    std::unordered_map<uint32_t, MultiLocalPtr> multi_ptrs;
    for (auto [gidx, pvar] : global_priv_vars) {
        uint32_t et = map_type(map_type, mod.values[gidx].type_id);
        local_ptrs[gidx] = {pvar, et, global_wg_vars.count(gidx) ? kSpvStorageWorkgroup : kSpvStoragePrivate,
                            mod.values[gidx].type_id};
        local_paths[gidx] = {pvar, et, {}, {}};
    }
    for (auto [aidx, avar] : alloca_vars) {
        uint32_t air_et = mod.values[aidx].local_alloca_elem_air_type;
        local_ptrs[aidx] = {avar, map_type(map_type, air_et), kSpvStorageFunction, air_et};
        local_paths[aidx] = {avar, local_ptrs[aidx].elem_spv_type, {}, {}};
    }
    // Pointer to the first scalar/vector inside an aggregate local (LLVM stores to an array/struct base
    // address mean element 0): descends with index-0 access chains. Returns {ptr, elem spv type}.
    // With want_bits, also descends into vector component 0 when the vector is wider than the access
    // (a scalar store to the address of a float4 writes its .x).
    auto first_leaf_ptr = [&](const LocalPtrRef& lp, uint32_t want_bits = 0) -> std::pair<uint32_t, uint32_t> {
        uint32_t ptr = lp.spv_ptr, ty = lp.elem_spv_type, at = lp.elem_air_type;
        for (int depth = 0; depth < 8 && at < mod.types.size(); ++depth) {
            const auto& t = mod.types[at];
            const bool into_vec = t.kind == AirType::Vector && want_bits != 0 && spv.numeric_type_bits(ty) != want_bits;
            if ((t.kind != AirType::Array && t.kind != AirType::Struct && !into_vec) || t.elems.empty()) break;
            at = t.elems[0];
            ty = map_type(map_type, at);
            uint32_t ac = spv.alloc_id();
            spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(lp.storage, ty), ac, ptr, spv.const_u32(0)});
            ptr = ac;
        }
        return {ptr, ty};
    };

    // MultiLocalPtr helpers. Pointee type of the access, one access chain per root (emitted at the use),
    // and "candidate c is selected".
    auto multi_elem = [&](const MultiLocalPtr& m) -> uint32_t {
        return m.idxs.empty() ? m.root_type : m.elem_spv_type;
    };
    auto multi_chains = [&](const MultiLocalPtr& m) -> std::vector<uint32_t> {
        std::vector<uint32_t> out;
        const uint32_t pt = spv.type_pointer(m.storage, m.elem_spv_type);
        for (uint32_t root : m.roots) {
            if (m.idxs.empty()) {
                out.push_back(root);
                continue;
            }
            const uint32_t ac = spv.alloc_id();
            std::vector<uint32_t> ops{pt, ac, root};
            ops.insert(ops.end(), m.idxs.begin(), m.idxs.end());
            spv.emit_op(65 /* OpAccessChain */, ops);
            out.push_back(ac);
        }
        return out;
    };
    auto multi_is = [&](const MultiLocalPtr& m, size_t c) -> uint32_t {
        const uint32_t eq = spv.alloc_id();
        spv.emit_op(170 /* OpIEqual */, {t_bool, eq, m.sel, spv.const_u32(static_cast<uint32_t>(c))});
        return eq;
    };
    // Shape shared by the local pointers `vals` (phi/select operands): same storage, pointee and index
    // types. Fills m (without sel/idxs) and each operand's root index; returns a failure reason or "".
    auto multi_shape = [&](const std::vector<uint32_t>& vals, MultiLocalPtr& m,
                           std::vector<uint32_t>& cand_of) -> std::string {
        for (size_t i = 0; i < vals.size(); ++i) {
            auto pit = local_paths.find(vals[i]);
            if (pit == local_paths.end() || !local_ptrs.count(vals[i])) {
                return multi_ptrs.count(vals[i]) ? "operand is itself a phi/select of local pointers"
                                                 : "operand is not a local pointer defined before its use";
            }
            const LocalPtrPath& p = pit->second;
            const LocalPtrRef& lp = local_ptrs[vals[i]];
            if (i == 0) {
                m.storage = lp.storage;
                m.elem_spv_type = lp.elem_spv_type;
                m.elem_air_type = lp.elem_air_type;
                m.root_type = p.root_type;
                m.idx_types = p.idx_types;
            } else if (lp.storage != m.storage || lp.elem_spv_type != m.elem_spv_type ||
                       p.root_type != m.root_type || p.idx_types != m.idx_types) {
                return "operands point into differently typed locals";
            }
            auto it = std::find(m.roots.begin(), m.roots.end(), p.root);
            if (it == m.roots.end()) {
                m.roots.push_back(p.root);
                it = m.roots.end() - 1;
            }
            cand_of.push_back(static_cast<uint32_t>(it - m.roots.begin()));
        }
        for (uint32_t t : m.idx_types) {
            if (t == 0) return "index of unknown type";
        }
        return "";
    };

    // Structured CFG: a phi is a Function variable written on each incoming edge (Op::StorePhis), which
    // cannot hold a logical pointer. A phi of local pointers instead gets a candidate-index variable and one
    // variable per access-chain index. Its candidate roots are resolved statically from the AIR (GEP /
    // bitcast chains down to the alloca or global), so a back edge lowered after the phi still agrees on the
    // numbering; the index shape is taken from the first incoming value lowered.
    struct StructLocalPhi {
        std::vector<uint32_t> roots;     // root variable ids, candidate order
        std::vector<uint32_t> cand_of;   // per incoming
        bool shaped = false;
        MultiLocalPtr shape;             // storage / types / root_type (sel, idxs unused)
        uint32_t sel_var = 0;
        std::vector<uint32_t> idx_vars;
    };
    std::unordered_map<uint32_t, StructLocalPhi> struct_local_phis;  // phi value idx ->
    std::vector<int32_t> lp_inst_of_val;  // value idx -> defining inst (built on first use)
    std::vector<uint32_t> lp_root_memo;   // static_local_root results (~2u: not computed)
    // Underlying alloca/global value of a local pointer value; ~0u when it is not one, ~1u for a phi/select
    // of local pointers.
    auto static_local_root = [&](auto& self, uint32_t vid, int depth) -> uint32_t {
        if (vid >= mod.values.size() || depth > 64) return ~0u;
        if (lp_root_memo.empty()) lp_root_memo.assign(mod.values.size(), ~2u);
        if (lp_root_memo[vid] != ~2u) return lp_root_memo[vid];
        lp_root_memo[vid] = ~0u;  // cycle guard (loop phis): provisionally "not local"
        uint32_t r = ~0u;
        auto finish = [&](uint32_t x) { return lp_root_memo[vid] = x; };
        if (alloca_vars.count(vid) || global_priv_vars.count(vid)) return finish(vid);
        const AirValue& v = mod.values[vid];
        if ((v.ce_rec_code == 12 || v.ce_rec_code == 20 || (v.ce_rec_code == 11 && v.ce_opcode == 11)) &&
            !v.elems.empty()) {
            return finish(self(self, v.elems[0], depth + 1));
        }
        if (lp_inst_of_val.empty()) {
            lp_inst_of_val.assign(mod.values.size(), -1);
            for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
                const uint32_t d = mod.insts[ii].val_idx;
                if (d != ~0u && d < lp_inst_of_val.size()) lp_inst_of_val[d] = static_cast<int32_t>(ii);
            }
        }
        if (lp_inst_of_val[vid] < 0) return finish(~0u);
        const AirInst& di = mod.insts[static_cast<size_t>(lp_inst_of_val[vid])];
        if (di.rec_code == 43 /* GEP */ || (di.rec_code == 3 /* CAST */ && di.op_kind == 11 /* BITCAST */)) {
            return finish(di.args.empty() ? ~0u : self(self, di.args[0], depth + 1));
        }
        if (di.rec_code == 16 /* PHI */) {
            for (const auto& in : di.phi_incoming) {
                if (in.first >= 0 && self(self, static_cast<uint32_t>(in.first), depth + 1) != ~0u) r = ~1u;
            }
        } else if ((di.rec_code == 29 || di.rec_code == 5 /* SELECT */) && di.args.size() >= 2) {
            for (int k = 0; k < 2; ++k) {
                if (self(self, di.args[k], depth + 1) != ~0u) r = ~1u;
            }
        }
        return finish(r);
    };
    auto root_var_of = [&](uint32_t root_vid) -> uint32_t {
        if (auto it = alloca_vars.find(root_vid); it != alloca_vars.end()) return it->second;
        if (auto it = global_priv_vars.find(root_vid); it != global_priv_vars.end()) return it->second;
        return 0;
    };
    // Integer values known to be non-negative as signed numbers (LLVM sign-extends GEP indices, so only these may
    // become an unsigned 32-bit word offset). Optimistic fixed point over the whole function (loop counters are
    // phis of themselves): every instruction result starts "non-negative" and drops to "unknown" until stable.
    // Sources: non-negative constants, zext, id built-ins (thread/vertex/instance ids, texture sizes), unsigned
    // shifts/divisions/remainders. add/mul/shl/or/xor of non-negative values count as non-negative: an overflow
    // into the sign bit would be a >= 2 GiB offset, outside any buffer. Anything loaded, sub, float->int: unknown.
    std::vector<uint8_t> nonneg_val;  // built on first use
    auto is_nonneg = [&](uint32_t vid) -> bool {
        if (nonneg_val.empty()) {
            const size_t n = mod.values.size();
            nonneg_val.assign(n, 0);
            std::vector<int32_t> def(n, -1);
            for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
                const uint32_t d = mod.insts[ii].val_idx;
                if (d != ~0u && d < n) def[d] = static_cast<int32_t>(ii);
            }
            static const char* const kIdBuiltins[] = {
                "air.thread_position_in_grid", "air.thread_position_in_threadgroup", "air.threadgroup_position_in_grid",
                "air.thread_index_in_threadgroup", "air.threads_per_threadgroup", "air.threadgroups_per_grid",
                "air.threads_per_grid", "air.thread_index_in_simdgroup", "air.simdgroup_index_in_threadgroup",
                "air.thread_index_in_quadgroup", "air.threads_per_simdgroup", "air.vertex_id", "air.instance_id",
                "air.base_vertex", "air.base_instance", "air.render_target_array_index", "air.viewport_array_index",
                "air.sample_id", "air.primitive_id"};
            for (size_t v = 0; v < n; ++v) {
                const AirValue& av = mod.values[v];
                if (def[v] >= 0) {
                    nonneg_val[v] = 1;  // optimistic
                } else if (av.kind == AirValue::Const) {
                    nonneg_val[v] = av.ce_rec_code == 0 && (av.is_undef || av.is_null || (av.elems.empty() && av.i_val >= 0));
                } else if (av.kind == AirValue::Param) {
                    for (const auto& pm : mod.param_meta) {
                        if (pm.arg_idx != av.param_idx) continue;
                        for (const char* b : kIdBuiltins) nonneg_val[v] |= pm.semantic == b;
                    }
                }
            }
            auto nn = [&](uint32_t a) { return a < n && nonneg_val[a] != 0; };
            auto const_at_least = [&](uint32_t a, int64_t lo) {
                return a < n && mod.values[a].kind == AirValue::Const && mod.values[a].ce_rec_code == 0 &&
                       mod.values[a].elems.empty() && !mod.values[a].is_undef && mod.values[a].i_val >= lo;
            };
            for (bool changed = true; changed;) {
                changed = false;
                for (const AirInst& in : mod.insts) {
                    const uint32_t v = in.val_idx;
                    if (v == ~0u || v >= n || nonneg_val[v] == 0) continue;
                    const auto& a = in.args;
                    bool ok = false;
                    switch (in.rec_code) {
                        case 3: /* CAST */
                            // 0 trunc, 1 zext, 2 sext, 3 fptoui
                            ok = in.op_kind == 1 || in.op_kind == 3 ||
                                 ((in.op_kind == 0 || in.op_kind == 2) && !a.empty() && nn(a[0]));
                            break;
                        case 2: /* BINOP */
                            if (a.size() < 2) break;
                            switch (in.op_kind) {
                                case 0: case 2: case 4: case 7: case 11: case 12:  // add mul sdiv shl or xor
                                    ok = nn(a[0]) && nn(a[1]);
                                    break;
                                case 10: ok = nn(a[0]) || nn(a[1]); break;                    // and
                                case 8: ok = const_at_least(a[1], 1) || nn(a[0]); break;      // lshr
                                case 3: ok = const_at_least(a[1], 2) || nn(a[0]); break;      // udiv
                                case 5: ok = nn(a[1]) || nn(a[0]); break;                     // urem
                                case 6: case 9: ok = nn(a[0]); break;                         // srem ashr
                                default: break;                                               // sub
                            }
                            break;
                        case 29: case 5: /* SELECT */
                            ok = a.size() >= 2 && nn(a[0]) && nn(a[1]);
                            break;
                        case 16: /* PHI */
                            ok = !in.phi_incoming.empty();
                            for (const auto& inc : in.phi_incoming) ok = ok && inc.first >= 0 && nn(static_cast<uint32_t>(inc.first));
                            break;
                        case 6: /* EXTRACTELT */
                            ok = !a.empty() && nn(a[0]);
                            break;
                        case 34: /* CALL */ {
                            if (in.callee_val_idx >= n) break;
                            const std::string& cn = mod.values[in.callee_val_idx].name;
                            if (cn.rfind("air.get_", 0) == 0) {
                                ok = true;  // texture width/height/depth/array size/mip count
                            } else if (cn.rfind("llvm.umin", 0) == 0 || cn.rfind("air.min.u", 0) == 0 ||
                                       cn.rfind("llvm.smax", 0) == 0 || cn.rfind("air.max.s", 0) == 0) {
                                ok = a.size() >= 2 && (nn(a[0]) || nn(a[1]));
                            } else if (cn.rfind("llvm.smin", 0) == 0 || cn.rfind("air.min.s", 0) == 0 ||
                                       cn.rfind("llvm.umax", 0) == 0 || cn.rfind("air.max.u", 0) == 0) {
                                ok = a.size() >= 2 && nn(a[0]) && nn(a[1]);
                            }
                            break;
                        }
                        default:
                            break;
                    }
                    if (!ok) {
                        nonneg_val[v] = 0;
                        changed = true;
                    }
                }
            }
        }
        return vid < nonneg_val.size() && nonneg_val[vid] != 0;
    };
    // Defining instruction of an instruction value (nullptr for constants, params, globals).
    auto def_of = [&](uint32_t vid) -> const AirInst* {
        if (lp_inst_of_val.empty()) {
            lp_inst_of_val.assign(mod.values.size(), -1);
            for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
                const uint32_t d = mod.insts[ii].val_idx;
                if (d != ~0u && d < lp_inst_of_val.size()) lp_inst_of_val[d] = static_cast<int32_t>(ii);
            }
        }
        if (vid >= lp_inst_of_val.size() || lp_inst_of_val[vid] < 0) return nullptr;
        return &mod.insts[static_cast<size_t>(lp_inst_of_val[vid])];
    };
    // Pointer value into Metal `constant` memory (addrspace 2). GEP values carry their source element type, so the
    // address space comes from the GEP's base.
    auto is_constant_ptr = [&](uint32_t vid) -> bool {
        for (int depth = 0; depth < 32 && vid < mod.values.size(); ++depth) {
            const AirInst* d = def_of(vid);
            if (d != nullptr && d->rec_code == 43 /* GEP */ && !d->args.empty()) {
                vid = d->args[0];
                continue;
            }
            const uint32_t t = mod.values[vid].type_id;
            return t < mod.types.size() && mod.types[t].kind == AirType::Pointer && mod.types[t].addrspace == 2;
        }
        return false;
    };
    // simd_broadcast_first `bf` heads a waterfall (scalarization) loop:
    //   H: r = simd_broadcast_first(v); c = icmp eq r, v; br c, T, L
    //   L: phis + one integer icmp + br {H, exit}   (latch)
    // where every other use of r is dominated by T, the H -> L edge carries each lane's loop state back to H
    // unchanged, and the latch never exits on that edge (its continue condition is the loop's entry guard).
    // A lane that does not match then retries with identical state, so for every lane the result is the same
    // whichever lane's value is broadcast, as long as the first active lane matches itself. Such a broadcast may
    // use the whole 64-wide wave (OpGroupNonUniformBroadcastFirst, wave-uniform result) instead of the 32-lane
    // SIMD-group (two broadcasts + select, divergent result): with the divergent r, cs:9e8b's light-list loops
    // lost their uniform loads (Turnip: 32 -> 48 registers, 6 -> 4 waves, ~240 spill instructions, 15.8 ms per
    // frame in 0.1.78).
    auto waterfall_bf = [&](const AirInst& bf) -> bool {
        const uint32_t nb = mod.num_bbs;
        if (nb < 3 || bf.args.empty() || bf.val_idx == ~0u || bf.bb_idx >= nb) return false;
        const uint32_t r = bf.val_idx, v = bf.args[0], H = bf.bb_idx;
        std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
        std::vector<int32_t> term(nb, -1);
        for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
            const auto& ins = mod.insts[ii];
            if (ins.bb_idx >= nb) continue;
            auto add = [&](uint64_t t) {
                if (t < nb) {
                    succ[ins.bb_idx].push_back(static_cast<uint32_t>(t));
                    pred[t].push_back(ins.bb_idx);
                }
            };
            if (ins.rec_code == 11 /* BR */) {
                term[ins.bb_idx] = static_cast<int32_t>(ii);
                if (ins.args.size() == 1) add(ins.args[0]);
                else if (ins.args.size() >= 3) { add(ins.args[0]); add(ins.args[1]); }
            } else if (ins.rec_code == 12 /* SWITCH */) {
                term[ins.bb_idx] = static_cast<int32_t>(ii);
                if (ins.args.size() >= 2) add(ins.args[1]);
                for (const auto& c : ins.switch_cases) add(c.second);
            }
        }
        // Uses of r and of the compare.
        const AirInst* cmp = nullptr;
        std::vector<uint32_t> r_use_bbs;
        auto for_each_use = [&](const AirInst& ins, auto&& fn_use) {
            switch (ins.rec_code) {
                case 11: /* BR */ if (ins.args.size() >= 3) fn_use(static_cast<int64_t>(ins.args[2]), ins.bb_idx); break;
                case 12: /* SWITCH */ if (!ins.args.empty()) fn_use(static_cast<int64_t>(ins.args[0]), ins.bb_idx); break;
                case 16: /* PHI */ for (const auto& inc : ins.phi_incoming) fn_use(inc.first, inc.second); break;
                default: for (uint32_t a : ins.args) fn_use(static_cast<int64_t>(a), ins.bb_idx); break;
            }
        };
        for (const auto& ins : mod.insts) {
            if (&ins == &bf) continue;
            if (!cmp && ins.rec_code == 28 && ins.op_kind == 32 /* ICMP_EQ */ && ins.bb_idx == H &&
                ins.val_idx != ~0u && ins.args.size() >= 2 &&
                ((ins.args[0] == r && ins.args[1] == v) || (ins.args[0] == v && ins.args[1] == r))) {
                cmp = &ins;
                continue;
            }
            for_each_use(ins, [&](int64_t a, uint32_t ub) {
                if (a == static_cast<int64_t>(r)) r_use_bbs.push_back(ub);
            });
        }
        if (!cmp || v == r) return false;
        const uint32_t c = cmp->val_idx;
        const AirInst* hbr = nullptr;
        uint32_t c_uses = 0;
        for (const auto& ins : mod.insts) {
            for_each_use(ins, [&](int64_t a, uint32_t) {
                if (a == static_cast<int64_t>(c)) {
                    ++c_uses;
                    if (ins.rec_code == 11 && ins.bb_idx == H && ins.args.size() >= 3 && ins.args[2] == c) hbr = &ins;
                }
            });
        }
        if (c_uses != 1 || !hbr || term[H] < 0 || &mod.insts[static_cast<size_t>(term[H])] != hbr) return false;
        const uint32_t T = hbr->args[0], L = hbr->args[1];
        if (T >= nb || L >= nb || T == L || T == H || L == H) return false;
        auto reach = [&](uint32_t start, uint32_t avoid) {
            std::vector<uint8_t> vis(nb, 0);
            std::vector<uint32_t> q;
            if (start != avoid) { vis[start] = 1; q.push_back(start); }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                for (uint32_t s : succ[q[qi]]) {
                    if (s != avoid && !vis[s]) { vis[s] = 1; q.push_back(s); }
                }
            }
            return vis;
        };
        // Other uses of r: dominated by T (not reachable from the entry once T is removed).
        const std::vector<uint8_t> no_t = reach(0, T);
        for (uint32_t ub : r_use_bbs) {
            if (ub >= nb || no_t[ub]) return false;
        }
        // No other lane-set dependent operation in T's region (its active lanes differ from the SIMD-group model).
        for (const auto& ins : mod.insts) {
            if (ins.rec_code != 34 /* CALL */ || ins.bb_idx >= nb || no_t[ins.bb_idx]) continue;
            if (ins.callee_val_idx >= mod.values.size()) return false;
            const std::string& nm = mod.values[ins.callee_val_idx].name;
            if (nm.rfind("air.simd_", 0) == 0 || nm.rfind("air.quad_", 0) == 0 || nm.find("barrier") != std::string::npos) {
                return false;
            }
        }
        // Latch: only phis, one compare and the branch.
        for (const auto& ins : mod.insts) {
            if (ins.bb_idx != L) continue;
            if (ins.rec_code != 16 && ins.rec_code != 28 && ins.rec_code != 11) return false;
        }
        if (term[L] < 0) return false;
        const AirInst& lbr = mod.insts[static_cast<size_t>(term[L])];
        if (lbr.rec_code != 11) return false;
        const bool latch_cond = lbr.args.size() >= 3;
        if (latch_cond ? (lbr.args[0] != H && lbr.args[1] != H) || lbr.args[0] == lbr.args[1]
                       : (lbr.args.empty() || lbr.args[0] != H)) {
            return false;
        }
        // Natural loop of the back edge L -> H: H plus the blocks reaching L without passing H. Loop entries are
        // H's predecessors outside it (any other predecessor inside would be a second back edge).
        std::vector<uint8_t> from_h(nb, 0);
        {
            from_h[H] = 1;
            std::vector<uint32_t> q;
            if (!from_h[L]) { from_h[L] = 1; q.push_back(L); }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                for (uint32_t p : pred[q[qi]]) {
                    if (!from_h[p]) { from_h[p] = 1; q.push_back(p); }
                }
            }
        }
        std::vector<uint32_t> entries;
        bool has_latch_pred = false;
        for (uint32_t p : pred[H]) {
            if (p == L) { has_latch_pred = true; continue; }
            if (from_h[p]) return false;
            entries.push_back(p);
        }
        if (!has_latch_pred || entries.empty()) return false;
        auto incoming = [&](const AirInst& phi, uint32_t from_bb) -> int64_t {
            int64_t val = -1;
            for (const auto& inc : phi.phi_incoming) {
                if (inc.second != from_bb) continue;
                if (val >= 0 && val != inc.first) return -1;
                val = inc.first;
            }
            return val;
        };
        auto phi_in = [&](int64_t val, uint32_t bb) -> const AirInst* {
            const AirInst* d = val >= 0 ? def_of(static_cast<uint32_t>(val)) : nullptr;
            return d && d->rec_code == 16 && d->bb_idx == bb ? d : nullptr;
        };
        // Loop state is unchanged on H -> L: each H phi's latch value is itself or an L phi taking it back from H.
        for (const auto& ins : mod.insts) {
            if (ins.bb_idx != H || ins.rec_code != 16 || ins.val_idx == ~0u) continue;
            const int64_t q = incoming(ins, L);
            if (q < 0) return false;
            if (q == static_cast<int64_t>(ins.val_idx)) continue;
            const AirInst* lq = phi_in(q, L);
            if (!lq || incoming(*lq, H) != static_cast<int64_t>(ins.val_idx)) return false;
        }
        if (!latch_cond) return true;
        // The latch does not exit on H -> L: its continue condition, evaluated on the state H was entered with,
        // is the condition every entry edge took to reach H.
        const AirInst* lc = lbr.args[2] < mod.values.size() ? def_of(lbr.args[2]) : nullptr;
        if (!lc || lc->rec_code != 28 || lc->bb_idx != L || lc->args.size() < 2 || lc->op_kind < 32 || lc->op_kind > 41) {
            return false;
        }
        auto const_int = [&](uint32_t x, int64_t* out) {
            if (x >= mod.values.size()) return false;
            const AirValue& cv = mod.values[x];
            if (cv.kind != AirValue::Const || cv.is_undef || !cv.elems.empty() || !cv.data_words.empty()) return false;
            *out = cv.is_null ? 0 : cv.i_val;
            return true;
        };
        auto same_val = [&](uint32_t x, uint32_t y) {
            int64_t a = 0, b = 0;
            return x == y || (const_int(x, &a) && const_int(y, &b) && a == b);
        };
        struct Fact { uint32_t pred, a, b; };
        // Canonical form of "icmp pred a, b == taken".
        auto norm = [&](uint32_t p, uint32_t a, uint32_t b, bool taken) {
            static constexpr uint32_t kInv[10] = {33, 32, 37, 36, 35, 34, 41, 40, 39, 38};
            if (!taken) p = kInv[p - 32];
            if (p == 34 || p == 35 || p == 38 || p == 39) {  // UGT/UGE/SGT/SGE -> ULT/ULE/SLT/SLE swapped
                std::swap(a, b);
                p = p + 2;
            }
            int64_t k = 0;
            if (p == 36 /* ULT */ && const_int(a, &k) && k == 0) { p = 33; a = b; b = 0xFFFFFFFFu; }  // 0 < x: x != 0
            else if (p == 37 /* ULE */ && const_int(b, &k) && k == 0) { p = 32; b = 0xFFFFFFFFu; }   // x <= 0: x == 0
            else if (p == 32 || p == 33) {
                if (const_int(a, &k) && k == 0) std::swap(a, b);
                if (const_int(b, &k) && k == 0) b = 0xFFFFFFFFu;  // zero marker
            }
            return Fact{p, a, b};
        };
        auto same_fact = [&](const Fact& x, const Fact& y) {
            auto eq = [&](uint32_t s, uint32_t t) { return s == t || (s != 0xFFFFFFFFu && t != 0xFFFFFFFFu && same_val(s, t)); };
            return x.pred == y.pred && eq(x.a, y.a) && eq(x.b, y.b);
        };
        // Operand of the latch compare on the H -> L edge, then on an entry edge.
        auto on_h_edge = [&](uint32_t x, uint32_t* out) {
            if (const AirInst* lq = phi_in(x, L)) {
                const int64_t hv = incoming(*lq, H);
                if (hv < 0) return false;
                *out = static_cast<uint32_t>(hv);
                return true;
            }
            const AirInst* d = def_of(x);
            if (d && from_h[d->bb_idx] && !(d->rec_code == 16 && d->bb_idx == H)) return false;  // computed in the loop
            *out = x;
            return true;
        };
        uint32_t ha = 0, hb = 0;
        if (!on_h_edge(lc->args[0], &ha) || !on_h_edge(lc->args[1], &hb)) return false;
        const bool cont_true = lbr.args[0] == H;
        for (uint32_t p : entries) {
            auto on_entry = [&](uint32_t x) -> int64_t {
                if (const AirInst* hp = phi_in(x, H)) return incoming(*hp, p);
                return x;
            };
            const int64_t ea = on_entry(ha), eb = on_entry(hb);
            if (ea < 0 || eb < 0 || term[p] < 0) return false;
            const AirInst& pbr = mod.insts[static_cast<size_t>(term[p])];
            if (pbr.rec_code != 11 || pbr.args.size() < 3 || pbr.args[0] == pbr.args[1]) return false;
            const AirInst* g = pbr.args[2] < mod.values.size() ? def_of(pbr.args[2]) : nullptr;
            if (!g || g->rec_code != 28 || g->args.size() < 2 || g->op_kind < 32 || g->op_kind > 41) return false;
            const Fact need = norm(lc->op_kind, static_cast<uint32_t>(ea), static_cast<uint32_t>(eb), cont_true);
            const Fact have = norm(g->op_kind, g->args[0], g->args[1], pbr.args[0] == H);
            if (!same_fact(need, have)) return false;
        }
        return true;
    };
    if (struct_cfg) {
        for (const auto& phi : mod.insts) {
            if (phi.rec_code != 16 /* PHI */ || phi.val_idx == ~0u) continue;
            StructLocalPhi sp;
            bool any_local = false, bad = false;
            for (const auto& in : phi.phi_incoming) {
                const uint32_t r = (in.first >= 0) ? static_local_root(static_local_root, static_cast<uint32_t>(in.first), 0)
                                                   : ~0u;
                if (r == ~0u) {
                    bad = true;
                    continue;
                }
                any_local = true;
                if (r == ~1u) {
                    bad = true;
                    continue;
                }
                const uint32_t var = root_var_of(r);
                auto it = std::find(sp.roots.begin(), sp.roots.end(), var);
                if (it == sp.roots.end()) {
                    sp.roots.push_back(var);
                    it = sp.roots.end() - 1;
                }
                sp.cand_of.push_back(static_cast<uint32_t>(it - sp.roots.begin()));
            }
            if (!any_local) continue;
            if (bad) sp.roots.clear();  // reported when the phi is lowered
            struct_local_phis[phi.val_idx] = std::move(sp);
        }
    }

    uint32_t cur_bb = 0;
    bool block_terminated = false;
    std::string fail_reason = (shared_merge_conflict && !flat_cfg && !struct_cfg) ? "Shared structured merge block" : "";

    // Local (Function/Private) pointer GEP lowering. Kept as a helper so the flattened CFG can
    // re-materialize access chains in blocks other than their definition block (logical pointers
    // cannot be spilled to variables).
    std::unordered_map<uint32_t, uint32_t> local_ptr_bb;  // GEP value -> block its chain was emitted in
    auto emit_local_gep = [&](const AirInst& gi) {
        uint32_t base_vi = gi.args[0];
        std::vector<uint32_t> idxs;
        std::vector<uint32_t> idx_types;
        uint32_t cur_air_t = gi.explicit_type;
        for (size_t k = 1; k < gi.args.size(); ++k) {
            uint32_t iv = get_val(get_val, gi.args[k]);
            uint32_t iv_t = 0;
            {
                const auto& raw_av = mod.values[gi.args[k]];
                iv_t = raw_av.spv_type ? raw_av.spv_type : map_type(map_type, raw_av.type_id);
            }
            // Skip leading zero index on Private/Function pointers if indexing directly
            if (k == 1) {
                const auto& idx_av = mod.values[gi.args[k]];
                if (idx_av.kind == AirValue::Const && idx_av.u_val == 0) continue;
            }
            if (k >= 2 && cur_air_t < mod.types.size()) {
                if (mod.types[cur_air_t].kind == AirType::Struct) {
                    uint32_t fi = static_cast<uint32_t>(mod.values[gi.args[k]].u_val);
                    iv = spv.const_u32(fi);
                    iv_t = t_u32;
                    cur_air_t = (fi < mod.types[cur_air_t].elems.size()) ? mod.types[cur_air_t].elems[fi] : 0;
                } else if (mod.types[cur_air_t].kind == AirType::Array ||
                           mod.types[cur_air_t].kind == AirType::Vector) {
                    const uint32_t cnt = mod.types[cur_air_t].count;
                    if (cnt > 0 && gi.args[k] < mod.values.size()) {
                        const auto& idx_av = mod.values[gi.args[k]];
                        iv_t = t_u32;
                        if (idx_av.kind == AirValue::Const && idx_av.ce_rec_code == 0) {
                            iv = spv.const_u32(static_cast<uint32_t>(std::min<uint64_t>(idx_av.u_val, cnt - 1)));
                        } else {
                            // DXIL->AIR speculatively indexes Function/Private arrays at -1 before an OpSelect
                            // (e.g. cs:53f4e96f7f11 CalcSurfelShadow `%41[sext(-1)]`, cs:aa95 `CASCADE[-1]`),
                            // which is SPIR-V UB and faults/hangs Adreno PVTMEM when spilled.
                            const uint32_t idx_spv_t =
                                idx_av.spv_type ? idx_av.spv_type : map_type(map_type, idx_av.type_id);
                            uint32_t idx_u32 = iv;
                            if (idx_spv_t == t_i32) {
                                idx_u32 = spv.alloc_id();
                                spv.emit_op(124 /* OpBitcast */, {t_u32, idx_u32, iv});
                            } else if (idx_spv_t != t_u32) {
                                idx_u32 = spv.alloc_id();
                                spv.emit_op(113 /* OpUConvert */, {t_u32, idx_u32, iv});
                            }
                            uint32_t clamped = spv.alloc_id();
                            spv.emit_op(12 /* OpExtInst */,
                                        {t_u32, clamped, glsl_ext, 38 /* UMin */, idx_u32, spv.const_u32(cnt - 1)});
                            iv = clamped;
                        }
                    }
                    cur_air_t = mod.types[cur_air_t].elems.empty() ? 0 : mod.types[cur_air_t].elems[0];
                }
            }
            idxs.push_back(iv);
            idx_types.push_back(iv_t);
        }
        uint32_t elem_spv_t = map_type(map_type, cur_air_t);
        if (auto mit = multi_ptrs.find(base_vi); mit != multi_ptrs.end()) {
            // GEP of a pointer that selects between locals: same selector, longer shared index list.
            MultiLocalPtr m = mit->second;
            m.idxs.insert(m.idxs.end(), idxs.begin(), idxs.end());
            m.idx_types.insert(m.idx_types.end(), idx_types.begin(), idx_types.end());
            if (!idxs.empty()) {
                m.elem_spv_type = elem_spv_t;
                m.elem_air_type = cur_air_t;
            }
            mod.values[gi.val_idx].spv_id = m.sel ? m.sel : spv.const_u32(0);
            mod.values[gi.val_idx].spv_type = t_u32;
            multi_ptrs[gi.val_idx] = std::move(m);
            return;
        }
        const LocalPtrRef lp = local_ptrs[base_vi];
        if (auto pit = local_paths.find(base_vi); pit != local_paths.end()) {
            LocalPtrPath p = pit->second;
            p.idxs.insert(p.idxs.end(), idxs.begin(), idxs.end());
            p.idx_types.insert(p.idx_types.end(), idx_types.begin(), idx_types.end());
            local_paths[gi.val_idx] = std::move(p);
        } else {
            local_paths.erase(gi.val_idx);
        }
        uint32_t sc = lp.storage;
        uint32_t ptr_ty = spv.type_pointer(sc, elem_spv_t);
        if (idxs.empty()) {
            local_ptrs[gi.val_idx] = lp;
            mod.values[gi.val_idx].spv_id = lp.spv_ptr;
        } else {
            uint32_t ac = spv.alloc_id();
            std::vector<uint32_t> ops_ac{ptr_ty, ac, lp.spv_ptr};
            ops_ac.insert(ops_ac.end(), idxs.begin(), idxs.end());
            spv.emit_op(65 /* OpAccessChain */, ops_ac);
            local_ptrs[gi.val_idx] = {ac, elem_spv_t, sc, cur_air_t};
            mod.values[gi.val_idx].spv_id = ac;
        }
        mod.values[gi.val_idx].spv_type = ptr_ty;
        local_ptr_bb[gi.val_idx] = flat_cur_bb;
    };
    // Flattened CFG: make sure a local pointer used in the current block has a chain emitted here.
    auto refresh_local_ptr = [&](auto& self, uint32_t vid, int depth) -> void {
        if (!(flat_cfg || struct_spill) || depth > 16) return;
        if (struct_spill && (vid >= flat_escapes.size() || !flat_escapes[vid])) return;
        auto it = local_ptr_bb.find(vid);
        if (it == local_ptr_bb.end() || it->second == flat_cur_bb) return;
        if (vid >= flat_inst_of_val.size() || flat_inst_of_val[vid] < 0) return;
        const AirInst& gi = mod.insts[static_cast<size_t>(flat_inst_of_val[vid])];
        if (gi.rec_code != 43 || gi.args.empty()) return;
        self(self, gi.args[0], depth + 1);
        emit_local_gep(gi);
    };

    auto ensure_u64 = [&](uint32_t spv_id, uint32_t air_tid) -> uint32_t {
        if (air_tid < mod.types.size() && mod.types[air_tid].kind == AirType::Int && mod.types[air_tid].bits < 64) {
            uint32_t r = spv.alloc_id();
            spv.emit_op(113 /* OpUConvert */, {t_u64, r, spv_id});
            return r;
        }
        return spv_id;
    };

    // Materialize ConstantExprs (CE_BINOP/CE_CAST/CE_GEP/CE_INBOUNDS_GEP) in the function entry
    // block so they dominate all blocks (struct_cfg & flat_cfg) and register Workgroup/Private
    // global base pointers/GEPs (e.g. `store 0, getelementptr(@prefixSum2, 0, 0)`) in local_ptrs.
    std::vector<uint8_t> ce_state(mod.values.size(), 0);  // 0=unvisited, 1=visiting, 2=done
    auto resolve_ce = [&](auto& self, uint32_t vid) -> void {
        if (vid >= mod.values.size() || ce_state[vid] != 0) return;
        AirValue& v = mod.values[vid];
        if (v.ce_rec_code == 0) {
            ce_state[vid] = 2;
            return;
        }
        ce_state[vid] = 1;
        for (uint32_t op : v.elems) self(self, op);

        if (v.ce_rec_code == 11 /* CE_CAST */ && !v.elems.empty()) {
            uint32_t src_vi = v.elems[0];
            if (src_vi < mod.values.size()) {
                const uint32_t op = v.ce_opcode;
                if (op == 11 /* BITCAST */ && local_ptrs.count(src_vi)) {
                    local_ptrs[vid] = local_ptrs[src_vi];
                    if (local_paths.count(src_vi)) local_paths[vid] = local_paths[src_vi];
                    v.spv_id = local_ptrs[src_vi].spv_ptr;
                    v.spv_type = spv.type_pointer(local_ptrs[src_vi].storage, local_ptrs[src_vi].elem_spv_type);
                } else {
                    const uint32_t src_t = mod.values[src_vi].type_id;
                    const uint32_t a = get_val(get_val, src_vi);
                    const uint32_t rt = map_type(map_type, v.type_id);
                    const bool dst_ptr = v.type_id < mod.types.size() && mod.types[v.type_id].kind == AirType::Pointer;
                    if (dst_ptr && (op == 10 /* INTTOPTR */ || op == 11 /* BITCAST */)) {
                        v.is_physical_ptr = true;
                        v.spv_id = ensure_u64(a, src_t);
                        v.spv_type = t_u64;
                    } else if (op == 9 /* PTRTOINT */) {
                        const uint32_t src_u = (local_ptrs.count(src_vi) || mod.values[src_vi].spv_type != t_u64)
                                                   ? spv.const_u64(0)
                                                   : a;
                        if (rt == t_u64) {
                            v.spv_id = src_u;
                        } else {
                            v.spv_id = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {rt, v.spv_id, src_u});
                        }
                        v.spv_type = rt;
                    } else if (op == 11 /* BITCAST */ || op == 0 /* TRUNC */ || op == 1 /* ZEXT */ || op == 2 /* SEXT */) {
                        const uint32_t src_spv =
                            mod.values[src_vi].spv_type ? mod.values[src_vi].spv_type : map_type(map_type, src_t);
                        if (src_spv == rt) {
                            v.spv_id = a;
                        } else {
                            const uint16_t spv_op = (op == 11) ? 124 /* OpBitcast */
                                                               : (op == 2 ? 114 /* OpSConvert */ : 113 /* OpUConvert */);
                            v.spv_id = spv.alloc_id();
                            spv.emit_op(spv_op, {rt, v.spv_id, a});
                        }
                        v.spv_type = rt;
                    }
                }
            }
        } else if ((v.ce_rec_code == 12 /* CE_GEP */ || v.ce_rec_code == 20 /* CE_INBOUNDS_GEP */) && !v.elems.empty()) {
            AirInst gi;
            gi.val_idx = vid;
            gi.rec_code = 43 /* GEP */;
            gi.explicit_type = v.ce_src_elem_ty != UINT32_MAX ? v.ce_src_elem_ty : 0;
            gi.args = v.elems;
            const uint32_t base_vi = gi.args[0];
            if (local_ptrs.count(base_vi)) {
                emit_local_gep(gi);
                local_ptr_bb.erase(vid);  // emitted in entry block: dominates all blocks
            } else {
                uint32_t addr = ensure_u64(get_val(get_val, base_vi),
                                           base_vi < mod.values.size() ? mod.values[base_vi].type_id : 0);
                uint32_t cur_air_t = gi.explicit_type;
                for (size_t k = 1; k < gi.args.size(); ++k) {
                    const uint32_t idx_vid = gi.args[k];
                    if (idx_vid >= mod.values.size()) break;
                    const auto& idx_av = mod.values[idx_vid];
                    if (k == 1) {
                        const uint64_t stride = air_type_byte_size(mod, cur_air_t);
                        const uint64_t delta = static_cast<uint64_t>(idx_av.i_val) * stride;
                        if (delta != 0) {
                            const uint32_t nxt = spv.alloc_id();
                            spv.emit_op(128 /* OpIAdd */, {t_u64, nxt, addr, spv.const_u64(delta)});
                            addr = nxt;
                        }
                    } else if (cur_air_t < mod.types.size()) {
                        const auto& ct = mod.types[cur_air_t];
                        if (ct.kind == AirType::Struct) {
                            const uint32_t fidx = static_cast<uint32_t>(idx_av.u_val);
                            const uint64_t foff = air_struct_field_offset(mod, cur_air_t, fidx);
                            if (foff != 0) {
                                const uint32_t nxt = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */, {t_u64, nxt, addr, spv.const_u64(foff)});
                                addr = nxt;
                            }
                            cur_air_t = (fidx < ct.elems.size()) ? ct.elems[fidx] : 0;
                        } else if (ct.kind == AirType::Array || ct.kind == AirType::Vector) {
                            const uint32_t et = ct.elems.empty() ? 0 : ct.elems[0];
                            const uint64_t stride = air_type_byte_size(mod, et);
                            const uint64_t delta = static_cast<uint64_t>(idx_av.i_val) * stride;
                            if (delta != 0) {
                                const uint32_t nxt = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */, {t_u64, nxt, addr, spv.const_u64(delta)});
                                addr = nxt;
                            }
                            cur_air_t = et;
                        }
                    }
                }
                v.spv_id = addr;
                v.spv_type = t_u64;
                v.is_physical_ptr = true;
            }
        } else if (v.ce_rec_code == 10 /* CE_BINOP */ && v.elems.size() >= 2) {
            const uint32_t rt = map_type(map_type, v.type_id);
            const uint32_t a = get_val(get_val, v.elems[0]);
            const uint32_t b = get_val(get_val, v.elems[1]);
            uint16_t op = 0;
            switch (v.ce_opcode) {
                case 0: op = 128; break;   // add
                case 1: op = 129; break;   // fadd
                case 2: op = 130; break;   // sub
                case 3: op = 131; break;   // fsub
                case 4: op = 132; break;   // mul
                case 5: op = 133; break;   // fmul
                case 12: op = 196; break;  // shl
                case 13: op = 194; break;  // lshr
                case 14: op = 195; break;  // ashr
                case 15: op = 199; break;  // and
                case 16: op = 197; break;  // or
                case 17: op = 198; break;  // xor
                default: break;
            }
            if (op != 0) {
                const uint32_t res = spv.alloc_id();
                spv.emit_op(op, {rt, res, a, b});
                v.spv_id = res;
                v.spv_type = rt;
            }
        }
        ce_state[vid] = 2;
    };
    for (uint32_t vi = 0; vi < mod.values.size(); ++vi) {
        if (mod.values[vi].ce_rec_code != 0) resolve_ce(resolve_ce, vi);
    }

    // Flattened CFG: leave the current block with `state = next_state` (EXIT == return).
    auto flat_leave_block = [&](uint32_t next_state_id) {
        spv.emit_op(62 /* OpStore */, {flat_state_var, next_state_id});
        if (flat_sched && cur_bb == 0) {
            // Every invocation passes here exactly once before the loop: slots 0 and 1 start at EXIT (slot 2 is
            // reset during iteration 0), and the barrier orders that before the first atomic min.
            uint32_t p_u32 = spv.type_pointer(kSpvStorageWorkgroup, t_u32);
            for (uint32_t k = 0; k < 2; ++k) {
                uint32_t slot = spv.alloc_id();
                spv.emit_op(65 /* OpAccessChain */, {p_u32, slot, var_flat_sched, spv.const_u32(k)});
                spv.emit_op(228 /* OpAtomicStore */, {slot, spv.const_u32(2 /* Workgroup */), spv.const_u32(0), spv.const_u32(kFlatExit)});
            }
            spv.emit_op(62 /* OpStore */, {flat_iter_var, spv.const_u32(0)});
            spv.emit_op(224 /* OpControlBarrier */, {spv.const_u32(2), spv.const_u32(2), spv.const_u32(0x108 /* AcqRel|Workgroup */)});
        }
        uint32_t tgt = cur_bb == 0 ? flat_hdr : flat_swm;
        if (flat_chain) {
            tgt = cur_bb == 0 ? chain_chk[1] : (chain_selfloop[cur_bb] ? chain_cont[cur_bb] : chain_post[cur_bb]);
        }
        spv.emit_op(249 /* OpBranch */, {tgt});
        block_terminated = true;
    };
    // Chain form: closes block b (continue -> back edge for self-loops, then the merge block) and
    // falls through to `next_lbl`.
    auto chain_close_block = [&](uint32_t b, uint32_t next_lbl, bool ret) {
        if (chain_selfloop[b]) {
            spv.add_label_id(chain_cont[b]);
            spv.emit_op(249 /* OpBranch */, {chain_chk[b]});
        }
        spv.add_label_id(chain_post[b]);
        if (ret) spv.emit_op(253 /* OpReturn */, {});
        else spv.emit_op(249 /* OpBranch */, {next_lbl});
    };
    // Flattened CFG: write phi edge variables for each (condition, target) edge, then leave.
    // cond == 0 means the edge is taken unconditionally. All incoming values are read before any
    // variable is written (parallel-copy semantics).
    auto flat_take_edges = [&](const std::vector<std::pair<uint32_t, uint32_t>>& edges, uint32_t next_state_id) {
        struct EdgeStore {
            uint32_t var, ty, val, cond;
        };
        std::vector<EdgeStore> stores;
        for (const auto& [cond, tgt] : edges) {
            if (tgt >= flat_phis_of_bb.size()) continue;
            for (uint32_t pii : flat_phis_of_bb[tgt]) {
                const AirInst& pi = mod.insts[pii];
                if (pi.val_idx == ~0u || flat_var[pi.val_idx] == 0) continue;
                int64_t inc_val = -1;
                bool found = false;
                for (const auto& inc : pi.phi_incoming) {
                    if (inc.second == cur_bb) {
                        inc_val = inc.first;
                        found = true;
                        break;
                    }
                }
                if (!found) continue;
                uint32_t ty = flat_var_type[pi.val_idx];
                uint32_t v = (inc_val >= 0 && static_cast<size_t>(inc_val) < mod.values.size())
                                 ? get_val(get_val, static_cast<uint32_t>(inc_val))
                                 : spv.const_undef(ty);
                stores.push_back({flat_var[pi.val_idx], ty, v, cond});
            }
        }
        for (const auto& s : stores) {
            if (s.cond == 0) {
                spv.emit_op(62 /* OpStore */, {s.var, s.val});
            } else {
                uint32_t old = spv.alloc_id();
                spv.emit_op(61 /* OpLoad */, {s.ty, old, s.var});
                uint32_t sel = spv.alloc_id();
                spv.emit_op(169 /* OpSelect */, {s.ty, sel, s.cond, s.val, old});
                spv.emit_op(62 /* OpStore */, {s.var, sel});
            }
        }
        flat_leave_block(next_state_id);
    };
    auto flat_begin_block = [&](uint32_t bb) {
        if (flat_chain) {
            if (bb == 0) return;
            if (bb >= 2) chain_close_block(bb - 1, chain_chk[bb], false);
            // chk_b: if (state == b) { bb_b }   /   self-loop: while (state == b) { bb_b }
            spv.add_label_id(chain_chk[bb]);
            uint32_t st = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, st, flat_state_var});
            uint32_t hit = spv.alloc_id();
            spv.emit_op(170 /* OpIEqual */, {t_bool, hit, st, spv.const_u32(bb)});
            if (chain_selfloop[bb]) {
                spv.emit_op(246 /* OpLoopMerge */, {chain_post[bb], chain_cont[bb], 0});
            } else {
                spv.emit_op(247 /* OpSelectionMerge */, {chain_post[bb], 0});
            }
            spv.emit_op(250 /* OpBranchConditional */, {hit, bb_labels[bb], chain_post[bb]});
            spv.add_label_id(bb_labels[bb]);
            return;
        }
        if (!flat_loop_emitted) {
            flat_loop_emitted = true;
            spv.add_label_id(flat_hdr);
            spv.emit_op(246 /* OpLoopMerge */, {flat_merge, flat_cont, 0});
            spv.emit_op(249 /* OpBranch */, {flat_disp});
            spv.add_label_id(flat_disp);
            uint32_t st = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, st, flat_state_var});
            uint32_t sel_state = st;
            if (flat_sched) {
                // slot = sched[iter % 3]: atomic min of all states, barrier, read the agreed state, then reset
                // the slot used two iterations ahead (nobody reads it any more; the next barrier orders the
                // reset before its first atomic).
                uint32_t p_u32 = spv.type_pointer(kSpvStorageWorkgroup, t_u32);
                uint32_t it = spv.alloc_id();
                spv.emit_op(61 /* OpLoad */, {t_u32, it, flat_iter_var});
                uint32_t k = spv.alloc_id();
                spv.emit_op(137 /* OpUMod */, {t_u32, k, it, spv.const_u32(3)});
                uint32_t slot = spv.alloc_id();
                spv.emit_op(65 /* OpAccessChain */, {p_u32, slot, var_flat_sched, k});
                // vote = busy ? 0 : state   (parked at a barrier block: its state; done: EXIT)
                uint32_t parked = 0;
                for (uint32_t r : flat_bar_ranks) {
                    uint32_t eq = spv.alloc_id();
                    spv.emit_op(170 /* OpIEqual */, {t_bool, eq, st, spv.const_u32(r)});
                    if (parked == 0) {
                        parked = eq;
                    } else {
                        uint32_t o = spv.alloc_id();
                        spv.emit_op(166 /* OpLogicalOr */, {t_bool, o, parked, eq});
                        parked = o;
                    }
                }
                uint32_t live = spv.alloc_id();
                spv.emit_op(171 /* OpINotEqual */, {t_bool, live, st, spv.const_u32(kFlatExit)});
                uint32_t not_parked = spv.alloc_id();
                spv.emit_op(168 /* OpLogicalNot */, {t_bool, not_parked, parked});
                uint32_t busy = spv.alloc_id();
                spv.emit_op(167 /* OpLogicalAnd */, {t_bool, busy, live, not_parked});
                uint32_t vote = spv.alloc_id();
                spv.emit_op(169 /* OpSelect */, {t_u32, vote, busy, spv.const_u32(0), st});
                uint32_t old = spv.alloc_id();
                spv.emit_op(237 /* OpAtomicUMin */, {t_u32, old, slot, spv.const_u32(2), spv.const_u32(0), vote});
                spv.emit_op(224 /* OpControlBarrier */, {spv.const_u32(2), spv.const_u32(2), spv.const_u32(0x108)});
                flat_sched_min = spv.alloc_id();
                spv.emit_op(227 /* OpAtomicLoad */, {t_u32, flat_sched_min, slot, spv.const_u32(2), spv.const_u32(0)});
                uint32_t it2 = spv.alloc_id();
                spv.emit_op(128 /* OpIAdd */, {t_u32, it2, it, spv.const_u32(2)});
                uint32_t k2 = spv.alloc_id();
                spv.emit_op(137 /* OpUMod */, {t_u32, k2, it2, spv.const_u32(3)});
                uint32_t slot2 = spv.alloc_id();
                spv.emit_op(65 /* OpAccessChain */, {p_u32, slot2, var_flat_sched, k2});
                spv.emit_op(228 /* OpAtomicStore */, {slot2, spv.const_u32(2), spv.const_u32(0), spv.const_u32(kFlatExit)});
                uint32_t it1 = spv.alloc_id();
                spv.emit_op(128 /* OpIAdd */, {t_u32, it1, it, spv.const_u32(1)});
                spv.emit_op(62 /* OpStore */, {flat_iter_var, it1});
                // run = (min == 0) ? busy : (state == min)
                uint32_t any_busy = spv.alloc_id();
                spv.emit_op(170 /* OpIEqual */, {t_bool, any_busy, flat_sched_min, spv.const_u32(0)});
                uint32_t at_min = spv.alloc_id();
                spv.emit_op(170 /* OpIEqual */, {t_bool, at_min, st, flat_sched_min});
                uint32_t run = spv.alloc_id();
                spv.emit_op(169 /* OpSelect */, {t_bool, run, any_busy, busy, at_min});
                sel_state = spv.alloc_id();  // not running this iteration: no case matches -> idle
                spv.emit_op(169 /* OpSelect */, {t_u32, sel_state, run, st, spv.const_u32(kFlatExit - 1)});
            }
            spv.emit_op(247 /* OpSelectionMerge */, {flat_swm, 0});
            std::vector<uint32_t> sw{sel_state, flat_swm};
            for (uint32_t b = 1; b < mod.num_bbs; ++b) {
                sw.push_back(b < flat_rank.size() ? flat_rank[b] : b);
                sw.push_back(bb_labels[b]);
            }
            spv.emit_op(251 /* OpSwitch */, sw);
        }
        if (bb != 0) spv.add_label_id(bb_labels[bb]);
    };

    // Stores a texture-style result (float4 carrier holding the texel bits) into the AIR call result:
    // the bare vector, or a struct whose member 0 is the vector (half / int vectors converted / bitcast).
    auto pack_v4_result = [&](const AirInst& inst, uint32_t c_v4f) {
        uint32_t ret_st = map_type(map_type, inst.explicit_type);
        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct &&
            !mod.types[inst.explicit_type].elems.empty()) {
            const auto& st = mod.types[inst.explicit_type];
            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
            fields.push_back(0);
            for (size_t mi = 0; mi < st.elems.size(); ++mi) {
                uint32_t m_spv = map_type(map_type, st.elems[mi]);
                uint32_t mv = 0;
                if (mi == 0) {
                    mv = c_v4f;
                    const auto& m0t = mod.types[st.elems[0]];
                    if (m_spv != t_v4f32 && m0t.kind == AirType::Vector && !m0t.elems.empty() &&
                        m0t.elems[0] < mod.types.size()) {
                        mv = spv.alloc_id();
                        spv.emit_op(mod.types[m0t.elems[0]].kind == AirType::Half ? 115 /* OpFConvert */ : 124 /* OpBitcast */,
                                    {m_spv, mv, c_v4f});
                    } else if (m_spv != t_v4f32) {
                        mv = spv.const_null(m_spv);
                    }
                    fields[2] = mv;
                } else {
                    fields.push_back(spv.const_null(m_spv));
                }
            }
            spv.emit_op(80 /* OpCompositeConstruct */, fields);
            mod.values[inst.val_idx].spv_id = fields[1];
            mod.values[inst.val_idx].spv_type = ret_st;
            return;
        }
        uint32_t out = c_v4f;
        if (ret_st != t_v4f32 && inst.explicit_type < mod.types.size()) {
            const auto& t = mod.types[inst.explicit_type];
            out = spv.alloc_id();
            const bool half = t.kind == AirType::Vector && !t.elems.empty() && t.elems[0] < mod.types.size() &&
                              mod.types[t.elems[0]].kind == AirType::Half;
            spv.emit_op(half ? 115 /* OpFConvert */ : 124 /* OpBitcast */, {ret_st, out, c_v4f});
        }
        mod.values[inst.val_idx].spv_id = out;
        mod.values[inst.val_idx].spv_type = ret_st;
    };

    // ---- Structured lowering: plan item execution ---------------------------------------------------
    // Every BlockBegin / LoopBegin becomes a SPIR-V loop (BlockBegin: a single-iteration one, so leaving to
    // its merge node is a break). A branch whose target is not the innermost loop's merge / continue stores
    // a target id in `struct_brk`, breaks the innermost loop, and is re-dispatched after that loop's merge
    // (ids: target block + 1 for forward branches, num_bbs + 1 + header for continues).
    // Exception: a BlockBegin marked `sel` by the plan (the plain join of the if/else that ends it) emits no
    // loop; its merge node becomes that If's OpSelectionMerge, branches to it from the If's arms are plain
    // branches to the merge, and other branches skip it and resolve against the enclosing constructs.
    struct SCtx {
        cfg::Op kind = cfg::Op::BlockBegin;
        uint32_t node = 0;
        uint32_t hdr = 0, merge = 0, cont = 0;
        uint32_t fall = cfg::kNoBlock;
        bool sel = false;  // BlockBegin: selection-merge block; IfBegin: the If whose merge is that block's
        std::vector<uint32_t> pending;
        std::vector<uint32_t> lbls;  // If: {true, false}; Switch: per target
    };
    std::vector<SCtx> sctx;
    uint32_t struct_brk = 0;
    auto struct_brk_var = [&]() -> uint32_t {
        if (struct_brk == 0) {
            struct_brk = spv.alloc_id();
            flat_var_words.push_back((5u << 16) | 59u /* OpVariable */);
            flat_var_words.push_back(spv.type_pointer(kSpvStorageFunction, t_u32));
            flat_var_words.push_back(struct_brk);
            flat_var_words.push_back(kSpvStorageFunction);
            flat_var_words.push_back(spv.const_u32(0));
        }
        return struct_brk;
    };
    auto struct_br_to = [&](auto& self, uint32_t target, bool to_loop, bool flag_set) -> void {
        if (!to_loop && sctx.size() >= 2 && sctx.back().kind == cfg::Op::IfBegin && sctx.back().sel) {
            const SCtx& S = sctx[sctx.size() - 2];
            if (S.node == target) {
                // The plan only marks blocks whose every branch to y is at this level; a re-dispatched break
                // (flag_set) sits in a selection of its own and could not leave it to y.
                if (flag_set && fail_reason.empty()) fail_reason = "Structured CFG: selection merge reached from a dispatch";
                spv.emit_op(249 /* OpBranch */, {S.merge});
                block_terminated = true;
                return;
            }
        }
        SCtx* L = nullptr;
        for (auto it = sctx.rbegin(); it != sctx.rend(); ++it) {
            if (it->sel) continue;
            if (it->kind == cfg::Op::BlockBegin || it->kind == cfg::Op::LoopBegin) {
                L = &*it;
                break;
            }
        }
        if (L == nullptr) {
            if (fail_reason.empty()) fail_reason = "Structured CFG: branch outside every construct";
            spv.emit_op(255 /* OpUnreachable */, {});
            block_terminated = true;
            return;
        }
        const bool direct = to_loop ? (L->kind == cfg::Op::LoopBegin && L->node == target)
                                    : (L->kind == cfg::Op::BlockBegin && L->node == target);
        const bool fall_break = !to_loop && L->kind == cfg::Op::LoopBegin && L->fall == target;
        if (direct || fall_break) {
            if (flag_set) spv.emit_op(62 /* OpStore */, {struct_brk_var(), spv.const_u32(0)});
            spv.emit_op(249 /* OpBranch */, {(direct && to_loop) ? L->cont : L->merge});
        } else {
            const uint32_t id = to_loop ? mod.num_bbs + 1 + target : target + 1;
            if (!flag_set) spv.emit_op(62 /* OpStore */, {struct_brk_var(), spv.const_u32(id)});
            if (std::find(L->pending.begin(), L->pending.end(), id) == L->pending.end()) L->pending.push_back(id);
            spv.emit_op(249 /* OpBranch */, {L->merge});
        }
        block_terminated = true;
        (void)self;
    };
    auto struct_close_loop = [&]() {
        SCtx c = std::move(sctx.back());
        if (!block_terminated) spv.emit_op(249 /* OpBranch */, {c.merge});
        spv.add_label_id(c.cont);
        spv.emit_op(249 /* OpBranch */, {c.hdr});
        sctx.pop_back();
        spv.add_label_id(c.merge);
        block_terminated = false;
        for (uint32_t id : c.pending) {
            uint32_t cur = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, cur, struct_brk_var()});
            uint32_t eq = spv.alloc_id();
            spv.emit_op(170 /* OpIEqual */, {t_bool, eq, cur, spv.const_u32(id)});
            uint32_t hit = spv.alloc_id(), next = spv.alloc_id();
            spv.emit_op(247 /* OpSelectionMerge */, {next, 0});
            spv.emit_op(250 /* OpBranchConditional */, {eq, hit, next});
            spv.add_label_id(hit);
            block_terminated = false;
            if (id > mod.num_bbs) struct_br_to(struct_br_to, id - mod.num_bbs - 1, true, true);
            else struct_br_to(struct_br_to, id - 1, false, true);
            spv.add_label_id(next);
            block_terminated = false;
        }
    };
    auto struct_exec = [&](const cfg::PlanItem& it) {
        using cfg::Op;
        // These read values of block it.a (phi incomings, branch condition / selector) at a point its code
        // dominates; a block of only a terminator emits no instruction that would have set flat_cur_bb.
        if (it.op == Op::StorePhis || it.op == Op::IfBegin || it.op == Op::SwitchBegin) flat_cur_bb = it.a;
        switch (it.op) {
            case Op::Code:
                break;  // expanded into instructions when the emission sequence is built
            case Op::BlockBegin:
                if (it.sel) {
                    SCtx c;
                    c.kind = Op::BlockBegin;
                    c.node = it.a;
                    c.fall = it.a;
                    c.sel = true;
                    c.merge = spv.alloc_id();
                    if (block_terminated) {  // the code below needs a block (unreachable here)
                        spv.add_label_id(spv.alloc_id());
                        block_terminated = false;
                    }
                    sctx.push_back(std::move(c));
                    break;
                }
                [[fallthrough]];
            case Op::LoopBegin: {
                SCtx c;
                c.kind = it.op;
                c.node = it.a;
                c.fall = it.op == Op::LoopBegin ? it.fall : it.a;
                c.hdr = spv.alloc_id();
                c.merge = spv.alloc_id();
                c.cont = spv.alloc_id();
                uint32_t body = spv.alloc_id();
                if (!block_terminated) spv.emit_op(249 /* OpBranch */, {c.hdr});
                spv.add_label_id(c.hdr);
                spv.emit_op(246 /* OpLoopMerge */, {c.merge, c.cont, 0});
                spv.emit_op(249 /* OpBranch */, {body});
                spv.add_label_id(body);
                block_terminated = false;
                sctx.push_back(std::move(c));
                break;
            }
            case Op::BlockEnd:
            case Op::LoopEnd:
                if (sctx.empty() || (sctx.back().kind != Op::BlockBegin && sctx.back().kind != Op::LoopBegin)) {
                    fail_reason = "Structured CFG: unbalanced construct";
                    break;
                }
                if (sctx.back().sel) {
                    if (!block_terminated) spv.emit_op(249 /* OpBranch */, {sctx.back().merge});
                    spv.add_label_id(sctx.back().merge);
                    block_terminated = false;
                    sctx.pop_back();
                    break;
                }
                struct_close_loop();
                break;
            case Op::StorePhis: {
                if (it.b >= struct_phis_of_bb.size()) break;
                std::vector<std::pair<uint32_t, uint32_t>> stores;  // var, value
                for (uint32_t pi : struct_phis_of_bb[it.b]) {
                    const AirInst& phi = mod.insts[pi];
                    if (auto lit = struct_local_phis.find(phi.val_idx); lit != struct_local_phis.end()) {
                        // Phi of local pointers: store this edge's candidate index and access-chain indices.
                        StructLocalPhi& sp = lit->second;
                        size_t ii = 0;
                        while (ii < phi.phi_incoming.size() && phi.phi_incoming[ii].second != it.a) ++ii;
                        if (sp.roots.empty() || struct_spill || ii == phi.phi_incoming.size()) {
                            fail_reason = "Phi of local pointers: unsupported incoming (structured CFG)";
                            break;
                        }
                        const uint32_t v = static_cast<uint32_t>(phi.phi_incoming[ii].first);
                        auto pit = local_paths.find(v);
                        if (pit == local_paths.end() || !local_ptrs.count(v)) {
                            fail_reason = "Phi of local pointers: incoming not lowered before its edge";
                            break;
                        }
                        const LocalPtrRef& lp = local_ptrs[v];
                        if (!sp.shaped) {
                            sp.shaped = true;
                            sp.shape.storage = lp.storage;
                            sp.shape.elem_spv_type = lp.elem_spv_type;
                            sp.shape.elem_air_type = lp.elem_air_type;
                            sp.shape.root_type = pit->second.root_type;
                            sp.shape.idx_types = pit->second.idx_types;
                            if (sp.roots.size() > 1) sp.sel_var = flat_new_var(t_u32);
                            for (uint32_t t : sp.shape.idx_types) {
                                if (t == 0) {
                                    fail_reason = "Phi of local pointers: index of unknown type";
                                    break;
                                }
                                sp.idx_vars.push_back(flat_new_var(t));
                            }
                            if (!fail_reason.empty()) break;
                        } else if (lp.storage != sp.shape.storage || lp.elem_spv_type != sp.shape.elem_spv_type ||
                                   pit->second.root_type != sp.shape.root_type ||
                                   pit->second.idx_types != sp.shape.idx_types) {
                            fail_reason = "Phi of local pointers: operands point into differently typed locals";
                            break;
                        }
                        if (sp.sel_var) stores.emplace_back(sp.sel_var, spv.const_u32(sp.cand_of[ii]));
                        for (size_t j = 0; j < sp.idx_vars.size(); ++j) {
                            stores.emplace_back(sp.idx_vars[j], pit->second.idxs[j]);
                        }
                        continue;
                    }
                    if (phi.val_idx == ~0u || phi.val_idx >= struct_phi_var.size() || struct_phi_var[phi.val_idx] == 0) continue;
                    const uint32_t ty = struct_phi_type[phi.val_idx];
                    uint32_t val = 0;
                    for (const auto& inc : phi.phi_incoming) {
                        if (inc.second != it.a) continue;
                        if (inc.first >= 0 && static_cast<size_t>(inc.first) < mod.values.size()) {
                            val = get_val(get_val, static_cast<uint32_t>(inc.first));
                        }
                        break;
                    }
                    if (val == 0) val = spv.const_undef(ty);
                    stores.emplace_back(struct_phi_var[phi.val_idx], val);
                }
                for (const auto& [var, val] : stores) spv.emit_op(62 /* OpStore */, {var, val});
                break;
            }
            case Op::Br:
                struct_br_to(struct_br_to, it.a, it.to_loop, false);
                break;
            case Op::IfBegin: {
                const int32_t ti = it.a < struct_term_inst.size() ? struct_term_inst[it.a] : -1;
                if (ti < 0 || mod.insts[ti].args.size() < 3) {
                    fail_reason = "Structured CFG: conditional branch missing";
                    break;
                }
                const uint32_t cond = get_val(get_val, mod.insts[ti].args[2]);
                SCtx c;
                c.kind = Op::IfBegin;
                c.node = it.a;
                if (!sctx.empty() && sctx.back().sel && sctx.back().kind == Op::BlockBegin) {
                    c.sel = true;
                    c.merge = sctx.back().merge;
                } else {
                    c.merge = spv.alloc_id();
                }
                c.lbls = {spv.alloc_id(), spv.alloc_id()};
                spv.emit_op(247 /* OpSelectionMerge */, {c.merge, 0});
                spv.emit_op(250 /* OpBranchConditional */, {cond, c.lbls[0], c.lbls[1]});
                block_terminated = true;
                sctx.push_back(std::move(c));
                break;
            }
            case Op::SwitchBegin: {
                const int32_t ti = it.a < struct_term_inst.size() ? struct_term_inst[it.a] : -1;
                if (ti < 0 || mod.insts[ti].args.size() < 2 || it.targets.empty()) {
                    fail_reason = "Structured CFG: switch missing";
                    break;
                }
                const AirInst& sw = mod.insts[ti];
                const uint32_t sel = get_val(get_val, sw.args[0]);
                const uint32_t sel_air_t = mod.values[sw.args[0]].type_id;
                const uint32_t sel_bits = (sel_air_t < mod.types.size()) ? mod.types[sel_air_t].bits : 32;
                SCtx c;
                c.kind = Op::SwitchBegin;
                c.node = it.a;
                c.merge = spv.alloc_id();
                for (size_t k = 0; k < it.targets.size(); ++k) c.lbls.push_back(spv.alloc_id());
                auto lbl_of = [&](uint64_t tgt) {
                    for (size_t k = 0; k < it.targets.size(); ++k) {
                        if (it.targets[k] == tgt) return c.lbls[k];
                    }
                    return c.lbls[0];
                };
                std::vector<uint32_t> ops{sel, c.lbls[0]};
                for (const auto& [cv, tgt] : sw.switch_cases) {
                    if (sel_bits > 32) {
                        ops.push_back(static_cast<uint32_t>(cv));
                        ops.push_back(static_cast<uint32_t>(cv >> 32));
                    } else {
                        const uint64_t mask = sel_bits >= 32 ? 0xFFFFFFFFull : ((1ull << sel_bits) - 1);
                        ops.push_back(static_cast<uint32_t>(cv & mask));
                    }
                    ops.push_back(lbl_of(tgt));
                }
                spv.emit_op(247 /* OpSelectionMerge */, {c.merge, 0});
                spv.emit_op(251 /* OpSwitch */, ops);
                block_terminated = true;
                sctx.push_back(std::move(c));
                break;
            }
            case Op::ArmBegin:
            case Op::CaseBegin: {
                const Op want = it.op == Op::ArmBegin ? Op::IfBegin : Op::SwitchBegin;
                if (sctx.empty() || sctx.back().kind != want || it.a >= sctx.back().lbls.size()) {
                    fail_reason = "Structured CFG: arm outside its construct";
                    break;
                }
                spv.add_label_id(sctx.back().lbls[it.a]);
                block_terminated = false;
                break;
            }
            case Op::ArmEnd:
            case Op::CaseEnd:
                if (block_terminated) break;
                if (it.fall == cfg::kNoBlock) {
                    spv.emit_op(255 /* OpUnreachable */, {});
                    block_terminated = true;
                } else {
                    struct_br_to(struct_br_to, it.fall, false, false);
                }
                break;
            case Op::IfEnd:
            case Op::SwitchEnd: {
                const Op want = it.op == Op::IfEnd ? Op::IfBegin : Op::SwitchBegin;
                if (sctx.empty() || sctx.back().kind != want) {
                    fail_reason = "Structured CFG: unbalanced selection";
                    break;
                }
                if (!block_terminated) spv.emit_op(255 /* OpUnreachable */, {});
                if (sctx.back().sel) {  // the merge label is the enclosing block's, placed by its BlockEnd
                    block_terminated = true;
                    sctx.pop_back();
                    break;
                }
                spv.add_label_id(sctx.back().merge);
                spv.emit_op(255 /* OpUnreachable */, {});  // every arm leaves through a break / return
                block_terminated = true;
                sctx.pop_back();
                break;
            }
            case Op::Unreachable:
                if (!block_terminated) {
                    spv.emit_op(255 /* OpUnreachable */, {});
                    block_terminated = true;
                }
                break;
        }
    };
    // Emission sequence: >= 0 instruction index, < 0 plan item -(k + 1).
    std::vector<int64_t> emit_seq;
    if (struct_cfg) {
        for (size_t k = 0; k < struct_plan.size(); ++k) {
            const auto& it = struct_plan[k];
            if (it.op == cfg::Op::Code) {
                if (it.a < struct_block_insts.size()) {
                    for (uint32_t ii : struct_block_insts[it.a]) emit_seq.push_back(ii);
                }
            } else {
                emit_seq.push_back(-static_cast<int64_t>(k) - 1);
            }
        }
    } else {
        emit_seq.resize(mod.insts.size());
        for (size_t ii = 0; ii < mod.insts.size(); ++ii) emit_seq[ii] = static_cast<int64_t>(ii);
    }
    // Grid clip position: after the leading uniform chain members of the entry block. The structured plan may open
    // constructs before the entry block's code: BlockBegin of a selection join (emits nothing) or of a breakable
    // construct (a loop-once wrapper: OpBranch to a header with OpLoopMerge, 145 of 825 corpus compute shaders in
    // v41, among them the hot ones of log 194215). The chain members are moved in front of those BlockBegins: they
    // are pure loads / address math of the entry block that read only kernel arguments, so their ids dominate the
    // whole function either way, and a clip inside the loop-once body would leave the chain inside a loop for NIR.
    // The clip stays in the entry block's code; struct_cfg passes phi values through variables (StorePhis), and the
    // flat path has no plan items, so OpPhi predecessors are unchanged.
    size_t clip_seq_pos = 0;
    if (grid_clip_cond != 0) {
        size_t lead = 0;  // leading BlockBegin plan items
        while (lead < emit_seq.size() && emit_seq[lead] < 0 &&
               struct_plan[static_cast<size_t>(-(emit_seq[lead] + 1))].op == cfg::Op::BlockBegin) {
            ++lead;
        }
        size_t k = lead;
        for (; k < emit_seq.size(); ++k) {
            const int64_t e = emit_seq[k];
            if (e < 0) break;
            if (static_cast<uint64_t>(e) >= mod.entry_uniform_prefix || mod.insts[static_cast<size_t>(e)].bb_idx != 0) break;
        }
        if (k > lead && k < emit_seq.size()) {
            // [lead plan items][chain run][rest] -> [chain run][lead plan items][rest], clip right after the run.
            std::rotate(emit_seq.begin(), emit_seq.begin() + static_cast<std::ptrdiff_t>(lead),
                        emit_seq.begin() + static_cast<std::ptrdiff_t>(k));
            clip_seq_pos = k - lead;
        }
        // How many chain members run before the clip (0 = clip at the top, as before v41).
        size_t before = 0;
        for (size_t j = 0; j < clip_seq_pos; ++j) before += emit_seq[j] >= 0 ? 1 : 0;
        // What stopped the walk: a plan item (its op) or an instruction (index, block).
        long stop_op = -1, stop_inst = -1, stop_bb = -1;
        if (k < emit_seq.size()) {
            if (emit_seq[k] < 0) {
                stop_op = static_cast<long>(struct_plan[static_cast<size_t>(-(emit_seq[k] + 1))].op);
            } else {
                stop_inst = static_cast<long>(emit_seq[k]);
                stop_bb = static_cast<long>(mod.insts[static_cast<size_t>(emit_seq[k])].bb_idx);
            }
        }
        size_t lead_loop = 0;  // non-selection BlockBegins among them (v41 kept the clip on top for these)
        for (size_t j = 0; clip_seq_pos > 0 && j < lead; ++j) {
            lead_loop += struct_plan[static_cast<size_t>(-(emit_seq[clip_seq_pos + j] + 1))].sel ? 0 : 1;
        }
        CYP_LOGD("AIR2SPV",
                 "%s: grid clip after %zu of %u uniform chain members, moved past %zu leading plan items (%zu loop-once) "
                 "(stop: plan op %ld, inst %ld bb %ld)",
                 fn.name.c_str(), before, mod.entry_uniform_prefix, clip_seq_pos > 0 ? lead : size_t{0}, lead_loop,
                 stop_op, stop_inst, stop_bb);
    }

    for (size_t seq_i = 0; seq_i < emit_seq.size(); ++seq_i) {
        const int64_t seq_entry = emit_seq[seq_i];
        if (seq_i == clip_seq_pos) emit_grid_clip();
        if (seq_entry < 0) {
            if (!fail_reason.empty()) break;
            struct_exec(struct_plan[static_cast<size_t>(-(seq_entry + 1))]);
            continue;
        }
        const auto& inst = mod.insts[static_cast<size_t>(seq_entry)];
        if (struct_cfg) {
            cur_bb = inst.bb_idx;
            flat_cur_bb = cur_bb;  // spill reads (struct_spill) compare against the block being emitted
        } else if (inst.bb_idx != cur_bb) {
            if (inst.bb_idx < bb_labels.size()) {
                if (flat_cfg) {
                    if (!block_terminated) flat_leave_block(spv.const_u32(kFlatExit));
                    cur_bb = inst.bb_idx;
                    flat_cur_bb = cur_bb;
                    ++flat_epoch;
                    flat_begin_block(cur_bb);
                } else {
                    if (!block_terminated) {
                        spv.emit_op(249 /* OpBranch */, {bb_labels[inst.bb_idx]});
                    }
                    spv.add_label_id(bb_labels[inst.bb_idx]);
                    cur_bb = inst.bb_idx;
                }
                block_terminated = false;
            }
        }
        if (!fail_reason.empty()) break;
        if (!flat_err.empty()) {
            fail_reason = flat_err;
            break;
        }
        if ((flat_cfg || struct_spill) && inst.rec_code != 16 /* PHI */ && inst.rec_code != 11 /* BR */ &&
            inst.rec_code != 12 /* SWITCH */) {
            for (uint32_t a : inst.args) {
                if (a < mod.values.size()) refresh_local_ptr(refresh_local_ptr, a, 0);
            }
        }

        uint32_t rc = inst.rec_code;
        if (inst.val_idx != ~0u && inst.val_idx >= mod.values.size()) {
            fail_reason = "Out-of-range inst val_idx";
            break;
        }
        bool args_ok = true;
        if (rc == 11 /* BR */) {
            if (inst.args.size() >= 3 && inst.args[2] >= mod.values.size()) args_ok = false;
        } else if (rc == 12 /* SWITCH */) {
            if (!inst.args.empty() && inst.args[0] >= mod.values.size()) args_ok = false;
        } else {
            for (uint32_t av : inst.args) {
                if (av >= mod.values.size()) { args_ok = false; break; }
            }
            if (rc == 34 /* CALL */ && inst.callee_val_idx >= mod.values.size()) args_ok = false;
        }
        if (!args_ok) {
            fail_reason = "Forward or out-of-range value reference (rc=" + std::to_string(rc) + ")";
            break;
        }
        if (!multi_ptrs.empty()) {
            // Pointers that select between locals are understood by GEP, LOAD, STORE and pointer BITCAST only.
            const bool multi_ok = rc == 43 /* GEP */ || rc == 20 /* LOAD */ || rc == 24 || rc == 44 /* STORE */ ||
                                  rc == 16 /* PHI */ || (rc == 3 /* CAST */ && inst.op_kind == 11 /* BITCAST */);
            for (size_t ai = 0; ai < inst.args.size() && !multi_ok; ++ai) {
                // STORE: only the pointer operand may be one (storing the pointer itself is unsupported).
                if (multi_ptrs.count(inst.args[ai])) {
                    fail_reason = "Unsupported use of a phi/select of local pointers (rc=" + std::to_string(rc) + ")";
                    break;
                }
            }
            if ((rc == 24 || rc == 44) && inst.args.size() >= 2 && multi_ptrs.count(inst.args[0]) &&
                multi_ptrs.count(inst.args[1])) {
                fail_reason = "Store of a phi/select of local pointers";
            }
            if (!fail_reason.empty()) break;
        }
        switch (rc) {
            case 19: /* ALLOCA */
                break;

            case 43: /* GEP */ {
                if (inst.args.empty()) break;
                uint32_t base_vi = inst.args[0];
                if (local_ptrs.count(base_vi) || multi_ptrs.count(base_vi)) {
                    emit_local_gep(inst);
                } else {
                    // PhysicalStorageBuffer u64 pointer arithmetic!
                    auto has_guarded_ptr = [&](uint32_t vid) -> bool {
                        if (vid >= mod.values.size()) return false;
                        const auto& bv = mod.values[vid];
                        if (bv.guarded_spv_id == 0) return false;
                        if ((flat_cfg || struct_spill) && vid < flat_escapes.size() && flat_escapes[vid] &&
                            flat_def_bb[vid] != flat_cur_bb) {
                            return false;
                        }
                        return true;
                    };
                    const bool base_has_guard = has_guarded_ptr(base_vi);
                    uint32_t addr = base_has_guard ? mod.values[base_vi].guarded_spv_id : get_val(get_val, base_vi);
                    uint32_t cur_air_t = inst.explicit_type;
                    int64_t const_delta = 0;
                    // Runtime indices with their element strides, emitted after the walk (u64 sum + full guard, or
                    // a masked u32 word index off the guarded root).
                    std::vector<std::pair<uint32_t, uint64_t>> dyn_terms;
                    for (size_t k = 1; k < inst.args.size(); ++k) {
                        uint32_t idx_vid = inst.args[k];
                        const auto& idx_av = mod.values[idx_vid];
                        const bool is_const_idx =
                            (idx_av.kind == AirValue::Const && idx_av.ce_rec_code == 0 && !idx_av.is_undef);
                        if (k == 1) {
                            uint64_t stride = air_type_byte_size(mod, cur_air_t);
                            if (is_const_idx) {
                                const_delta += idx_av.i_val * static_cast<int64_t>(stride);
                            } else {
                                dyn_terms.emplace_back(idx_vid, stride);
                            }
                        } else if (cur_air_t < mod.types.size()) {
                            const auto& ct = mod.types[cur_air_t];
                            if (ct.kind == AirType::Struct) {
                                uint32_t fidx = static_cast<uint32_t>(idx_av.u_val);
                                uint64_t foff = air_struct_field_offset(mod, cur_air_t, fidx);
                                const_delta += static_cast<int64_t>(foff);
                                cur_air_t = (fidx < ct.elems.size()) ? ct.elems[fidx] : 0;
                            } else if (ct.kind == AirType::Array || ct.kind == AirType::Vector) {
                                uint32_t et = ct.elems.empty() ? 0 : ct.elems[0];
                                uint64_t stride = air_type_byte_size(mod, et);
                                if (is_const_idx) {
                                    const_delta += idx_av.i_val * static_cast<int64_t>(stride);
                                } else {
                                    dyn_terms.emplace_back(idx_vid, stride);
                                }
                                cur_air_t = et;
                            }
                        }
                    }
                    const bool has_dynamic = !dyn_terms.empty();
                    struct {
                        uint32_t guarded_off, guarded_root, guarded_dyn, guard_mask;
                        bool dyn_signed;
                        uint32_t dyn_base;
                    } const bv{mod.values[base_vi].guarded_off,        mod.values[base_vi].guarded_root,
                               mod.values[base_vi].guarded_dyn,        mod.values[base_vi].guard_mask,
                               mod.values[base_vi].guarded_dyn_signed, mod.values[base_vi].guarded_dyn_base};
                    // Root-relative dynamic path: guarded base with a known root mask, every runtime index a 32/64-bit
                    // integer times a stride that is a whole number of words, and a non-negative constant part.
                    // Constant addends of an index (i + 1, (i << 2) | 3) move into the constant part, so arr[i] and
                    // arr[i + 1] share one masked word index and their loads can be merged (ldg.4).
                    // The 32-bit word sum equals the true offset mod 2^32 either way, so the split is exact for
                    // a zext'ed (uint) index too; through a sext the remaining value decides signedness.
                    int64_t const_total_delta = const_delta;
                    struct PeeledTerm {
                        uint32_t vid;
                        uint64_t stride;
                        bool nonneg;  // known non-negative regardless of is_nonneg(vid) (peeled through a zext)
                    };
                    std::vector<PeeledTerm> peeled_terms;
                    for (const auto& [idx_vid0, stride0] : dyn_terms) peeled_terms.push_back({idx_vid0, stride0, false});
                    auto const_val = [&](uint32_t c, int64_t& out) {
                        const AirValue& cv = mod.values[c];
                        if (cv.kind != AirValue::Const || cv.ce_rec_code != 0 || !cv.elems.empty() || cv.is_undef)
                            return false;
                        out = cv.i_val;
                        return true;
                    };
                    for (auto& pt : peeled_terms) {
                        uint32_t& idx_vid = pt.vid;
                        const uint64_t stride = pt.stride;
                        for (int peel = 0; peel < 6; ++peel) {
                            const AirInst* di = def_of(idx_vid);
                            if (di != nullptr && di->rec_code == 3 /* CAST */ && (di->op_kind == 1 || di->op_kind == 2) &&
                                !di->args.empty()) {
                                // zext / sext of an i32 add/or: step into it.
                                const uint32_t src = di->args[0];
                                const uint32_t st = mod.values[src].type_id;
                                const AirInst* si = def_of(src);
                                if (st >= mod.types.size() || mod.types[st].kind != AirType::Int || mod.types[st].bits != 32 ||
                                    si == nullptr || si->rec_code != 2 || (si->op_kind != 0 && si->op_kind != 11)) {
                                    break;
                                }
                                if (di->op_kind == 1) pt.nonneg = true;
                                idx_vid = src;
                                continue;
                            }
                            if (di == nullptr || di->rec_code != 2 /* BINOP */ || di->args.size() < 2) break;
                            int64_t c = 0;
                            uint32_t rest = ~0u;
                            if (di->op_kind == 0 /* add */) {
                                if (const_val(di->args[1], c)) rest = di->args[0];
                                else if (const_val(di->args[0], c)) rest = di->args[1];
                            } else if (di->op_kind == 11 /* or */ && const_val(di->args[1], c) && c >= 0) {
                                // (x << k) | c with c < 2^k: the or is an add.
                                const AirInst* si = def_of(di->args[0]);
                                int64_t k = 0;
                                if (si != nullptr && si->rec_code == 2 && si->op_kind == 7 /* shl */ &&
                                    si->args.size() >= 2 && const_val(si->args[1], k) && k > 0 && k < 31 &&
                                    c < (int64_t{1} << k)) {
                                    rest = di->args[0];
                                }
                            }
                            if (rest == ~0u || c <= 0) break;
                            const int64_t add = c * static_cast<int64_t>(stride);
                            if (const_total_delta + add > static_cast<int64_t>(kMaxGuardedOffsetDyn)) break;
                            const_total_delta += add;
                            idx_vid = rest;
                        }
                    }
                    const int64_t total_const = static_cast<int64_t>(bv.guarded_off) + const_total_delta;
                    bool dyn_ok = has_dynamic && base_has_guard && bv.guard_mask != 0 && bv.guarded_root != 0 &&
                                  const_delta >= 0 && total_const <= static_cast<int64_t>(kMaxGuardedOffsetDyn);
                    // The word offset is unsigned (root-relative loads: Turnip zero-extends their 32-bit offset) when
                    // every index is provably non-negative; otherwise it is sign-extended into a 64-bit base.
                    bool dyn_signed = bv.dyn_signed;
                    for (const auto& [idx_vid, stride, known_nonneg] : peeled_terms) {
                        if (!dyn_ok) break;
                        const uint32_t itid = mod.values[idx_vid].type_id;
                        const bool int_ok = itid < mod.types.size() && mod.types[itid].kind == AirType::Int &&
                                            (mod.types[itid].bits == 32 || mod.types[itid].bits == 64);
                        dyn_ok = int_ok && stride != 0 && (stride % 4) == 0 && stride / 4 <= 0x7FFFFFFFull;
                        if (dyn_ok && !known_nonneg && !is_nonneg(idx_vid)) dyn_signed = true;
                    }
                    if (dyn_ok) {
                        uint32_t words = bv.guarded_dyn;  // 0 = none yet
                        for (const auto& [idx_vid, stride, known_nonneg] : peeled_terms) {
                            const uint32_t itid = mod.values[idx_vid].type_id;
                            const uint32_t iv = get_val(get_val, idx_vid);
                            uint32_t iv32 = iv;  // AIR i32 maps to t_u32
                            if (mod.types[itid].bits == 64) {
                                iv32 = spv.alloc_id();
                                spv.emit_op(113 /* OpUConvert */, {t_u32, iv32, iv});  // low word
                            }
                            uint32_t term = iv32;
                            if (stride != 4) {
                                term = spv.alloc_id();
                                spv.emit_op(132 /* OpIMul */,
                                            {t_u32, term, iv32, spv.const_u32(static_cast<uint32_t>(stride / 4))});
                            }
                            if (words == 0) {
                                words = term;
                            } else {
                                const uint32_t s = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */, {t_u32, s, words, term});
                                words = s;
                            }
                        }
                        // Redirected root (mask kDynNullWordMask): masked is a small non-negative index either way.
                        const uint32_t masked = spv.alloc_id();
                        spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, masked, words, bv.guard_mask});
                        // Generic consumers (stores, atomics, pointer casts) get root + 4 * masked + const as a u64.
                        const uint32_t sh = spv.alloc_id();
                        spv.emit_op(196 /* OpShiftLeftLogical */, {t_u32, sh, masked, spv.const_u32(2)});
                        uint32_t a64 = 0;
                        uint32_t dyn_base = 0;
                        if (!dyn_signed) {
                            uint32_t off32 = sh;
                            if (total_const != 0) {
                                off32 = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */,
                                            {t_u32, off32, sh, spv.const_u32(static_cast<uint32_t>(total_const))});
                            }
                            const uint32_t off64 = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {t_u64, off64, off32});
                            a64 = spv.alloc_id();
                            spv.emit_op(128 /* OpIAdd */, {t_u64, a64, bv.guarded_root, off64});
                        } else {
                            // root + sext64(4 * words): the base loads index with constant word offsets.
                            const uint32_t off64 = spv.alloc_id();
                            spv.emit_op(114 /* OpSConvert */, {t_u64, off64, sh});
                            dyn_base = spv.alloc_id();
                            spv.emit_op(128 /* OpIAdd */, {t_u64, dyn_base, bv.guarded_root, off64});
                            a64 = dyn_base;
                            if (total_const != 0) {
                                a64 = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */,
                                            {t_u64, a64, dyn_base, spv.const_u64(static_cast<uint64_t>(total_const))});
                            }
                        }
                        const uint32_t root = bv.guarded_root;
                        const uint32_t mask = bv.guard_mask;
                        auto& dst_v = mod.values[inst.val_idx];
                        dst_v.spv_id = a64;
                        dst_v.guarded_spv_id = a64;
                        dst_v.guarded_off = static_cast<uint32_t>(total_const);
                        dst_v.guarded_root = root;
                        dst_v.guarded_dyn = masked;
                        dst_v.guarded_dyn_signed = dyn_signed;
                        dst_v.guarded_dyn_base = dyn_base;
                        dst_v.guard_mask = mask;
                        dst_v.spv_type = t_u64;
                        dst_v.is_physical_ptr = true;
                        break;
                    }
                    // Generic path: the index values as written (peeled constant addends are not used here).
                    for (const auto& [idx_vid, stride] : dyn_terms) {
                        uint32_t iv64 = ensure_u64(get_val(get_val, idx_vid), mod.values[idx_vid].type_id);
                        uint32_t mul_id = spv.alloc_id();
                        spv.emit_op(132 /* OpIMul */, {t_u64, mul_id, iv64, spv.const_u64(stride)});
                        uint32_t nxt = spv.alloc_id();
                        spv.emit_op(128 /* OpIAdd */, {t_u64, nxt, addr, mul_id});
                        addr = nxt;
                    }
                    if (const_delta != 0) {
                        uint32_t nxt = spv.alloc_id();
                        spv.emit_op(128 /* OpIAdd */, {t_u64, nxt, addr, spv.const_u64(static_cast<uint64_t>(const_delta))});
                        addr = nxt;
                    }
                    auto& dst_v = mod.values[inst.val_idx];
                    const uint32_t const_limit = bv.guarded_dyn != 0 ? kMaxGuardedOffsetDyn : kMaxGuardedOffset;
                    if (!has_dynamic && base_has_guard && const_delta >= 0 &&
                        static_cast<uint64_t>(bv.guarded_off) + static_cast<uint64_t>(const_delta) <= const_limit) {
                        dst_v.spv_id = addr;
                        dst_v.guarded_spv_id = addr;
                        dst_v.guarded_off = bv.guarded_off + static_cast<uint32_t>(const_delta);
                        dst_v.guarded_root = bv.guarded_root;
                        dst_v.guarded_dyn = bv.guarded_dyn;
                        dst_v.guarded_dyn_signed = bv.dyn_signed;
                        dst_v.guarded_dyn_base = bv.dyn_base;
                        dst_v.guard_mask = bv.guard_mask;
                    } else {
                        dst_v.guarded_dyn_signed = false;
                        dst_v.guarded_dyn_base = 0;
                        uint32_t gaddr = guard_addr(addr, &dst_v.guard_mask);
                        dst_v.spv_id = gaddr;
                        dst_v.guarded_spv_id = gaddr;
                        dst_v.guarded_off = 0;
                        dst_v.guarded_root = gaddr;
                        dst_v.guarded_dyn = 0;
                    }
                    dst_v.spv_type = t_u64;
                    dst_v.is_physical_ptr = true;
                }
                break;
            }

            case 20: /* LOAD */ {
                if (inst.args.empty()) break;
                uint32_t pvi = inst.args[0];
                uint32_t res_t = map_type(map_type, inst.explicit_type);
                uint32_t out_id = spv.alloc_id();
                if (auto mit = multi_ptrs.find(pvi); mit != multi_ptrs.end()) {
                    // Load every candidate and keep the selected one.
                    const MultiLocalPtr& m = mit->second;
                    const uint32_t et = multi_elem(m);
                    const uint32_t eb = spv.numeric_type_bits(et);
                    if ((et != res_t && (eb == 0 || eb != spv.numeric_type_bits(res_t))) ||
                        (m.roots.size() > 1 && eb == 0)) {
                        fail_reason = "Load type through a phi/select of local pointers";
                        break;
                    }
                    const std::vector<uint32_t> chains = multi_chains(m);
                    uint32_t v = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {et, v, chains[0]});
                    for (size_t c = 1; c < chains.size(); ++c) {
                        const uint32_t lc = spv.alloc_id();
                        spv.emit_op(61 /* OpLoad */, {et, lc, chains[c]});
                        const uint32_t eq = multi_is(m, c);
                        const uint32_t nv = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {et, nv, eq, lc, v});
                        v = nv;
                    }
                    if (et == res_t) {
                        out_id = v;
                    } else {
                        spv.emit_op(124 /* OpBitcast */, {res_t, out_id, v});
                    }
                    mod.values[inst.val_idx].spv_id = out_id;
                    mod.values[inst.val_idx].spv_type = res_t;
                    break;
                }
                if (local_ptrs.count(pvi)) {
                    uint32_t et = local_ptrs[pvi].elem_spv_type;
                    if (et != 0 && et != res_t && spv.numeric_type_bits(res_t) != 0 &&
                        spv.numeric_type_bits(et) != spv.numeric_type_bits(res_t)) {
                        // Scalar load from an aggregate / wider-vector base address = its first element.
                        auto [leaf_ptr, leaf_t] = first_leaf_ptr(local_ptrs[pvi], spv.numeric_type_bits(res_t));
                        if (leaf_t == res_t || spv.numeric_type_bits(leaf_t) == spv.numeric_type_bits(res_t)) {
                            uint32_t raw = spv.alloc_id();
                            spv.emit_op(61 /* OpLoad */, {leaf_t, raw, leaf_ptr});
                            if (leaf_t == res_t) {
                                out_id = raw;
                            } else {
                                spv.emit_op(124 /* OpBitcast */, {res_t, out_id, raw});
                            }
                            mod.values[inst.val_idx].spv_id = out_id;
                            mod.values[inst.val_idx].spv_type = res_t;
                            break;
                        }
                    }
                    if (et != 0 && et != res_t) {
                        // Type-punned load (e.g. i32 from a float array element): load + bitcast.
                        auto same_width = [&](uint32_t x, uint32_t y) {
                            auto norm = [&](uint32_t t) -> uint32_t {
                                if (t == t_f32 || t == t_i32) return t_u32;
                                for (uint32_t n = 2; n <= 4; ++n) {
                                    if (t == spv.type_vector(t_f32, n)) return spv.type_vector(t_u32, n);
                                }
                                return t;
                            };
                            return norm(x) == norm(y);
                        };
                        if (!same_width(et, res_t)) {
                            fail_reason = "Mismatched local load type";
                            break;
                        }
                        uint32_t raw = spv.alloc_id();
                        spv.emit_op(61 /* OpLoad */, {et, raw, local_ptrs[pvi].spv_ptr});
                        spv.emit_op(124 /* OpBitcast */, {res_t, out_id, raw});
                    } else {
                        spv.emit_op(61 /* OpLoad */, {res_t, out_id, local_ptrs[pvi].spv_ptr});
                    }
                } else {
                    uint64_t align = std::min<uint64_t>(16, air_type_byte_size(mod, inst.explicit_type));
                    const bool ptr_preguarded =
                        pvi < mod.values.size() && mod.values[pvi].guarded_spv_id != 0 &&
                        !((flat_cfg || struct_spill) && pvi < flat_escapes.size() && flat_escapes[pvi] &&
                          flat_def_bb[pvi] != flat_cur_bb);
                    // A signed dynamic offset is already folded into guarded_dyn_base (64-bit), the load indexes
                    // it with constant words only.
                    uint32_t root_id = 0;
                    const bool ro = is_constant_ptr(pvi);  // read-only Block access (see ro_block_ptr_type)
                    if (ptr_preguarded) {
                        const AirValue& pv = mod.values[pvi];  // emit_root_load does not touch mod.values
                        root_id = pv.guarded_dyn_signed
                                      ? emit_root_load(inst.explicit_type, res_t, pv.guarded_dyn_base, pv.guarded_off, 0,
                                                       ro)
                                      : emit_root_load(inst.explicit_type, res_t, pv.guarded_root, pv.guarded_off,
                                                       pv.guarded_dyn, ro);
                    }
                    if (root_id != 0) {
                        out_id = root_id;
                    } else if (ptr_preguarded) {
                        out_id = emit_phys_load(res_t, align, mod.values[pvi].guarded_spv_id, true, ro);
                    } else {
                        out_id = emit_phys_load(res_t, align, get_val(get_val, pvi), false, ro);
                    }
                    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Pointer) {
                        mod.values[inst.val_idx].is_physical_ptr = true;
                        mod.values[inst.val_idx].guarded_spv_id =
                            guard_addr(out_id, &mod.values[inst.val_idx].guard_mask);
                        mod.values[inst.val_idx].guarded_off = 0;
                        mod.values[inst.val_idx].guarded_dyn = 0;
                        mod.values[inst.val_idx].guarded_dyn_signed = false;
                        mod.values[inst.val_idx].guarded_dyn_base = 0;
                        mod.values[inst.val_idx].guarded_root = mod.values[inst.val_idx].guarded_spv_id;
                    }
                }
                mod.values[inst.val_idx].spv_id = out_id;
                mod.values[inst.val_idx].spv_type = res_t;
                break;
            }

            case 24:
            case 44: /* STORE */ {
                if (inst.args.size() < 2) break;
                uint32_t pvi = inst.args[0];
                uint32_t vvi = inst.args[1];
                // LLVM 15 STORE arg ordering: check whether args[0] is value & args[1] is pointer
                if (!local_ptrs.count(pvi) && !multi_ptrs.count(pvi) && !mod.values[pvi].is_physical_ptr &&
                    (local_ptrs.count(vvi) || multi_ptrs.count(vvi) || mod.values[vvi].is_physical_ptr)) {
                    std::swap(pvi, vvi);
                }
                if (multi_ptrs.count(vvi)) {
                    fail_reason = "Store of a phi/select of local pointers";
                    break;
                }
                uint32_t val_id = get_val(get_val, vvi);
                if (auto mit = multi_ptrs.find(pvi); mit != multi_ptrs.end()) {
                    // Store to the selected candidate; the others get their own value back (Function/Private
                    // memory is per invocation, so the rewrite is invisible).
                    const MultiLocalPtr& m = mit->second;
                    const uint32_t et = multi_elem(m);
                    const uint32_t val_spv_t = mod.values[vvi].spv_type ? mod.values[vvi].spv_type
                                                                         : map_type(map_type, mod.values[vvi].type_id);
                    const uint32_t eb = spv.numeric_type_bits(et);
                    if ((et != val_spv_t && (eb == 0 || eb != spv.numeric_type_bits(val_spv_t))) ||
                        (m.roots.size() > 1 && (eb == 0 || m.storage == kSpvStorageWorkgroup))) {
                        fail_reason = "Store type/storage through a phi/select of local pointers";
                        break;
                    }
                    if (et != val_spv_t) {
                        const uint32_t bc = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {et, bc, val_id});
                        val_id = bc;
                    }
                    const std::vector<uint32_t> chains = multi_chains(m);
                    if (chains.size() == 1) {
                        spv.emit_op(62 /* OpStore */, {chains[0], val_id});
                        break;
                    }
                    for (size_t c = 0; c < chains.size(); ++c) {
                        const uint32_t old = spv.alloc_id();
                        spv.emit_op(61 /* OpLoad */, {et, old, chains[c]});
                        const uint32_t eq = multi_is(m, c);
                        const uint32_t nv = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {et, nv, eq, val_id, old});
                        spv.emit_op(62 /* OpStore */, {chains[c], nv});
                    }
                    break;
                }
                if (local_ptrs.count(pvi)) {
                    uint32_t dst_et = local_ptrs[pvi].elem_spv_type;
                    uint32_t val_spv_t = mod.values[vvi].spv_type ? mod.values[vvi].spv_type : map_type(map_type, mod.values[vvi].type_id);
                    if (dst_et != 0 && val_spv_t != dst_et) {
                        // Type-punned store into a local (e.g. uint4 into a float4 array element, half2 into
                        // a uint): bitcast between scalar/vector types of the same total width.
                        uint32_t dst_ptr = local_ptrs[pvi].spv_ptr;
                        const uint32_t val_bits = spv.numeric_type_bits(val_spv_t);
                        if (spv.numeric_type_bits(dst_et) != val_bits && val_bits != 0) {
                            auto [leaf_ptr, leaf_t] = first_leaf_ptr(local_ptrs[pvi], val_bits);
                            dst_ptr = leaf_ptr;
                            dst_et = leaf_t;
                        }
                        const uint32_t db = spv.numeric_type_bits(dst_et), vb = spv.numeric_type_bits(val_spv_t);
                        if (dst_et == val_spv_t) {
                            spv.emit_op(62 /* OpStore */, {dst_ptr, val_id});
                        } else if (db != 0 && db == vb) {
                            uint32_t bc = spv.alloc_id();
                            spv.emit_op(124 /* OpBitcast */, {dst_et, bc, val_id});
                            spv.emit_op(62 /* OpStore */, {dst_ptr, bc});
                        } else {
                            fail_reason = "Mismatched local alloca OpStore type (dst " + std::to_string(db) + " bits, value " +
                                          std::to_string(vb) + " bits)";
                        }
                    } else {
                        spv.emit_op(62 /* OpStore */, {local_ptrs[pvi].spv_ptr, val_id});
                    }
                } else {
                    uint32_t val_spv_t = map_type(map_type, mod.values[vvi].type_id);
                    uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, val_spv_t);
                    uint32_t ptr_id = spv.alloc_id();
                    spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, store_addr(get_val(get_val, pvi))});
                    uint64_t align = std::min<uint64_t>(16, air_type_byte_size(mod, mod.values[vvi].type_id));
                    spv.emit_op(62 /* OpStore */, {ptr_id, val_id, 0x2, static_cast<uint32_t>(std::max<uint64_t>(1, align))});
                }
                break;
            }

            case 2: /* BINOP */ {
                if (inst.args.size() < 2) break;
                uint32_t a = get_val(get_val, inst.args[0]);
                uint32_t b = get_val(get_val, inst.args[1]);
                uint32_t a_spv = mod.values[inst.args[0]].spv_type ? mod.values[inst.args[0]].spv_type : map_type(map_type, mod.values[inst.args[0]].type_id);
                uint32_t b_spv = mod.values[inst.args[1]].spv_type ? mod.values[inst.args[1]].spv_type : map_type(map_type, mod.values[inst.args[1]].type_id);
                auto is_bool_spv = [&](uint32_t sid) {
                    return sid == t_bool || sid == spv.type_vector(t_bool, 2) ||
                           sid == spv.type_vector(t_bool, 3) || sid == spv.type_vector(t_bool, 4);
                };
                if (is_bool_spv(a_spv) || is_bool_spv(b_spv)) {
                    uint32_t bool_rt = is_bool_spv(a_spv) ? a_spv : b_spv;
                    uint16_t lop = (inst.op_kind == 10) ? 167 /* OpLogicalAnd */
                                   : (inst.op_kind == 11 ? 166 /* OpLogicalOr */
                                                         : 165 /* OpLogicalNotEqual */);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(lop, {bool_rt, res, a, b});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = bool_rt;
                    break;
                }
                uint32_t rt = map_type(map_type, inst.explicit_type);
                bool is_fp = inst.explicit_type < mod.types.size() &&
                             (mod.types[inst.explicit_type].kind == AirType::Float ||
                              mod.types[inst.explicit_type].kind == AirType::Half ||
                              (mod.types[inst.explicit_type].kind == AirType::Vector &&
                               !mod.types[inst.explicit_type].elems.empty() &&
                               (mod.types[mod.types[inst.explicit_type].elems[0]].kind == AirType::Float ||
                                mod.types[mod.types[inst.explicit_type].elems[0]].kind == AirType::Half)));
                if (!is_fp) {
                    if (a_spv != rt) {
                        uint32_t conv = spv.alloc_id();
                        spv.emit_op(113 /* OpUConvert */, {rt, conv, a});
                        a = conv;
                    }
                    if (b_spv != rt) {
                        uint32_t conv = spv.alloc_id();
                        spv.emit_op(113 /* OpUConvert */, {rt, conv, b});
                        b = conv;
                    }
                }
                uint16_t spv_op = 0;
                // LLVM BINOP codes: 0=ADD, 1=SUB, 2=MUL, 3=UDIV, 4=SDIV, 5=UREM, 6=SREM, 7=SHL, 8=LSHR, 9=ASHR, 10=AND, 11=OR, 12=XOR
                switch (inst.op_kind) {
                    case 0: spv_op = is_fp ? 129 /* OpFAdd */ : 128 /* OpIAdd */; break;
                    case 1: spv_op = is_fp ? 131 /* OpFSub */ : 130 /* OpISub */; break;
                    case 2: spv_op = is_fp ? 133 /* OpFMul */ : 132 /* OpIMul */; break;
                    case 3: spv_op = is_fp ? 136 /* OpFDiv */ : 134 /* OpUDiv */; break;
                    case 4: spv_op = is_fp ? 136 /* OpFDiv */ : 135 /* OpSDiv */; break;
                    case 5: spv_op = is_fp ? 140 /* OpFRem */ : 137 /* OpUMod */; break;
                    case 6: spv_op = is_fp ? 140 /* OpFRem */ : 138 /* OpSRem */; break;
                    case 7: spv_op = 196 /* OpShiftLeftLogical */; break;
                    case 8: spv_op = 194 /* OpShiftRightLogical */; break;
                    case 9: spv_op = 195 /* OpShiftRightArithmetic */; break;
                    case 10: spv_op = 199 /* OpBitwiseAnd */; break;
                    case 11: spv_op = 197 /* OpBitwiseOr */; break;
                    case 12: spv_op = 198 /* OpBitwiseXor */; break;
                    default: fail_reason = "Unsupported BINOP " + std::to_string(inst.op_kind); break;
                }
                if (spv_op) {
                    if (inst.op_kind >= 7 && inst.op_kind <= 12 && is_fp) {
                        // LLVM can apply bitwise ops (or/and/xor) to float bit patterns; bitcast via matching int type.
                        uint32_t int_rt = t_u32;
                        if (inst.explicit_type < mod.types.size()) {
                            const auto& at = mod.types[inst.explicit_type];
                            if (at.kind == AirType::Half) int_rt = spv.type_int(16, 0);
                            else if (at.kind == AirType::Vector) {
                                uint32_t eb = (!at.elems.empty() && at.elems[0] < mod.types.size() &&
                                               mod.types[at.elems[0]].kind == AirType::Half) ? 16u : 32u;
                                int_rt = spv.type_vector(spv.type_int(eb, 0), std::max(2u, at.count));
                            }
                        }
                        uint32_t ia = spv.alloc_id(), ib = spv.alloc_id(), ires = spv.alloc_id(), res = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {int_rt, ia, a});
                        spv.emit_op(124 /* OpBitcast */, {int_rt, ib, b});
                        spv.emit_op(spv_op, {int_rt, ires, ia, ib});
                        spv.emit_op(124 /* OpBitcast */, {rt, res, ires});
                        mod.values[inst.val_idx].spv_id = res;
                        mod.values[inst.val_idx].spv_type = rt;
                    } else {
                        uint32_t res = spv.alloc_id();
                        spv.emit_op(spv_op, {rt, res, a, b});
                        mod.values[inst.val_idx].spv_id = res;
                        mod.values[inst.val_idx].spv_type = rt;
                    }
                }
                break;
            }

            case 56: /* UNOP */ {
                if (inst.args.empty()) break;
                if (inst.op_kind != 0 /* fneg */) {
                    fail_reason = "Unsupported unary opcode " + std::to_string(inst.op_kind);
                    break;
                }
                uint32_t a = get_val(get_val, inst.args[0]);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                spv.emit_op(127 /* OpFNegate */, {rt, res, a});
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 58: /* FREEZE */ {
                if (inst.args.empty()) break;
                uint32_t fsrc = inst.args[0];
                mod.values[inst.val_idx].spv_id = get_val(get_val, fsrc);
                mod.values[inst.val_idx].spv_type = mod.values[fsrc].spv_type
                                                        ? mod.values[fsrc].spv_type
                                                        : map_type(map_type, inst.explicit_type);
                mod.values[inst.val_idx].is_physical_ptr = mod.values[fsrc].is_physical_ptr;
                if (mod.values[fsrc].guarded_spv_id != 0 &&
                    !((flat_cfg || struct_spill) && fsrc < flat_escapes.size() && flat_escapes[fsrc] &&
                      flat_def_bb[fsrc] != flat_cur_bb)) {
                    copy_guard(mod.values[inst.val_idx], mod.values[fsrc]);
                }
                break;
            }

            case 59: /* ATOMICRMW */ {
                if (inst.args.size() < 2) break;
                uint32_t pvi = inst.args[0];
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t val = get_val(get_val, inst.args[1]);
                bool is_float = inst.explicit_type < mod.types.size() &&
                                (mod.types[inst.explicit_type].kind == AirType::Float ||
                                 mod.types[inst.explicit_type].kind == AirType::Half);
                uint32_t res = spv.alloc_id();
                bool wg_ptr = local_ptrs.count(pvi) && local_ptrs[pvi].storage == kSpvStorageWorkgroup;
                if (local_ptrs.count(pvi) && !wg_ptr) {
                    // Private/Function memory is per-invocation: a plain read-modify-write is exact.
                    uint32_t ptr = local_ptrs[pvi].spv_ptr;
                    spv.emit_op(61 /* OpLoad */, {rt, res, ptr});
                    uint32_t nv = 0;
                    uint16_t op = 0;
                    switch (inst.op_kind) {
                        case 0: nv = val; break;
                        case 1: op = is_float ? 129 : 128; break;  // add
                        case 2: op = is_float ? 131 : 130; break;  // sub
                        case 3: op = 199; break;                   // and
                        case 5: op = 197; break;                   // or
                        case 6: op = 198; break;                   // xor
                        case 11: op = 129; break;                  // fadd
                        case 12: op = 131; break;                  // fsub
                        default: break;
                    }
                    if (op != 0) {
                        nv = spv.alloc_id();
                        spv.emit_op(op, {rt, nv, res, val});
                    } else if (nv == 0) {
                        // GLSL.std.450: UMin=38, SMin=39, UMax=41, SMax=42
                        uint32_t ext = 0;
                        switch (inst.op_kind) {
                            case 7: ext = 42; break;   // max
                            case 8: ext = 39; break;   // min
                            case 9: ext = 41; break;   // umax
                            case 10: ext = 38; break;  // umin
                            default: break;
                        }
                        if (ext == 0) {
                            fail_reason = "Unsupported local atomicrmw op " + std::to_string(inst.op_kind);
                            break;
                        }
                        nv = spv.alloc_id();
                        spv.emit_op(12 /* OpExtInst */, {rt, nv, glsl_ext, ext, res, val});
                    }
                    spv.emit_op(62 /* OpStore */, {ptr, nv});
                } else {
                    uint16_t op = 0;
                    switch (inst.op_kind) {
                        case 0: op = 229; break;   // OpAtomicExchange
                        case 1: op = 234; break;   // OpAtomicIAdd
                        case 2: op = 235; break;   // OpAtomicISub
                        case 3: op = 240; break;   // OpAtomicAnd
                        case 5: op = 241; break;   // OpAtomicOr
                        case 6: op = 242; break;   // OpAtomicXor
                        case 7: op = 238; break;   // OpAtomicSMax
                        case 8: op = 236; break;   // OpAtomicSMin
                        case 9: op = 239; break;   // OpAtomicUMax
                        case 10: op = 237; break;  // OpAtomicUMin
                        default: break;
                    }
                    if (op == 0 || is_float) {
                        fail_reason = "Unsupported atomicrmw op " + std::to_string(inst.op_kind);
                        break;
                    }
                    if (wg_ptr) {
                        spv.emit_op(op, {rt, res, local_ptrs[pvi].spv_ptr, spv.const_u32(2 /* Workgroup */),
                                         spv.const_u32(0 /* Relaxed */), val});
                    } else {
                        uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, rt);
                        uint32_t ptr_id = spv.alloc_id();
                        spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, store_addr(get_val(get_val, pvi))});
                        spv.emit_op(op, {rt, res, ptr_id, spv.const_u32(1 /* Device */), spv.const_u32(0 /* Relaxed */), val});
                    }
                }
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 15: /* UNREACHABLE */ {
                spv.emit_op(255 /* OpUnreachable */, {});
                block_terminated = true;
                break;
            }

            case 8: /* SHUFFLEVEC */ {
                if (inst.args.size() < 3) break;
                const auto& mask = mod.values[inst.args[2]];
                std::vector<uint32_t> comps;
                uint32_t n = (mask.type_id < mod.types.size()) ? mod.types[mask.type_id].count : 0;
                for (uint32_t k = 0; k < n; ++k) {
                    uint32_t c = 0xFFFFFFFFu;  // undef lane
                    if (mask.is_null) {
                        c = 0;
                    } else if (!mask.data_words.empty() && k < mask.data_words.size()) {
                        c = static_cast<uint32_t>(mask.data_words[k]);
                    } else if (!mask.elems.empty() && k < mask.elems.size() && mask.elems[k] < mod.values.size()) {
                        const auto& ev = mod.values[mask.elems[k]];
                        if (!ev.is_undef) c = static_cast<uint32_t>(ev.u_val);
                    }
                    comps.push_back(c);
                }
                if (comps.empty() || mask.kind != AirValue::Const) {
                    fail_reason = "Unsupported shufflevector mask";
                    break;
                }
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                std::vector<uint32_t> ops_sh{rt, res, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])};
                ops_sh.insert(ops_sh.end(), comps.begin(), comps.end());
                spv.emit_op(79 /* OpVectorShuffle */, ops_sh);
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 3: /* CAST */ {
                if (inst.args.empty()) break;
                uint32_t src_vi = inst.args[0];
                uint32_t a = get_val(get_val, src_vi);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t src_spv = mod.values[src_vi].spv_type ? mod.values[src_vi].spv_type : map_type(map_type, mod.values[src_vi].type_id);
                uint32_t res = a;
                // LLVM CAST codes: 0=TRUNC, 1=ZEXT, 2=SEXT, 3=FPTOUI, 4=FPTOSI, 5=UITOFP, 6=SITOFP, 7=FPTRUNC, 8=FPEXT, 9=PTRTOINT, 10=INTTOPTR, 11=BITCAST
                switch (inst.op_kind) {
                    case 0: /* TRUNC */ {
                        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].bits == 1) {
                            uint32_t src_t = src_spv;
                            if (src_t != t_bool) {
                                res = spv.alloc_id();
                                spv.emit_op(171 /* OpINotEqual */, {t_bool, res, a, spv.const_null(src_t)});
                            }
                        } else if (src_spv != rt) {
                            res = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {rt, res, a});
                        }
                        break;
                    }
                    case 1: /* ZEXT */ {
                        uint32_t src_t = mod.values[src_vi].type_id;
                        bool is_bool_src = (src_spv == t_bool) ||
                                           (src_t < mod.types.size() && (mod.types[src_t].kind == AirType::Bool || mod.types[src_t].bits == 1));
                        if (is_bool_src) {
                            if (rt != t_bool) {
                                res = spv.alloc_id();
                                const uint32_t rbits = inst.explicit_type < mod.types.size() ? mod.types[inst.explicit_type].bits : 32;
                                uint32_t c1 = (rt == t_u64) ? spv.const_u64(1)
                                            : rbits == 16  ? spv.const_u16(1)
                                            : rbits == 8   ? spv.const_u8(1)
                                                           : spv.const_u32(1);
                                uint32_t c0 = spv.const_null(rt);
                                spv.emit_op(169 /* OpSelect */, {rt, res, a, c1, c0});
                            }
                        } else if (src_spv != rt) {
                            res = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {rt, res, a});
                        }
                        break;
                    }
                    case 2: /* SEXT */ {
                        uint32_t src_t = mod.values[src_vi].type_id;
                        bool is_bool_src = (src_spv == t_bool) ||
                                           (src_t < mod.types.size() && (mod.types[src_t].kind == AirType::Bool || mod.types[src_t].bits == 1));
                        if (is_bool_src) {
                            if (rt != t_bool) {
                                res = spv.alloc_id();
                                const uint32_t rbits = inst.explicit_type < mod.types.size() ? mod.types[inst.explicit_type].bits : 32;
                                uint32_t cm1 = (rt == t_u64) ? spv.const_u64(~0ULL)
                                             : rbits == 16  ? spv.const_u16(0xFFFF)
                                             : rbits == 8   ? spv.const_u8(0xFF)
                                                            : spv.const_u32(0xFFFFFFFFu);
                                uint32_t c0 = spv.const_null(rt);
                                spv.emit_op(169 /* OpSelect */, {rt, res, a, cm1, c0});
                            }
                        } else if (src_spv != rt) {
                            res = spv.alloc_id();
                            spv.emit_op(114 /* OpSConvert */, {rt, res, a});
                        }
                        break;
                    }
                    case 3: res = spv.alloc_id(); spv.emit_op(109 /* OpConvertFToU */, {rt, res, a}); break;
                    case 4: res = spv.alloc_id(); spv.emit_op(110 /* OpConvertFToS */, {rt, res, a}); break;
                    case 5: /* UITOFP */
                    case 6: /* SITOFP */ {
                        uint32_t src_t = mod.values[src_vi].type_id;
                        bool is_bool_src = (src_spv == t_bool) ||
                                           (src_t < mod.types.size() && (mod.types[src_t].kind == AirType::Bool || mod.types[src_t].bits == 1));
                        if (is_bool_src) {
                            res = spv.alloc_id();
                            uint32_t c_true = (inst.op_kind == 6) ? spv.const_f32(-1.0f) : spv.const_f32(1.0f);
                            uint32_t c_false = spv.const_f32(0.0f);
                            if (rt != t_f32 && inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Half) {
                                uint32_t ht = spv.alloc_id(), hf = spv.alloc_id();
                                spv.emit_op(115 /* OpFConvert */, {rt, ht, c_true});
                                spv.emit_op(115 /* OpFConvert */, {rt, hf, c_false});
                                c_true = ht;
                                c_false = hf;
                            }
                            spv.emit_op(169 /* OpSelect */, {rt, res, a, c_true, c_false});
                        } else {
                            res = spv.alloc_id();
                            spv.emit_op(inst.op_kind == 5 ? 112 /* OpConvertUToF */ : 111 /* OpConvertSToF */, {rt, res, a});
                        }
                        break;
                    }
                    case 7:
                    case 8:
                        if (src_spv != rt) {
                            res = spv.alloc_id();
                            spv.emit_op(115 /* OpFConvert */, {rt, res, a});
                        }
                        break;
                    case 9: /* PTRTOINT */
                        if (src_spv != rt) {
                            res = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {rt, res, a});
                        }
                        break;
                    case 10: /* INTTOPTR */
                        mod.values[inst.val_idx].is_physical_ptr = true;
                        res = ensure_u64(a, mod.values[src_vi].type_id);
                        rt = t_u64;
                        break;
                    case 11: /* BITCAST */ {
                        if (multi_ptrs.count(src_vi)) {
                            multi_ptrs[inst.val_idx] = multi_ptrs[src_vi];
                            res = a;
                            rt = t_u32;
                        } else if (local_ptrs.count(src_vi)) {
                            local_ptrs[inst.val_idx] = local_ptrs[src_vi];
                            if (local_paths.count(src_vi)) local_paths[inst.val_idx] = local_paths[src_vi];
                            res = local_ptrs[src_vi].spv_ptr;
                        } else if (mod.values[src_vi].is_physical_ptr ||
                                   (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Pointer)) {
                            mod.values[inst.val_idx].is_physical_ptr = true;
                            if (mod.values[src_vi].guarded_spv_id != 0 &&
                                !((flat_cfg || struct_spill) && src_vi < flat_escapes.size() && flat_escapes[src_vi] &&
                                  flat_def_bb[src_vi] != flat_cur_bb)) {
                                copy_guard(mod.values[inst.val_idx], mod.values[src_vi]);
                            }
                            res = a;
                        } else if (rt != src_spv) {
                            res = spv.alloc_id();
                            spv.emit_op(124 /* OpBitcast */, {rt, res, a});
                        }
                        break;
                    }
                    default: break;
                }
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 28: /* CMP2 */ {
                if (inst.args.size() < 2) break;
                uint32_t a = get_val(get_val, inst.args[0]);
                uint32_t b = get_val(get_val, inst.args[1]);
                uint32_t op_t = inst.explicit_type;
                uint32_t rt = t_bool;
                if (op_t < mod.types.size() && mod.types[op_t].kind == AirType::Vector) {
                    rt = spv.type_vector(t_bool, std::max(2u, mod.types[op_t].count));
                }
                uint16_t spv_op = 0;
                // LLVM CmpInst::Predicate: 0..15 FCMP, 32..41 ICMP
                switch (inst.op_kind) {
                    case 1: spv_op = 180; break;  // FCMP_OEQ
                    case 2: spv_op = 186; break;  // FCMP_OGT
                    case 3: spv_op = 190; break;  // FCMP_OGE
                    case 4: spv_op = 184; break;  // FCMP_OLT
                    case 5: spv_op = 188; break;  // FCMP_OLE
                    case 6: spv_op = 182; break;  // FCMP_ONE
                    case 9: spv_op = 181; break;  // FCMP_UEQ
                    case 10: spv_op = 187; break; // FCMP_UGT
                    case 11: spv_op = 191; break; // FCMP_UGE
                    case 12: spv_op = 185; break; // FCMP_ULT
                    case 13: spv_op = 189; break; // FCMP_ULE
                    case 14: spv_op = 183; break; // FCMP_UNE
                    case 32: spv_op = 170; break; // ICMP_EQ
                    case 33: spv_op = 171; break; // ICMP_NE
                    case 34: spv_op = 172; break; // ICMP_UGT
                    case 35: spv_op = 174; break; // ICMP_UGE
                    case 36: spv_op = 176; break; // ICMP_ULT
                    case 37: spv_op = 178; break; // ICMP_ULE
                    case 38: spv_op = 173; break; // ICMP_SGT
                    case 39: spv_op = 175; break; // ICMP_SGE
                    case 40: spv_op = 177; break; // ICMP_SLT
                    case 41: spv_op = 179; break; // ICMP_SLE
                    default: spv_op = 170; break;
                }
                uint32_t res = spv.alloc_id();
                spv.emit_op(spv_op, {rt, res, a, b});
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 5:
            case 29: /* SELECT / VSELECT */ {
                if (inst.args.size() < 3) break;
                if (local_ptrs.count(inst.args[0]) || local_ptrs.count(inst.args[1])) {
                    // select of two local pointers -> selected root + selected indices.
                    MultiLocalPtr m;
                    std::vector<uint32_t> cand;
                    const std::string why = multi_shape({inst.args[0], inst.args[1]}, m, cand);
                    const uint32_t cond = get_val(get_val, inst.args[2]);
                    if (!why.empty() || spv.result_type_of(cond) != t_bool) {
                        fail_reason = "Select of local pointers: " + (why.empty() ? std::string("non-scalar condition") : why);
                        break;
                    }
                    if (m.roots.size() > 1) {
                        m.sel = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */,
                                    {t_u32, m.sel, cond, spv.const_u32(cand[0]), spv.const_u32(cand[1])});
                    }
                    const auto& pa = local_paths[inst.args[0]].idxs;
                    const auto& pb = local_paths[inst.args[1]].idxs;
                    for (size_t j = 0; j < m.idx_types.size(); ++j) {
                        if (pa[j] == pb[j]) {
                            m.idxs.push_back(pa[j]);
                            continue;
                        }
                        const uint32_t s = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {m.idx_types[j], s, cond, pa[j], pb[j]});
                        m.idxs.push_back(s);
                    }
                    mod.values[inst.val_idx].spv_id = m.sel ? m.sel : spv.const_u32(0);
                    mod.values[inst.val_idx].spv_type = t_u32;
                    multi_ptrs[inst.val_idx] = std::move(m);
                    break;
                }
                uint32_t tv = get_val(get_val, inst.args[0]);
                uint32_t fv = get_val(get_val, inst.args[1]);
                uint32_t cond = get_val(get_val, inst.args[2]);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                spv.emit_op(169 /* OpSelect */, {rt, res, cond, tv, fv});
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 6: /* EXTRACTELT */ {
                if (inst.args.size() < 2) break;
                uint32_t vec = get_val(get_val, inst.args[0]);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                const auto& iv = mod.values[inst.args[1]];
                if (iv.kind == AirValue::Const) {
                    spv.emit_op(81 /* OpCompositeExtract */, {rt, res, vec, static_cast<uint32_t>(iv.u_val)});
                } else {
                    spv.emit_op(77 /* OpVectorExtractDynamic */, {rt, res, vec, get_val(get_val, inst.args[1])});
                }
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 7: /* INSERTELT */ {
                if (inst.args.size() < 3) break;
                uint32_t vec = get_val(get_val, inst.args[0]);
                uint32_t elt = get_val(get_val, inst.args[1]);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                const auto& iv = mod.values[inst.args[2]];
                if (iv.kind == AirValue::Const) {
                    spv.emit_op(82 /* OpCompositeInsert */, {rt, res, elt, vec, static_cast<uint32_t>(iv.u_val)});
                } else {
                    spv.emit_op(78 /* OpVectorInsertDynamic */, {rt, res, vec, elt, get_val(get_val, inst.args[2])});
                }
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 26: /* EXTRACTVAL */ {
                if (inst.args.empty()) break;
                uint32_t agg = get_val(get_val, inst.args[0]);
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                std::vector<uint32_t> w{rt, res, agg};
                w.insert(w.end(), inst.indices.begin(), inst.indices.end());
                spv.emit_op(81 /* OpCompositeExtract */, w);
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 27: /* INSERTVAL */ {
                if (inst.args.size() < 2) break;
                uint32_t agg_vi = inst.args[0];
                uint32_t val_vi = inst.args[1];
                auto is_comp = [&](uint32_t tid) {
                    return tid < mod.types.size() &&
                           (mod.types[tid].kind == AirType::Struct ||
                            mod.types[tid].kind == AirType::Array ||
                            mod.types[tid].kind == AirType::Vector);
                };
                if (!is_comp(mod.values[agg_vi].type_id) && is_comp(mod.values[val_vi].type_id)) {
                    std::swap(agg_vi, val_vi);
                }
                if (!is_comp(mod.values[agg_vi].type_id)) {
                    fail_reason = "Invalid INSERTVAL aggregate";
                    break;
                }
                uint32_t agg = get_val(get_val, agg_vi);
                uint32_t val = get_val(get_val, val_vi);
                uint32_t rt = map_type(map_type, mod.values[agg_vi].type_id);
                uint32_t res = spv.alloc_id();
                std::vector<uint32_t> w{rt, res, val, agg};
                w.insert(w.end(), inst.indices.begin(), inst.indices.end());
                spv.emit_op(82 /* OpCompositeInsert */, w);
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                mod.values[inst.val_idx].type_id = mod.values[agg_vi].type_id;
                break;
            }

            case 34: /* CALL */ {
                if (inst.callee_val_idx >= mod.values.size()) break;
                const std::string& cname = mod.values[inst.callee_val_idx].name;
                auto glsl1 = [&](uint32_t ext_op, uint32_t a) -> uint32_t {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12 /* OpExtInst */, {rt, res, glsl_ext, ext_op, a});
                    return res;
                };
                if (cname.rfind("cyp.rq.", 0) == 0 || cname == "cyp.rt.fn_id" ||
                    cname == "air.get_function_pointer_visible_function_table" ||
                    cname == "air.get_size_visible_function_table") {
                    // Ray tracing (air_rt_link.inl). A function "pointer" is the function's id as a u64, 0 = none.
                    auto set = [&](uint32_t id, uint32_t type) {
                        mod.values[inst.val_idx].spv_id = id;
                        mod.values[inst.val_idx].spv_type = type;
                    };
                    auto op = [&](uint16_t opcode, uint32_t type, std::vector<uint32_t> operands) -> uint32_t {
                        const uint32_t id = spv.alloc_id();
                        operands.insert(operands.begin(), {type, id});
                        spv.emit_op(opcode, operands);
                        return id;
                    };
                    auto arg = [&](size_t i) { return get_val(get_val, inst.args[i]); };
                    // Entry min(index, count) of a function table { u32 count; u32 id[count]; u32 zero; }.
                    auto table_entry = [&](uint32_t table_u64, uint32_t index_u32) -> uint32_t {
                        const uint32_t count = emit_phys_load(t_u32, 4, table_u64);
                        const uint32_t clamped = op(12 /* OpExtInst */, t_u32, {glsl_ext, 38 /* UMin */, index_u32, count});
                        const uint32_t word = op(128 /* OpIAdd */, t_u32, {clamped, spv.const_u32(1)});
                        const uint32_t off = op(196 /* OpShiftLeftLogical */, t_u32, {word, spv.const_u32(2)});
                        const uint32_t off64 = op(113 /* OpUConvert */, t_u64, {off});
                        return emit_phys_load(t_u32, 4, op(128 /* OpIAdd */, t_u64, {table_u64, off64}));
                    };
                    const uint32_t rq = var_rt_query;
                    const uint32_t k_candidate = spv.const_u32(0), k_committed = spv.const_u32(1);
                    static const std::pair<const char*, uint16_t> kCandidate[] = {
                        {"cyp.rq.cand.obj_origin", 6028},   {"cyp.rq.cand.obj_direction", 6027},
                        {"cyp.rq.cand.geometry", 6022},     {"cyp.rq.cand.primitive", 6023},
                        {"cyp.rq.cand.instance", 6020},     {"cyp.rq.cand.user_instance", 6019},
                        {"cyp.rq.cand.table_offset", 6021}, {"cyp.rq.cand.barycentrics", 6024},
                        {"cyp.rq.cand.front_facing", 6025}, {"cyp.rq.cand.distance", 6018}};
                    uint16_t getter = 0;
                    for (const auto& g : kCandidate) {
                        if (cname == g.first) getter = g.second;
                    }
                    if (cname.rfind("cyp.rq.", 0) == 0 && rq == 0) {
                        fail_reason = "Ray query call without a query object: " + cname;
                    } else if (getter != 0) {  // OpRayQueryGetIntersection*KHR of the candidate
                        const uint32_t rt = map_type(map_type, inst.explicit_type);
                        set(op(getter, rt, {rq, k_candidate}), rt);
                    } else if (cname == "air.get_size_visible_function_table") {
                        set(emit_phys_load(t_u32, 4, arg(0)), t_u32);
                    } else if (cname == "air.get_function_pointer_visible_function_table") {
                        set(op(113 /* OpUConvert */, t_u64, {table_entry(arg(0), arg(1))}), t_u64);
                    } else if (cname == "cyp.rt.fn_id") {
                        set(op(113 /* OpUConvert */, t_u32, {arg(0)}), t_u32);
                    } else if (cname == "cyp.rq.init" && inst.args.size() == 9) {
                        // (accel, mask, origin, min, direction, max, triangle cull mode, forced opacity, accept any)
                        const uint32_t slot = op(199 /* OpBitwiseAnd */, t_u32,
                                                 {op(113 /* OpUConvert */, t_u32, {arg(0)}), spv.const_u32(kRtAccelSlots - 1)});
                        const uint32_t as_ptr = op(65 /* OpAccessChain */,
                                                   spv.type_pointer(kSpvStorageUniformConstant, t_rt_accel), {var_rt_accel, slot});
                        const uint32_t as = op(61 /* OpLoad */, t_rt_accel, {as_ptr});
                        const uint64_t cull = mod.values[inst.args[6]].u_val, forced = mod.values[inst.args[7]].u_val;
                        const uint32_t base = (cull == 2 ? 0x10u /* CullBackFacingTriangles */ : cull == 1 ? 0x20u : 0u) |
                                              (forced == 2 ? 0x2u /* NoOpaque */ : forced == 1 ? 0x1u : 0u);
                        const AirValue& any = mod.values[inst.args[8]];
                        uint32_t flags = 0;
                        if (any.kind == AirValue::Const) {
                            const bool on = !any.is_null && !any.is_undef && any.u_val != 0;
                            flags = spv.const_u32(base | (on ? 0x4u /* TerminateOnFirstHit */ : 0u));
                        } else {
                            flags = op(169 /* OpSelect */, t_u32, {arg(8), spv.const_u32(base | 0x4u), spv.const_u32(base)});
                        }
                        const uint32_t mask = op(199 /* OpBitwiseAnd */, t_u32, {arg(1), spv.const_u32(0xFF)});
                        spv.emit_op(4473 /* OpRayQueryInitializeKHR */, {rq, as, flags, mask, arg(2), arg(3), arg(4), arg(5)});
                    } else if (cname == "cyp.rq.proceed") {
                        set(op(4477 /* OpRayQueryProceedKHR */, t_bool, {rq}), t_bool);
                    } else if (cname == "cyp.rq.confirm") {
                        spv.emit_op(4476 /* OpRayQueryConfirmIntersectionKHR */, {rq});
                    } else if (cname == "cyp.rq.terminate") {
                        spv.emit_op(4474 /* OpRayQueryTerminateKHR */, {rq});
                    } else if (cname == "cyp.rq.hit") {
                        const uint32_t type = op(4479 /* OpRayQueryGetIntersectionTypeKHR */, t_u32, {rq, k_committed});
                        set(op(171 /* OpINotEqual */, t_bool, {type, spv.const_u32(0)}), t_bool);
                    } else if (cname == "cyp.rq.cand_fn") {
                        // The candidate's instance names its intersection function by a table offset, carried
                        // in the instance's shader binding table record offset.
                        const uint32_t off = op(6021, t_u32, {rq, k_candidate});
                        set(table_entry(arg(0), off), t_u32);
                    } else if (cname == "cyp.rq.result" && inst.explicit_type < mod.types.size()) {
                        // %struct.IntersectRet = { type, distance, primitive, geometry, primitive data, instance,
                        // user instance id, barycentrics, front facing, 8 x float3 (transforms) }. No kernel reads
                        // the primitive data pointer or the transforms: they are zero.
                        static const uint16_t kField[9] = {4479, 6018, 6023, 6022, 0, 6020, 6019, 6024, 6025};
                        const uint32_t rt = map_type(map_type, inst.explicit_type);
                        const auto& fields = mod.types[inst.explicit_type].elems;
                        std::vector<uint32_t> members;
                        for (size_t f = 0; f < fields.size(); ++f) {
                            const uint32_t mt = map_type(map_type, fields[f]);
                            members.push_back(f < 9 && kField[f] != 0 ? op(kField[f], mt, {rq, k_committed})
                                                                      : spv.const_null(mt));
                        }
                        set(op(80 /* OpCompositeConstruct */, rt, members), rt);
                    } else {
                        fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                    }
                } else if (cname.rfind("@air.fast_fabs", 0) == 0 || cname.rfind("air.fast_fabs", 0) == 0 || cname.rfind("air.fabs", 0) == 0) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(4 /* FAbs */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_floor") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(8 /* Floor */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_ceil") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(9 /* Ceil */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_rint") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(1 /* Round */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_clamp") != std::string::npos && inst.args.size() >= 3) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 43 /* FClamp */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1]), get_val(get_val, inst.args[2])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if ((cname.find("air.min.s.") != std::string::npos || cname.find("llvm.smin") != std::string::npos) && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 39 /* SMin */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if ((cname.find("air.min.u.") != std::string::npos || cname.find("llvm.umin") != std::string::npos) && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 38 /* UMin */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if ((cname.find("air.max.s.") != std::string::npos || cname.find("llvm.smax") != std::string::npos) && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 42 /* SMax */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if ((cname.find("air.max.u.") != std::string::npos || cname.find("llvm.umax") != std::string::npos) && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 41 /* UMax */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.dfdx") != std::string::npos && !inst.args.empty()) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(207 /* OpDPdx */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.dfdy") != std::string::npos && !inst.args.empty()) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(208 /* OpDPdy */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.fast_sqrt") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(31 /* Sqrt */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_rsqrt") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(32 /* InverseSqrt */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_sin") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(13 /* Sin */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_cos") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(14 /* Cos */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_exp2") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(29 /* Exp2 */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_log2") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(30 /* Log2 */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_fract") != std::string::npos) {
                    if (!inst.args.empty()) {
                        mod.values[inst.val_idx].spv_id = glsl1(10 /* Fract */, get_val(get_val, inst.args[0]));
                        mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                    }
                } else if (cname.find("air.fast_fmin") != std::string::npos && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 37 /* FMin */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.fast_fmax") != std::string::npos && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 40 /* FMax */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.fma") != std::string::npos && inst.args.size() >= 3) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(12, {rt, res, glsl_ext, 50 /* Fma */, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1]), get_val(get_val, inst.args[2])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.fast_saturate") != std::string::npos && !inst.args.empty()) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    // Scalar or vector (half/float) 0 and 1 matching the result type.
                    uint32_t lo = 0, hi = 0;
                    const AirType* st = inst.explicit_type < mod.types.size() ? &mod.types[inst.explicit_type] : nullptr;
                    uint32_t scalar_air = (st && st->kind == AirType::Vector && !st->elems.empty()) ? st->elems[0] : inst.explicit_type;
                    bool is_half = scalar_air < mod.types.size() && mod.types[scalar_air].kind == AirType::Half;
                    uint32_t s0 = is_half ? spv.const_f16_bits(0x0000) : spv.const_f32(0.0f);
                    uint32_t s1 = is_half ? spv.const_f16_bits(0x3C00) : spv.const_f32(1.0f);
                    if (st && st->kind == AirType::Vector) {
                        std::vector<uint32_t> z(std::max(2u, st->count), s0), o(std::max(2u, st->count), s1);
                        lo = spv.const_composite(rt, z);
                        hi = spv.const_composite(rt, o);
                    } else {
                        lo = s0;
                        hi = s1;
                    }
                    spv.emit_op(12, {rt, res, glsl_ext, 43 /* FClamp */, get_val(get_val, inst.args[0]), lo, hi});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.dot.") != std::string::npos && inst.args.size() >= 2) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(148 /* OpDot */, {rt, res, get_val(get_val, inst.args[0]), get_val(get_val, inst.args[1])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.find("air.convert.f.") != std::string::npos && !inst.args.empty()) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(115 /* OpFConvert */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (((cname.rfind("air.sample_texture_3d", 0) == 0 && var_tex3d && inst.args.size() >= 3) ||
                            (cname.rfind("air.sample_texture_cube", 0) == 0 && var_texcube && inst.args.size() >= 3) ||
                            (cname.rfind("air.read_texture_3d", 0) == 0 &&
                             (var_tex3d || var_simg3d_f || var_simg3d_u || var_simg3d_s) && inst.args.size() >= 2))) {
                    // sample_texture_3d:         (tex, smp, float3 coord, ...)            -> binding 3, Lod 0
                    // sample_texture_cube[_array]: (tex, smp, float3 dir, [uint layer,] ...) -> binding 4, Lod 0
                    // read_texture_3d:           (tex, uint3 coord, uint lod, ...)         -> binding 3 (or 5 for RW)
                    const bool is_read = cname.rfind("air.read_texture_3d", 0) == 0;
                    const bool is_rw_3d = is_read && is_rw_tex_read_3d(inst, cname);
                    const bool is_cube = cname.rfind("air.sample_texture_cube", 0) == 0;
                    const bool is_cube_arr = cname.rfind("air.sample_texture_cube_array", 0) == 0;
                    auto slot_of = [&](uint32_t handle, uint64_t base) {
                        uint32_t id32 = emit_slot32(handle, base);
                        spv.add_decorate(id32, kSpvDecNonUniform);
                        return id32;
                    };
                    auto to_f32 = [&](uint32_t air_val) -> uint32_t {
                        uint32_t vt = mod.values[air_val].type_id;
                        uint32_t v = get_val(get_val, air_val);
                        if (vt >= mod.types.size()) return spv.const_f32(0.0f);
                        if (mod.types[vt].kind == AirType::Float) return v;
                        uint32_t r = spv.alloc_id();
                        if (mod.types[vt].kind == AirType::Half) {
                            spv.emit_op(115 /* OpFConvert */, {t_f32, r, v});
                        } else if (mod.types[vt].kind == AirType::Int) {
                            spv.emit_op(112 /* OpConvertUToF */, {t_f32, r, v});
                        } else {
                            return spv.const_f32(0.0f);
                        }
                        return r;
                    };
                    const bool is_sint3 = cname.find(".s.") != std::string::npos;
                    const bool is_uint3 = cname.find(".u.") != std::string::npos;
                    const uint32_t img_t = is_rw_3d ? (is_sint3 ? t_simg3d_s : (is_uint3 ? t_simg3d_u : t_simg3d_f))
                                                    : (is_cube ? t_imgcube : t_img3d);
                    const uint32_t img_var = is_rw_3d ? (is_sint3 ? var_simg3d_s : (is_uint3 ? var_simg3d_u : var_simg3d_f))
                                                      : (is_cube ? var_texcube : var_tex3d);
                    uint32_t tid32 = slot_of(get_val(get_val, inst.args[0]), kTexGpuIdBase);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, img_t), tex_ptr, img_var, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {img_t, tex_obj, tex_ptr});
                    uint32_t col = spv.alloc_id();
                    if (is_rw_3d) {
                        uint32_t xyz = get_val(get_val, inst.args[1]);
                        if (is_sint3 || is_uint3) {
                            uint32_t icol = spv.alloc_id();
                            uint32_t iv_t = spv.type_vector(is_sint3 ? t_i32 : t_u32, 4);
                            spv.emit_op(98 /* OpImageRead */, {iv_t, icol, tex_obj, xyz});
                            spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, icol});
                        } else {
                            spv.emit_op(98 /* OpImageRead */, {t_v4f32, col, tex_obj, xyz});
                        }
                    } else if (is_read) {
                        uint32_t xyz = get_val(get_val, inst.args[1]);
                        uint32_t lod = spv.const_u32(0);
                        if (inst.args.size() > 2) {
                            uint32_t lt = mod.values[inst.args[2]].type_id;
                            if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int) {
                                lod = get_val(get_val, inst.args[2]);
                            }
                        }
                        spv.emit_op(95 /* OpImageFetch */, {t_v4f32, col, tex_obj, xyz, 0x2 /* Lod */, lod});
                    } else {
                        uint32_t sid32 = slot_of(get_val(get_val, inst.args[1]), kSmpGpuIdBase);
                        uint32_t smp_ptr = spv.alloc_id();
                        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
                        uint32_t smp_obj = spv.alloc_id();
                        spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
                        uint32_t si = spv.alloc_id();
                        spv.emit_op(86 /* OpSampledImage */, {is_cube ? t_sampled_imgcube : t_sampled_img3d, si, tex_obj, smp_obj});
                        uint32_t coord = get_val(get_val, inst.args[2]);
                        uint32_t c[3];
                        for (uint32_t k = 0; k < 3; ++k) {
                            c[k] = spv.alloc_id();
                            spv.emit_op(81 /* OpCompositeExtract */, {t_f32, c[k], coord, k});
                        }
                        uint32_t coord_v = spv.alloc_id();
                        if (is_cube) {
                            uint32_t layer = (is_cube_arr && inst.args.size() > 3) ? to_f32(inst.args[3]) : spv.const_f32(0.0f);
                            spv.emit_op(80 /* OpCompositeConstruct */, {t_v4f32, coord_v, c[0], c[1], c[2], layer});
                        } else {
                            spv.emit_op(80 /* OpCompositeConstruct */, {t_v3f32, coord_v, c[0], c[1], c[2]});
                        }
                        // 3d: (.., float3, i1, int3 offset, i1 is_level, float, float min_lod, i32);
                        // cube_array: (.., float3, layer, i1 is_level, float, float min_lod, i32); cube: no layer.
                        const uint32_t lf = is_cube ? (is_cube_arr ? 4u : 3u) : 5u;
                        SampleLod sl = sample_lod(inst, cname, lf, lf + 1, ~0u, is_cube ? ~0u : 4u, lf + 2);
                        std::vector<uint32_t> sop{t_v4f32, col, si, coord_v};
                        sop.insert(sop.end(), sl.ops.begin(), sl.ops.end());
                        spv.emit_op(sl.opcode, sop);
                    }
                    uint32_t ret_st = map_type(map_type, inst.explicit_type);
                    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
                        const auto& st = mod.types[inst.explicit_type];
                        std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
                        for (size_t mi = 0; mi < st.elems.size(); ++mi) {
                            uint32_t m_air = st.elems[mi];
                            uint32_t m_spv = map_type(map_type, m_air);
                            uint32_t m_val = spv.const_null(m_spv);
                            if (mi == 0) {
                                m_val = col;
                                if (m_spv != t_v4f32 && m_air < mod.types.size()) {
                                    const auto& mt = mod.types[m_air];
                                    if (mt.kind == AirType::Vector && !mt.elems.empty() && mt.elems[0] < mod.types.size() &&
                                        mod.types[mt.elems[0]].kind == AirType::Half) {
                                        m_val = spv.alloc_id();
                                        spv.emit_op(115 /* OpFConvert */, {m_spv, m_val, col});
                                    } else if (mt.kind == AirType::Vector && !mt.elems.empty() && mt.elems[0] < mod.types.size() &&
                                               mod.types[mt.elems[0]].kind == AirType::Int) {
                                        m_val = spv.alloc_id();
                                        spv.emit_op(124 /* OpBitcast */, {m_spv, m_val, col});
                                    } else {
                                        m_val = spv.const_null(m_spv);
                                    }
                                }
                            }
                            fields.push_back(m_val);
                        }
                        uint32_t pack = fields[1];
                        spv.emit_op(80 /* OpCompositeConstruct */, fields);
                        mod.values[inst.val_idx].spv_id = pack;
                        mod.values[inst.val_idx].spv_type = ret_st;
                    } else {
                        mod.values[inst.val_idx].spv_id = col;
                        mod.values[inst.val_idx].spv_type = t_v4f32;
                    }
                } else if (cname.rfind("air.sample_compare_depth_2d", 0) == 0 && inst.args.size() >= 5 &&
                           var_tex_depth != 0) {
                    // (depth tex, smp, [i32 0,] float2 coord, [uint layer,] float ref, ...) -> float.
                    // Depth=1 image from binding 6 + compare sampler from binding 7, sampled at LOD 0 through
                    // Grad (0,0),(0,0): what glslc emits for textureGrad(sampler2DArrayShadow) (GLSL has no
                    // textureLod for that sampler type). The game's calls all pass explicit level 0, offset 0.
                    const bool is_arr = cname.rfind("air.sample_compare_depth_2d_array", 0) == 0;
                    auto kind_of = [&](uint32_t air_val) -> int {
                        uint32_t vt = mod.values[air_val].type_id;
                        return vt < mod.types.size() ? static_cast<int>(mod.types[vt].kind) : -1;
                    };
                    size_t ci = 2;
                    while (ci < inst.args.size() && kind_of(inst.args[ci]) != static_cast<int>(AirType::Vector)) ++ci;
                    size_t li = ci + 1;
                    size_t ri = is_arr ? ci + 2 : ci + 1;
                    if (ri < inst.args.size() && kind_of(inst.args[ri]) == static_cast<int>(AirType::Float)) {
                        uint32_t tex_h = get_val(get_val, inst.args[0]);
                        uint32_t smp_h = get_val(get_val, inst.args[1]);
                        uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                        spv.add_decorate(tid32, kSpvDecNonUniform);
                        uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
                        spv.add_decorate(sid32, kSpvDecNonUniform);
                        uint32_t tex_ptr = spv.alloc_id();
                        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr_depth), tex_ptr,
                                         var_tex_depth, tid32});
                        uint32_t tex_obj = spv.alloc_id();
                        spv.emit_op(61, {t_img2d_arr_depth, tex_obj, tex_ptr});
                        uint32_t smp_ptr = spv.alloc_id();
                        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_cmp_samplers,
                                         sid32});
                        uint32_t smp_obj = spv.alloc_id();
                        spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
                        uint32_t si = spv.alloc_id();
                        spv.emit_op(86 /* OpSampledImage */, {t_sampled_img_depth, si, tex_obj, smp_obj});
                        uint32_t uv = get_val(get_val, inst.args[ci]);
                        uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
                        spv.emit_op(81, {t_f32, u0, uv, 0});
                        spv.emit_op(81, {t_f32, v0, uv, 1});
                        uint32_t w0 = spv.const_f32(0.0f);
                        if (is_arr && kind_of(inst.args[li]) == static_cast<int>(AirType::Int)) {
                            w0 = spv.alloc_id();
                            spv.emit_op(112 /* OpConvertUToF */, {t_f32, w0, get_val(get_val, inst.args[li])});
                        }
                        uint32_t uvw = spv.alloc_id();
                        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3f32, uvw, u0, v0, w0});
                        uint32_t res = spv.alloc_id();
                        const uint32_t zero_grad = spv.const_composite(spv.type_vector(t_f32, 2), {spv.const_f32(0.0f), spv.const_f32(0.0f)});
                        spv.emit_op(90 /* OpImageSampleDrefExplicitLod */,
                                    {t_f32, res, si, uvw, get_val(get_val, inst.args[ri]), 0x4 /* Grad */, zero_grad, zero_grad});
                        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
                            // { float value, <residency/extra fields> }
                            const auto& st = mod.types[inst.explicit_type];
                            uint32_t ret_st = map_type(map_type, inst.explicit_type);
                            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
                            for (size_t mi = 0; mi < st.elems.size(); ++mi) {
                                uint32_t m_spv = map_type(map_type, st.elems[mi]);
                                uint32_t m_val = spv.const_null(m_spv);
                                if (mi == 0) {
                                    if (m_spv == t_f32) {
                                        m_val = res;
                                    } else if (st.elems[0] < mod.types.size() && mod.types[st.elems[0]].kind == AirType::Half) {
                                        m_val = spv.alloc_id();
                                        spv.emit_op(115 /* OpFConvert */, {m_spv, m_val, res});
                                    }
                                }
                                fields.push_back(m_val);
                            }
                            spv.emit_op(80 /* OpCompositeConstruct */, fields);
                            mod.values[inst.val_idx].spv_id = fields[1];
                            mod.values[inst.val_idx].spv_type = ret_st;
                        } else {
                            mod.values[inst.val_idx].spv_id = res;
                            mod.values[inst.val_idx].spv_type = t_f32;
                        }
                    } else {
                        fail_reason = "Unsupported sample_compare_depth argument layout: " + cname;
                        break;
                    }
                } else if ((cname.find("air.sample_texture_2d_array") != std::string::npos ||
                            cname.find("air.sample_texture_2d") != std::string::npos) && inst.args.size() >= 3) {
                    // args[0]=tex handle (u64), args[1]=smp handle (u64), args[2]=vec2 coord, args[3]=array idx
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t smp_h = get_val(get_val, inst.args[1]);
                    uint32_t uv = get_val(get_val, inst.args[2]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
                    spv.add_decorate(sid32, kSpvDecNonUniform);

                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
                    uint32_t smp_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
                    uint32_t smp_obj = spv.alloc_id();
                    spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});

                    uint32_t si = spv.alloc_id();
                    spv.emit_op(86 /* OpSampledImage */, {t_sampled_img, si, tex_obj, smp_obj});
                    // Append slice 0 (or args[3]) to make vec3 UVW for arrayed 2D image
                    uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
                    spv.emit_op(81, {t_f32, u0, uv, 0});
                    spv.emit_op(81, {t_f32, v0, uv, 1});
                    uint32_t w0 = spv.const_f32(0.0f);
                    if (cname.find("array") != std::string::npos && inst.args.size() > 3) {
                        uint32_t sl_t = mod.values[inst.args[3]].type_id;
                        uint32_t sl_v = get_val(get_val, inst.args[3]);
                        if (sl_t < mod.types.size()) {
                            if (mod.types[sl_t].kind == AirType::Float) {
                                w0 = sl_v;
                            } else if (mod.types[sl_t].kind == AirType::Half) {
                                uint32_t wf = spv.alloc_id();
                                spv.emit_op(115 /* OpFConvert */, {t_f32, wf, sl_v});
                                w0 = wf;
                            } else if (mod.types[sl_t].kind == AirType::Int) {
                                uint32_t wf = spv.alloc_id();
                                spv.emit_op(112 /* OpConvertUToF */, {t_f32, wf, sl_v});
                                w0 = wf;
                            }
                        }
                    }
                    uint32_t uvw = spv.alloc_id();
                    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3f32, uvw, u0, v0, w0});
                    uint32_t col = spv.alloc_id();
                    // Mip selection (was a fixed level 0 before cache v31: no mipmapping or anisotropy anywhere,
                    // i.e. shimmering detail and full-resolution texture traffic). See sample_lod for the layouts.
                    const bool is_grad = cname.find("_grad") != std::string::npos;
                    const uint32_t a0 = (cname.find("array") != std::string::npos) ? 4u : 3u;  // first arg after coord/layer
                    SampleLod sl = is_grad ? sample_lod(inst, cname, ~0u, ~0u, a0, a0 + 4, a0 + 2)
                                           : sample_lod(inst, cname, a0 + 2, a0 + 3, ~0u, a0 + 1, a0 + 4);
                    std::vector<uint32_t> sop{t_v4f32, col, si, uvw};
                    sop.insert(sop.end(), sl.ops.begin(), sl.ops.end());
                    spv.emit_op(sl.opcode, sop);
                    auto pack_tex_ret = [&](uint32_t c_v4f) {
                        uint32_t ret_st = map_type(map_type, inst.explicit_type);
                        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
                            const auto& st = mod.types[inst.explicit_type];
                            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
                            if (!st.elems.empty()) {
                                uint32_t m0_air = st.elems[0];
                                uint32_t m0_spv = map_type(map_type, m0_air);
                                uint32_t m0_val = c_v4f;
                                if (m0_spv != t_v4f32 && m0_air < mod.types.size()) {
                                    const auto& m0t = mod.types[m0_air];
                                    if (m0t.kind == AirType::Vector && !m0t.elems.empty() && m0t.elems[0] < mod.types.size()) {
                                        if (mod.types[m0t.elems[0]].kind == AirType::Half) {
                                            m0_val = spv.alloc_id();
                                            spv.emit_op(115 /* OpFConvert */, {m0_spv, m0_val, c_v4f});
                                        } else if (mod.types[m0t.elems[0]].kind == AirType::Int) {
                                            m0_val = spv.alloc_id();
                                            spv.emit_op(124 /* OpBitcast */, {m0_spv, m0_val, c_v4f});
                                        }
                                    } else {
                                        m0_val = spv.const_null(m0_spv);
                                    }
                                }
                                fields.push_back(m0_val);
                                for (size_t mi = 1; mi < st.elems.size(); ++mi) {
                                    fields.push_back(spv.const_null(map_type(map_type, st.elems[mi])));
                                }
                            }
                            uint32_t pack = fields[1];
                            spv.emit_op(80 /* OpCompositeConstruct */, fields);
                            mod.values[inst.val_idx].spv_id = pack;
                            mod.values[inst.val_idx].spv_type = ret_st;
                        } else {
                            mod.values[inst.val_idx].spv_id = c_v4f;
                            mod.values[inst.val_idx].spv_type = t_v4f32;
                        }
                    };
                    pack_tex_ret(col);
                } else if ((cname.find("air.read_texture_2d_array") != std::string::npos ||
                            cname.find("air.read_texture_2d") != std::string::npos) && inst.args.size() >= 2) {
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t xy = get_val(get_val, inst.args[1]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t x0 = spv.alloc_id(), y0 = spv.alloc_id();
                    spv.emit_op(81, {t_u32, x0, xy, 0});
                    spv.emit_op(81, {t_u32, y0, xy, 1});
                    uint32_t z0 = spv.const_u32(0);
                    if (cname.find("array") != std::string::npos && inst.args.size() > 2) {
                        uint32_t zt = mod.values[inst.args[2]].type_id;
                        if (zt < mod.types.size() && mod.types[zt].kind == AirType::Int) {
                            z0 = get_val(get_val, inst.args[2]);
                        }
                    }
                    uint32_t xyz = spv.alloc_id();
                    spv.emit_op(80, {t_v3u32, xyz, x0, y0, z0});
                    uint32_t col = spv.alloc_id();
                    if (is_rw_tex_read_2d(inst, cname)) {
                        const bool is_sint = cname.find(".s.") != std::string::npos;
                        const bool is_uint = cname.find(".u.") != std::string::npos;
                        const uint32_t simg_t = is_sint ? t_simg_s : (is_uint ? t_simg_u : t_simg_f);
                        const uint32_t simg_var = is_sint ? var_simg_s : (is_uint ? var_simg_u : var_simg_f);
                        uint32_t img_ptr = spv.alloc_id();
                        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, simg_t), img_ptr, simg_var, tid32});
                        uint32_t img_obj = spv.alloc_id();
                        spv.emit_op(61, {simg_t, img_obj, img_ptr});
                        if (is_sint || is_uint) {
                            uint32_t icol = spv.alloc_id();
                            uint32_t iv_t = spv.type_vector(is_sint ? t_i32 : t_u32, 4);
                            spv.emit_op(98 /* OpImageRead */, {iv_t, icol, img_obj, xyz});
                            spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, icol});
                        } else {
                            spv.emit_op(98 /* OpImageRead */, {t_v4f32, col, img_obj, xyz});
                        }
                    } else {
                        const Tex2DView view = tex2d_view_for(cname);
                        uint32_t tex_ptr = spv.alloc_id();
                        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, view.img_t), tex_ptr, view.var, tid32});
                        uint32_t tex_obj = spv.alloc_id();
                        spv.emit_op(61, {view.img_t, tex_obj, tex_ptr});
                        uint32_t lod_arg = (cname.find("array") != std::string::npos) ? 3u : 2u;
                        uint32_t lod = spv.const_u32(0);
                        if (inst.args.size() > lod_arg) {
                            uint32_t lt = mod.values[inst.args[lod_arg]].type_id;
                            if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int) {
                                lod = get_val(get_val, inst.args[lod_arg]);
                            }
                        }
                        if (view.is_int) {
                            // Fetch with the integer texel type, then reuse the float-carrier packing below
                            // (it bitcasts back to the AIR integer vector).
                            uint32_t icol = spv.alloc_id();
                            spv.emit_op(95 /* OpImageFetch */, {view.texel_t, icol, tex_obj, xyz, 0x2 /* Lod */, lod});
                            spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, icol});
                        } else {
                            spv.emit_op(95 /* OpImageFetch */, {t_v4f32, col, tex_obj, xyz, 0x2 /* Lod */, lod});
                        }
                    }
                    auto pack_tex_ret = [&](uint32_t c_v4f) {
                        uint32_t ret_st = map_type(map_type, inst.explicit_type);
                        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
                            const auto& st = mod.types[inst.explicit_type];
                            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
                            if (!st.elems.empty()) {
                                uint32_t m0_air = st.elems[0];
                                uint32_t m0_spv = map_type(map_type, m0_air);
                                uint32_t m0_val = c_v4f;
                                if (m0_spv != t_v4f32 && m0_air < mod.types.size()) {
                                    const auto& m0t = mod.types[m0_air];
                                    if (m0t.kind == AirType::Vector && !m0t.elems.empty() && m0t.elems[0] < mod.types.size()) {
                                        if (mod.types[m0t.elems[0]].kind == AirType::Half) {
                                            m0_val = spv.alloc_id();
                                            spv.emit_op(115 /* OpFConvert */, {m0_spv, m0_val, c_v4f});
                                        } else if (mod.types[m0t.elems[0]].kind == AirType::Int) {
                                            m0_val = spv.alloc_id();
                                            spv.emit_op(124 /* OpBitcast */, {m0_spv, m0_val, c_v4f});
                                        }
                                    } else {
                                        m0_val = spv.const_null(m0_spv);
                                    }
                                }
                                fields.push_back(m0_val);
                                for (size_t mi = 1; mi < st.elems.size(); ++mi) {
                                    fields.push_back(spv.const_null(map_type(map_type, st.elems[mi])));
                                }
                            }
                            uint32_t pack = fields[1];
                            spv.emit_op(80 /* OpCompositeConstruct */, fields);
                            mod.values[inst.val_idx].spv_id = pack;
                            mod.values[inst.val_idx].spv_type = ret_st;
                        } else {
                            mod.values[inst.val_idx].spv_id = c_v4f;
                            mod.values[inst.val_idx].spv_type = t_v4f32;
                        }
                    };
                    pack_tex_ret(col);
                } else if ((cname.rfind("air.write_texture_2d", 0) == 0 && (var_simg_f != 0 || var_simg_u != 0)) ||
                           (cname.rfind("air.write_texture_3d", 0) == 0 && (var_simg3d_f != 0 || var_simg3d_u != 0))) {
                    // 2D: (tex, uint2 coord, [uint layer,] color, uint lod, access)
                    // 3D: (tex, uint3 coord, color, uint lod, access) -> binding 5
                    const bool is_3d = cname.rfind("air.write_texture_3d", 0) == 0;
                    bool is_arr = cname.rfind("air.write_texture_2d_array", 0) == 0;
                    bool is_int = cname.find(".u.") != std::string::npos || cname.find(".s.") != std::string::npos;
                    size_t color_arg = is_arr ? 3 : 2;
                    uint32_t img_t = is_3d ? (is_int ? t_simg3d_u : t_simg3d_f) : (is_int ? t_simg_u : t_simg_f);
                    uint32_t img_var = is_3d ? (is_int ? var_simg3d_u : var_simg3d_f) : (is_int ? var_simg_u : var_simg_f);
                    if (inst.args.size() <= color_arg || img_var == 0) {
                        fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                        break;
                    }
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t img_ptr = spv.alloc_id();
                    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStorageUniformConstant, img_t), img_ptr, img_var, tid32});
                    uint32_t img = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {img_t, img, img_ptr});
                    uint32_t xyz = 0;
                    if (is_3d) {
                        xyz = get_val(get_val, inst.args[1]);
                    } else {
                        uint32_t xy = get_val(get_val, inst.args[1]);
                        uint32_t x = spv.alloc_id(), y = spv.alloc_id();
                        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, x, xy, 0});
                        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, y, xy, 1});
                        uint32_t layer = is_arr ? get_val(get_val, inst.args[2]) : spv.const_u32(0);
                        xyz = spv.alloc_id();
                        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, xyz, x, y, layer});
                    }
                    uint32_t color = get_val(get_val, inst.args[color_arg]);
                    uint32_t want_t = is_int ? spv.type_vector(t_u32, 4) : t_v4f32;
                    uint32_t have_t = mod.values[inst.args[color_arg]].spv_type
                                          ? mod.values[inst.args[color_arg]].spv_type
                                          : map_type(map_type, mod.values[inst.args[color_arg]].type_id);
                    if (have_t != want_t) {
                        uint32_t cv = spv.alloc_id();
                        spv.emit_op(is_int ? 113 /* OpUConvert */ : 115 /* OpFConvert */, {want_t, cv, color});
                        color = cv;
                    }
                    if (!is_3d || (mod.values[inst.args[1]].spv_type ? mod.values[inst.args[1]].spv_type
                                                                      : map_type(map_type, mod.values[inst.args[1]].type_id)) == t_v3u32) {
                        xyz = write_coord(xyz);
                    }
                    spv.emit_op(99 /* OpImageWrite */, {img, xyz, color});
                } else if ((cname.rfind("air.gather_texture_2d_array.v4f32", 0) == 0 ||
                            cname.rfind("air.gather_texture_2d_array.u.v4i32", 0) == 0 ||
                            cname.rfind("air.gather_texture_2d_array.s.v4i32", 0) == 0) && inst.args.size() >= 7 &&
                           inst.val_idx != ~0u) {
                    // (tex, smp, float2 coord, uint layer, bool, int2 offset, int component, ...)
                    // Integer variants gather through the uint/int binding-0 alias and bitcast to the float carrier.
                    const auto& comp_v = mod.values[inst.args[6]];
                    const auto& off_v = mod.values[inst.args[5]];
                    bool off_zero = off_v.kind == AirValue::Const &&
                                    (off_v.is_null || (off_v.elems.empty() && off_v.data_words.empty() && off_v.u_val == 0));
                    if (comp_v.kind != AirValue::Const) {
                        fail_reason = "Unsupported gather (non-constant component)";
                        break;
                    }
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t smp_h = get_val(get_val, inst.args[1]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
                    spv.add_decorate(sid32, kSpvDecNonUniform);
                    const Tex2DView view = tex2d_view_for(cname);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, view.img_t), tex_ptr, view.var, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {view.img_t, tex_obj, tex_ptr});
                    uint32_t smp_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
                    uint32_t smp_obj = spv.alloc_id();
                    spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
                    uint32_t si = spv.alloc_id();
                    spv.emit_op(86 /* OpSampledImage */,
                                {view.is_int ? spv.type_sampled_image(view.img_t) : t_sampled_img, si, tex_obj, smp_obj});
                    uint32_t uv = get_val(get_val, inst.args[2]);
                    uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
                    spv.emit_op(81, {t_f32, u0, uv, 0});
                    spv.emit_op(81, {t_f32, v0, uv, 1});
                    uint32_t lf = spv.alloc_id();
                    spv.emit_op(112 /* OpConvertUToF */, {t_f32, lf, get_val(get_val, inst.args[3])});
                    uint32_t uvw = spv.alloc_id();
                    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3f32, uvw, u0, v0, lf});
                    uint32_t col = spv.alloc_id();
                    const uint32_t gather_t = view.is_int ? view.texel_t : t_v4f32;
                    const uint32_t gather_res = view.is_int ? spv.alloc_id() : col;
                    if (off_zero) {
                        spv.emit_op(96 /* OpImageGather */, {gather_t, gather_res, si, uvw, spv.const_u32(static_cast<uint32_t>(comp_v.u_val & 3))});
                    } else {
                        spv.add_capability(25 /* ImageGatherExtended */);
                        spv.emit_op(96 /* OpImageGather */, {gather_t, gather_res, si, uvw, spv.const_u32(static_cast<uint32_t>(comp_v.u_val & 3)),
                                                             0x10 /* Offset */, get_val(get_val, inst.args[5])});
                    }
                    if (view.is_int) spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, gather_res});
                    const bool int_gather = cname.find(".v4i32") != std::string::npos;
                    uint32_t ret_st = map_type(map_type, inst.explicit_type);
                    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct &&
                        !mod.types[inst.explicit_type].elems.empty()) {
                        const auto& st = mod.types[inst.explicit_type];
                        std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
                        uint32_t m0 = map_type(map_type, st.elems[0]);
                        uint32_t c0 = col;
                        if (m0 != t_v4f32) {
                            c0 = spv.alloc_id();
                            spv.emit_op(int_gather ? 124 /* OpBitcast */ : 115 /* OpFConvert */, {m0, c0, col});
                        }
                        fields.push_back(c0);
                        for (size_t mi = 1; mi < st.elems.size(); ++mi) fields.push_back(spv.const_null(map_type(map_type, st.elems[mi])));
                        spv.emit_op(80 /* OpCompositeConstruct */, fields);
                        mod.values[inst.val_idx].spv_id = fields[1];
                        mod.values[inst.val_idx].spv_type = ret_st;
                    } else {
                        mod.values[inst.val_idx].spv_id = col;
                        mod.values[inst.val_idx].spv_type = t_v4f32;
                    }
                } else if (cname.rfind("llvm.lifetime.", 0) == 0 || cname.rfind("llvm.dbg.", 0) == 0 ||
                           cname.rfind("llvm.assume", 0) == 0 || cname.rfind("llvm.experimental.noalias", 0) == 0 ||
                           cname == "llvm.donothing") {
                    // Optimizer hints without runtime semantics.
                } else if (cname.rfind("air.simdgroup.barrier", 0) == 0 || cname.rfind("air.wg.barrier", 0) == 0) {
                    // (mem_flags, scope): mem_flags bit0 = device, bit1 = threadgroup, bit2 = texture.
                    uint32_t flags = 0;
                    if (!inst.args.empty() && mod.values[inst.args[0]].kind == AirValue::Const) {
                        flags = static_cast<uint32_t>(mod.values[inst.args[0]].u_val);
                    }
                    uint32_t sem = 0;
                    if (flags & 1u) sem |= 0x40;   // UniformMemory (device buffers)
                    if (flags & 2u) sem |= 0x100;  // WorkgroupMemory
                    if (flags & 4u) sem |= 0x800;  // ImageMemory
                    if (sem) sem |= 0x8;           // AcquireRelease
                    bool simd = cname.rfind("air.simdgroup.barrier", 0) == 0;
                    if (fn.stage == ShaderStage::Compute) {
                        uint32_t exec_scope = simd ? 3u /* Subgroup */ : 2u /* Workgroup */;
                        uint32_t mem_scope = (flags & 1u) ? 1u /* Device */ : exec_scope;
                        if (simd) {
                            // simdgroup_barrier: Metal code issues it inside per-thread loops with differing trip
                            // counts (e.g. `for (i = tid; i < 216; i += 64)`), which Apple GPUs tolerate but an
                            // OpControlBarrier in non-uniform control flow hangs Adreno (DEVICE_LOST). SIMD lanes
                            // already execute in lockstep, so only the memory ordering is kept (OpMemoryBarrier is
                            // valid anywhere).
                            if (sem) spv.emit_op(225 /* OpMemoryBarrier */, {spv.const_u32(mem_scope), spv.const_u32(sem)});
                        } else {
                            spv.emit_op(224 /* OpControlBarrier */, {spv.const_u32(exec_scope), spv.const_u32(mem_scope), spv.const_u32(sem)});
                        }
                    } else if (sem) {
                        spv.emit_op(225 /* OpMemoryBarrier */, {spv.const_u32(1 /* Device */), spv.const_u32(sem)});
                    }
                } else if (cname.rfind("air.fence_texture", 0) == 0) {
                    // Read-write texture fence: order UAV image writes/atomics and reads in UCHE across device scope.
                    spv.emit_op(225 /* OpMemoryBarrier */, {spv.const_u32(1 /* Device */), spv.const_u32(0x800 | 0x8)});
                } else if (cname == "irconverter_discard") {
                    // irconverter_discard(cond): demote to helper when cond holds (see demote_fn).
                    if (fn.stage == ShaderStage::Fragment && demote_fn != 0) {
                        uint32_t c = spv.const_bool(true);
                        if (!inst.args.empty()) {
                            uint32_t a = get_val(get_val, inst.args[0]);
                            uint32_t at = mod.values[inst.args[0]].spv_type ? mod.values[inst.args[0]].spv_type
                                                                              : map_type(map_type, mod.values[inst.args[0]].type_id);
                            if (at == t_bool) {
                                c = a;
                            } else {
                                fail_reason = "irconverter_discard with a non-bool condition";
                                break;
                            }
                        }
                        spv.emit_op(57 /* OpFunctionCall */, {t_void, spv.alloc_id(), demote_fn, c});
                    }
                } else if (cname.rfind("air.simd_broadcast_first", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    // Value of the first active lane. Not an identity: "leader" code computes a value in one lane
                    // only (`if (simd_is_first()) base = atomic_add(...)`) and broadcasts it, and waterfall loops
                    // compare a lane's value with the broadcast one. Vertex shaders keep the identity (subgroup
                    // operations are not supported there on every device).
                    const uint32_t val = get_val(get_val, inst.args[0]);
                    const uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t elem_t = inst.explicit_type, lanes = 1;
                    if (elem_t < mod.types.size() && mod.types[elem_t].kind == AirType::Vector && !mod.types[elem_t].elems.empty()) {
                        lanes = mod.types[elem_t].count;
                        elem_t = mod.types[elem_t].elems[0];
                    }
                    const AirType* et = elem_t < mod.types.size() ? &mod.types[elem_t] : nullptr;
                    const bool is_bool = et && (et->kind == AirType::Bool || (et->kind == AirType::Int && et->bits == 1));
                    const bool is_int = et && et->kind == AirType::Int && !is_bool;
                    const bool is_ptr = et && et->kind == AirType::Pointer && rt == t_u64;
                    const bool is_half = et && et->kind == AirType::Half;
                    const bool is_f32 = et && et->kind == AirType::Float;
                    uint32_t res = 0;
                    if (fn.stage != ShaderStage::Vertex && var_sg_lane != 0 && (is_bool || is_int || is_ptr || is_half || is_f32)) {
                        // First active lane of this lane's 32-lane SIMD-group (see var_sg_lane), loop-free.
                        (void)lanes;
                        if ((is_int || is_ptr) && waterfall_bf(inst)) {
                            // Waterfall loop (see waterfall_bf): whole-wave first lane, wave-uniform result.
                            res = sg_xfer(338 /* OpGroupNonUniformBroadcastFirst */, val, rt, inst.explicit_type, 0);
                            CYP_LOGD("AIR2SPV", "%s: %s in a waterfall loop: wave-wide broadcast", fn.name.c_str(),
                                     cname.c_str());
                        } else {
                            res = sg_read_first_of(val, rt, inst.explicit_type, sg_ballot_vec(spv.const_bool(true)));
                        }
                    } else {
                        if (fn.stage != ShaderStage::Vertex) {
                            CYP_LOGW("AIR2SPV", "%s: %s on an unsupported operand type: lane value kept (identity)",
                                     fn.name.c_str(), cname.c_str());
                        }
                        res = val;
                    }
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname == "air.simd_is_helper_thread" && inst.val_idx != ~0u) {
                    // Helper invocation (quad padding or demoted by a discard); compute/vertex have none.
                    uint32_t h = spv.const_bool(false);
                    if (fs_helper_query) {
                        h = spv.alloc_id();
                        spv.emit_op(5381 /* OpIsHelperInvocationEXT */, {t_bool, h});
                    }
                    mod.values[inst.val_idx].spv_id = h;
                    mod.values[inst.val_idx].spv_type = t_bool;
                } else if ((cname.rfind("air.atomic.global.", 0) == 0 || cname.rfind("air.atomic.local.", 0) == 0) &&
                           inst.args.size() >= 2 && inst.val_idx != ~0u) {
                    // air.atomic.<space>.<op>.<s|u>.<type>(ptr, val, order, scope, volatile)
                    std::string rest = cname.substr(cname.find('.', 11) + 1);
                    std::string opn = rest.substr(0, rest.find('.'));
                    bool is_signed = rest.find(".s.") != std::string::npos;
                    uint16_t op = 0;
                    if (opn == "add") op = 234;
                    else if (opn == "sub") op = 235;
                    else if (opn == "and") op = 240;
                    else if (opn == "or") op = 241;
                    else if (opn == "xor") op = 242;
                    else if (opn == "xchg") op = 229;
                    else if (opn == "min") op = is_signed ? 236 : 237;
                    else if (opn == "max") op = is_signed ? 238 : 239;
                    uint32_t pvi = inst.args[0];
                    bool wg_ptr = local_ptrs.count(pvi) && local_ptrs[pvi].storage == kSpvStorageWorkgroup;
                    if (op == 0 || (local_ptrs.count(pvi) && !wg_ptr)) {
                        fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                    } else {
                        uint32_t rt = map_type(map_type, inst.explicit_type);
                        uint32_t ptr_id = 0;
                        uint32_t scope = 1 /* Device */;
                        if (wg_ptr) {
                            ptr_id = local_ptrs[pvi].spv_ptr;
                            scope = 2 /* Workgroup */;
                        } else {
                            ptr_id = spv.alloc_id();
                            spv.emit_op(120 /* OpConvertUToPtr */, {spv.type_pointer(kSpvStoragePhysicalStorageBuffer, rt), ptr_id,
                                                                    store_addr(get_val(get_val, pvi))});
                        }
                        uint32_t res = spv.alloc_id();
                        spv.emit_op(op, {rt, res, ptr_id, spv.const_u32(scope), spv.const_u32(0), get_val(get_val, inst.args[1])});
                        mod.values[inst.val_idx].spv_id = res;
                        mod.values[inst.val_idx].spv_type = rt;
                    }
                } else if ((cname.rfind("air.fast_atan.", 0) == 0 || cname.rfind("air.atan.", 0) == 0 ||
                            cname.rfind("air.fast_acos.", 0) == 0 || cname.rfind("air.acos.", 0) == 0 ||
                            cname.rfind("air.fast_asin.", 0) == 0 || cname.rfind("air.asin.", 0) == 0) &&
                           !inst.args.empty() && inst.val_idx != ~0u) {
                    uint32_t ext = cname.find("atan") != std::string::npos ? 18u : (cname.find("acos") != std::string::npos ? 17u : 16u);
                    mod.values[inst.val_idx].spv_id = glsl1(ext, get_val(get_val, inst.args[0]));
                    mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                } else if (cname == "air.atomic.fence") {
                    spv.emit_op(225 /* OpMemoryBarrier */, {spv.const_u32(1 /* Device */), spv.const_u32(0x8 | 0x40 | 0x100 | 0x800)});
                } else if ((cname.rfind("air.fast_tan.", 0) == 0 || cname.rfind("air.tan.", 0) == 0) && !inst.args.empty() &&
                           inst.val_idx != ~0u) {
                    mod.values[inst.val_idx].spv_id = glsl1(15 /* Tan */, get_val(get_val, inst.args[0]));
                    mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                } else if (cname.rfind("air.reverse_bits.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(204 /* OpBitReverse */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if ((cname.rfind("air.simd_or.", 0) == 0 || cname.rfind("air.simd_and.", 0) == 0 ||
                            cname.rfind("air.simd_xor.", 0) == 0 || cname.rfind("air.simd_max.", 0) == 0 ||
                            cname.rfind("air.simd_min.", 0) == 0 || cname.rfind("air.simd_sum.", 0) == 0 ||
                            cname == "air.simd_any" || cname == "air.simd_all") &&
                           !inst.args.empty() && inst.val_idx != ~0u && fn.stage == ShaderStage::Vertex) {
                    // Vertex stage: Adreno exposes no subgroup operations there, so every vertex invocation is
                    // treated as a one-lane SIMD-group and the reduction over it is the value itself. The game's
                    // vertex uses (vs:087fa3ce9f79 / vs:6b4f3350ece4) are scalarization loops,
                    // `m = simd_or(own); while (m) { i = ctz(m); m &= m - 1; if (own & (1 << i)) ... }`, whose
                    // result does not depend on the SIMD-group width (docs/workarounds.md section 10).
                    mod.values[inst.val_idx].spv_id = get_val(get_val, inst.args[0]);
                    mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                } else if ((cname.rfind("air.simd_or.", 0) == 0 || cname.rfind("air.simd_and.", 0) == 0 ||
                            cname.rfind("air.simd_xor.", 0) == 0 || cname.rfind("air.simd_max.", 0) == 0 ||
                            cname.rfind("air.simd_min.", 0) == 0 || cname.rfind("air.simd_sum.", 0) == 0) &&
                           !inst.args.empty() && inst.val_idx != ~0u && fn.stage != ShaderStage::Vertex) {
                    // Subgroup reductions (fragment/compute only; Adreno lacks subgroup ops in vertex).
                    bool is_f = cname.find(".f") != std::string::npos && cname.find(".u.") == std::string::npos &&
                                cname.find(".s.") == std::string::npos;
                    bool is_s = cname.find(".s.") != std::string::npos;
                    uint16_t op = 0;
                    if (cname.rfind("air.simd_or.", 0) == 0) op = 360;
                    else if (cname.rfind("air.simd_and.", 0) == 0) op = 359;
                    else if (cname.rfind("air.simd_xor.", 0) == 0) op = 361;
                    else if (cname.rfind("air.simd_max.", 0) == 0) op = is_f ? 358 : (is_s ? 356 : 357);
                    else if (cname.rfind("air.simd_min.", 0) == 0) op = is_f ? 355 : (is_s ? 353 : 354);
                    else op = is_f ? 350 : 349;  // sum
                    spv.add_capability(61 /* GroupNonUniform */);
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    const uint32_t val = get_val(get_val, inst.args[0]);
                    // Identity of the reduction for the types the game reduces (u32 / i32 as u32, f32); 0 = none.
                    uint32_t ident = 0;
                    if (rt == t_u32 || rt == t_f32) {
                        switch (op) {
                            case 349: case 350: case 360: case 361: case 357: ident = spv.const_null(rt); break;
                            case 359: case 354: ident = spv.const_u32(0xFFFFFFFFu); break;           // and, umin
                            case 356: ident = spv.const_u32(0x80000000u); break;                     // smax
                            case 353: ident = spv.const_u32(0x7FFFFFFFu); break;                     // smin
                            case 358: ident = spv.const_f32(-std::numeric_limits<float>::infinity()); break;
                            case 355: ident = spv.const_f32(std::numeric_limits<float>::infinity()); break;
                            default: break;
                        }
                    }
                    if (subgroup_clustered_supported() || ident == 0) {
                        // Reduction over the 32-lane SIMD-group (consecutive wave lanes), see var_sg_lane.
                        spv.add_capability(67 /* GroupNonUniformClustered */);
                        spv.emit_op(op, {rt, res, spv.const_u32(3 /* Subgroup */), 3 /* ClusteredReduce */, val,
                                         spv.const_u32(32)});
                    } else {
                        // No clustered operations on this device (Qualcomm's driver; its compiler crashes on one):
                        // the same result from two reductions over the whole 64-lane wave, each seeing the lanes of
                        // one 32-lane cluster and the reduction's identity for the others, picked by the lane's own
                        // cluster. Same two-cluster model as sg_cluster_read.
                        spv.add_capability(63 /* GroupNonUniformArithmetic */);
                        const uint32_t in0 = spv.alloc_id();
                        spv.emit_op(176 /* OpULessThan */, {t_bool, in0, sg_wave_lane(), spv.const_u32(32)});
                        const uint32_t m0 = spv.alloc_id(), m1 = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {rt, m0, in0, val, ident});
                        spv.emit_op(169 /* OpSelect */, {rt, m1, in0, ident, val});
                        const uint32_t r0 = spv.alloc_id(), r1 = spv.alloc_id();
                        spv.emit_op(op, {rt, r0, spv.const_u32(3 /* Subgroup */), 0 /* Reduce */, m0});
                        spv.emit_op(op, {rt, r1, spv.const_u32(3 /* Subgroup */), 0 /* Reduce */, m1});
                        spv.emit_op(169 /* OpSelect */, {rt, res, in0, r0, r1});
                    }
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.rfind("air.simd_ballot.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u &&
                           fn.stage != ShaderStage::Vertex) {
                    // Bit i = lane i of this lane's 32-lane SIMD-group (see var_sg_lane); a 64-bit simd_vote has
                    // the same 32 bits zero-extended.
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = sg_ballot_word(get_val(get_val, inst.args[0]));
                    if (rt == t_u64) {
                        uint32_t r64 = spv.alloc_id();
                        spv.emit_op(113 /* OpUConvert */, {t_u64, r64, res});
                        res = r64;
                    } else if (rt != t_u32) {
                        fail_reason = "Unsupported simd_ballot result type";
                    }
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.rfind("air.get_num_mip_levels_texture_2d", 0) == 0 && !inst.args.empty() &&
                           inst.val_idx != ~0u) {
                    spv.add_capability(50 /* ImageQuery */);
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(106 /* OpImageQueryLevels */, {t_u32, res, tex_obj});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if ((cname.rfind("air.get_width_texture_2d", 0) == 0 || cname.rfind("air.get_height_texture_2d", 0) == 0 ||
                            cname.rfind("air.get_array_size_texture_2d_array", 0) == 0) &&
                           !inst.args.empty() && inst.val_idx != ~0u) {
                    spv.add_capability(50 /* ImageQuery */);
                    uint32_t tex_h = get_val(get_val, inst.args[0]);
                    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
                    uint32_t lod = spv.const_u32(0);
                    if (inst.args.size() > 1) {
                        uint32_t lt = mod.values[inst.args[1]].type_id;
                        if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int && mod.types[lt].bits == 32) {
                            lod = get_val(get_val, inst.args[1]);
                        }
                    }
                    uint32_t sz = spv.alloc_id();
                    spv.emit_op(103 /* OpImageQuerySizeLod */, {t_v3u32, sz, tex_obj, lod});
                    uint32_t comp = cname.find("get_width") != std::string::npos ? 0u : (cname.find("get_height") != std::string::npos ? 1u : 2u);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, res, sz, comp});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if ((cname.rfind("air.ctz.", 0) == 0 || cname.rfind("llvm.cttz.", 0) == 0) && !inst.args.empty() &&
                           inst.val_idx != ~0u) {
                    // FindILsb returns -1 for 0, Metal ctz returns the bit width: select it explicitly.
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t a = get_val(get_val, inst.args[0]);
                    uint32_t lsb = spv.alloc_id();
                    spv.emit_op(12 /* OpExtInst */, {rt, lsb, glsl_ext, 73 /* FindILsb */, a});
                    if (rt == t_u32) {
                        uint32_t is0 = spv.alloc_id();
                        spv.emit_op(170 /* OpIEqual */, {t_bool, is0, a, spv.const_u32(0)});
                        uint32_t res = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {t_u32, res, is0, spv.const_u32(32), lsb});
                        lsb = res;
                    }
                    mod.values[inst.val_idx].spv_id = lsb;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.rfind("llvm.ctpop.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(205 /* OpBitCount */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname == "air.simd_is_first" && inst.val_idx != ~0u && fn.stage != ShaderStage::Vertex &&
                           var_sg_lane != 0) {
                    // Lowest active lane of the 32-lane SIMD-group.
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(170 /* OpIEqual */, {t_bool, res, sg_wave_lane(), sg_first_lane()});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_bool;
                } else if (cname.rfind("llvm.abs.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    mod.values[inst.val_idx].spv_id = glsl1(5 /* SAbs */, get_val(get_val, inst.args[0]));
                    mod.values[inst.val_idx].spv_type = map_type(map_type, inst.explicit_type);
                } else if (cname.rfind("air.popcount.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(205 /* OpBitCount */, {rt, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else if (cname.rfind("llvm.bitreverse.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u &&
                           map_type(map_type, inst.explicit_type) == t_u32) {
                    // Vulkan OpBitReverse is 32-bit only.
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(204 /* OpBitReverse */, {t_u32, res, get_val(get_val, inst.args[0])});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if (cname.rfind("air.clz.", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u &&
                           map_type(map_type, inst.explicit_type) == t_u32) {
                    // clz(x) = 31 - FindUMsb(x); FindUMsb(0) == -1 gives clz(0) == 32 as Metal requires.
                    uint32_t msb = spv.alloc_id();
                    spv.emit_op(12 /* OpExtInst */, {t_u32, msb, glsl_ext, 75 /* FindUMsb */, get_val(get_val, inst.args[0])});
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(130 /* OpISub */, {t_u32, res, spv.const_u32(31), msb});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if ((cname == "air.simd_any" || cname == "air.simd_all") && !inst.args.empty() &&
                           inst.val_idx != ~0u && fn.stage != ShaderStage::Vertex && var_sg_lane != 0) {
                    // Over the 32-lane SIMD-group: any = some active lane set, all = no active lane clear.
                    const bool any = cname == "air.simd_any";
                    uint32_t p = get_val(get_val, inst.args[0]);
                    if (!any) {
                        uint32_t np = spv.alloc_id();
                        spv.emit_op(168 /* OpLogicalNot */, {t_bool, np, p});
                        p = np;
                    }
                    uint32_t w = sg_ballot_word(p);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(any ? 171 /* OpINotEqual */ : 170 /* OpIEqual */, {t_bool, res, w, spv.const_u32(0)});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_bool;
                } else if ((cname.rfind("llvm.fshl.i32", 0) == 0 || cname.rfind("llvm.fshr.i32", 0) == 0) &&
                           inst.args.size() >= 3 && inst.val_idx != ~0u) {
                    // Funnel shifts: fshl(a, b, s) = (a << s) | (b >> (32 - s)), s mod 32; s == 0 -> a.
                    // (b >> 1) >> (31 - s) avoids the undefined shift by 32.
                    const bool left = cname.rfind("llvm.fshl", 0) == 0;
                    uint32_t a = get_val(get_val, inst.args[0]);
                    uint32_t b = get_val(get_val, inst.args[1]);
                    uint32_t s = spv.alloc_id();
                    spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, s, get_val(get_val, inst.args[2]), spv.const_u32(31)});
                    uint32_t inv = spv.alloc_id();
                    spv.emit_op(130 /* OpISub */, {t_u32, inv, spv.const_u32(31), s});
                    uint32_t hi = spv.alloc_id(), lo = spv.alloc_id(), t1 = spv.alloc_id(), res = spv.alloc_id();
                    if (left) {
                        spv.emit_op(196 /* OpShiftLeftLogical */, {t_u32, hi, a, s});
                        spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, t1, b, spv.const_u32(1)});
                        spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, lo, t1, inv});
                    } else {
                        // fshr(a, b, s) = (b >> s) | (a << (32 - s)); s == 0 -> b.
                        spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, lo, b, s});
                        spv.emit_op(196 /* OpShiftLeftLogical */, {t_u32, t1, a, spv.const_u32(1)});
                        spv.emit_op(196 /* OpShiftLeftLogical */, {t_u32, hi, t1, inv});
                    }
                    spv.emit_op(197 /* OpBitwiseOr */, {t_u32, res, hi, lo});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if (cname.rfind("air.store.device_coherent.i32", 0) == 0 && inst.args.size() >= 2) {
                    // Coherent device store: a relaxed device-scope atomic store is visible to other workgroups.
                    uint32_t pvi = inst.args[0], vvi = inst.args[1];
                    if (!mod.values[pvi].is_physical_ptr && mod.values[vvi].is_physical_ptr) std::swap(pvi, vvi);
                    uint32_t ptr_id = spv.alloc_id();
                    spv.emit_op(120 /* OpConvertUToPtr */, {spv.type_pointer(kSpvStoragePhysicalStorageBuffer, t_u32), ptr_id,
                                                            store_addr(get_val(get_val, pvi))});
                    spv.emit_op(228 /* OpAtomicStore */, {ptr_id, spv.const_u32(1 /* Device */), spv.const_u32(0), get_val(get_val, vvi)});
                } else if (cname.rfind("air.load.device_coherent.i32", 0) == 0 && !inst.args.empty() && inst.val_idx != ~0u) {
                    uint32_t ptr_id = spv.alloc_id();
                    spv.emit_op(120 /* OpConvertUToPtr */, {spv.type_pointer(kSpvStoragePhysicalStorageBuffer, t_u32), ptr_id,
                                                            guard_addr(get_val(get_val, inst.args[0]))});
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(227 /* OpAtomicLoad */, {t_u32, res, ptr_id, spv.const_u32(1 /* Device */), spv.const_u32(0)});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if ((cname.rfind("air.get_width_texture_3d", 0) == 0 || cname.rfind("air.get_height_texture_3d", 0) == 0 ||
                            cname.rfind("air.get_depth_texture_3d", 0) == 0) &&
                           !inst.args.empty() && inst.val_idx != ~0u && var_tex3d != 0) {
                    spv.add_capability(50 /* ImageQuery */);
                    uint32_t tid32 = emit_slot32(get_val(get_val, inst.args[0]), kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img3d), tex_ptr, var_tex3d, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {t_img3d, tex_obj, tex_ptr});
                    uint32_t lod = spv.const_u32(0);
                    if (inst.args.size() > 1) {
                        uint32_t lt = mod.values[inst.args[1]].type_id;
                        if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int && mod.types[lt].bits == 32) {
                            lod = get_val(get_val, inst.args[1]);
                        }
                    }
                    uint32_t sz = spv.alloc_id();
                    spv.emit_op(103 /* OpImageQuerySizeLod */, {t_v3u32, sz, tex_obj, lod});
                    uint32_t comp = cname.find("get_width") != std::string::npos ? 0u : (cname.find("get_height") != std::string::npos ? 1u : 2u);
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, res, sz, comp});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if (cname.rfind("air.get_num_mip_levels_texture_3d", 0) == 0 && !inst.args.empty() &&
                           inst.val_idx != ~0u && var_tex3d != 0) {
                    spv.add_capability(50 /* ImageQuery */);
                    uint32_t tid32 = emit_slot32(get_val(get_val, inst.args[0]), kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t tex_ptr = spv.alloc_id();
                    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img3d), tex_ptr, var_tex3d, tid32});
                    uint32_t tex_obj = spv.alloc_id();
                    spv.emit_op(61, {t_img3d, tex_obj, tex_ptr});
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(106 /* OpImageQueryLevels */, {t_u32, res, tex_obj});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = t_u32;
                } else if (cname.rfind("air.atomic_", 0) == 0 && cname.find("_explicit_texture_2d") != std::string::npos &&
                           var_simg_r32u != 0 && inst.args.size() >= 4) {
                    // air.atomic_fetch_<op>_explicit_texture_2d[_array].u.v4i32(tex, uint2 coord, [uint layer,] value, order, scope)
                    const bool is_arr = cname.find("texture_2d_array") != std::string::npos;
                    const std::string opn = cname.substr(11, cname.find("_explicit") - 11);  // "fetch_add", "exchange", ...
                    const bool sgn = cname.find(".s.") != std::string::npos;
                    uint16_t op = 0;
                    if (opn == "fetch_add") op = 234;
                    else if (opn == "fetch_sub") op = 235;
                    else if (opn == "fetch_and") op = 240;
                    else if (opn == "fetch_or") op = 241;
                    else if (opn == "fetch_xor") op = 242;
                    else if (opn == "fetch_min") op = sgn ? 236 : 237;
                    else if (opn == "fetch_max") op = sgn ? 238 : 239;
                    else if (opn == "exchange") op = 229;
                    const size_t val_arg = is_arr ? 3 : 2;
                    if (op == 0 || inst.args.size() <= val_arg) {
                        fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                        break;
                    }
                    uint32_t tid32 = emit_slot32(get_val(get_val, inst.args[0]), kTexGpuIdBase);
                    spv.add_decorate(tid32, kSpvDecNonUniform);
                    uint32_t img_ptr = spv.alloc_id();
                    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStorageUniformConstant, t_simg_r32u), img_ptr,
                                                         var_simg_r32u, tid32});
                    spv.add_decorate(img_ptr, kSpvDecNonUniform);
                    uint32_t xy = get_val(get_val, inst.args[1]);
                    uint32_t x = spv.alloc_id(), y = spv.alloc_id();
                    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, x, xy, 0});
                    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, y, xy, 1});
                    uint32_t layer = is_arr ? get_val(get_val, inst.args[2]) : spv.const_u32(0);
                    uint32_t xyz = spv.alloc_id();
                    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, xyz, x, y, layer});
                    uint32_t texel = spv.alloc_id();
                    xyz = write_coord(xyz);
                    spv.emit_op(60 /* OpImageTexelPointer */, {spv.type_pointer(11 /* Image */, t_u32), texel, img_ptr, xyz,
                                                               spv.const_u32(0)});
                    spv.add_decorate(texel, kSpvDecNonUniform);
                    uint32_t v = get_val(get_val, inst.args[val_arg]);
                    const AirValue& vv = mod.values[inst.args[val_arg]];
                    if (vv.type_id < mod.types.size() && mod.types[vv.type_id].kind == AirType::Vector) {
                        uint32_t v0 = spv.alloc_id();
                        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, v0, v, 0});
                        v = v0;
                    }
                    uint32_t old = spv.alloc_id();
                    spv.emit_op(op, {t_u32, old, texel, spv.const_u32(1 /* Device */), spv.const_u32(0), v});
                    if (inst.val_idx != ~0u) {
                        uint32_t v4 = spv.alloc_id();
                        spv.emit_op(80 /* OpCompositeConstruct */, {t_v4u32, v4, old, spv.const_u32(0), spv.const_u32(0), spv.const_u32(0)});
                        uint32_t carrier = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {t_v4f32, carrier, v4});
                        pack_v4_result(inst, carrier);
                    }
                } else if ((cname.rfind("air.read_texture_buffer_1d", 0) == 0 || cname.rfind("air.write_texture_buffer_1d", 0) == 0 ||
                            (cname.rfind("air.atomic_", 0) == 0 && cname.find("_explicit_texture_buffer_1d") != std::string::npos)) &&
                           inst.args.size() >= 2) {
                    // Texture buffers live in buffer memory: table[slot] = {u64 addr, u32 elems, u32 bpp | kind << 8}
                    // (metal_runtime TexBufEntry). Out-of-range elements read 0 (null page) and write to a sink.
                    const bool is_read = cname.rfind("air.read_", 0) == 0;
                    const bool is_write = cname.rfind("air.write_", 0) == 0;
                    const bool is_atomic = !is_read && !is_write;
                    const bool float_res = cname.find(".v4f") != std::string::npos;
                    auto is_vec = [&](uint32_t vi) {
                        const uint32_t ti = mod.values[vi].type_id;
                        return ti < mod.types.size() && mod.types[ti].kind == AirType::Vector;
                    };
                    uint32_t coord_vi = inst.args[1];
                    uint32_t data_vi = inst.args.size() > 2 ? inst.args[2] : 0;
                    if (is_write && inst.args.size() > 2 && is_vec(inst.args[1]) && !is_vec(inst.args[2])) {
                        std::swap(coord_vi, data_vi);  // (tex, color, coord, ...) ordering
                    }
                    if ((is_write || is_atomic) && inst.args.size() < 3) {
                        fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                        break;
                    }
                    uint16_t aop = 0;
                    if (is_atomic) {
                        const std::string opn = cname.substr(11, cname.find("_explicit") - 11);
                        const bool sgn = cname.find(".s.") != std::string::npos;
                        if (opn == "fetch_add") aop = 234;
                        else if (opn == "fetch_sub") aop = 235;
                        else if (opn == "fetch_and") aop = 240;
                        else if (opn == "fetch_or") aop = 241;
                        else if (opn == "fetch_xor") aop = 242;
                        else if (opn == "fetch_min") aop = sgn ? 236 : 237;
                        else if (opn == "fetch_max") aop = sgn ? 238 : 239;
                        else if (opn == "exchange") aop = 229;
                        if (aop == 0) {
                            fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                            break;
                        }
                    }
                    auto u32c = [&](uint32_t c) { return spv.const_u32(c); };
                    auto op2 = [&](uint16_t opc, uint32_t ty, uint32_t a, uint32_t b) {
                        uint32_t r = spv.alloc_id();
                        spv.emit_op(opc, {ty, r, a, b});
                        return r;
                    };
                    // Table entry.
                    uint32_t slot = spv.alloc_id();
                    emit_slot64(slot, get_val(get_val, inst.args[0]), kTexGpuIdBase);
                    uint32_t pcp = spv.alloc_id();
                    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStoragePushConstant, t_u64), pcp, var_pc, u32c(4)});
                    uint32_t tbl = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {t_u64, tbl, pcp});
                    uint32_t ent = op2(128 /* OpIAdd */, t_u64, tbl, op2(132 /* OpIMul */, t_u64, slot, spv.const_u64(16)));
                    uint32_t base = emit_phys_load(t_u64, 8, ent);
                    uint32_t elems = emit_phys_load(t_u32, 4, op2(128, t_u64, ent, spv.const_u64(8)));
                    uint32_t meta = emit_phys_load(t_u32, 4, op2(128, t_u64, ent, spv.const_u64(12)));
                    uint32_t bpp = op2(199 /* OpBitwiseAnd */, t_u32, meta, u32c(0xFF));
                    uint32_t kind = op2(199, t_u32, op2(194 /* OpShiftRightLogical */, t_u32, meta, u32c(8)), u32c(0xFF));
                    // Element address (word aligned) and byte shift.
                    uint32_t coord = get_val(get_val, coord_vi);
                    {
                        uint32_t ct = mod.values[coord_vi].spv_type ? mod.values[coord_vi].spv_type
                                                                    : map_type(map_type, mod.values[coord_vi].type_id);
                        if (ct != t_u32) {
                            uint32_t cv = spv.alloc_id();
                            spv.emit_op(113 /* OpUConvert */, {t_u32, cv, coord});
                            coord = cv;
                        }
                    }
                    uint32_t inb = op2(176 /* OpULessThan */, t_bool, coord, elems);
                    uint32_t coord64 = spv.alloc_id();
                    spv.emit_op(113 /* OpUConvert */, {t_u64, coord64, coord});
                    uint32_t bpp64 = spv.alloc_id();
                    spv.emit_op(113 /* OpUConvert */, {t_u64, bpp64, bpp});
                    uint32_t boff = op2(132 /* OpIMul */, t_u64, coord64, bpp64);
                    uint32_t waddr = op2(128 /* OpIAdd */, t_u64, base, op2(199, t_u64, boff, spv.const_u64(~3ull)));
                    uint32_t boff32 = spv.alloc_id();
                    spv.emit_op(113 /* OpUConvert */, {t_u32, boff32, boff});
                    uint32_t sh = op2(132 /* OpIMul */, t_u32, op2(199, t_u32, boff32, u32c(3)), u32c(8));
                    uint32_t ret_carrier = 0;
                    if (is_read) {
                        // OOB / unpublished -> address 0 (null guard page reads zero).
                        uint32_t raddr = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {t_u64, raddr, inb, waddr, spv.const_u64(0)});
                        uint32_t word = emit_phys_load(t_u32, 4, raddr);
                        uint32_t b0 = op2(199, t_u32, op2(194, t_u32, word, sh), u32c(0xFF));
                        auto byte_k = [&](uint32_t k) { return op2(199, t_u32, op2(194, t_u32, word, u32c(8 * k)), u32c(0xFF)); };
                        uint32_t one_bits = float_res ? 0x3f800000u : 1u;
                        auto unorm = [&](uint32_t bv) {
                            uint32_t f = spv.alloc_id();
                            spv.emit_op(112 /* OpConvertUToF */, {t_f32, f, bv});
                            uint32_t fs = op2(133 /* OpFMul */, t_f32, f, spv.const_f32(1.0f / 255.0f));
                            uint32_t bits = spv.alloc_id();
                            spv.emit_op(124 /* OpBitcast */, {t_u32, bits, fs});
                            return bits;
                        };
                        auto vec4 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(80 /* OpCompositeConstruct */, {t_v4u32, r, a, b, c, d});
                            return r;
                        };
                        uint32_t z = u32c(0);
                        uint32_t v_raw = vec4(word, z, z, u32c(one_bits));
                        uint32_t v_r8n = vec4(unorm(b0), z, z, u32c(0x3f800000u));
                        uint32_t v_r8u = vec4(b0, z, z, u32c(one_bits));
                        uint32_t v_rgba8n = vec4(unorm(byte_k(0)), unorm(byte_k(1)), unorm(byte_k(2)), unorm(byte_k(3)));
                        uint32_t v_rgba8u = vec4(byte_k(0), byte_k(1), byte_k(2), byte_k(3));
                        // 16-bit kinds: element = half-word at the (2-byte aligned) shift.
                        uint32_t h0 = op2(199, t_u32, op2(194, t_u32, word, sh), u32c(0xFFFF));
                        uint32_t h0f = spv.alloc_id();
                        spv.emit_op(112 /* OpConvertUToF */, {t_f32, h0f, h0});
                        uint32_t r16n = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {t_u32, r16n, op2(133 /* OpFMul */, t_f32, h0f, spv.const_f32(1.0f / 65535.0f))});
                        uint32_t h2 = spv.alloc_id();
                        spv.emit_op(12 /* OpExtInst */, {spv.type_vector(t_f32, 2), h2, glsl_ext, 62 /* UnpackHalf2x16 */, h0});
                        uint32_t hx = spv.alloc_id();
                        spv.emit_op(81 /* OpCompositeExtract */, {t_f32, hx, h2, 0});
                        uint32_t r16f = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {t_u32, r16f, hx});
                        uint32_t v_r16n = vec4(r16n, z, z, u32c(0x3f800000u));
                        uint32_t v_r16u = vec4(h0, z, z, u32c(one_bits));
                        uint32_t v_r16f = vec4(r16f, z, z, u32c(0x3f800000u));
                        uint32_t res = v_raw;
                        auto pick = [&](uint32_t k, uint32_t v) {
                            uint32_t is_k = op2(170 /* OpIEqual */, t_bool, kind, u32c(k));
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(169 /* OpSelect */, {t_v4u32, r, is_k, v, res});
                            res = r;
                        };
                        pick(3, v_r8n);
                        pick(4, v_r8u);
                        pick(5, v_rgba8n);
                        pick(6, v_rgba8u);
                        pick(7, v_r16n);
                        pick(8, v_r16u);
                        pick(9, v_r16f);
                        ret_carrier = spv.alloc_id();
                        spv.emit_op(124 /* OpBitcast */, {t_v4f32, ret_carrier, res});
                    } else {
                        // Sink for out-of-range writes: the null buffer's write sink, above everything a redirected
                        // read (base & (kNullGuardLimit - 1), plus guarded offsets) can reach.
                        uint32_t sink = op2(128 /* OpIAdd */, t_u64, null_bda, spv.const_u64(kWriteSinkOffset));
                        uint32_t addr = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {t_u64, addr, inb, waddr, sink});
                        if (thread_inactive != 0) {
                            uint32_t a2 = spv.alloc_id();
                            spv.emit_op(169 /* OpSelect */, {t_u64, a2, thread_inactive, write_sink, addr});
                            addr = a2;
                        }
                        uint32_t ptr = spv.alloc_id();
                        spv.emit_op(120 /* OpConvertUToPtr */, {spv.type_pointer(kSpvStoragePhysicalStorageBuffer, t_u32), ptr, addr});
                        uint32_t dv = get_val(get_val, data_vi);
                        uint32_t dt = mod.values[data_vi].spv_type ? mod.values[data_vi].spv_type
                                                                  : map_type(map_type, mod.values[data_vi].type_id);
                        if (is_atomic) {
                            uint32_t v = dv;
                            if (is_vec(data_vi)) {
                                v = spv.alloc_id();
                                spv.emit_op(81 /* OpCompositeExtract */, {t_u32, v, dv, 0});
                            }
                            uint32_t old = spv.alloc_id();
                            spv.emit_op(aop, {t_u32, old, ptr, u32c(1 /* Device */), u32c(0), v});
                            uint32_t v4 = spv.alloc_id();
                            spv.emit_op(80 /* OpCompositeConstruct */, {t_v4u32, v4, old, u32c(0), u32c(0), u32c(0)});
                            ret_carrier = spv.alloc_id();
                            spv.emit_op(124 /* OpBitcast */, {t_v4f32, ret_carrier, v4});
                        } else {
                            // Encode the texel for every kind, then merge it into its word: full-word kinds
                            // replace the word (AND 0, OR value), byte kinds clear and set their byte.
                            uint32_t cf = 0, cu = 0;  // float view / uint view of the color
                            bool data_is_float = dt == t_v4f32;
                            {
                                const uint32_t ti = mod.values[data_vi].type_id;
                                if (ti < mod.types.size() && mod.types[ti].kind == AirType::Vector && !mod.types[ti].elems.empty() &&
                                    mod.types[ti].elems[0] < mod.types.size()) {
                                    const auto k = mod.types[mod.types[ti].elems[0]].kind;
                                    data_is_float = k == AirType::Float || k == AirType::Half;
                                }
                            }
                            if (data_is_float) {
                                cf = dv;
                                if (dt != t_v4f32) {
                                    cf = spv.alloc_id();
                                    spv.emit_op(115 /* OpFConvert */, {t_v4f32, cf, dv});
                                }
                                cu = spv.alloc_id();
                                spv.emit_op(124 /* OpBitcast */, {t_v4u32, cu, cf});
                            } else {
                                cu = dv;
                                if (dt != t_v4u32) {
                                    cu = spv.alloc_id();
                                    spv.emit_op(113 /* OpUConvert */, {t_v4u32, cu, dv});
                                }
                                cf = spv.alloc_id();
                                spv.emit_op(112 /* OpConvertUToF */, {t_v4f32, cf, cu});
                            }
                            auto comp = [&](uint32_t v, uint32_t ty, uint32_t k) {
                                uint32_t r = spv.alloc_id();
                                spv.emit_op(81 /* OpCompositeExtract */, {ty, r, v, k});
                                return r;
                            };
                            uint32_t w_raw = comp(cu, t_u32, 0);
                            uint32_t packn = spv.alloc_id();
                            spv.emit_op(12 /* OpExtInst */, {t_u32, packn, glsl_ext, 55 /* PackUnorm4x8 */, cf});
                            auto ubyte = [&](uint32_t k) {
                                return op2(196 /* OpShiftLeftLogical */, t_u32, op2(199, t_u32, comp(cu, t_u32, k), u32c(0xFF)),
                                           u32c(8 * k));
                            };
                            uint32_t w_rgba8u = op2(197, t_u32, op2(197, t_u32, ubyte(0), ubyte(1)), op2(197, t_u32, ubyte(2), ubyte(3)));
                            uint32_t b_n = op2(199, t_u32, packn, u32c(0xFF));          // R8Unorm byte
                            uint32_t b_u = op2(199, t_u32, w_raw, u32c(0xFF));          // R8Uint byte
                            auto is_k = [&](uint32_t k) { return op2(170 /* OpIEqual */, t_bool, kind, u32c(k)); };
                            auto sel = [&](uint32_t c, uint32_t a, uint32_t b) {
                                uint32_t r = spv.alloc_id();
                                spv.emit_op(169 /* OpSelect */, {t_u32, r, c, a, b});
                                return r;
                            };
                            uint32_t byte_v = sel(is_k(3), b_n, b_u);
                            // 16-bit kinds (7 R16Unorm, 8 R16Uint/Sint, 9 R16Float): half-word value.
                            const uint32_t t_v2f32 = spv.type_vector(t_f32, 2);
                            uint32_t c2 = spv.alloc_id();
                            spv.emit_op(79 /* OpVectorShuffle */, {t_v2f32, c2, cf, cf, 0, 0xFFFFFFFFu});
                            uint32_t c2z = spv.alloc_id();
                            spv.emit_op(82 /* OpCompositeInsert */, {t_v2f32, c2z, spv.const_f32(0.0f), c2, 1});
                            uint32_t pack16n = spv.alloc_id();
                            spv.emit_op(12 /* OpExtInst */, {t_u32, pack16n, glsl_ext, 57 /* PackUnorm2x16 */, c2z});
                            uint32_t pack16f = spv.alloc_id();
                            spv.emit_op(12 /* OpExtInst */, {t_u32, pack16f, glsl_ext, 58 /* PackHalf2x16 */, c2z});
                            uint32_t half_v = op2(199, t_u32, sel(is_k(7), pack16n, sel(is_k(9), pack16f, w_raw)), u32c(0xFFFF));
                            uint32_t is_half = op2(166 /* OpLogicalOr */, t_bool, is_k(7),
                                                   op2(166, t_bool, is_k(8), is_k(9)));
                            uint32_t word_v = sel(is_k(5), packn, sel(is_k(6), w_rgba8u, w_raw));
                            uint32_t is_byte = op2(166 /* OpLogicalOr */, t_bool, is_k(3), is_k(4));
                            uint32_t bmask = op2(196, t_u32, sel(is_half, u32c(0xFFFF), u32c(0xFF)), sh);
                            uint32_t nmask = spv.alloc_id();
                            spv.emit_op(200 /* OpNot */, {t_u32, nmask, bmask});
                            uint32_t is_sub = op2(166, t_bool, is_byte, is_half);
                            uint32_t and_m = sel(is_sub, nmask, u32c(0));
                            uint32_t or_v = sel(is_sub, op2(196, t_u32, sel(is_half, half_v, byte_v), sh), word_v);
                            uint32_t r1 = spv.alloc_id(), r2 = spv.alloc_id();
                            spv.emit_op(240 /* OpAtomicAnd */, {t_u32, r1, ptr, u32c(1 /* Device */), u32c(0), and_m});
                            spv.emit_op(241 /* OpAtomicOr */, {t_u32, r2, ptr, u32c(1 /* Device */), u32c(0), or_v});
                        }
                    }
                    if (ret_carrier != 0 && inst.val_idx != ~0u) pack_v4_result(inst, ret_carrier);
                } else if ((cname.rfind("air.simd_shuffle.", 0) == 0 || cname.rfind("air.simd_shuffle_xor.", 0) == 0 ||
                            cname.rfind("air.quad_shuffle_xor.", 0) == 0 ||
                            cname.rfind("air.simd_shuffle_up.", 0) == 0 || cname.rfind("air.simd_shuffle_down.", 0) == 0) &&
                           inst.args.size() >= 2 && inst.val_idx != ~0u && fn.stage != ShaderStage::Vertex) {
                    // quad_shuffle_xor: a quad is 4 consecutive SIMD lanes, so lane ^ mask (mask < 4) is the
                    // same subgroup-wide xor shuffle.
                    uint16_t op = 345;  // OpGroupNonUniformShuffle
                    if (cname.rfind("air.simd_shuffle_xor.", 0) == 0 || cname.rfind("air.quad_shuffle_xor.", 0) == 0) op = 346;
                    else if (cname.rfind("air.simd_shuffle_up.", 0) == 0) op = 347;
                    else if (cname.rfind("air.simd_shuffle_down.", 0) == 0) op = 348;
                    spv.add_capability(61 /* GroupNonUniform */);
                    spv.add_capability(op <= 346 ? 65 /* GroupNonUniformShuffle */ : 66 /* GroupNonUniformShuffleRelative */);
                    // Lane/delta operand must be a 32-bit unsigned scalar (Metal passes ushort).
                    uint32_t lane = get_val(get_val, inst.args[1]);
                    uint32_t lane_t = mod.values[inst.args[1]].spv_type ? mod.values[inst.args[1]].spv_type
                                                                       : map_type(map_type, mod.values[inst.args[1]].type_id);
                    if (lane_t != t_u32) {
                        uint32_t cv = spv.alloc_id();
                        spv.emit_op(113 /* OpUConvert */, {t_u32, cv, lane});
                        lane = cv;
                    }
                    uint32_t rt = map_type(map_type, inst.explicit_type);
                    uint32_t res = 0;
                    if (var_sg_lane != 0 && op != 346) {
                        // 32-lane SIMD-group (see var_sg_lane): source lane inside this lane's cluster. Metal leaves
                        // a source outside the group undefined; up/down keep the own value there.
                        // Turnip's shfl needs a wave-uniform lane / delta (see sg_cluster_read): forms whose source
                        // is uniform per cluster avoid absolute shuffles with a per-cluster index.
                        const uint32_t wl = sg_wave_lane();
                        const uint32_t x = get_val(get_val, inst.args[0]);
                        // simd_shuffle(x, ctz(simd_ballot(p))) (irconverter's read-first-lane) -> ballot predicate.
                        auto ballot_ctz_pred = [&](uint32_t vid) -> uint32_t {
                            if (lp_inst_of_val.empty()) {
                                lp_inst_of_val.assign(mod.values.size(), -1);
                                for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
                                    const uint32_t d = mod.insts[ii].val_idx;
                                    if (d != ~0u && d < lp_inst_of_val.size()) lp_inst_of_val[d] = static_cast<int32_t>(ii);
                                }
                            }
                            auto def = [&](uint32_t v) -> const AirInst* {
                                return v < lp_inst_of_val.size() && lp_inst_of_val[v] >= 0
                                           ? &mod.insts[static_cast<size_t>(lp_inst_of_val[v])] : nullptr;
                            };
                            auto callee = [&](const AirInst* di) -> std::string {
                                return di && di->rec_code == 34 && di->callee_val_idx < mod.values.size()
                                           ? mod.values[di->callee_val_idx].name : std::string();
                            };
                            const AirInst* di = def(vid);
                            while (di && di->rec_code == 3 /* CAST */ && !di->args.empty()) di = def(di->args[0]);
                            const std::string cz = callee(di);
                            if (cz.rfind("air.ctz.", 0) != 0 && cz.rfind("llvm.cttz.", 0) != 0) return 0;
                            if (di->args.empty()) return 0;
                            const AirInst* bi = def(di->args[0]);
                            if (callee(bi).rfind("air.simd_ballot.", 0) != 0 || bi->args.empty()) return 0;
                            return get_val(get_val, bi->args[0]);
                        };
                        const auto& lv = mod.values[inst.args[1]];
                        uint32_t pred = 0;
                        if (op == 345 && lv.kind == AirValue::Const) {
                            // Constant cluster lane: the same uniform lane in both clusters.
                            const uint32_t c = spv.const_u32(static_cast<uint32_t>(lv.u_val) & 31u);
                            res = sg_cluster_read(x, rt, inst.explicit_type, c, c);
                        } else if (op == 345 && (pred = ballot_ctz_pred(inst.args[1])) != 0) {
                            res = sg_read_first_of(x, rt, inst.explicit_type, sg_ballot_vec(pred));
                        } else if (op == 345) {  // simd_shuffle(x, lane), lane divergent: absolute shuffle
                            uint32_t src = spv.alloc_id();
                            spv.emit_op(197 /* OpBitwiseOr */, {t_u32, src, sg_and(wl, ~31u), sg_and(lane, 31u)});
                            res = sg_shuffle(x, rt, inst.explicit_type, src);
                        } else {
                            // Relative shuffle by the (normally uniform) delta, then keep the own value where the
                            // source lies outside this lane's cluster (Metal: undefined; up/down keep own value).
                            const uint32_t cl = sg_and(wl, 31u);
                            const uint32_t moved = sg_xfer(op, x, rt, inst.explicit_type, lane);
                            uint32_t inside = spv.alloc_id();
                            if (op == 347) {  // up: lane - delta
                                spv.emit_op(174 /* OpUGreaterThanEqual */, {t_bool, inside, cl, lane});
                            } else {  // down: lane + delta
                                uint32_t cd = spv.alloc_id();
                                spv.emit_op(128 /* OpIAdd */, {t_u32, cd, cl, lane});
                                spv.emit_op(176 /* OpULessThan */, {t_bool, inside, cd, spv.const_u32(32)});
                            }
                            res = spv.alloc_id();
                            spv.emit_op(169 /* OpSelect */, {rt, res, inside, moved, x});
                        }
                    } else {
                        // xor with a mask < 32 stays inside the 32-lane cluster (quad masks are 1..3).
                        uint32_t m = (op == 346) ? sg_and(lane, 31u) : lane;
                        res = spv.alloc_id();
                        spv.emit_op(op, {rt, res, spv.const_u32(3 /* Subgroup */), get_val(get_val, inst.args[0]), m});
                    }
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = rt;
                } else {
                    {
                        std::string sig;
                        for (uint32_t a : inst.args) {
                            const auto& av = mod.values[a];
                            const AirType* at = av.type_id < mod.types.size() ? &mod.types[av.type_id] : nullptr;
                            sig += " [k" + std::to_string(at ? static_cast<int>(at->kind) : -1) + " b" +
                                   std::to_string(at ? at->bits : 0) + " n" + std::to_string(at ? at->count : 0);
                            if (at && at->kind == AirType::Vector && !at->elems.empty() && at->elems[0] < mod.types.size()) {
                                sig += " e" + std::to_string(static_cast<int>(mod.types[at->elems[0]].kind));
                            }
                            if (av.kind == AirValue::Const) sig += " c=" + std::to_string(av.u_val);
                            sig += "]";
                        }
                        CYP_LOGD("AIR2SPV", "SIG %s ->%s", cname.c_str(), sig.c_str());
                    }
                    fail_reason = "Unsupported call " + cname + " (argc=" + std::to_string(inst.args.size()) + ")";
                }
                break;
            }

            case 10: /* RET */ {
                auto coerce_to_v4f32 = [&](uint32_t val_id, uint32_t air_tid, uint32_t spv_ty = 0) -> uint32_t {
                    if (spv_ty == t_v4f32) return val_id;
                    uint32_t st = spv_ty ? spv_ty : map_type(map_type, air_tid);
                    if (st == t_v4f32) return val_id;
                    if (air_tid >= mod.types.size()) return spv.const_null(t_v4f32);
                    const auto& at = mod.types[air_tid];
                    uint32_t c0 = spv.const_f32(0.0f);
                    uint32_t c1 = spv.const_f32(1.0f);
                    auto elem_to_f32 = [&](uint32_t ev, uint32_t etid) -> uint32_t {
                        if (etid >= mod.types.size()) return c0;
                        const auto& eat = mod.types[etid];
                        if (eat.kind == AirType::Float) return ev;
                        if (eat.kind == AirType::Half) {
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(115 /* OpFConvert */, {t_f32, r, ev});
                            return r;
                        }
                        if (eat.kind == AirType::Int && eat.bits == 32) {
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(124 /* OpBitcast */, {t_f32, r, ev});
                            return r;
                        }
                        if (eat.kind == AirType::Int && eat.bits == 1) {
                            // i1 maps to OpTypeBool, which OpConvertUToF does not accept (invalid SPIR-V).
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(169 /* OpSelect */, {t_f32, r, ev, c1, c0});
                            return r;
                        }
                        if (eat.kind == AirType::Int) {
                            uint32_t r = spv.alloc_id();
                            spv.emit_op(112 /* OpConvertUToF */, {t_f32, r, ev});
                            return r;
                        }
                        return c0;
                    };
                    if (at.kind == AirType::Float || at.kind == AirType::Half || at.kind == AirType::Int) {
                        uint32_t f = elem_to_f32(val_id, air_tid);
                        uint32_t r = spv.alloc_id();
                        spv.emit_op(80 /* OpCompositeConstruct */, {t_v4f32, r, f, c0, c0, c1});
                        return r;
                    }
                    if (at.kind == AirType::Vector) {
                        uint32_t etid = at.elems.empty() ? 0 : at.elems[0];
                        uint32_t et_spv = map_type(map_type, etid);
                        uint32_t comps[4] = {c0, c0, c0, c1};
                        for (uint32_t k = 0; k < std::min<uint32_t>(4, at.count); ++k) {
                            uint32_t ex = spv.alloc_id();
                            spv.emit_op(81 /* OpCompositeExtract */, {et_spv, ex, val_id, k});
                            comps[k] = elem_to_f32(ex, etid);
                        }
                        uint32_t r = spv.alloc_id();
                        spv.emit_op(80 /* OpCompositeConstruct */, {t_v4f32, r, comps[0], comps[1], comps[2], comps[3]});
                        return r;
                    }
                    return spv.const_null(t_v4f32);
                };
                // Integer [[color(n)]]: widen each component to 32 bits of the output's signedness (missing = 0).
                auto coerce_to_v4int = [&](uint32_t val_id, uint32_t air_tid, bool is_signed) -> uint32_t {
                    const uint32_t et32 = is_signed ? t_i32 : t_u32;
                    const uint32_t vt = spv.type_vector(et32, 4);
                    if (air_tid >= mod.types.size()) return spv.const_null(vt);
                    const auto& at = mod.types[air_tid];
                    auto to32 = [&](uint32_t ev, uint32_t etid) -> uint32_t {
                        if (etid >= mod.types.size()) return spv.const_null(et32);
                        const auto& eat = mod.types[etid];
                        uint32_t r = spv.alloc_id();
                        if (eat.kind == AirType::Float) {  // float in an integer varying: carry the bits
                            spv.emit_op(124 /* OpBitcast */, {et32, r, ev});
                            return r;
                        }
                        if (eat.kind == AirType::Bool || (eat.kind == AirType::Int && eat.bits == 1)) {
                            // i1 is OpTypeBool: S/UConvert do not accept it.
                            spv.emit_op(169 /* OpSelect */, {et32, r, ev, is_signed ? spv.const_i32(1) : spv.const_u32(1),
                                                             spv.const_null(et32)});
                            return r;
                        }
                        if (eat.kind != AirType::Int) return spv.const_null(et32);
                        const uint32_t bits = eat.bits;
                        if (bits == 32) {
                            if (!is_signed) return ev;  // AIR i32 maps to u32
                            spv.emit_op(124 /* OpBitcast */, {et32, r, ev});
                        } else {
                            spv.emit_op(is_signed ? 114u : 113u /* OpSConvert / OpUConvert */, {et32, r, ev});
                        }
                        return r;
                    };
                    uint32_t comps[4] = {spv.const_null(et32), spv.const_null(et32), spv.const_null(et32), spv.const_null(et32)};
                    if (at.kind == AirType::Vector) {
                        const uint32_t etid = at.elems.empty() ? ~0u : at.elems[0];
                        const uint32_t et_spv = map_type(map_type, etid);
                        for (uint32_t k = 0; k < std::min<uint32_t>(4, at.count); ++k) {
                            uint32_t ex = spv.alloc_id();
                            spv.emit_op(81 /* OpCompositeExtract */, {et_spv, ex, val_id, k});
                            comps[k] = to32(ex, etid);
                        }
                    } else {
                        comps[0] = to32(val_id, air_tid);
                    }
                    uint32_t r = spv.alloc_id();
                    spv.emit_op(80 /* OpCompositeConstruct */, {vt, r, comps[0], comps[1], comps[2], comps[3]});
                    return r;
                };
                auto store_frag_output = [&](uint32_t fi, uint32_t val_id, uint32_t air_tid) {
                    if (fi >= out_targets.size() || !out_targets[fi]) return;
                    const FragOut kind = fi < frag_out_kind.size() ? frag_out_kind[fi] : FragOut::Float;
                    const AirType* at = air_tid < mod.types.size() ? &mod.types[air_tid] : nullptr;
                    switch (kind) {
                        case FragOut::None: return;
                        case FragOut::UInt:
                        case FragOut::SInt:
                            spv.emit_op(62 /* OpStore */, {out_targets[fi], coerce_to_v4int(val_id, air_tid, kind == FragOut::SInt)});
                            return;
                        case FragOut::Depth: {
                            uint32_t d = val_id;
                            if (at && at->kind == AirType::Half) {
                                d = spv.alloc_id();
                                spv.emit_op(115 /* OpFConvert */, {t_f32, d, val_id});
                            } else if (!at || at->kind != AirType::Float) {
                                uint32_t v4 = coerce_to_v4f32(val_id, air_tid);
                                d = spv.alloc_id();
                                spv.emit_op(81 /* OpCompositeExtract */, {t_f32, d, v4, 0});
                            }
                            spv.emit_op(62, {out_targets[fi], d});
                            return;
                        }
                        case FragOut::SampleMask: {
                            uint32_t m = val_id;
                            if (!at || at->kind != AirType::Int || at->bits != 32) m = spv.const_u32(0xFFFFFFFFu);
                            uint32_t ptr = spv.alloc_id();
                            spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStorageOutput, t_u32), ptr, out_targets[fi],
                                                                 spv.const_u32(0)});
                            spv.emit_op(62, {ptr, m});
                            return;
                        }
                        case FragOut::Float:
                        default:
                            spv.emit_op(62, {out_targets[fi], coerce_to_v4f32(val_id, air_tid)});
                            return;
                    }
                };
                if (!inst.args.empty()) {
                    uint32_t rv = get_val(get_val, inst.args[0]);
                    uint32_t rt_air = mod.values[inst.args[0]].type_id;
                    if (fn.stage == ShaderStage::Vertex) {
                        if (rt_air < mod.types.size() && mod.types[rt_air].kind == AirType::Struct) {
                            for (uint32_t fi = 0; fi < mod.types[rt_air].elems.size(); ++fi) {
                                uint32_t fair_t = mod.types[rt_air].elems[fi];
                                uint32_t ft = map_type(map_type, fair_t);
                                uint32_t fv = spv.alloc_id();
                                spv.emit_op(81 /* OpCompositeExtract */, {ft, fv, rv, fi});
                                bool is_pos = (fi < mod.output_meta.size() && mod.output_meta[fi].semantic == "air.position") ||
                                              (fi == 0 && out_targets.empty());
                                const VsOut kind = fi < vs_out_kind.size() ? vs_out_kind[fi] : VsOut::Float;
                                if (is_pos && out_pos) {
                                    spv.emit_op(62 /* OpStore */, {out_pos, coerce_to_v4f32(fv, fair_t)});
                                } else if (fi < out_targets.size() && out_targets[fi] && kind == VsOut::Clip) {
                                    // float or [N x float] -> ClipDistance[0..N)
                                    const AirType* ct = fair_t < mod.types.size() ? &mod.types[fair_t] : nullptr;
                                    const bool agg = ct && (ct->kind == AirType::Array || ct->kind == AirType::Vector) &&
                                                     !ct->elems.empty();
                                    const uint32_t n = agg ? std::min(ct->count, out_clip_count) : 1u;
                                    for (uint32_t k = 0; k < n; ++k) {
                                        uint32_t etid = agg ? ct->elems[0] : fair_t;
                                        uint32_t e = fv;
                                        if (agg) {
                                            e = spv.alloc_id();
                                            spv.emit_op(81 /* OpCompositeExtract */, {map_type(map_type, etid), e, fv, k});
                                        }
                                        if (etid < mod.types.size() && mod.types[etid].kind == AirType::Half) {
                                            uint32_t f = spv.alloc_id();
                                            spv.emit_op(115 /* OpFConvert */, {t_f32, f, e});
                                            e = f;
                                        } else if (etid >= mod.types.size() || mod.types[etid].kind != AirType::Float) {
                                            e = spv.const_f32(1.0f);  // not a float: keep the vertex (logged once below)
                                            CYP_LOGW("AIR2SPV", "%s: clip_distance field %u is not float: unclipped",
                                                     fn.name.c_str(), fi);
                                        }
                                        uint32_t ptr = spv.alloc_id();
                                        spv.emit_op(65 /* OpAccessChain */,
                                                    {spv.type_pointer(kSpvStorageOutput, t_f32), ptr, out_clip, spv.const_u32(k)});
                                        spv.emit_op(62 /* OpStore */, {ptr, e});
                                    }
                                } else if (fi < out_targets.size() && out_targets[fi] && kind == VsOut::UInt) {
                                    spv.emit_op(62 /* OpStore */, {out_targets[fi], coerce_to_v4int(fv, fair_t, false)});
                                } else if (fi < out_targets.size() && out_targets[fi]) {
                                    spv.emit_op(62 /* OpStore */, {out_targets[fi], coerce_to_v4f32(fv, fair_t)});
                                }
                            }
                        } else if (out_pos) {
                            spv.emit_op(62 /* OpStore */, {out_pos, coerce_to_v4f32(rv, rt_air)});
                        }
                    } else if (fn.stage == ShaderStage::Fragment) {
                        if (rt_air < mod.types.size() && mod.types[rt_air].kind == AirType::Struct) {
                            for (uint32_t fi = 0; fi < mod.types[rt_air].elems.size() && fi < out_targets.size(); ++fi) {
                                uint32_t fair_t = mod.types[rt_air].elems[fi];
                                uint32_t ft = map_type(map_type, fair_t);
                                uint32_t fv = spv.alloc_id();
                                spv.emit_op(81, {ft, fv, rv, fi});
                                store_frag_output(fi, fv, fair_t);
                            }
                        } else {
                            store_frag_output(0, rv, rt_air);
                        }
                    }
                }
                if (flat_cfg) {
                    flat_leave_block(spv.const_u32(kFlatExit));
                } else {
                    spv.emit_op(253 /* OpReturn */, {});
                    block_terminated = true;
                }
                break;
            }

            case 11: /* BR */ {
                if (mod.num_bbs <= 1) break;
                if (flat_cfg) {
                    if (inst.args.size() == 1) {
                        flat_take_edges({{0u, inst.args[0]}}, st_const(inst.args[0]));
                    } else if (inst.args.size() >= 3) {
                        uint32_t cond = get_val(get_val, inst.args[2]);
                        uint32_t ncond = spv.alloc_id();
                        spv.emit_op(168 /* OpLogicalNot */, {t_bool, ncond, cond});
                        uint32_t next = spv.alloc_id();
                        spv.emit_op(169 /* OpSelect */, {t_u32, next, cond, st_const(inst.args[0]), st_const(inst.args[1])});
                        flat_take_edges({{cond, inst.args[0]}, {ncond, inst.args[1]}}, next);
                    }
                    break;
                }
                auto bb_lbl = [&](uint32_t b) -> uint32_t {
                    return (b < bb_labels.size()) ? bb_labels[b] : dummy_exit_lbl;
                };
                if (inst.args.size() == 1 && inst.args[0] < bb_labels.size()) {
                    if (loop_hdr_merge_cont[cur_bb].first != UINT32_MAX) {
                        uint32_t m_bb = loop_hdr_merge_cont[cur_bb].first;
                        uint32_t c_bb = loop_hdr_merge_cont[cur_bb].second;
                        spv.emit_op(246 /* OpLoopMerge */, {bb_lbl(m_bb), bb_lbl(c_bb), 0});
                    }
                    spv.emit_op(249 /* OpBranch */, {bb_labels[inst.args[0]]});
                    block_terminated = true;
                } else if (inst.args.size() >= 3 && inst.args[0] < bb_labels.size() && inst.args[1] < bb_labels.size()) {
                    if (loop_hdr_merge_cont[cur_bb].first != UINT32_MAX) {
                        uint32_t m_bb = loop_hdr_merge_cont[cur_bb].first;
                        uint32_t c_bb = loop_hdr_merge_cont[cur_bb].second;
                        spv.emit_op(246 /* OpLoopMerge */, {bb_lbl(m_bb), bb_lbl(c_bb), 0});
                    } else if (sel_merge_bb[cur_bb] != UINT32_MAX) {
                        spv.emit_op(247 /* OpSelectionMerge */, {bb_lbl(sel_merge_bb[cur_bb]), 0});
                    }
                    uint32_t cond = get_val(get_val, inst.args[2]);
                    spv.emit_op(250 /* OpBranchConditional */, {cond, bb_labels[inst.args[0]], bb_labels[inst.args[1]]});
                    block_terminated = true;
                }
                break;
            }

            case 16: /* PHI */ {
                bool local_phi = false;
                for (const auto& in : inst.phi_incoming) {
                    if (in.first >= 0 && static_cast<size_t>(in.first) < mod.values.size() &&
                        (local_ptrs.count(static_cast<uint32_t>(in.first)) ||
                         multi_ptrs.count(static_cast<uint32_t>(in.first)))) {
                        local_phi = true;
                    }
                }
                if (struct_cfg) {
                    if (auto lit = struct_local_phis.find(inst.val_idx); lit != struct_local_phis.end()) {
                        const StructLocalPhi& sp = lit->second;
                        if (sp.roots.empty() || !sp.shaped || struct_spill) {
                            fail_reason = "Phi of local pointers: unsupported incoming (structured CFG)";
                            break;
                        }
                        MultiLocalPtr m = sp.shape;
                        m.roots = sp.roots;
                        if (sp.sel_var) {
                            m.sel = spv.alloc_id();
                            spv.emit_op(61 /* OpLoad */, {t_u32, m.sel, sp.sel_var});
                        }
                        for (size_t j = 0; j < sp.idx_vars.size(); ++j) {
                            const uint32_t ld = spv.alloc_id();
                            spv.emit_op(61 /* OpLoad */, {m.idx_types[j], ld, sp.idx_vars[j]});
                            m.idxs.push_back(ld);
                        }
                        mod.values[inst.val_idx].spv_id = m.sel ? m.sel : spv.const_u32(0);
                        mod.values[inst.val_idx].spv_type = t_u32;
                        multi_ptrs[inst.val_idx] = std::move(m);
                        break;
                    }
                }
                if (local_phi) {
                    // phi of local pointers -> phi of the root index and of each access-chain index.
                    if (struct_cfg || flat_cfg) {
                        fail_reason = "Phi of local pointers in a restructured CFG";
                        break;
                    }
                    std::vector<uint32_t> vals;
                    for (const auto& in : inst.phi_incoming) {
                        if (in.first < 0 || static_cast<size_t>(in.first) >= mod.values.size()) {
                            fail_reason = "Phi of local pointers with an undefined incoming value";
                            break;
                        }
                        vals.push_back(static_cast<uint32_t>(in.first));
                    }
                    if (!fail_reason.empty()) break;
                    MultiLocalPtr m;
                    std::vector<uint32_t> cand;
                    const std::string why = multi_shape(vals, m, cand);
                    if (!why.empty()) {
                        fail_reason = "Phi of local pointers: " + why;
                        break;
                    }
                    auto edge_lbl = [&](uint32_t pred_bb) {
                        return pred_bb < bb_labels.size() ? bb_labels[pred_bb] : entry_lbl;
                    };
                    if (m.roots.size() > 1) {
                        m.sel = spv.alloc_id();
                        std::vector<uint32_t> ops{t_u32, m.sel};
                        for (size_t i = 0; i < vals.size(); ++i) {
                            ops.push_back(spv.const_u32(cand[i]));
                            ops.push_back(edge_lbl(inst.phi_incoming[i].second));
                        }
                        spv.emit_op(245 /* OpPhi */, ops);
                    }
                    for (size_t j = 0; j < m.idx_types.size(); ++j) {
                        const uint32_t first = local_paths[vals[0]].idxs[j];
                        bool same = true;
                        for (uint32_t v : vals) same = same && local_paths[v].idxs[j] == first;
                        if (same) {
                            m.idxs.push_back(first);
                            continue;
                        }
                        const uint32_t ph = spv.alloc_id();
                        std::vector<uint32_t> ops{m.idx_types[j], ph};
                        for (size_t i = 0; i < vals.size(); ++i) {
                            ops.push_back(local_paths[vals[i]].idxs[j]);
                            ops.push_back(edge_lbl(inst.phi_incoming[i].second));
                        }
                        spv.emit_op(245 /* OpPhi */, ops);
                        m.idxs.push_back(ph);
                    }
                    mod.values[inst.val_idx].spv_id = m.sel ? m.sel : spv.const_u32(0);
                    mod.values[inst.val_idx].spv_type = t_u32;
                    multi_ptrs[inst.val_idx] = std::move(m);
                    break;
                }
                if (struct_cfg) {
                    const uint32_t ty = struct_phi_type[inst.val_idx];
                    const uint32_t res = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {ty, res, struct_phi_var[inst.val_idx]});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = ty;
                    break;
                }
                if (flat_cfg) {
                    uint32_t ty = flat_var_type[inst.val_idx];
                    uint32_t res = spv.alloc_id();
                    spv.emit_op(61 /* OpLoad */, {ty, res, flat_var[inst.val_idx]});
                    mod.values[inst.val_idx].spv_id = res;
                    mod.values[inst.val_idx].spv_type = ty;
                    break;
                }
                uint32_t rt = map_type(map_type, inst.explicit_type);
                uint32_t res = spv.alloc_id();
                size_t start = spv.emit_placeholder_op(245 /* OpPhi */, 2 + inst.phi_incoming.size() * 2);
                spv.patch_function_word(start, rt);
                spv.patch_function_word(start + 1, res);
                PendingPhi pp;
                pp.op_start = start + 2;
                pp.incoming = inst.phi_incoming;
                pending_phis.push_back(std::move(pp));
                mod.values[inst.val_idx].spv_id = res;
                mod.values[inst.val_idx].spv_type = rt;
                break;
            }

            case 12: /* SWITCH */ {
                if (!flat_cfg || inst.args.size() < 2) {
                    fail_reason = "Unsupported complex opcode rec=" + std::to_string(rc);
                    break;
                }
                uint32_t sel = get_val(get_val, inst.args[0]);
                uint32_t sel_air_t = mod.values[inst.args[0]].type_id;
                uint32_t sel_bits = (sel_air_t < mod.types.size()) ? mod.types[sel_air_t].bits : 32;
                uint32_t sel_spv_t = map_type(map_type, sel_air_t);
                auto case_const = [&](uint64_t cv) -> uint32_t {
                    if (sel_bits <= 8) return spv.const_u8(static_cast<uint8_t>(cv));
                    if (sel_bits <= 16) return spv.const_u16(static_cast<uint16_t>(cv));
                    if (sel_bits <= 32) return spv.const_u32(static_cast<uint32_t>(cv));
                    return spv.const_u64(cv);
                };
                (void)sel_spv_t;
                std::vector<std::pair<uint32_t, uint32_t>> edges;
                uint32_t next = st_const(inst.args[1]);
                uint32_t any_case = 0;
                for (const auto& [cv, tgt] : inst.switch_cases) {
                    uint32_t eq = spv.alloc_id();
                    spv.emit_op(170 /* OpIEqual */, {t_bool, eq, sel, case_const(cv)});
                    uint32_t nx = spv.alloc_id();
                    spv.emit_op(169 /* OpSelect */, {t_u32, nx, eq, st_const(tgt), next});
                    next = nx;
                    edges.emplace_back(eq, tgt);
                    if (any_case == 0) {
                        any_case = eq;
                    } else {
                        uint32_t o = spv.alloc_id();
                        spv.emit_op(166 /* OpLogicalOr */, {t_bool, o, any_case, eq});
                        any_case = o;
                    }
                }
                uint32_t is_default = spv.const_bool(true);
                if (any_case != 0) {
                    is_default = spv.alloc_id();
                    spv.emit_op(168 /* OpLogicalNot */, {t_bool, is_default, any_case});
                }
                edges.emplace_back(is_default, inst.args[1]);
                flat_take_edges(edges, next);
                break;
            }

            default:
                break;
        }

        // Flattened CFG: spill values that are read in other blocks right after their definition.
        // Structured CFG (struct_spill): same, for values read after a loop they are defined in; phis there
        // are SSA loads of their edge variable, so they are spilled like any other value.
        if ((flat_cfg || struct_spill) && fail_reason.empty() && inst.val_idx != ~0u &&
            inst.val_idx < flat_escapes.size()) {
            flat_defined[inst.val_idx] = 1;
            if (flat_escapes[inst.val_idx] && multi_ptrs.count(inst.val_idx)) {
                // Its root/index ids cannot be re-materialized in another block like a plain local GEP.
                fail_reason = "Phi/select of local pointers used across spilled blocks";
            } else if (flat_escapes[inst.val_idx] && (rc != 16 /* PHI */ || struct_spill) && rc != 19 /* ALLOCA */ &&
                       !local_ptrs.count(inst.val_idx)) {
                uint32_t id = mod.values[inst.val_idx].spv_id;
                uint32_t ty = id ? spv.result_type_of(id) : 0;
                if (ty != 0) {
                    uint32_t var = flat_new_var(ty);
                    flat_var[inst.val_idx] = var;
                    flat_var_type[inst.val_idx] = ty;
                    spv.emit_op(62 /* OpStore */, {var, id});
                }
                // ty == 0: the value is a module-level id (constant / global / entry-block variable)
                // that dominates every block, so it is used directly.
            }
        }
    }
    if (fail_reason.empty() && !flat_err.empty()) fail_reason = flat_err;

    if (!fail_reason.empty()) {
        out_error = fail_reason;
        return false;
    }

    if (struct_cfg) {
        if (!sctx.empty()) {
            out_error = "Structured CFG: constructs left open";
            return false;
        }
        if (!block_terminated) spv.emit_op(255 /* OpUnreachable */, {});
        spv.end_function();
        emit_aux_functions();
        spv.insert_function_words(entry_var_pos, flat_var_words);
        out_spirv = spv.finalize();
        return true;
    }
    if (flat_cfg && flat_chain) {
        if (!block_terminated) flat_leave_block(spv.const_u32(kFlatExit));
        chain_close_block(mod.num_bbs - 1, 0, true);
        spv.end_function();
        emit_aux_functions();
        spv.insert_function_words(entry_var_pos, flat_var_words);
        out_spirv = spv.finalize();
        return true;
    }
    if (flat_cfg) {
        if (!block_terminated) flat_leave_block(spv.const_u32(kFlatExit));
        if (!flat_loop_emitted) {
            // Only bb0 had instructions; still emit the (trivial) loop so bb0's branch target exists.
            flat_begin_block(0);
            spv.emit_op(249 /* OpBranch */, {flat_swm});
        }
        spv.add_label_id(flat_swm);
        spv.emit_op(249 /* OpBranch */, {flat_cont});
        spv.add_label_id(flat_cont);
        uint32_t st = flat_sched_min;  // scheduled: loop while the workgroup has work (uniform exit)
        if (st == 0) {
            st = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {t_u32, st, flat_state_var});
        }
        uint32_t more = spv.alloc_id();
        spv.emit_op(171 /* OpINotEqual */, {t_bool, more, st, spv.const_u32(kFlatExit)});
        spv.emit_op(250 /* OpBranchConditional */, {more, flat_hdr, flat_merge});
        spv.add_label_id(flat_merge);
        spv.emit_op(253 /* OpReturn */, {});
        spv.end_function();
        emit_aux_functions();
        spv.insert_function_words(entry_var_pos, flat_var_words);
        out_spirv = spv.finalize();
        return true;
    }

    // Patch all OpPhi incoming value IDs and predecessor block labels now that all blocks are lowered.
    for (const auto& pp : pending_phis) {
        for (size_t i = 0; i < pp.incoming.size(); ++i) {
            int64_t val_idx = pp.incoming[i].first;
            uint32_t pred_bb = pp.incoming[i].second;
            uint32_t val_spv = (val_idx >= 0 && static_cast<size_t>(val_idx) < mod.values.size())
                                   ? get_val(get_val, static_cast<uint32_t>(val_idx))
                                   : spv.const_u32(0);
            uint32_t lbl_spv = (pred_bb < bb_labels.size()) ? bb_labels[pred_bb] : entry_lbl;
            spv.patch_function_word(pp.op_start + i * 2, val_spv);
            spv.patch_function_word(pp.op_start + i * 2 + 1, lbl_spv);
        }
    }

    if (!block_terminated) spv.emit_op(253 /* OpReturn */, {});
    if (need_dummy_exit) {
        spv.add_label_id(dummy_exit_lbl);
        spv.emit_op(253 /* OpReturn */, {});
    }
    spv.end_function();
    emit_aux_functions();

    out_spirv = spv.finalize();
    return true;
}

}  // namespace cyport::gfx::metal
