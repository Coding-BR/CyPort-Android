// AIR bitcode decoder: LLVM bitstream -> AirModule (air_module.hpp).
// Split out of air_to_spirv.cpp in 0.1.231 (docs/runtime-audit.md, phase 5, S16).

#include "air_module.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../core/logger.hpp"

namespace cyport::gfx::metal::air {

namespace {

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

// Relative operand id as LLVM's writer emits it: (InstID - ValID) in 32-bit unsigned arithmetic, so a forward
// reference (ValID >= InstID) wraps around (BitcodeReader: ValNo = InstNum - (unsigned)Record[Slot]).
uint32_t resolve_rel_id(uint32_t cur_id, uint64_t rel_op) {
    return cur_id - static_cast<uint32_t>(rel_op);
}

}  // namespace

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
    std::string record_error;  // first record the decoder cannot represent faithfully (fails the translation)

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
                } else if (rc == 3 /* NODE */ || rc == 5 /* DISTINCT_NODE */) {
                    AirMdNode mn;
                    for (uint64_t e : ops) mn.elems.push_back(static_cast<uint32_t>(e));
                    mod.md_nodes.push_back(std::move(mn));
                } else if (rc == 4 /* NAME */) {
                    pending_struct_name.clear();
                    for (uint64_t c : ops) pending_struct_name.push_back(static_cast<char>(c));
                } else if (rc == 10 /* NAMED_NODE */) {
                    if (!pending_struct_name.empty()) {
                        auto& dst = mod.named_md[pending_struct_name];
                        for (uint64_t e : ops) dst.push_back(static_cast<uint32_t>(e));
                        pending_struct_name.clear();
                    }
                } else if (rc == 6 /* KIND */ || rc == 11 /* ATTACHMENT */ || rc == 36 /* GLOBAL_DECL_ATTACHMENT */ ||
                           rc == 38 /* INDEX_OFFSET */ || rc == 39 /* INDEX */) {
                    // No metadata id of their own.
                } else if (rc == 7 /* LOCATION */ || rc == 8 /* OLD_NODE */ || rc == 9 /* OLD_FN_NODE */ ||
                           (rc >= 12 && rc <= 34) /* GENERIC_DEBUG .. MACRO_FILE */ || rc == 37 /* GLOBAL_VAR_EXPR */ ||
                           rc == 40 /* LABEL */ || rc == 41 /* STRING_TYPE */ || (rc >= 44 && rc <= 47)
                           /* COMMON_BLOCK, GENERIC_SUBRANGE, ARG_LIST, ASSIGN_ID */) {
                    // Debug info and other records the translator does not read still take the next metadata id: a
                    // placeholder keeps the ids of later nodes (the air.* argument / output descriptions) right.
                    // Until cache v43 they were dropped, and code 12 (GENERIC_DEBUG) was read as DISTINCT_NODE (5).
                    mod.md_nodes.emplace_back();
                } else if (record_error.empty()) {
                    record_error = "Unsupported or malformed metadata record " + std::to_string(rc) +
                                   " (later metadata ids unknown)";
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
                // LOAD / STORE alignment field: log2(align) + 1, 0 = not given (LLVM's encodeAlign).
                auto align_lit = [&]() -> uint32_t {
                    const uint32_t a = lit();
                    return a >= 1 && a <= 31 ? 1u << (a - 1) : 0u;
                };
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
                            inst.align = align_lit();
                        }
                        break;
                    }
                    case 24: /* OLD STORE: [ptr(vt), val(v), align, vol] */ {
                        produces_val = false;
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());  // ptr
                            inst.args.push_back(v());   // val
                            inst.align = align_lit();
                        }
                        break;
                    }
                    case 44: /* STORE: [ptr(vt), val(vt), align, vol] */ {
                        produces_val = false;
                        if (ops.size() >= 2) {
                            inst.args.push_back(vt());  // ptr
                            inst.args.push_back(vt());  // val
                            inst.align = align_lit();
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
                        produces_val = false;
                        // Debug locations, operand bundles and block-address users define no value and do nothing.
                        if (rc == 33 /* DEBUG_LOC_AGAIN */ || rc == 35 /* DEBUG_LOC */ || rc == 55 /* OPERAND_BUNDLE */ ||
                            rc == 60 /* BLOCKADDR_USERS */ || (rc >= 61 && rc <= 65) /* DEBUG_RECORD_* */) {
                            break;
                        }
                        // Anything else the decoder does not model fails the translation: skipping a record that
                        // defines a value (CMPXCHG, VAARG, LANDINGPAD, the pre-LLVM-3.3 GEP / CMP forms, ...) shifts
                        // every later relative operand id and gives wrong code that still validates; FENCE defines
                        // none but orders memory, which would be dropped (until cache v43 all of them were skipped
                        // with a debug-level log line).
                        if (record_error.empty()) {
                            record_error = "Unsupported function record " + std::to_string(rc) + " (" +
                                           std::to_string(ops.size()) + " operands)";
                        }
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
    if (!record_error.empty()) {
        out_error = record_error;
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
                        } else if (s == "air.invariant") {
                            om.invariant = true;
                        } else if (s == "air.vertex_output" && k + 1 < onode.elems.size()) {
                            om.semantic = s;
                            const std::string& u = get_md_str(onode.elems[++k]);  // "user(texcoord3)"
                            if (u.size() > 6 && u.rfind("user(", 0) == 0 && u.back() == ')') {
                                om.user_name = u.substr(5, u.size() - 6);
                            }
                        } else if (s == "air.clip_distance_array_size" && k + 1 < onode.elems.size()) {
                            uint32_t mid = onode.elems[++k];
                            if (mid > 0 && mid <= mod.md_nodes.size() && mod.md_nodes[mid - 1].is_val) {
                                uint32_t vid = mod.md_nodes[mid - 1].val_idx;
                                if (vid < mod.values.size()) om.clip_array_size = static_cast<uint32_t>(mod.values[vid].u_val);
                            }
                        } else if (s == "air.depth_qualifier" && k + 1 < onode.elems.size()) {
                            om.depth_qualifier = get_md_str(onode.elems[++k]);
                        } else if (s == "air.arg_type_name" && k + 1 < onode.elems.size()) {
                            om.type_name = get_md_str(onode.elems[++k]);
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
                            om.arg_name = get_md_str(onode.elems[++k]);
                        } else if (s.rfind("air.", 0) == 0 && om.unknown.empty()) {
                            // Until cache v43 skipped without a word (air.invariant among them).
                            om.unknown = s;
                        }
                    }
                    if (!om.unknown.empty()) {
                        CYP_LOGW("AIR2SPV", "%s: output field %u attribute '%s' is not handled (ignored)", fn.name.c_str(),
                                 om.field_idx, om.unknown.c_str());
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

}  // namespace cyport::gfx::metal::air
