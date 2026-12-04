// Memory: pointer guard and pointers.
//
// The null / wild pointer guard on PhysicalStorageBuffer addresses, read-only and StageArgs loads, local
// (Function / Private / Workgroup) pointers as access chains, constant expressions, GEP / LOAD / STORE /
// ATOMICRMW.
// Part of the AIR -> SPIR-V lowering (class air::AirLowering, air_lower.hpp), split out of the former
// lower_air_bitcode_to_spirv function in 0.1.231 (docs/runtime-audit.md, phase 5, S16).

#include "air_lower.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "../../core/logger.hpp"

namespace cyport::gfx::metal::air {

void AirLowering::split_u64(uint32_t v64, uint32_t& lo, uint32_t& hi) {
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
}

uint32_t AirLowering::guard_addr(uint32_t addr_u64, uint32_t* mask_out) {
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
}

// Address for a device-memory WRITE (store / atomic). Goes to the write sink (null_bda + kWriteSinkOffset)
// instead of memory when the address is one the read guard would redirect (nil, wild), when it already points
// into the null buffer's zero region [null_bda, null_bda + kWriteSinkOffset) (a pointer derived from a redirected
// root: its guard ran at the root, not here), and for inactive threads. A write through nil must never make
// later nil reads return non-zero data.
uint32_t AirLowering::store_addr(uint32_t addr_u64) {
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
}

// Address for a device-memory write through the AIR pointer value `pvi`. A pointer derived from a guarded root (GEP,
// freeze or pointer cast of one, under the same condition as lower_load's ptr_preguarded) needs no second validity
// test: its root either passed guard_addr (guard_mask 0xFFFFFFFF) or was redirected into the null buffer's zero
// region, where root + constant offset + masked dynamic offset stays below kWriteSinkOffset (kMaxGuardedOffset,
// kDynNullWordMask). The root's mask alone then picks memory or the write sink, as loads through such a pointer
// trust the root's guard (docs/runtime-audit.md S12, cache v46: before, every store and atomic ran the full test of
// store_addr, ~17 operations, on the guarded address again). Other pointers keep store_addr.
uint32_t AirLowering::store_addr_of(uint32_t pvi) {
    const bool preguarded = pvi < mod.values.size() && mod.values[pvi].guarded_spv_id != 0 &&
                            mod.values[pvi].guard_mask != 0 &&
                            !(struct_spill && pvi < spill_escapes.size() && spill_escapes[pvi] &&
                              spill_def_bb[pvi] != spill_cur_bb);
    if (!preguarded) return store_addr(get_val(pvi));
    const uint32_t addr = mod.values[pvi].guarded_spv_id;
    const uint32_t mask = mod.values[pvi].guard_mask;
    auto op = [&](uint32_t opcode, uint32_t type, std::initializer_list<uint32_t> args) {
        uint32_t id = spv.alloc_id();
        std::vector<uint32_t> w{type, id};
        w.insert(w.end(), args.begin(), args.end());
        spv.emit_op(opcode, w);
        return id;
    };
    uint32_t sink = op(171 /* OpINotEqual */, t_bool, {mask, spv.const_u32(0xFFFFFFFFu)});
    if (thread_inactive != 0) sink = op(166 /* OpLogicalOr */, t_bool, {sink, thread_inactive});
    uint32_t lo = 0, hi = 0;
    split_u64(addr, lo, hi);
    const uint32_t sink_lo = op(128 /* OpIAdd */, t_u32, {null_lo, spv.const_u32(static_cast<uint32_t>(kWriteSinkOffset))});
    const uint32_t g_lo = op(169 /* OpSelect */, t_u32, {sink, sink_lo, lo});
    const uint32_t g_hi = op(169 /* OpSelect */, t_u32, {sink, null_hi, hi});
    const uint32_t gv = op(80 /* OpCompositeConstruct */, t_v2u32, {g_lo, g_hi});
    return op(124 /* OpBitcast */, t_u64, {gv});
}

// uint3 image coordinate for a write / image atomic: out of range for inactive threads.
uint32_t AirLowering::write_coord(uint32_t xyz_v3u32) {
    if (thread_inactive == 0) return xyz_v3u32;
    uint32_t t_v3b = spv.type_vector(t_bool, 3);
    uint32_t cond = spv.alloc_id();
    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3b, cond, thread_inactive, thread_inactive, thread_inactive});
    const uint32_t oob = spv.const_u32(0xFFFFFFFFu);
    uint32_t r = spv.alloc_id();
    spv.emit_op(169 /* OpSelect */, {t_v3u32, r, cond, spv.const_composite(t_v3u32, {oob, oob, oob}), xyz_v3u32});
    return r;
}

uint32_t AirLowering::ro_block_ptr_type(uint32_t member_t) {
    if (auto it = t_ro_block_ptr.find(member_t); it != t_ro_block_ptr.end()) return it->second;
    const uint32_t blk = spv.type_struct_unique({member_t});
    spv.add_decorate(blk, 2 /* Block */);
    spv.add_member_decorate(blk, 0, 35 /* Offset */, {0});
    spv.add_member_decorate(blk, 0, 24 /* NonWritable */);
    const uint32_t p = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, blk);
    t_ro_block_ptr[member_t] = p;
    return p;
}

// Read-only Block { member_t } pointer at `addr_u64` (index it with OpAccessChain 0, ...).
uint32_t AirLowering::ro_member_ptr(uint32_t member_t, uint32_t addr_u64) {
    const uint32_t blk_ptr = spv.alloc_id();
    spv.emit_op(120 /* OpConvertUToPtr */, {ro_block_ptr_type(member_t), blk_ptr, addr_u64});
    return blk_ptr;
}

uint32_t AirLowering::emit_phys_load(uint32_t spv_val_type, uint64_t align, uint32_t addr_u64, bool already_guarded, bool read_only) {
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
}

// Reads of our own StageArgs table: the runtime guarantees stage_args_bda is a live ring address (it falls
// back to the zero-filled null buffer, never 0), so the per-load null guard (64-bit compare + add +
// select) is skipped. Game-supplied pointers loaded from it still go through emit_phys_load.
// Shaders never write the table (the CPU fills it before the draw / dispatch), so it is read through a read-only
// Block like constant memory: the buffer-argument roots of the hoisted constant loads come from here, and the
// preamble can only take those loads together with their root.
uint32_t AirLowering::emit_stage_args_load(uint32_t spv_val_type, uint64_t align, uint32_t addr_u64) {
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
}

// `dyn` (u32 word index, 0 = none) is added to every word index: Turnip keeps the 64-bit root as the base and
// the 32-bit dynamic offset as the offset of load_global_offset (ldg base + register offset, no 64-bit add).
// `read_only` (constant memory): the words are addressed as OpAccessChain(Block { NonWritable uint[] }, 0, i)
// instead (see ro_block_ptr_type); the deref chain is the same cast + array offset for Turnip.
uint32_t AirLowering::emit_root_load(uint32_t air_t, uint32_t res_t, uint32_t root, uint32_t off, uint32_t dyn, bool read_only) {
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
    // EXP kExpQcomUboCbuffers: a constant offset off a `constant` [[buffer(0..7)]] root that stays inside the bound
    // 64 KiB (less the up to 63 words of delta) is read from its uniform block.
    if (read_only && dyn == 0 && !ubo_roots.empty() && off / 4 + words <= kUboWords - kUboAlign / 4) {
        if (auto it = ubo_roots.find(root); it != ubo_roots.end()) {
            std::vector<uint32_t> w;
            for (uint32_t k = 0; k < words; ++k) {
                const uint32_t idx = spv.alloc_id();
                spv.emit_op(128 /* OpIAdd */, {t_u32, idx, it->second.delta, spv.const_u32(off / 4 + k)});
                const uint32_t elem_ptr = spv.alloc_id();
                spv.emit_op(65 /* OpAccessChain */, {t_ptr_ubo_u32, elem_ptr, it->second.var, spv.const_u32(0), idx});
                const uint32_t v = spv.alloc_id();
                spv.emit_op(61 /* OpLoad */, {t_u32, v, elem_ptr});
                w.push_back(v);
            }
            ++ubo_loads;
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
        }
    }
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
}

// Pointer to the first scalar/vector inside an aggregate local (LLVM stores to an array/struct base
// address mean element 0): descends with index-0 access chains. Returns {ptr, elem spv type}.
// With want_bits, also descends into vector component 0 when the vector is wider than the access
// (a scalar store to the address of a float4 writes its .x).
std::pair<uint32_t, uint32_t> AirLowering::first_leaf_ptr(const LocalPtrRef& lp, uint32_t want_bits) {
    uint32_t ptr = lp.spv_ptr, ty = lp.elem_spv_type, at = lp.elem_air_type;
    for (int depth = 0; depth < 8 && at < mod.types.size(); ++depth) {
        const auto& t = mod.types[at];
        const bool into_vec = t.kind == AirType::Vector && want_bits != 0 && spv.numeric_type_bits(ty) != want_bits;
        if ((t.kind != AirType::Array && t.kind != AirType::Struct && !into_vec) || t.elems.empty()) break;
        at = t.elems[0];
        ty = map_type(at);
        uint32_t ac = spv.alloc_id();
        spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(lp.storage, ty), ac, ptr, spv.const_u32(0)});
        ptr = ac;
    }
    return {ptr, ty};
}

// MultiLocalPtr helpers. Pointee type of the access, one access chain per root (emitted at the use),
// and "candidate c is selected".
uint32_t AirLowering::multi_elem(const MultiLocalPtr& m) {
    return m.idxs.empty() ? m.root_type : m.elem_spv_type;
}

std::vector<uint32_t> AirLowering::multi_chains(const MultiLocalPtr& m) {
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
}

uint32_t AirLowering::multi_is(const MultiLocalPtr& m, size_t c) {
    const uint32_t eq = spv.alloc_id();
    spv.emit_op(170 /* OpIEqual */, {t_bool, eq, m.sel, spv.const_u32(static_cast<uint32_t>(c))});
    return eq;
}

// Shape shared by the local pointers `vals` (phi/select operands): same storage, pointee and index
// types. Fills m (without sel/idxs) and each operand's root index; returns a failure reason or "".
std::string AirLowering::multi_shape(const std::vector<uint32_t>& vals, MultiLocalPtr& m, std::vector<uint32_t>& cand_of) {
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
            m.last_count = p.last_count;
        } else if (lp.storage != m.storage || lp.elem_spv_type != m.elem_spv_type ||
                   p.root_type != m.root_type || p.idx_types != m.idx_types) {
            return "operands point into differently typed locals";
        } else if (p.last_count != m.last_count) {
            m.last_count = 0;  // no pointer arithmetic on the result (emit_local_gep fails it loudly)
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
}

// Underlying alloca/global value of a local pointer value; ~0u when it is not one, ~1u for a phi/select
// of local pointers.
uint32_t AirLowering::static_local_root(uint32_t vid, int depth) {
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
        return finish(static_local_root(v.elems[0], depth + 1));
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
        return finish(di.args.empty() ? ~0u : static_local_root(di.args[0], depth + 1));
    }
    if (di.rec_code == 16 /* PHI */) {
        for (const auto& in : di.phi_incoming) {
            if (in.first >= 0 && static_local_root(static_cast<uint32_t>(in.first), depth + 1) != ~0u) r = ~1u;
        }
    } else if ((di.rec_code == 29 || di.rec_code == 5 /* SELECT */) && di.args.size() >= 2) {
        for (int k = 0; k < 2; ++k) {
            if (static_local_root(di.args[k], depth + 1) != ~0u) r = ~1u;
        }
    }
    return finish(r);
}

uint32_t AirLowering::root_var_of(uint32_t root_vid) {
    if (auto it = alloca_vars.find(root_vid); it != alloca_vars.end()) return it->second;
    if (auto it = global_priv_vars.find(root_vid); it != global_priv_vars.end()) return it->second;
    return 0;
}

bool AirLowering::is_nonneg(uint32_t vid) {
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
}

// Defining instruction of an instruction value (nullptr for constants, params, globals).
const AirInst* AirLowering::def_of(uint32_t vid) {
    if (lp_inst_of_val.empty()) {
        lp_inst_of_val.assign(mod.values.size(), -1);
        for (size_t ii = 0; ii < mod.insts.size(); ++ii) {
            const uint32_t d = mod.insts[ii].val_idx;
            if (d != ~0u && d < lp_inst_of_val.size()) lp_inst_of_val[d] = static_cast<int32_t>(ii);
        }
    }
    if (vid >= lp_inst_of_val.size() || lp_inst_of_val[vid] < 0) return nullptr;
    return &mod.insts[static_cast<size_t>(lp_inst_of_val[vid])];
}

// Pointer value into Metal `constant` memory (addrspace 2). GEP values carry their source element type, so the
// address space comes from the GEP's base.
bool AirLowering::is_constant_ptr(uint32_t vid) {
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
}

// u32 form of an index value id of spv type `t` (GEP indices are i32 / i64; arithmetic on them is modulo 2^32 here).
uint32_t AirLowering::index_u32(uint32_t id, uint32_t t) {
    if (t == t_u32) return id;
    const uint32_t r = spv.alloc_id();
    spv.emit_op(t == t_i32 ? 124 /* OpBitcast */ : 113 /* OpUConvert */, {t_u32, r, id});
    return r;
}

// Array / vector index clamped to [0, cnt - 1]. DXIL->AIR speculatively indexes Function/Private arrays at -1
// before an OpSelect (e.g. cs:53f4e96f7f11 CalcSurfelShadow `%41[sext(-1)]`, cs:aa95 `CASCADE[-1]`), which is
// SPIR-V UB and faults/hangs Adreno PVTMEM when spilled.
uint32_t AirLowering::clamped_index(uint32_t arg_vi, uint32_t cnt) {
    const auto& idx_av = mod.values[arg_vi];
    if (idx_av.kind == AirValue::Const && idx_av.ce_rec_code == 0) {
        return spv.const_u32(static_cast<uint32_t>(std::min<uint64_t>(idx_av.u_val, cnt - 1)));
    }
    const uint32_t idx_spv_t = idx_av.spv_type ? idx_av.spv_type : map_type(idx_av.type_id);
    const uint32_t idx_u32 = index_u32(get_val(arg_vi), idx_spv_t);
    const uint32_t clamped = spv.alloc_id();
    spv.emit_op(12 /* OpExtInst */, {t_u32, clamped, glsl_ext, 38 /* UMin */, idx_u32, spv.const_u32(cnt - 1)});
    return clamped;
}

void AirLowering::emit_local_gep(const AirInst& gi) {
    uint32_t base_vi = gi.args[0];
    std::vector<uint32_t> idxs;
    std::vector<uint32_t> idx_types;
    uint32_t cur_air_t = gi.explicit_type;
    uint32_t last_count = 0;  // container size of the last index in idxs (0: struct field / none)
    auto mit = multi_ptrs.find(base_vi);
    // What the base points at in SPIR-V (a bitcast of a local pointer keeps the chain and its pointee).
    const uint32_t base_air = mit != multi_ptrs.end() ? mit->second.elem_air_type : local_ptrs[base_vi].elem_air_type;
    // The first index steps over whole objects of the GEP's source type. The base is either
    //   * an object of that type (same type): index 0 is a no-op; another index is pointer arithmetic, which
    //     a logical pointer can only do inside the array the base is an element of, so it is added to the
    //     base's last array index (`fold`);
    //   * an array / vector of that type viewed as a pointer to its first element (bitcast [N x T]* -> T*):
    //     the first index selects the element and is an ordinary (clamped) array index.
    // Until cache v43 a nonzero first index was always appended as a further access-chain index: right for
    // the array view, wrong element or an invalid chain for real pointer arithmetic, and never clamped.
    const bool same_type = base_air == gi.explicit_type ||
                           (base_air < mod.types.size() && gi.explicit_type < mod.types.size() &&
                            map_type(base_air) == map_type(gi.explicit_type));
    const bool array_view =
        !same_type && base_air < mod.types.size() &&
        (mod.types[base_air].kind == AirType::Array || mod.types[base_air].kind == AirType::Vector) &&
        mod.types[base_air].count > 0 && !mod.types[base_air].elems.empty() &&
        (mod.types[base_air].elems[0] == gi.explicit_type ||
         map_type(mod.types[base_air].elems[0]) == map_type(gi.explicit_type));
    uint32_t fold = 0;  // u32 id added to the base's last array index (0 = none)
    for (size_t k = 1; k < gi.args.size(); ++k) {
        uint32_t iv = get_val(gi.args[k]);
        uint32_t iv_t = 0;
        {
            const auto& raw_av = mod.values[gi.args[k]];
            iv_t = raw_av.spv_type ? raw_av.spv_type : map_type(raw_av.type_id);
        }
        if (k == 1) {
            const auto& idx_av = mod.values[gi.args[k]];
            const bool zero = idx_av.kind == AirValue::Const && idx_av.ce_rec_code == 0 && idx_av.u_val == 0;
            if (array_view && (!zero || gi.args.size() > 2)) {
                const uint32_t cnt = mod.types[base_air].count;
                idxs.push_back(clamped_index(gi.args[k], cnt));
                idx_types.push_back(t_u32);
                last_count = cnt;
                continue;
            }
            if (zero) continue;  // same object (or a view the access chain already points at)
            if (!same_type) {
                fail_reason = "Pointer arithmetic on a local pointer whose pointee type differs from the GEP's";
                return;
            }
            fold = index_u32(iv, iv_t);
            continue;
        }
        if (cur_air_t < mod.types.size()) {
            if (mod.types[cur_air_t].kind == AirType::Struct) {
                uint32_t fi = static_cast<uint32_t>(mod.values[gi.args[k]].u_val);
                iv = spv.const_u32(fi);
                iv_t = t_u32;
                last_count = 0;
                cur_air_t = (fi < mod.types[cur_air_t].elems.size()) ? mod.types[cur_air_t].elems[fi] : 0;
            } else if (mod.types[cur_air_t].kind == AirType::Array ||
                       mod.types[cur_air_t].kind == AirType::Vector) {
                const uint32_t cnt = mod.types[cur_air_t].count;
                if (cnt > 0 && gi.args[k] < mod.values.size()) {
                    iv_t = t_u32;
                    iv = clamped_index(gi.args[k], cnt);
                }
                last_count = cnt;
                cur_air_t = mod.types[cur_air_t].elems.empty() ? 0 : mod.types[cur_air_t].elems[0];
            }
        }
        idxs.push_back(iv);
        idx_types.push_back(iv_t);
    }
    // Base's last array index + fold, clamped to that array. False when the base is not an array element.
    auto fold_last = [&](std::vector<uint32_t>& path_idxs, std::vector<uint32_t>& path_types,
                         uint32_t path_last_count) -> bool {
        if (path_idxs.empty() || path_last_count == 0 || path_types.size() != path_idxs.size()) return false;
        const uint32_t sum = spv.alloc_id();
        spv.emit_op(128 /* OpIAdd */, {t_u32, sum, index_u32(path_idxs.back(), path_types.back()), fold});
        const uint32_t clamped = spv.alloc_id();
        spv.emit_op(12 /* OpExtInst */,
                    {t_u32, clamped, glsl_ext, 38 /* UMin */, sum, spv.const_u32(path_last_count - 1)});
        path_idxs.back() = clamped;
        path_types.back() = t_u32;
        return true;
    };
    uint32_t elem_spv_t = map_type(cur_air_t);
    if (mit != multi_ptrs.end()) {
        // GEP of a pointer that selects between locals: same selector, longer shared index list.
        MultiLocalPtr m = mit->second;
        if (fold != 0 && !fold_last(m.idxs, m.idx_types, m.last_count)) {
            fail_reason = "Pointer arithmetic on a phi/select of local pointers that are not array elements";
            return;
        }
        m.idxs.insert(m.idxs.end(), idxs.begin(), idxs.end());
        m.idx_types.insert(m.idx_types.end(), idx_types.begin(), idx_types.end());
        if (!idxs.empty()) {
            m.elem_spv_type = elem_spv_t;
            m.elem_air_type = cur_air_t;
            m.last_count = last_count;
        }
        mod.values[gi.val_idx].spv_id = m.sel ? m.sel : spv.const_u32(0);
        mod.values[gi.val_idx].spv_type = t_u32;
        multi_ptrs[gi.val_idx] = std::move(m);
        return;
    }
    const LocalPtrRef lp = local_ptrs[base_vi];
    uint32_t sc = lp.storage;
    uint32_t ptr_ty = spv.type_pointer(sc, elem_spv_t);
    if (fold != 0) {
        // Rebuilt from the root: the base's own chain cannot be indexed backwards.
        auto pit = local_paths.find(base_vi);
        LocalPtrPath p;
        if (pit != local_paths.end()) p = pit->second;
        if (pit == local_paths.end() || !fold_last(p.idxs, p.idx_types, p.last_count)) {
            fail_reason = "Pointer arithmetic on a local pointer that is not an array element";
            return;
        }
        p.idxs.insert(p.idxs.end(), idxs.begin(), idxs.end());
        p.idx_types.insert(p.idx_types.end(), idx_types.begin(), idx_types.end());
        if (!idxs.empty()) p.last_count = last_count;
        uint32_t ac = spv.alloc_id();
        std::vector<uint32_t> ops_ac{ptr_ty, ac, p.root};
        ops_ac.insert(ops_ac.end(), p.idxs.begin(), p.idxs.end());
        spv.emit_op(65 /* OpAccessChain */, ops_ac);
        local_ptrs[gi.val_idx] = {ac, elem_spv_t, sc, cur_air_t};
        mod.values[gi.val_idx].spv_id = ac;
        local_paths[gi.val_idx] = std::move(p);
        mod.values[gi.val_idx].spv_type = ptr_ty;
        local_ptr_bb[gi.val_idx] = spill_cur_bb;
        return;
    }
    if (auto pit = local_paths.find(base_vi); pit != local_paths.end()) {
        LocalPtrPath p = pit->second;
        p.idxs.insert(p.idxs.end(), idxs.begin(), idxs.end());
        p.idx_types.insert(p.idx_types.end(), idx_types.begin(), idx_types.end());
        if (!idxs.empty()) p.last_count = last_count;
        local_paths[gi.val_idx] = std::move(p);
    } else {
        local_paths.erase(gi.val_idx);
    }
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
    local_ptr_bb[gi.val_idx] = spill_cur_bb;
}

// Spilled structured CFG: make sure a local pointer used in the current block has a chain emitted here.
void AirLowering::refresh_local_ptr(uint32_t vid, int depth) {
    if (!struct_spill || depth > 16) return;
    if (vid >= spill_escapes.size() || !spill_escapes[vid]) return;
    auto it = local_ptr_bb.find(vid);
    if (it == local_ptr_bb.end() || it->second == spill_cur_bb) return;
    if (vid >= spill_inst_of_val.size() || spill_inst_of_val[vid] < 0) return;
    const AirInst& gi = mod.insts[static_cast<size_t>(spill_inst_of_val[vid])];
    if (gi.rec_code != 43 || gi.args.empty()) return;
    refresh_local_ptr(gi.args[0], depth + 1);
    emit_local_gep(gi);
}

uint32_t AirLowering::ensure_u64(uint32_t spv_id, uint32_t air_tid) {
    if (air_tid < mod.types.size() && mod.types[air_tid].kind == AirType::Int && mod.types[air_tid].bits < 64) {
        uint32_t r = spv.alloc_id();
        spv.emit_op(113 /* OpUConvert */, {t_u64, r, spv_id});
        return r;
    }
    return spv_id;
}

void AirLowering::resolve_ce(uint32_t vid) {
    if (vid >= mod.values.size() || ce_state[vid] != 0) return;
    AirValue& v = mod.values[vid];
    if (v.ce_rec_code == 0) {
        ce_state[vid] = 2;
        return;
    }
    ce_state[vid] = 1;
    for (uint32_t op : v.elems) resolve_ce(op);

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
                const uint32_t a = get_val(src_vi);
                const uint32_t rt = map_type(v.type_id);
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
                        mod.values[src_vi].spv_type ? mod.values[src_vi].spv_type : map_type(src_t);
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
            uint32_t addr = ensure_u64(get_val(base_vi),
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
        const uint32_t rt = map_type(v.type_id);
        const uint32_t a = get_val(v.elems[0]);
        const uint32_t b = get_val(v.elems[1]);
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
}

void AirLowering::lower_gep(const AirInst& inst) {
    if (inst.args.empty()) return;
    uint32_t base_vi = inst.args[0];
    if (local_ptrs.count(base_vi) || multi_ptrs.count(base_vi)) {
        emit_local_gep(inst);
    } else {
        // PhysicalStorageBuffer u64 pointer arithmetic!
        auto has_guarded_ptr = [&](uint32_t vid) -> bool {
            if (vid >= mod.values.size()) return false;
            const auto& bv = mod.values[vid];
            if (bv.guarded_spv_id == 0) return false;
            if (struct_spill && vid < spill_escapes.size() && spill_escapes[vid] &&
                spill_def_bb[vid] != spill_cur_bb) {
                return false;
            }
            return true;
        };
        const bool base_has_guard = has_guarded_ptr(base_vi);
        uint32_t addr = base_has_guard ? mod.values[base_vi].guarded_spv_id : get_val(base_vi);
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
                const uint32_t iv = get_val(idx_vid);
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
            return;
        }
        // Generic path: the index values as written (peeled constant addends are not used here).
        for (const auto& [idx_vid, stride] : dyn_terms) {
            uint32_t iv64 = ensure_u64(get_val(idx_vid), mod.values[idx_vid].type_id);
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
}

void AirLowering::lower_load(const AirInst& inst) {
    if (inst.args.empty()) return;
    uint32_t pvi = inst.args[0];
    uint32_t res_t = map_type(inst.explicit_type);
    uint32_t out_id = spv.alloc_id();
    if (auto mit = multi_ptrs.find(pvi); mit != multi_ptrs.end()) {
        // Load every candidate and keep the selected one.
        const MultiLocalPtr& m = mit->second;
        const uint32_t et = multi_elem(m);
        const uint32_t eb = spv.numeric_type_bits(et);
        if ((et != res_t && (eb == 0 || eb != spv.numeric_type_bits(res_t))) ||
            (m.roots.size() > 1 && eb == 0)) {
            fail_reason = "Load type through a phi/select of local pointers";
            return;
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
        return;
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
                return;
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
                return;
            }
            uint32_t raw = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {et, raw, local_ptrs[pvi].spv_ptr});
            spv.emit_op(124 /* OpBitcast */, {res_t, out_id, raw});
        } else {
            spv.emit_op(61 /* OpLoad */, {res_t, out_id, local_ptrs[pvi].spv_ptr});
        }
    } else {
        // The alignment the load states (none: the type's ABI alignment). Until cache v43 it was
        // min(16, size), stronger than AIR promises for e.g. a <4 x i32> raw-buffer load at align 4.
        const uint64_t align = inst.align ? inst.align : air_type_align(mod, inst.explicit_type);
        const bool ptr_preguarded =
            pvi < mod.values.size() && mod.values[pvi].guarded_spv_id != 0 &&
            !(struct_spill && pvi < spill_escapes.size() && spill_escapes[pvi] &&
              spill_def_bb[pvi] != spill_cur_bb);
        // A signed dynamic offset is already folded into guarded_dyn_base (64-bit), the load indexes
        // it with constant words only.
        uint32_t root_id = 0;
        const bool ro = is_constant_ptr(pvi);  // read-only Block access (see ro_block_ptr_type)
        if (ptr_preguarded && align >= 4) {  // emit_root_load reads whole words (Aligned 4)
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
            out_id = emit_phys_load(res_t, align, get_val(pvi), false, ro);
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
}

void AirLowering::lower_store(const AirInst& inst) {
    if (inst.args.size() < 2) return;
    uint32_t pvi = inst.args[0];
    uint32_t vvi = inst.args[1];
    // LLVM 15 STORE arg ordering: check whether args[0] is value & args[1] is pointer
    if (!local_ptrs.count(pvi) && !multi_ptrs.count(pvi) && !mod.values[pvi].is_physical_ptr &&
        (local_ptrs.count(vvi) || multi_ptrs.count(vvi) || mod.values[vvi].is_physical_ptr)) {
        std::swap(pvi, vvi);
    }
    if (multi_ptrs.count(vvi)) {
        fail_reason = "Store of a phi/select of local pointers";
        return;
    }
    uint32_t val_id = get_val(vvi);
    if (auto mit = multi_ptrs.find(pvi); mit != multi_ptrs.end()) {
        // Store to the selected candidate; the others get their own value back (Function/Private
        // memory is per invocation, so the rewrite is invisible).
        const MultiLocalPtr& m = mit->second;
        const uint32_t et = multi_elem(m);
        const uint32_t val_spv_t = mod.values[vvi].spv_type ? mod.values[vvi].spv_type
                                                             : map_type(mod.values[vvi].type_id);
        const uint32_t eb = spv.numeric_type_bits(et);
        if ((et != val_spv_t && (eb == 0 || eb != spv.numeric_type_bits(val_spv_t))) ||
            (m.roots.size() > 1 && (eb == 0 || m.storage == kSpvStorageWorkgroup))) {
            fail_reason = "Store type/storage through a phi/select of local pointers";
            return;
        }
        if (et != val_spv_t) {
            const uint32_t bc = spv.alloc_id();
            spv.emit_op(124 /* OpBitcast */, {et, bc, val_id});
            val_id = bc;
        }
        const std::vector<uint32_t> chains = multi_chains(m);
        if (chains.size() == 1) {
            spv.emit_op(62 /* OpStore */, {chains[0], val_id});
            return;
        }
        for (size_t c = 0; c < chains.size(); ++c) {
            const uint32_t old = spv.alloc_id();
            spv.emit_op(61 /* OpLoad */, {et, old, chains[c]});
            const uint32_t eq = multi_is(m, c);
            const uint32_t nv = spv.alloc_id();
            spv.emit_op(169 /* OpSelect */, {et, nv, eq, val_id, old});
            spv.emit_op(62 /* OpStore */, {chains[c], nv});
        }
        return;
    }
    if (local_ptrs.count(pvi)) {
        uint32_t dst_et = local_ptrs[pvi].elem_spv_type;
        uint32_t val_spv_t = mod.values[vvi].spv_type ? mod.values[vvi].spv_type : map_type(mod.values[vvi].type_id);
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
        uint32_t val_spv_t = map_type(mod.values[vvi].type_id);
        uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, val_spv_t);
        uint32_t ptr_id = spv.alloc_id();
        spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, store_addr_of(pvi)});
        // The alignment the store states (none: the type's ABI alignment), as for LOAD.
        const uint64_t align = inst.align ? inst.align : air_type_align(mod, mod.values[vvi].type_id);
        spv.emit_op(62 /* OpStore */, {ptr_id, val_id, 0x2, static_cast<uint32_t>(std::max<uint64_t>(1, align))});
    }
}

void AirLowering::lower_atomicrmw(const AirInst& inst) {
    if (inst.args.size() < 2) return;
    uint32_t pvi = inst.args[0];
    uint32_t rt = map_type(inst.explicit_type);
    uint32_t val = get_val(inst.args[1]);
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
                return;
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
            return;
        }
        if (wg_ptr) {
            spv.emit_op(op, {rt, res, local_ptrs[pvi].spv_ptr, spv.const_u32(2 /* Workgroup */),
                             spv.const_u32(0 /* Relaxed */), val});
        } else {
            uint32_t ptr_ty = spv.type_pointer(kSpvStoragePhysicalStorageBuffer, rt);
            uint32_t ptr_id = spv.alloc_id();
            spv.emit_op(120 /* OpConvertUToPtr */, {ptr_ty, ptr_id, store_addr_of(pvi)});
            spv.emit_op(op, {rt, res, ptr_id, spv.const_u32(1 /* Device */), spv.const_u32(0 /* Relaxed */), val});
        }
    }
    mod.values[inst.val_idx].spv_id = res;
    mod.values[inst.val_idx].spv_type = rt;
}

// Push-constant loads (StageArgs table, null buffer) and the pointer guard's constants.
void AirLowering::setup_memory_guard() {
    // Late Function variables (structured CFG phis and spills) are inserted here, right after the alloca variables.
    entry_var_pos = spv.function_words();
    // Load StageArgs base BDA from Push Constants
    pc_member = (fn.stage == ShaderStage::Vertex) ? 0u : (fn.stage == ShaderStage::Fragment ? 1u : 2u);
    pc_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStoragePushConstant, t_u64), pc_ptr, var_pc, spv.const_u32(pc_member)});
    stage_args_bda = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u64, stage_args_bda, pc_ptr});
    null_pc_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStoragePushConstant, t_u64), null_pc_ptr, var_pc, spv.const_u32(3)});
    null_bda = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u64, null_bda, null_pc_ptr});
    // The guard works on the two 32-bit halves of the address: Adreno has no 64-bit integer ALU, so 64-bit
    // sub / compare / add / select each lower to several instructions (~17 per guard); this form is ~9.
    //   valid      = hi < 2^(40-32) && (hi != 0 || lo >= kNullGuardLimit)   <=>  kNullGuardLimit <= addr < 2^40
    //   redirected = {null_lo + (lo & (kNullGuardLimit - 1)), null_hi}
    // The runtime aligns null_bda to 1 MiB (metal_runtime kNullBufAlign), so the low-word add never carries and
    // the redirected address equals null_bda + (addr & (kNullGuardLimit - 1)) exactly.
    static_assert(kWildAddrLimit == (1ULL << 40) && kNullGuardLimit <= (1u << 20), "32-bit guard form assumptions");
    t_v2u32 = spv.type_vector(t_u32, 2);
    // The two 32-bit words of a u64. One OpBitcast to uvec2 where the driver gets that right; Qualcomm's compiler
    // returns only 16 bits of the low word for a value loaded from a push constant or from memory (metal_runtime's
    // driver self-test sets u64_split_by_bitcast_ok), so there it is a truncating convert and a shift.
    split_by_bitcast = u64_split_by_bitcast_ok();
    split_u64(null_bda, null_lo, null_hi);
    static_assert(0x7FFFFu + 4u * kDynNullWordMask + kMaxGuardedOffsetDyn < kWriteSinkOffset,
                  "dynamic guarded offsets must stay in the null buffer's zero region");
}

// Local pointer roots (Private globals, allocas) and value analyses for the guard.
void AirLowering::setup_local_pointers() {
    for (auto [gidx, pvar] : global_priv_vars) {
        uint32_t et = map_type(mod.values[gidx].type_id);
        local_ptrs[gidx] = {pvar, et, global_wg_vars.count(gidx) ? kSpvStorageWorkgroup : kSpvStoragePrivate,
                            mod.values[gidx].type_id};
        local_paths[gidx] = {pvar, et, {}, {}, 0};
    }
    for (auto [aidx, avar] : alloca_vars) {
        uint32_t air_et = mod.values[aidx].local_alloca_elem_air_type;
        local_ptrs[aidx] = {avar, map_type(air_et), kSpvStorageFunction, air_et};
        local_paths[aidx] = {avar, local_ptrs[aidx].elem_spv_type, {}, {}, 0};
    }
}

// Constant expressions, materialised in the entry block.
void AirLowering::resolve_constant_exprs() {
    // Materialize ConstantExprs (CE_BINOP/CE_CAST/CE_GEP/CE_INBOUNDS_GEP) in the function entry
    // block so they dominate all blocks (struct_cfg) and register Workgroup/Private
    // global base pointers/GEPs (e.g. `store 0, getelementptr(@prefixSum2, 0, 0)`) in local_ptrs.
    ce_state = std::vector<uint8_t>(mod.values.size(), 0);
    for (uint32_t vi = 0; vi < mod.values.size(); ++vi) {
        if (mod.values[vi].ce_rec_code != 0) resolve_ce(vi);
    }
}

}  // namespace cyport::gfx::metal::air
