// Stage interface.
//
// Vertex / fragment inputs and outputs, kernel parameters and compute built-ins (thread position, SIMD
// group ids), the compute grid clip and RET (writing the stage outputs).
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

// Compute built-ins, all produced as uint3 then adapted to the declared parameter type.
bool AirLowering::is_compute_builtin(const std::string& s) {
    static const char* const kNames[] = {
        "air.thread_position_in_grid", "air.thread_position_in_threadgroup", "air.threadgroup_position_in_grid",
        "air.thread_index_in_threadgroup", "air.threads_per_threadgroup", "air.threadgroups_per_grid",
        "air.threads_per_grid", "air.thread_index_in_simdgroup", "air.simdgroup_index_in_threadgroup",
        "air.thread_index_in_quadgroup", "air.threads_per_simdgroup"};
    for (const char* n : kNames) {
        if (s == n) return true;
    }
    return false;
}

uint32_t AirLowering::load_u32_builtin(uint32_t var) {
    uint32_t id = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {t_u32, id, var});
    return id;
}

uint32_t AirLowering::splat_x(uint32_t s) {
    uint32_t id = spv.alloc_id();
    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, id, s, spv.const_u32(0), spv.const_u32(0)});
    return id;
}

uint32_t AirLowering::load_compute_builtin_u3(const std::string& s) {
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
}

// uint3 -> declared parameter type (uint/ushort scalar, 2- or 3-vectors).
uint32_t AirLowering::adapt_u3_to(uint32_t u3, uint32_t spv_t, uint32_t air_t) {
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
}

void AirLowering::emit_grid_clip() {
    if (grid_clip_cond == 0) return;
    const uint32_t ret_lbl = spv.alloc_id();
    spv.emit_op(247 /* OpSelectionMerge */, {grid_clip_body_lbl, 0});
    spv.emit_op(250 /* OpBranchConditional */, {grid_clip_cond, ret_lbl, grid_clip_body_lbl});
    spv.add_label_id(ret_lbl);
    spv.emit_op(253 /* OpReturn */, {});
    spv.add_label_id(grid_clip_body_lbl);
    grid_clip_cond = 0;
}

void AirLowering::lower_ret(const AirInst& inst) {
    auto coerce_to_v4f32 = [&](uint32_t val_id, uint32_t air_tid, uint32_t spv_ty = 0) -> uint32_t {
        if (spv_ty == t_v4f32) return val_id;
        uint32_t st = spv_ty ? spv_ty : map_type(air_tid);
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
            uint32_t et_spv = map_type(etid);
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
            const uint32_t et_spv = map_type(etid);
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
    if (fn.stage == ShaderStage::Vertex && clip_emul && out_clip != 0) {
        // Emulated clip distances: 1.0 (keep) first, the shader's own [[clip_distance]] values overwrite below.
        const uint32_t one = spv.const_f32(1.0f);
        const uint32_t keep = spv.alloc_id();
        spv.emit_op(80 /* OpCompositeConstruct */, {t_v4f32, keep, one, one, one, one});
        spv.emit_op(62 /* OpStore */, {out_clip, keep});
    }
    if (!inst.args.empty()) {
        uint32_t rv = get_val(inst.args[0]);
        uint32_t rt_air = mod.values[inst.args[0]].type_id;
        if (fn.stage == ShaderStage::Vertex) {
            if (rt_air < mod.types.size() && mod.types[rt_air].kind == AirType::Struct) {
                for (uint32_t fi = 0; fi < mod.types[rt_air].elems.size(); ++fi) {
                    uint32_t fair_t = mod.types[rt_air].elems[fi];
                    uint32_t ft = map_type(fair_t);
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
                                spv.emit_op(81 /* OpCompositeExtract */, {map_type(etid), e, fv, k});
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
                    uint32_t ft = map_type(fair_t);
                    uint32_t fv = spv.alloc_id();
                    spv.emit_op(81, {ft, fv, rv, fi});
                    store_frag_output(fi, fv, fair_t);
                }
            } else {
                store_frag_output(0, rv, rt_air);
            }
        }
    }
    spv.emit_op(253 /* OpReturn */, {});
    block_terminated = true;
}

// Input / output variables of the vertex or fragment stage.
void AirLowering::declare_stage_interface() {
    iface_vars = {var_pc, var_textures, var_samplers};
    declare_ubo_blocks();
    if (fn.stage == ShaderStage::Vertex) {
        in_vid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
        spv.add_decorate(in_vid, kSpvDecBuiltIn, {kSpvBuiltInVertexIndex});
        in_iid = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_u32), kSpvStorageInput);
        spv.add_decorate(in_iid, kSpvDecBuiltIn, {kSpvBuiltInInstanceIndex});
        out_pos = spv.add_variable(spv.type_pointer(kSpvStorageOutput, t_v4f32), kSpvStorageOutput);
        spv.add_decorate(out_pos, kSpvDecBuiltIn, {kSpvBuiltInPosition});
        for (const auto& om : mod.output_meta) {
            // [[position, invariant]]: the same position math in every pipeline that uses it (depth pre-pass).
            if (om.semantic == "air.position" && om.invariant) {
                spv.add_decorate(out_pos, 18 /* Invariant */);
                break;
            }
        }
        iface_vars.push_back(in_vid);
        iface_vars.push_back(in_iid);
        iface_vars.push_back(out_pos);

        // [[user(name)]] outputs -> Location from the name (see varying_location); integer ones as uvec4 so the
        // fragment side can read them flat and bit-exact. [[clip_distance]] -> BuiltIn ClipDistance: until v32 it
        // was a vec4 at the next Location (written as 0), so the game's clip planes never clipped anything.
        uint32_t used_locs = 0;
        uint32_t next_fallback = kVaryingFallbackBase;
        clip_emul = clip_distance_emulated();
        if (clip_emul) {
            // Every vertex shader writes the vec4 (1.0 where it has no clip distance): every fragment shader reads it.
            out_clip = spv.add_variable(spv.type_pointer(kSpvStorageOutput, t_v4f32), kSpvStorageOutput);
            spv.add_decorate(out_clip, kSpvDecLocation, {kClipEmulLocation});
            iface_vars.push_back(out_clip);
        }
        for (const auto& om : mod.output_meta) {
            if (om.semantic == "air.position") continue;
            if (out_targets.size() <= om.field_idx) {
                out_targets.resize(om.field_idx + 1, 0);
                vs_out_kind.resize(om.field_idx + 1, VsOut::Float);
            }
            if (om.semantic == "air.clip_distance" && clip_emul) {
                const uint32_t n = std::clamp<uint32_t>(om.clip_array_size, 1, 8);
                if (out_clip_count == 0) {
                    out_clip_count = std::min(n, kClipEmulMax);
                    if (n > kClipEmulMax) {
                        CYP_LOGW("AIR2SPV", "%s: %u clip distances, the emulation keeps the first %u", fn.name.c_str(),
                                 n, kClipEmulMax);
                    }
                }
                out_targets[om.field_idx] = out_clip;
                vs_out_kind[om.field_idx] = VsOut::Clip;
                continue;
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
        clip_emul = clip_distance_emulated();
        if (clip_emul) {  // tested at the start of main (emit_clip_emulation_test)
            in_clip_emul = spv.add_variable(spv.type_pointer(kSpvStorageInput, t_v4f32), kSpvStorageInput);
            spv.add_decorate(in_clip_emul, kSpvDecLocation, {kClipEmulLocation});
            iface_vars.push_back(in_clip_emul);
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
}

// EXP kExpQcomUboCbuffers (metal_shaders.hpp kUboSet): one uniform block per used `constant` [[buffer(0..7)]]
// parameter, declared before the entry point so it is in its interface list. Not for ray tracing kernels (their
// pipeline layout has another set 1) and not for stages other than vertex / fragment / compute.
void AirLowering::declare_ubo_blocks() {
    if (!ubo_cbuffers() || linked != nullptr) return;
    if (fn.stage != ShaderStage::Vertex && fn.stage != ShaderStage::Fragment && fn.stage != ShaderStage::Compute) return;
    for (const auto& ins : mod.insts) {
        if (ins.rec_code == 34 /* CALL */ && ins.callee_val_idx < mod.values.size() &&
            mod.values[ins.callee_val_idx].name == "cyp.rq.init") {
            return;  // ray queries: the ray tracing pipeline layout
        }
    }
    for (const auto& v : mod.values) {
        if (v.kind != AirValue::Param) continue;
        const AirParamMeta* pm = nullptr;
        for (const auto& m : mod.param_meta) {
            if (m.arg_idx == v.param_idx) {
                pm = &m;
                break;
            }
        }
        if (!pm || pm->unused || pm->semantic != "air.buffer" || pm->location_idx >= kPcInlineBufs) continue;
        if (v.type_id >= mod.types.size() || mod.types[v.type_id].kind != AirType::Pointer ||
            mod.types[v.type_id].addrspace != 2 /* constant */) {
            continue;
        }
        const uint32_t slot = static_cast<uint32_t>(pm->location_idx);
        if (ubo_slot_var[slot] != 0) continue;
        if (ubo_block_ptr_t == 0) {
            const uint32_t arr = spv.type_array(t_u32, spv.const_u32(kUboWords));
            spv.add_decorate(arr, 6 /* ArrayStride */, {4});
            const uint32_t blk = spv.type_struct_unique({arr});
            spv.add_decorate(blk, kSpvDecBlock);
            spv.add_member_decorate(blk, 0, kSpvDecOffset, {0});
            spv.add_member_decorate(blk, 0, 24 /* NonWritable */);
            ubo_block_ptr_t = spv.type_pointer(2 /* Uniform */, blk);
            t_ptr_ubo_u32 = spv.type_pointer(2 /* Uniform */, t_u32);
        }
        const uint32_t var = spv.add_variable(ubo_block_ptr_t, 2 /* Uniform */);
        spv.add_decorate(var, kSpvDecDescriptorSet, {kUboSet});
        spv.add_decorate(var, kSpvDecBinding,
                         {slot + (fn.stage == ShaderStage::Fragment ? kUboFragmentBindingBase : 0u)});
        ubo_slot_var[slot] = var;
        iface_vars.push_back(var);
    }
}

AirLowering::UboRoot AirLowering::make_ubo_root(uint32_t slot, uint32_t bda_u64) {
    if (slot >= kPcInlineBufs || ubo_slot_var[slot] == 0) return {};
    // delta = (u32(address) & (kUboAlign - 1)) >> 2: the runtime binds the block at the address rounded down.
    const uint32_t lo = spv.alloc_id();
    spv.emit_op(113 /* OpUConvert */, {t_u32, lo, bda_u64});
    const uint32_t masked = spv.alloc_id();
    spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, masked, lo, spv.const_u32(kUboAlign - 1)});
    const uint32_t delta = spv.alloc_id();
    spv.emit_op(194 /* OpShiftRightLogical */, {t_u32, delta, masked, spv.const_u32(2)});
    return {ubo_slot_var[slot], delta};
}

// Kernel / stage parameters: built-ins, inputs, buffers, textures.
void AirLowering::bind_parameters() {
    // Materialize Entry Function Parameters
    for (uint32_t vi = 0; vi < mod.values.size(); ++vi) {
        auto& v = mod.values[vi];
        if (v.kind != AirValue::Param) continue;
        AirParamMeta pm;
        for (const auto& m : mod.param_meta) {
            if (m.arg_idx == v.param_idx) { pm = m; break; }
        }
        uint32_t spv_t = map_type(v.type_id);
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
                const uint32_t et_spv = map_type(etid);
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
            if (pm.location_idx < kPcInlineBufs && ubo_slot_var[pm.location_idx] != 0) {
                const UboRoot ur = make_ubo_root(static_cast<uint32_t>(pm.location_idx), v.spv_id);
                if (ur.var != 0) ubo_roots[v.guarded_root] = ur;
            }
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
}

// Compute grid clip (threads outside a dispatchThreads grid).
void AirLowering::setup_grid_clip() {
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
    bb0_lbl = entry_lbl;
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
}

}  // namespace cyport::gfx::metal::air
