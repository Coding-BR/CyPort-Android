// Textures and samplers.
//
// Bindless slots, storage images and typed views, sampling operands, texture results, and the texture
// entries of the built-in function table (sample / read / write / gather / query / atomics / buffers).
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

// Bindless slot = (handle - base) & (table size - 1). The mask keeps nil (0) or stale handles inside
// the descriptor arrays (every slot holds at least a fallback descriptor), instead of indexing far
// out of bounds, which faults the GPU (VK_ERROR_DEVICE_LOST) on Adreno.
void AirLowering::emit_slot64(uint32_t dst, uint32_t handle, uint64_t base) {
    uint32_t diff = spv.alloc_id();
    spv.emit_op(130 /* OpISub */, {t_u64, diff, handle, spv.const_u64(base)});
    const uint64_t mask = base == kSmpGpuIdBase ? kBindlessSamplerSlots - 1 : kBindlessTextureSlots - 1;
    spv.emit_op(199 /* OpBitwiseAnd */, {t_u64, dst, diff, spv.const_u64(mask)});
}

// Same slot in 32-bit arithmetic: the table sizes are far below 2^32, so only the low word of the handle
// matters ((h - base) mod 2^32 has the same low bits). Adreno has no native 64-bit integer ALU; this
// turns a 64-bit sub/and/convert chain (в‰€5 ALU ops) into convert + 2 ops on every texture/sampler access.
uint32_t AirLowering::emit_slot32(uint32_t handle, uint64_t base) {
    uint32_t lo = spv.alloc_id();
    spv.emit_op(113 /* OpUConvert */, {t_u32, lo, handle});
    uint32_t diff = spv.alloc_id();
    spv.emit_op(130 /* OpISub */, {t_u32, diff, lo, spv.const_u32(static_cast<uint32_t>(base))});
    const uint64_t mask = base == kSmpGpuIdBase ? kBindlessSamplerSlots - 1 : kBindlessTextureSlots - 1;
    uint32_t dst = spv.alloc_id();
    spv.emit_op(199 /* OpBitwiseAnd */, {t_u32, dst, diff, spv.const_u32(static_cast<uint32_t>(mask))});
    return dst;  // callers add NonUniform where the index feeds a descriptor access chain
}

bool AirLowering::is_rw_tex_read_2d(const AirInst& ins, const std::string& n) {
    if (n.find("air.read_texture_2d") == std::string::npos || ins.args.size() < 2) return false;
    const bool is_arr = n.find("array") != std::string::npos;
    const uint32_t lod_arg = is_arr ? 3u : 2u;
    const uint32_t acc_arg = is_arr ? 4u : 3u;
    if (ins.args.size() > lod_arg && !is_const_zero(ins.args[lod_arg])) return false;
    return (ins.args.size() > acc_arg && is_const_u32(ins.args[acc_arg], 3 /* access::read_write */)) ||
           rw_tex_vals.count(ins.args[0]) != 0;
}

bool AirLowering::is_rw_tex_read_3d(const AirInst& ins, const std::string& n) {
    if (n.rfind("air.read_texture_3d", 0) != 0 || ins.args.size() < 2) return false;
    if (ins.args.size() > 2u && !is_const_zero(ins.args[2u])) return false;
    return (ins.args.size() > 3u && is_const_u32(ins.args[3u], 3 /* access::read_write */)) ||
           rw_tex_vals.count(ins.args[0]) != 0;
}

AirLowering::Tex2DView AirLowering::tex2d_view_for(const std::string& callee) {
    if (var_tex_u && callee.find(".u.") != std::string::npos) {
        return {t_img2d_arr_u, var_tex_u, spv.type_vector(t_u32, 4), true};
    }
    if (var_tex_s && callee.find(".s.") != std::string::npos) {
        return {t_img2d_arr_s, var_tex_s, spv.type_vector(t_i32, 4), true};
    }
    return {t_img2d_arr, var_textures, 0, false};
}

// level_flag_arg / value_arg: is_level flag and level-or-bias value; grad_arg: dPdx (dPdy follows);
// offset_arg: constant offset vector; min_lod_arg: min_lod_clamp. ~0u = absent.
AirLowering::SampleLod AirLowering::sample_lod(const AirInst& in, const std::string& callee, uint32_t level_flag_arg, uint32_t value_arg, uint32_t grad_arg, uint32_t offset_arg, uint32_t min_lod_arg) {
    SampleLod r;
    auto has = [&](uint32_t a) { return a != ~0u && a < in.args.size(); };
    uint32_t mask = 0;
    std::vector<uint32_t> words;
    if (has(grad_arg) && has(grad_arg + 1)) {
        mask |= 0x4;  // Grad
        words.push_back(get_val(in.args[grad_arg]));
        words.push_back(get_val(in.args[grad_arg + 1]));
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
            words.push_back(get_val(in.args[offset_arg]));
        } else {
            spv.add_capability(25 /* ImageGatherExtended */);
            mask |= 0x10;  // Offset
            words.push_back(get_val(in.args[offset_arg]));
        }
    }
    if (has(min_lod_arg) && !const_is_zero(in.args[min_lod_arg])) {
        // MinLod needs the MinLod capability (shaderResourceMinLod); no game shader passes one. Until cache v43
        // it was ignored with a warning.
        r.min_lod = true;
    }
    if (mask) {
        r.ops.push_back(mask);
        r.ops.insert(r.ops.end(), words.begin(), words.end());
    }
    return r;
}

// Stores a texture-style result (float4 carrier holding the texel bits) into the AIR call result:
// the bare vector, or a struct whose member 0 is the vector (half / int vectors converted / bitcast).
void AirLowering::pack_v4_result(const AirInst& inst, uint32_t c_v4f) {
    uint32_t ret_st = map_type(inst.explicit_type);
    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct &&
        !mod.types[inst.explicit_type].elems.empty()) {
        const auto& st = mod.types[inst.explicit_type];
        std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
        fields.push_back(0);
        for (size_t mi = 0; mi < st.elems.size(); ++mi) {
            uint32_t m_spv = map_type(st.elems[mi]);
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
}

// air.sample_texture_3d, air.sample_texture_cube, air.read_texture_3d
bool AirLowering::call_sample_texture_3d_cube(const AirInst& inst, const std::string& cname) {
    if (!(((cname.rfind("air.sample_texture_3d", 0) == 0 && var_tex3d && inst.args.size() >= 3) ||
        (cname.rfind("air.sample_texture_cube", 0) == 0 && var_texcube && inst.args.size() >= 3) ||
        (cname.rfind("air.read_texture_3d", 0) == 0 &&
        (var_tex3d || var_simg3d_f || var_simg3d_u || var_simg3d_s) && inst.args.size() >= 2)))) {
        return false;
    }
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
        uint32_t v = get_val(air_val);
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
    uint32_t tid32 = slot_of(get_val(inst.args[0]), kTexGpuIdBase);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, img_t), tex_ptr, img_var, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {img_t, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t col = spv.alloc_id();
    if (is_rw_3d) {
        uint32_t xyz = get_val(inst.args[1]);
        if (is_sint3 || is_uint3) {
            uint32_t icol = spv.alloc_id();
            uint32_t iv_t = spv.type_vector(is_sint3 ? t_i32 : t_u32, 4);
            spv.emit_op(98 /* OpImageRead */, {iv_t, icol, tex_obj, xyz});
            spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, icol});
        } else {
            spv.emit_op(98 /* OpImageRead */, {t_v4f32, col, tex_obj, xyz});
        }
    } else if (is_read) {
        uint32_t xyz = get_val(inst.args[1]);
        uint32_t lod = spv.const_u32(0);
        if (inst.args.size() > 2) {
            uint32_t lt = mod.values[inst.args[2]].type_id;
            if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int) {
                lod = get_val(inst.args[2]);
            }
        }
        spv.emit_op(95 /* OpImageFetch */, {t_v4f32, col, tex_obj, xyz, 0x2 /* Lod */, lod});
    } else {
        uint32_t sid32 = slot_of(get_val(inst.args[1]), kSmpGpuIdBase);
        uint32_t smp_ptr = spv.alloc_id();
        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
        spv.add_decorate(smp_ptr, kSpvDecNonUniform);
        uint32_t smp_obj = spv.alloc_id();
        spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
        spv.add_decorate(smp_obj, kSpvDecNonUniform);
        uint32_t si = spv.alloc_id();
        spv.emit_op(86 /* OpSampledImage */, {is_cube ? t_sampled_imgcube : t_sampled_img3d, si, tex_obj, smp_obj});
        spv.add_decorate(si, kSpvDecNonUniform);
        uint32_t coord = get_val(inst.args[2]);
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
        if (sl.min_lod) {
            fail_reason = "min_lod_clamp is not translated: " + cname;
            return true;
        }
        std::vector<uint32_t> sop{t_v4f32, col, si, coord_v};
        sop.insert(sop.end(), sl.ops.begin(), sl.ops.end());
        spv.emit_op(sl.opcode, sop);
    }
    uint32_t ret_st = map_type(inst.explicit_type);
    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
        const auto& st = mod.types[inst.explicit_type];
        std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
        for (size_t mi = 0; mi < st.elems.size(); ++mi) {
            uint32_t m_air = st.elems[mi];
            uint32_t m_spv = map_type(m_air);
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
    return true;
}

// air.sample_compare_depth_2d
bool AirLowering::call_sample_compare_depth(const AirInst& inst, const std::string& cname) {
    if (!(cname.rfind("air.sample_compare_depth_2d", 0) == 0 && inst.args.size() >= 5 &&
        var_tex_depth != 0)) {
        return false;
    }
    // (depth tex, smp, [i32 0,] float2 coord, [uint layer,] float ref, ...) -> float.
    // Depth=1 image from binding 6 + compare sampler from binding 7, sampled with an explicit Lod 0. The game's calls
    // all pass explicit level 0, offset 0. Until cache v45 this was Grad (0,0),(0,0) (what glslc emits for
    // textureGrad(sampler2DArrayShadow): GLSL has no textureLod for that sampler type, SPIR-V and Vulkan do); on ir3 a
    // gradient sample is a separate, slower instruction, and the shadow PCF loops repeat it per tap
    // (docs/runtime-audit.md, S11). Same texel: a zero gradient gives lambda -inf, Lod 0 gives 0, both clamp to the
    // sampler's minLod and both pick the magnification filter; the compare twins have mipLodBias 0
    // (metal_runtime_setup_register.inl), which a zero gradient ignored and an explicit Lod would not.
    const bool is_arr = cname.rfind("air.sample_compare_depth_2d_array", 0) == 0;
    auto kind_of = [&](uint32_t air_val) -> int {
        uint32_t vt = mod.values[air_val].type_id;
        return vt < mod.types.size() ? static_cast<int>(mod.types[vt].kind) : -1;
    };
    size_t ci = 2;
    while (ci < inst.args.size() && kind_of(inst.args[ci]) != static_cast<int>(AirType::Vector)) ++ci;
    size_t li = ci + 1;
    size_t ri = is_arr ? ci + 2 : ci + 1;
    // After the reference: (i1, int2 offset, i1 is_level, float level_or_bias, float min_lod, i32).
    // The lowering samples level 0 without offset; until cache v43 it assumed the arguments said so.
    // Anything else (an offset, a bias, a level above 0, a min_lod clamp) fails the translation.
    auto zero_arg = [&](size_t i) { return i < inst.args.size() && const_is_zero(inst.args[i]); };
    if (ri + 5 < inst.args.size() &&
        !(zero_arg(ri + 2) && const_flag(inst.args[ri + 3]) == 1 && zero_arg(ri + 4) && zero_arg(ri + 5))) {
        fail_reason = "sample_compare with an offset, a bias, a level above 0 or a min_lod clamp: " + cname;
        return true;
    }
    if (ri < inst.args.size() && kind_of(inst.args[ri]) == static_cast<int>(AirType::Float)) {
        uint32_t tex_h = get_val(inst.args[0]);
        uint32_t smp_h = get_val(inst.args[1]);
        uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
        spv.add_decorate(tid32, kSpvDecNonUniform);
        uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
        spv.add_decorate(sid32, kSpvDecNonUniform);
        uint32_t tex_ptr = spv.alloc_id();
        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr_depth), tex_ptr,
                         var_tex_depth, tid32});
        spv.add_decorate(tex_ptr, kSpvDecNonUniform);
        uint32_t tex_obj = spv.alloc_id();
        spv.emit_op(61, {t_img2d_arr_depth, tex_obj, tex_ptr});
        spv.add_decorate(tex_obj, kSpvDecNonUniform);
        uint32_t smp_ptr = spv.alloc_id();
        spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_cmp_samplers,
                         sid32});
        spv.add_decorate(smp_ptr, kSpvDecNonUniform);
        uint32_t smp_obj = spv.alloc_id();
        spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
        spv.add_decorate(smp_obj, kSpvDecNonUniform);
        uint32_t si = spv.alloc_id();
        spv.emit_op(86 /* OpSampledImage */, {t_sampled_img_depth, si, tex_obj, smp_obj});
        spv.add_decorate(si, kSpvDecNonUniform);
        uint32_t uv = get_val(inst.args[ci]);
        uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
        spv.emit_op(81, {t_f32, u0, uv, 0});
        spv.emit_op(81, {t_f32, v0, uv, 1});
        uint32_t w0 = spv.const_f32(0.0f);
        if (is_arr && kind_of(inst.args[li]) == static_cast<int>(AirType::Int)) {
            w0 = spv.alloc_id();
            spv.emit_op(112 /* OpConvertUToF */, {t_f32, w0, get_val(inst.args[li])});
        }
        uint32_t uvw = spv.alloc_id();
        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3f32, uvw, u0, v0, w0});
        uint32_t res = spv.alloc_id();
        spv.emit_op(90 /* OpImageSampleDrefExplicitLod */,
                    {t_f32, res, si, uvw, get_val(inst.args[ri]), 0x2 /* Lod */, spv.const_f32(0.0f)});
        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
            // { float value, <residency/extra fields> }
            const auto& st = mod.types[inst.explicit_type];
            uint32_t ret_st = map_type(inst.explicit_type);
            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
            for (size_t mi = 0; mi < st.elems.size(); ++mi) {
                uint32_t m_spv = map_type(st.elems[mi]);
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
        return true;
    }
    return true;
}

// air.sample_texture_2d_array, air.sample_texture_2d
bool AirLowering::call_sample_texture_2d(const AirInst& inst, const std::string& cname) {
    if (!((cname.find("air.sample_texture_2d_array") != std::string::npos ||
        cname.find("air.sample_texture_2d") != std::string::npos) && inst.args.size() >= 3)) {
        return false;
    }
    // args[0]=tex handle (u64), args[1]=smp handle (u64), args[2]=vec2 coord, args[3]=array idx
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t smp_h = get_val(inst.args[1]);
    uint32_t uv = get_val(inst.args[2]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
    spv.add_decorate(sid32, kSpvDecNonUniform);

    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t smp_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
    spv.add_decorate(smp_ptr, kSpvDecNonUniform);
    uint32_t smp_obj = spv.alloc_id();
    spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
    spv.add_decorate(smp_obj, kSpvDecNonUniform);

    uint32_t si = spv.alloc_id();
    spv.emit_op(86 /* OpSampledImage */, {t_sampled_img, si, tex_obj, smp_obj});
    spv.add_decorate(si, kSpvDecNonUniform);
    // Append slice 0 (or args[3]) to make vec3 UVW for arrayed 2D image
    uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
    spv.emit_op(81, {t_f32, u0, uv, 0});
    spv.emit_op(81, {t_f32, v0, uv, 1});
    uint32_t w0 = spv.const_f32(0.0f);
    if (cname.find("array") != std::string::npos && inst.args.size() > 3) {
        uint32_t sl_t = mod.values[inst.args[3]].type_id;
        uint32_t sl_v = get_val(inst.args[3]);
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
    if (sl.min_lod) {
        fail_reason = "min_lod_clamp is not translated: " + cname;
        return true;
    }
    std::vector<uint32_t> sop{t_v4f32, col, si, uvw};
    sop.insert(sop.end(), sl.ops.begin(), sl.ops.end());
    spv.emit_op(sl.opcode, sop);
    auto pack_tex_ret = [&](uint32_t c_v4f) {
        uint32_t ret_st = map_type(inst.explicit_type);
        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
            const auto& st = mod.types[inst.explicit_type];
            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
            if (!st.elems.empty()) {
                uint32_t m0_air = st.elems[0];
                uint32_t m0_spv = map_type(m0_air);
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
                    fields.push_back(spv.const_null(map_type(st.elems[mi])));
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
    return true;
}

// air.read_texture_2d_array, air.read_texture_2d
bool AirLowering::call_read_texture_2d(const AirInst& inst, const std::string& cname) {
    if (!((cname.find("air.read_texture_2d_array") != std::string::npos ||
        cname.find("air.read_texture_2d") != std::string::npos) && inst.args.size() >= 2)) {
        return false;
    }
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t xy = get_val(inst.args[1]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t x0 = spv.alloc_id(), y0 = spv.alloc_id();
    spv.emit_op(81, {t_u32, x0, xy, 0});
    spv.emit_op(81, {t_u32, y0, xy, 1});
    uint32_t z0 = spv.const_u32(0);
    if (cname.find("array") != std::string::npos && inst.args.size() > 2) {
        uint32_t zt = mod.values[inst.args[2]].type_id;
        if (zt < mod.types.size() && mod.types[zt].kind == AirType::Int) {
            z0 = get_val(inst.args[2]);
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
        spv.add_decorate(img_ptr, kSpvDecNonUniform);
        uint32_t img_obj = spv.alloc_id();
        spv.emit_op(61, {simg_t, img_obj, img_ptr});
        spv.add_decorate(img_obj, kSpvDecNonUniform);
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
        spv.add_decorate(tex_ptr, kSpvDecNonUniform);
        uint32_t tex_obj = spv.alloc_id();
        spv.emit_op(61, {view.img_t, tex_obj, tex_ptr});
        spv.add_decorate(tex_obj, kSpvDecNonUniform);
        uint32_t lod_arg = (cname.find("array") != std::string::npos) ? 3u : 2u;
        uint32_t lod = spv.const_u32(0);
        if (inst.args.size() > lod_arg) {
            uint32_t lt = mod.values[inst.args[lod_arg]].type_id;
            if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int) {
                lod = get_val(inst.args[lod_arg]);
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
        uint32_t ret_st = map_type(inst.explicit_type);
        if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct) {
            const auto& st = mod.types[inst.explicit_type];
            std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
            if (!st.elems.empty()) {
                uint32_t m0_air = st.elems[0];
                uint32_t m0_spv = map_type(m0_air);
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
                    fields.push_back(spv.const_null(map_type(st.elems[mi])));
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
    return true;
}

// air.write_texture_2d, air.write_texture_3d
bool AirLowering::call_write_texture(const AirInst& inst, const std::string& cname) {
    if (!((cname.rfind("air.write_texture_2d", 0) == 0 && (var_simg_f != 0 || var_simg_u != 0)) ||
        (cname.rfind("air.write_texture_3d", 0) == 0 && (var_simg3d_f != 0 || var_simg3d_u != 0)))) {
        return false;
    }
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
        return true;
    }
    // The storage image view is the texture's level 0; a write to another level would land there
    // (until cache v43 the lod argument was ignored).
    if (inst.args.size() > color_arg + 1 && !const_is_zero(inst.args[color_arg + 1])) {
        fail_reason = "Texture write to a mip level other than 0: " + cname;
        return true;
    }
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t img_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStorageUniformConstant, img_t), img_ptr, img_var, tid32});
    spv.add_decorate(img_ptr, kSpvDecNonUniform);
    uint32_t img = spv.alloc_id();
    spv.emit_op(61 /* OpLoad */, {img_t, img, img_ptr});
    spv.add_decorate(img, kSpvDecNonUniform);
    uint32_t xyz = 0;
    if (is_3d) {
        xyz = get_val(inst.args[1]);
    } else {
        uint32_t xy = get_val(inst.args[1]);
        uint32_t x = spv.alloc_id(), y = spv.alloc_id();
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, x, xy, 0});
        spv.emit_op(81 /* OpCompositeExtract */, {t_u32, y, xy, 1});
        uint32_t layer = is_arr ? get_val(inst.args[2]) : spv.const_u32(0);
        xyz = spv.alloc_id();
        spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, xyz, x, y, layer});
    }
    uint32_t color = get_val(inst.args[color_arg]);
    uint32_t want_t = is_int ? spv.type_vector(t_u32, 4) : t_v4f32;
    uint32_t have_t = mod.values[inst.args[color_arg]].spv_type
                          ? mod.values[inst.args[color_arg]].spv_type
                          : map_type(mod.values[inst.args[color_arg]].type_id);
    if (have_t != want_t) {
        uint32_t cv = spv.alloc_id();
        spv.emit_op(is_int ? 113 /* OpUConvert */ : 115 /* OpFConvert */, {want_t, cv, color});
        color = cv;
    }
    if (!is_3d || (mod.values[inst.args[1]].spv_type ? mod.values[inst.args[1]].spv_type
                                                      : map_type(mod.values[inst.args[1]].type_id)) == t_v3u32) {
        xyz = write_coord(xyz);
    }
    spv.emit_op(99 /* OpImageWrite */, {img, xyz, color});
    return true;
}

// air.gather_texture_2d_array.v4f32, air.gather_texture_2d_array.u.v4i32, air.gather_texture_2d_array.s.v4i32
bool AirLowering::call_gather_texture_2d(const AirInst& inst, const std::string& cname) {
    if (!((cname.rfind("air.gather_texture_2d_array.v4f32", 0) == 0 ||
        cname.rfind("air.gather_texture_2d_array.u.v4i32", 0) == 0 ||
        cname.rfind("air.gather_texture_2d_array.s.v4i32", 0) == 0) && inst.args.size() >= 7 &&
        inst.val_idx != ~0u)) {
        return false;
    }
    // (tex, smp, float2 coord, uint layer, bool, int2 offset, int component, ...)
    // Integer variants gather through the uint/int binding-0 alias and bitcast to the float carrier.
    const auto& comp_v = mod.values[inst.args[6]];
    const auto& off_v = mod.values[inst.args[5]];
    bool off_zero = off_v.kind == AirValue::Const &&
                    (off_v.is_null || (off_v.elems.empty() && off_v.data_words.empty() && off_v.u_val == 0));
    if (comp_v.kind != AirValue::Const) {
        fail_reason = "Unsupported gather (non-constant component)";
        return true;
    }
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t smp_h = get_val(inst.args[1]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t sid32 = emit_slot32(smp_h, kSmpGpuIdBase);
    spv.add_decorate(sid32, kSpvDecNonUniform);
    const Tex2DView view = tex2d_view_for(cname);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, view.img_t), tex_ptr, view.var, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {view.img_t, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t smp_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_sampler), smp_ptr, var_samplers, sid32});
    spv.add_decorate(smp_ptr, kSpvDecNonUniform);
    uint32_t smp_obj = spv.alloc_id();
    spv.emit_op(61, {t_sampler, smp_obj, smp_ptr});
    spv.add_decorate(smp_obj, kSpvDecNonUniform);
    uint32_t si = spv.alloc_id();
    spv.emit_op(86 /* OpSampledImage */,
                {view.is_int ? spv.type_sampled_image(view.img_t) : t_sampled_img, si, tex_obj, smp_obj});
    spv.add_decorate(si, kSpvDecNonUniform);
    uint32_t uv = get_val(inst.args[2]);
    uint32_t u0 = spv.alloc_id(), v0 = spv.alloc_id();
    spv.emit_op(81, {t_f32, u0, uv, 0});
    spv.emit_op(81, {t_f32, v0, uv, 1});
    uint32_t lf = spv.alloc_id();
    spv.emit_op(112 /* OpConvertUToF */, {t_f32, lf, get_val(inst.args[3])});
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
                                             0x10 /* Offset */, get_val(inst.args[5])});
    }
    if (view.is_int) spv.emit_op(124 /* OpBitcast */, {t_v4f32, col, gather_res});
    const bool int_gather = cname.find(".v4i32") != std::string::npos;
    uint32_t ret_st = map_type(inst.explicit_type);
    if (inst.explicit_type < mod.types.size() && mod.types[inst.explicit_type].kind == AirType::Struct &&
        !mod.types[inst.explicit_type].elems.empty()) {
        const auto& st = mod.types[inst.explicit_type];
        std::vector<uint32_t> fields{ret_st, spv.alloc_id()};
        uint32_t m0 = map_type(st.elems[0]);
        uint32_t c0 = col;
        if (m0 != t_v4f32) {
            c0 = spv.alloc_id();
            spv.emit_op(int_gather ? 124 /* OpBitcast */ : 115 /* OpFConvert */, {m0, c0, col});
        }
        fields.push_back(c0);
        for (size_t mi = 1; mi < st.elems.size(); ++mi) fields.push_back(spv.const_null(map_type(st.elems[mi])));
        spv.emit_op(80 /* OpCompositeConstruct */, fields);
        mod.values[inst.val_idx].spv_id = fields[1];
        mod.values[inst.val_idx].spv_type = ret_st;
    } else {
        mod.values[inst.val_idx].spv_id = col;
        mod.values[inst.val_idx].spv_type = t_v4f32;
    }
    return true;
}

// air.fence_texture
bool AirLowering::call_fence_texture(const AirInst& /*inst*/, const std::string& cname) {
    if (!(cname.rfind("air.fence_texture", 0) == 0)) return false;
    // Read-write texture fence: order UAV image writes/atomics and reads in UCHE across device scope.
    spv.emit_op(225 /* OpMemoryBarrier */, {spv.const_u32(1 /* Device */), spv.const_u32(0x800 | 0x8)});
    return true;
}

// air.get_num_mip_levels_texture_2d
bool AirLowering::call_texture_levels_2d(const AirInst& inst, const std::string& cname) {
    if (!(cname.rfind("air.get_num_mip_levels_texture_2d", 0) == 0 && !inst.args.empty() &&
        inst.val_idx != ~0u)) {
        return false;
    }
    spv.add_capability(50 /* ImageQuery */);
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t res = spv.alloc_id();
    spv.emit_op(106 /* OpImageQueryLevels */, {t_u32, res, tex_obj});
    mod.values[inst.val_idx].spv_id = res;
    mod.values[inst.val_idx].spv_type = t_u32;
    return true;
}

// air.get_width_texture_2d, air.get_height_texture_2d, air.get_array_size_texture_2d_array
bool AirLowering::call_texture_size_2d(const AirInst& inst, const std::string& cname) {
    if (!((cname.rfind("air.get_width_texture_2d", 0) == 0 || cname.rfind("air.get_height_texture_2d", 0) == 0 ||
        cname.rfind("air.get_array_size_texture_2d_array", 0) == 0) &&
        !inst.args.empty() && inst.val_idx != ~0u)) {
        return false;
    }
    spv.add_capability(50 /* ImageQuery */);
    uint32_t tex_h = get_val(inst.args[0]);
    uint32_t tid32 = emit_slot32(tex_h, kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img2d_arr), tex_ptr, var_textures, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {t_img2d_arr, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t lod = spv.const_u32(0);
    if (inst.args.size() > 1) {
        uint32_t lt = mod.values[inst.args[1]].type_id;
        if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int && mod.types[lt].bits == 32) {
            lod = get_val(inst.args[1]);
        }
    }
    uint32_t sz = spv.alloc_id();
    spv.emit_op(103 /* OpImageQuerySizeLod */, {t_v3u32, sz, tex_obj, lod});
    uint32_t comp = cname.find("get_width") != std::string::npos ? 0u : (cname.find("get_height") != std::string::npos ? 1u : 2u);
    uint32_t res = spv.alloc_id();
    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, res, sz, comp});
    mod.values[inst.val_idx].spv_id = res;
    mod.values[inst.val_idx].spv_type = t_u32;
    return true;
}

// air.get_width_texture_3d, air.get_height_texture_3d, air.get_depth_texture_3d
bool AirLowering::call_texture_size_3d(const AirInst& inst, const std::string& cname) {
    if (!((cname.rfind("air.get_width_texture_3d", 0) == 0 || cname.rfind("air.get_height_texture_3d", 0) == 0 ||
        cname.rfind("air.get_depth_texture_3d", 0) == 0) &&
        !inst.args.empty() && inst.val_idx != ~0u && var_tex3d != 0)) {
        return false;
    }
    spv.add_capability(50 /* ImageQuery */);
    uint32_t tid32 = emit_slot32(get_val(inst.args[0]), kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img3d), tex_ptr, var_tex3d, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {t_img3d, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t lod = spv.const_u32(0);
    if (inst.args.size() > 1) {
        uint32_t lt = mod.values[inst.args[1]].type_id;
        if (lt < mod.types.size() && mod.types[lt].kind == AirType::Int && mod.types[lt].bits == 32) {
            lod = get_val(inst.args[1]);
        }
    }
    uint32_t sz = spv.alloc_id();
    spv.emit_op(103 /* OpImageQuerySizeLod */, {t_v3u32, sz, tex_obj, lod});
    uint32_t comp = cname.find("get_width") != std::string::npos ? 0u : (cname.find("get_height") != std::string::npos ? 1u : 2u);
    uint32_t res = spv.alloc_id();
    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, res, sz, comp});
    mod.values[inst.val_idx].spv_id = res;
    mod.values[inst.val_idx].spv_type = t_u32;
    return true;
}

// air.get_num_mip_levels_texture_3d
bool AirLowering::call_texture_levels_3d(const AirInst& inst, const std::string& cname) {
    if (!(cname.rfind("air.get_num_mip_levels_texture_3d", 0) == 0 && !inst.args.empty() &&
        inst.val_idx != ~0u && var_tex3d != 0)) {
        return false;
    }
    spv.add_capability(50 /* ImageQuery */);
    uint32_t tid32 = emit_slot32(get_val(inst.args[0]), kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t tex_ptr = spv.alloc_id();
    spv.emit_op(65, {spv.type_pointer(kSpvStorageUniformConstant, t_img3d), tex_ptr, var_tex3d, tid32});
    spv.add_decorate(tex_ptr, kSpvDecNonUniform);
    uint32_t tex_obj = spv.alloc_id();
    spv.emit_op(61, {t_img3d, tex_obj, tex_ptr});
    spv.add_decorate(tex_obj, kSpvDecNonUniform);
    uint32_t res = spv.alloc_id();
    spv.emit_op(106 /* OpImageQueryLevels */, {t_u32, res, tex_obj});
    mod.values[inst.val_idx].spv_id = res;
    mod.values[inst.val_idx].spv_type = t_u32;
    return true;
}

// air.atomic_, _explicit_texture_2d
bool AirLowering::call_texture_atomic_2d(const AirInst& inst, const std::string& cname) {
    if (!(cname.rfind("air.atomic_", 0) == 0 && cname.find("_explicit_texture_2d") != std::string::npos &&
        var_simg_r32u != 0 && inst.args.size() >= 4)) {
        return false;
    }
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
        return true;
    }
    uint32_t tid32 = emit_slot32(get_val(inst.args[0]), kTexGpuIdBase);
    spv.add_decorate(tid32, kSpvDecNonUniform);
    uint32_t img_ptr = spv.alloc_id();
    spv.emit_op(65 /* OpAccessChain */, {spv.type_pointer(kSpvStorageUniformConstant, t_simg_r32u), img_ptr,
                                         var_simg_r32u, tid32});
    spv.add_decorate(img_ptr, kSpvDecNonUniform);
    uint32_t xy = get_val(inst.args[1]);
    uint32_t x = spv.alloc_id(), y = spv.alloc_id();
    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, x, xy, 0});
    spv.emit_op(81 /* OpCompositeExtract */, {t_u32, y, xy, 1});
    uint32_t layer = is_arr ? get_val(inst.args[2]) : spv.const_u32(0);
    uint32_t xyz = spv.alloc_id();
    spv.emit_op(80 /* OpCompositeConstruct */, {t_v3u32, xyz, x, y, layer});
    uint32_t texel = spv.alloc_id();
    xyz = write_coord(xyz);
    spv.emit_op(60 /* OpImageTexelPointer */, {spv.type_pointer(11 /* Image */, t_u32), texel, img_ptr, xyz,
                                               spv.const_u32(0)});
    spv.add_decorate(texel, kSpvDecNonUniform);
    uint32_t v = get_val(inst.args[val_arg]);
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
    return true;
}

// air.read_texture_buffer_1d, air.write_texture_buffer_1d, air.atomic_, _explicit_texture_buffer_1d
bool AirLowering::call_texture_buffer(const AirInst& inst, const std::string& cname) {
    if (!((cname.rfind("air.read_texture_buffer_1d", 0) == 0 || cname.rfind("air.write_texture_buffer_1d", 0) == 0 ||
        (cname.rfind("air.atomic_", 0) == 0 && cname.find("_explicit_texture_buffer_1d") != std::string::npos)) &&
        inst.args.size() >= 2)) {
        return false;
    }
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
        return true;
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
            return true;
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
    emit_slot64(slot, get_val(inst.args[0]), kTexGpuIdBase);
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
    uint32_t coord = get_val(coord_vi);
    {
        uint32_t ct = mod.values[coord_vi].spv_type ? mod.values[coord_vi].spv_type
                                                    : map_type(mod.values[coord_vi].type_id);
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
        uint32_t dv = get_val(data_vi);
        uint32_t dt = mod.values[data_vi].spv_type ? mod.values[data_vi].spv_type
                                                  : map_type(mod.values[data_vi].type_id);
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
    return true;
}

// Storage images, 3D / cube / depth-compare textures and integer views, declared for the texture functions the shader calls.
void AirLowering::declare_images() {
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
}

}  // namespace cyport::gfx::metal::air
