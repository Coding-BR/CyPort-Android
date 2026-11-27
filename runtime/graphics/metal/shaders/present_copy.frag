#version 450
// Plain (bilinear) copy of the game's frame into a pre-rotated swapchain image: the present path's blit cannot turn
// a picture, so with swapchain pre-rotation (VkContext::swapchain_rotation) the composite without an upscaler draws
// it with this shader instead (present_up in metal_runtime_present.inl). Same push block as the upscaler passes.
//   glslc --target-env=vulkan1.1 -O -mfmt=num present_copy.frag -o present_copy.frag.spv.inc
layout(set = 0, binding = 0) uniform sampler2DArray u_src;  // game frame, linear clamp sampler

layout(push_constant) uniform Params {
    vec4 con0;    // xy = 1 / output rectangle size
    vec4 con1;
    vec4 con2;
    vec4 con3;
    vec2 offset;  // output rectangle origin (pixels, as the user sees the picture)
    float sharp;
    float srgb;   // 1 = input holds linear values (sRGB drawable) and the target is UNORM: encode
    vec4 rot;     // swapchain pre-rotation: x = 0 / 1 / 2 / 3 (none, 90, 180, 270 clockwise), yz = target size
} pc;

layout(location = 0) out vec4 o_color;

vec2 frag_xy() {
    const vec2 p = gl_FragCoord.xy;
    if (pc.rot.x > 2.5) return vec2(pc.rot.z - p.y, p.x);
    if (pc.rot.x > 1.5) return vec2(pc.rot.y - p.x, pc.rot.z - p.y);
    if (pc.rot.x > 0.5) return vec2(p.y, pc.rot.y - p.x);
    return p;
}

vec3 encode_srgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

void main() {
    const vec2 uv = (floor(frag_xy() - pc.offset) + 0.5) * pc.con0.xy;
    vec3 c = textureLod(u_src, vec3(uv, 0.0), 0.0).rgb;
    if (pc.srgb > 0.5) c = encode_srgb(c);
    o_color = vec4(c, 1.0);
}
