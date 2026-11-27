// Part of metal_runtime.cpp: frame probe (per-frame CPU / GPU pacing diagnostics).
// Included there, inside namespace cyport::gfx::metal and its anonymous namespace, at the place the code
// used to stand: it is not a translation unit of its own and relies on everything defined above the include.

// --- Frame probe -------------------------------------------------------------------------------------------
// Black-screen bisection. Every kIntervalNs (at most kMaxProbes per run) one heavy frame (>= kMinDraws draws in
// the previous frame, i.e. the 3D world rather than menus) is probed: every render pass started during that
// frame copies a kGrid x kGrid grid of texels of its attachments into a host-visible buffer -- before the pass for
// attachments it loads (what earlier compute/render work left there) and after it for all of them -- and a
// swapchain pass also samples the textures its fragment shader reads (the image that is put on screen). Once the
// GPU has finished those command buffers, every sample set is logged in queue order ("PROBE ..." lines) with
// per-channel min/max/mean of the finite values and NaN/Inf/all-zero counts: the first pass whose output turns
// black or NaN is where the picture is lost.
//
// How the grid is read. A colour image is blitted (nearest) into a kGrid x kGrid staging image of its own format
// and that image goes to the buffer as one copy region; destination texel (i, j) of such a blit reads source texel
// floor((2i+1)*w/(2*kGrid)), floor((2j+1)*h/(2*kGrid)), the same grid the direct path addresses. Depth / stencil images, and
// formats the driver cannot blit, are read directly with one 1x1 copy region per texel. Up to 0.1.126 everything
// was read directly, and on the Qualcomm system driver (driverVersion 0x8032004d) vkCmdCopyImageToBuffer from a
// B8G8R8A8 or A2R10G10B10 image keeps a temporary the size of the whole image for EVERY region until the command
// buffer is freed: 64 regions of a 1280x720 G-buffer target took 220 MiB per sample set, a probed frame never
// finished and the device ran out of memory. Measured with tools/qgl_probe/copy_probe.cpp (docs/workarounds.md,
// item 20), which also shows the staged path costing no memory on any colour format the game uses.
//
// On demand (0.1.186): the file <log dir>/cyport_probe probes the next frame and is then deleted; its first line
// is a label for the result. Such a probe also writes every sampled texel to <log dir>/cyport_probe_f<frame>_<label>.txt
// (tools/probe_diff.py compares two of them: a frame showing a defect and a clean frame at the same spot). Up to 0.1.185
// the grid was 8x8.
//
// A probe changes what it measures: every sample set is a full barrier (on Turnip a wait for idle plus a cache
// flush), ~2700 of them in a world frame, and render passes of the probed frame end under the exclusive recording
// lock. The 0.1.186 run (log 222940) showed the idle black silhouettes on screen before and after the probed frame
// while the probed frame itself rendered clean, and for a while after it the picture stayed clean. So since 0.1.187
// there are no automatic probes (kMaxProbes 0; up to 0.1.186 four per run, one every 20 s): they would hide exactly
// such hazards. Probe on demand, and read a clean probe of a broken picture as "the probe's synchronization fixes it".
namespace frame_probe {
constexpr uint32_t kGrid = 16;
constexpr uint32_t kSamples = kGrid * kGrid;
constexpr uint32_t kSampleStride = 16;  // largest texel (RGBA32) -- keeps every region offset texel-aligned
constexpr uint32_t kRecBytes = kSamples * kSampleStride;
constexpr uint32_t kMaxRecs = 6144;     // a probed world frame has ~2500-3000 sample sets (24 MiB buffer)
constexpr uint32_t kMaxOnDemand = 64;
constexpr const char* kCommandFile = "cyport_probe";
// Storage textures at least this large are snapshotted after every compute encoder of a probed frame (compute
// outputs: lighting, upscaling, post-processing); those sample sets are logged only when they changed.
constexpr uint32_t kWatchMinW = 480, kWatchMinH = 270;
constexpr uint32_t kMaxProbes = 0;  // automatic probes (see above); on-demand probes are not limited by it
constexpr uint64_t kMinDraws = 300;
constexpr int64_t kIntervalNs = 20'000'000'000LL;

struct Rec {
    const void* cb = nullptr;
    uint64_t submit_seq = 0;
    std::string what;
    uint64_t tex_id = 0;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0, mip = 0, layer = 0;
    uint32_t texel = 4;               // bytes of one texel
    uint32_t stride = kSampleStride;  // distance between two samples in the buffer (staged path: packed, = texel)
    bool changes_only = false;  // compute snapshot: logged only when it differs from the texture's previous one
};
// Staging image of one format (see "How the grid is read"); `usable` false = the driver cannot blit the format.
struct Stage {
    vk::VkAllocatedImage img{};
    bool usable = false;
};
std::mutex g_mtx;  // lock order: g_vk_cmd_mtx -> g_mtx
std::vector<CypMTLTexture*> g_watch;
std::unordered_map<int, Stage> g_stage;  // by VkFormat
vk::VkAllocatedBuffer g_buf{};
std::vector<Rec> g_recs;
std::atomic<uint64_t> g_frame{~0ULL};  // g_present_count value while the probed frame is recorded
bool g_armed = false;                  // records accepted until the probe is flushed
uint32_t g_probes = 0;
uint32_t g_pass_seq = 0;
int64_t g_last_ns = 0;
uint64_t g_prev_draws = 0;
// On-demand probes. The command file is polled by its own thread (a stat on /sdcard can take milliseconds; on_present
// runs under the recording lock). g_req_* are guarded by g_req_mtx, g_on_demand / g_label by g_mtx.
std::mutex g_req_mtx;
bool g_req_pending = false;
std::string g_req_label;
bool g_on_demand = false;  // the armed probe came from the command file: its samples also go to a dump file
std::string g_label;
uint32_t g_on_demand_n = 0;
std::string g_dir;  // log folder, set once by the poll thread

bool active() { return g_frame.load(std::memory_order_relaxed) == g_present_count.load(std::memory_order_relaxed); }

uint32_t next_pass() {
    std::lock_guard lock(g_mtx);
    return ++g_pass_seq;
}

void watch_add(CypMTLTexture* t) {
    if (!t || t->vk_img.width < kWatchMinW || t->vk_img.height < kWatchMinH) return;
    std::lock_guard lock(g_mtx);
    g_watch.push_back(t);
}
void watch_remove(CypMTLTexture* t) {
    std::lock_guard lock(g_mtx);
    auto it = std::find(g_watch.begin(), g_watch.end(), t);
    if (it != g_watch.end()) g_watch.erase(it);
}

void record(CypMTLCommandBuffer* cb, CypMTLTexture* tex, uint32_t mip, uint32_t layer, const std::string& what,
            bool changes_only);

// Texture ids a stage can reach through the game's descriptor tables (Metal shader converter layout): every
// qword of the top-level argument buffer (index 2) that points into an MTLBuffer is read as a table of 24-byte
// {address, resource id, metadata} entries, and the live bindless texture ids found there are listed as
// "+<top-level offset>[<entry>]=<id>:<VkFormat>:<w>x<h>". The argument buffers bind almost every texture the
// game uses, so this is what shows which images a dispatch or draw reads and writes. Diagnostics only: the CPU
// view of the tables at encode time. Caller holds no Vulkan or bindless lock.
std::string bound_textures(const StageArgs& a) {
    const uint64_t top = a.buffers[2];
    if (!top) return " (no top-level argument buffer)";
    std::string out;
    std::vector<uint64_t> seen;
    for (uint32_t q = 0; q < 16 && out.size() < 900; ++q) {
        uint64_t table = 0;
        if (!read_gpu_qword(top + 8ull * q, table)) break;
        if (!table) continue;
        for (uint32_t i = 0; i < 32 && out.size() < 900; ++i) {
            uint64_t id = 0;
            if (!read_gpu_qword(table + 24ull * i + 8, id)) break;
            if (id < 0x10000001ULL || id - 0x10000001ULL >= kMaxBindlessTextures) continue;
            SlotDiag d;
            {
                std::lock_guard lock(g_bindless_mtx);
                const SlotDiag* p = slot_diag_locked(id);
                if (!p || p->state != 1) continue;
                d = *p;
            }
            const uint64_t key = (static_cast<uint64_t>(q) << 40) ^ id;
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
            seen.push_back(key);
            char b[80];
            std::snprintf(b, sizeof(b), " +%u[%u]=%llx:%u:%ux%u", 8 * q, i, static_cast<unsigned long long>(id), d.vk_fmt,
                          d.w, d.h);
            out += b;
        }
    }
    return out.empty() ? " (no live texture ids in the descriptor tables)" : out;
}

// Caller holds g_vk_cmd_mtx; the compute encoder has finished recording (outside any render pass).
void after_compute(CypMTLCommandBuffer* cb, uint32_t pass, const char* tags, uint32_t ndisp) {
    std::vector<CypMTLTexture*> watch;
    {
        std::lock_guard lock(g_mtx);
        if (!g_armed) return;
        watch = g_watch;
    }
    char d[320];
    std::snprintf(d, sizeof(d), "cs#%u AFTER compute encoder (%u dispatches: %s)", pass, ndisp, tags);
    for (CypMTLTexture* t : watch) record(cb, t, 0, 0, d, true);
}

// The staging image of a colour format, created on first use; null when the driver cannot blit the format (the
// caller then reads the texels directly). Caller holds g_mtx.
Stage* stage_for(VkFormat fmt) {
    auto [it, fresh] = g_stage.try_emplace(static_cast<int>(fmt));
    Stage& s = it->second;
    if (fresh) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(g_vk->physical_device(), fmt, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        s.usable = (fp.optimalTilingFeatures & need) == need &&
                   g_vk->create_image(kGrid, kGrid, 1, 1, fmt,
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                      VK_IMAGE_ASPECT_COLOR_BIT, s.img);
        if (!s.usable) {
            CYP_LOGI(kTag, "PROBE: VkFormat %d has no blit path on this driver (features 0x%x): its texels are "
                     "read with one copy region each", static_cast<int>(fmt), fp.optimalTilingFeatures);
        }
    }
    return s.usable ? &s : nullptr;
}

// Caller holds g_vk_cmd_mtx; `cmd` is outside a render pass. `mip` / `layer` are absolute (image) indices.
void record(CypMTLCommandBuffer* cb, CypMTLTexture* tex, uint32_t mip, uint32_t layer, const std::string& what,
            bool changes_only = false) {
    if (!cb || cb->cmd == VK_NULL_HANDLE || !tex || tex->vk_img.image == VK_NULL_HANDLE || tex->is_swapchain_image ||
        tex->tbuf_vk != VK_NULL_HANDLE || tex->vk_img.depth > 1 ||
        (tex->vk_usage != 0 && !(tex->vk_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))) {
        return;
    }
    const VkImageLayout cur = tex->vk_img.current_layout;
    if (cur == VK_IMAGE_LAYOUT_UNDEFINED) return;  // contents undefined: nothing to sample
    const VkFormat fmt = tex->vk_img.format;
    uint32_t blk_bytes = 4, blk_dim = 1;
    vk_format_block_info(fmt, blk_bytes, blk_dim);
    if (blk_dim != 1 || blk_bytes > kSampleStride || mip >= tex->vk_img.mip_levels || layer >= tex->vk_img.array_layers) {
        return;
    }
    std::lock_guard lock(g_mtx);
    if (!g_armed || g_recs.size() >= kMaxRecs) return;
    if (g_buf.buffer == VK_NULL_HANDLE) {
        if (!g_vk->create_buffer(static_cast<VkDeviceSize>(kMaxRecs) * kRecBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_buf) ||
            !g_buf.mapped) {
            CYP_LOGW(kTag, "PROBE: host-visible probe buffer unavailable, frame probe disabled");
            g_armed = false;
            g_probes = kMaxProbes;
            return;
        }
    }
    const uint32_t mw = std::max(1u, tex->vk_img.width >> mip);
    const uint32_t mh = std::max(1u, tex->vk_img.height >> mip);
    const uint64_t base = static_cast<uint64_t>(g_recs.size()) * kRecBytes;
    std::memset(static_cast<uint8_t*>(g_buf.mapped) + base, 0, kRecBytes);
    const VkImageAspectFlags aspect = vk_format_is_depth(fmt)
                                          ? (fmt == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT)
                                          : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags bar_aspect = aspect;
    if (fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        bar_aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    Stage* stage = aspect == VK_IMAGE_ASPECT_COLOR_BIT ? stage_for(fmt) : nullptr;
    VkCommandBuffer cmd = cb->cmd;
    // Only the sampled subresource changes layout (other mips/layers may rest in other layouts), and it returns
    // to the layout it was in, so the probe leaves the tracked state untouched.
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = tex->vk_img.image;
    ib.subresourceRange = {bar_aspect, mip, 1, layer, 1};
    ib.oldLayout = cur;
    ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ib.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &ib);
    if (stage) {
        // The staging image is rewritten whole, so it starts from UNDEFINED; the barrier still orders this write
        // after the previous sample set's read of it (an earlier command buffer runs first on the one queue).
        VkImageMemoryBarrier sb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        sb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sb.image = stage->img.image;
        sb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        sb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        sb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        sb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        sb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &sb);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(mw), static_cast<int32_t>(mh), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(kGrid), static_cast<int32_t>(kGrid), 1};
        vkCmdBlitImage(cmd, tex->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage->img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        sb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        sb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        sb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        sb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &sb);
        VkBufferImageCopy whole{};  // tightly packed: kGrid texels per row, kGrid rows
        whole.bufferOffset = base;
        whole.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        whole.imageExtent = {kGrid, kGrid, 1};
        vkCmdCopyImageToBuffer(cmd, stage->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_buf.buffer, 1, &whole);
    } else {
        VkBufferImageCopy regions[kSamples];
        for (uint32_t j = 0; j < kGrid; ++j) {
            for (uint32_t i = 0; i < kGrid; ++i) {
                VkBufferImageCopy& r = regions[j * kGrid + i];
                r = {};
                r.bufferOffset = base + static_cast<uint64_t>(j * kGrid + i) * kSampleStride;
                r.imageSubresource = {aspect, mip, layer, 1};
                r.imageOffset = {static_cast<int32_t>(std::min(mw - 1, (2 * i + 1) * mw / (2 * kGrid))),
                                 static_cast<int32_t>(std::min(mh - 1, (2 * j + 1) * mh / (2 * kGrid))), 0};
                r.imageExtent = {1, 1, 1};
            }
        }
        vkCmdCopyImageToBuffer(cmd, tex->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_buf.buffer, kSamples,
                               regions);
    }
    ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ib.newLayout = cur;
    ib.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &ib);
    VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb2.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb2, 0, nullptr, 0,
                         nullptr);
    Rec rec;
    rec.cb = cb;
    rec.what = what;
    rec.tex_id = tex->gpu_id;
    rec.fmt = fmt;
    rec.w = mw;
    rec.h = mh;
    rec.mip = mip;
    rec.layer = layer;
    rec.texel = blk_bytes;
    rec.stride = stage ? blk_bytes : kSampleStride;
    rec.changes_only = changes_only;
    g_recs.push_back(std::move(rec));
}

// Caller holds g_vk_cmd_mtx (cb_commit, after submit_seq was assigned).
void on_commit(CypMTLCommandBuffer* cb) {
    std::lock_guard lock(g_mtx);
    if (!g_armed) return;
    for (Rec& r : g_recs) {
        if (r.cb == cb && r.submit_seq == 0) r.submit_seq = cb->submit_seq;
    }
}

float half_to_f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(m | 0x400), static_cast<int>(e) - 25);
    return s ? -v : v;
}
// Unsigned small floats of B10G11R11 (5-bit exponent, `mb` mantissa bits).
float ufloat_to_f(uint32_t bits, uint32_t mb) {
    const uint32_t e = bits >> mb, m = bits & ((1u << mb) - 1);
    if (e == 0) return std::ldexp(static_cast<float>(m), -14 - static_cast<int>(mb));
    if (e == 31) return m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    return std::ldexp(static_cast<float>(m | (1u << mb)), static_cast<int>(e) - 15 - static_cast<int>(mb));
}

// Decodes one texel into up to 4 channels; returns the channel count (0 = format not decoded).
uint32_t decode(VkFormat f, const uint8_t* p, float out[4]) {
    uint32_t u32 = 0;
    std::memcpy(&u32, p, 4);
    auto u8 = [&](int i) { return static_cast<float>(p[i]); };
    auto s8 = [&](int i) { return static_cast<float>(static_cast<int8_t>(p[i])); };
    auto u16 = [&](int i) { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return v; };
    auto s16 = [&](int i) { int16_t v; std::memcpy(&v, p + 2 * i, 2); return static_cast<float>(v); };
    auto f32 = [&](int i) { float v; std::memcpy(&v, p + 4 * i, 4); return v; };
    auto u32i = [&](int i) { uint32_t v; std::memcpy(&v, p + 4 * i, 4); return static_cast<float>(v); };
    auto s32i = [&](int i) { int32_t v; std::memcpy(&v, p + 4 * i, 4); return static_cast<float>(v); };
    switch (f) {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SRGB: out[0] = u8(0) / 255.f; return 1;
        case VK_FORMAT_R8_SNORM: out[0] = s8(0) / 127.f; return 1;
        case VK_FORMAT_R8_UINT: case VK_FORMAT_S8_UINT: out[0] = u8(0); return 1;
        case VK_FORMAT_R8_SINT: out[0] = s8(0); return 1;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SRGB: for (int i = 0; i < 2; ++i) out[i] = u8(i) / 255.f; return 2;
        case VK_FORMAT_R8G8_SNORM: for (int i = 0; i < 2; ++i) out[i] = s8(i) / 127.f; return 2;
        case VK_FORMAT_R8G8_UINT: for (int i = 0; i < 2; ++i) out[i] = u8(i); return 2;
        case VK_FORMAT_R8G8_SINT: for (int i = 0; i < 2; ++i) out[i] = s8(i); return 2;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: for (int i = 0; i < 4; ++i) out[i] = u8(i) / 255.f; return 4;
        case VK_FORMAT_R8G8B8A8_SNORM: for (int i = 0; i < 4; ++i) out[i] = s8(i) / 127.f; return 4;
        case VK_FORMAT_R8G8B8A8_UINT: for (int i = 0; i < 4; ++i) out[i] = u8(i); return 4;
        case VK_FORMAT_R8G8B8A8_SINT: for (int i = 0; i < 4; ++i) out[i] = s8(i); return 4;
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
            out[0] = u8(2) / 255.f; out[1] = u8(1) / 255.f; out[2] = u8(0) / 255.f; out[3] = u8(3) / 255.f; return 4;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            out[0] = (u32 & 0x3FF) / 1023.f; out[1] = ((u32 >> 10) & 0x3FF) / 1023.f;
            out[2] = ((u32 >> 20) & 0x3FF) / 1023.f; out[3] = (u32 >> 30) / 3.f; return 4;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            out[0] = static_cast<float>(u32 & 0x3FF); out[1] = static_cast<float>((u32 >> 10) & 0x3FF);
            out[2] = static_cast<float>((u32 >> 20) & 0x3FF); out[3] = static_cast<float>(u32 >> 30); return 4;
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            out[2] = (u32 & 0x3FF) / 1023.f; out[1] = ((u32 >> 10) & 0x3FF) / 1023.f;
            out[0] = ((u32 >> 20) & 0x3FF) / 1023.f; out[3] = (u32 >> 30) / 3.f; return 4;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            out[0] = ufloat_to_f(u32 & 0x7FF, 6); out[1] = ufloat_to_f((u32 >> 11) & 0x7FF, 6);
            out[2] = ufloat_to_f(u32 >> 22, 5); return 3;
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: {
            const float sc = std::ldexp(1.0f, static_cast<int>(u32 >> 27) - 15 - 9);
            out[0] = (u32 & 0x1FF) * sc; out[1] = ((u32 >> 9) & 0x1FF) * sc; out[2] = ((u32 >> 18) & 0x1FF) * sc; return 3;
        }
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_D16_UNORM: out[0] = u16(0) / 65535.f; return 1;
        case VK_FORMAT_R16_SNORM: out[0] = s16(0) / 32767.f; return 1;
        case VK_FORMAT_R16_UINT: out[0] = u16(0); return 1;
        case VK_FORMAT_R16_SINT: out[0] = s16(0); return 1;
        case VK_FORMAT_R16_SFLOAT: out[0] = half_to_f(u16(0)); return 1;
        case VK_FORMAT_R16G16_UNORM: for (int i = 0; i < 2; ++i) out[i] = u16(i) / 65535.f; return 2;
        case VK_FORMAT_R16G16_SNORM: for (int i = 0; i < 2; ++i) out[i] = s16(i) / 32767.f; return 2;
        case VK_FORMAT_R16G16_UINT: for (int i = 0; i < 2; ++i) out[i] = u16(i); return 2;
        case VK_FORMAT_R16G16_SINT: for (int i = 0; i < 2; ++i) out[i] = s16(i); return 2;
        case VK_FORMAT_R16G16_SFLOAT: for (int i = 0; i < 2; ++i) out[i] = half_to_f(u16(i)); return 2;
        case VK_FORMAT_R16G16B16A16_UNORM: for (int i = 0; i < 4; ++i) out[i] = u16(i) / 65535.f; return 4;
        case VK_FORMAT_R16G16B16A16_SNORM: for (int i = 0; i < 4; ++i) out[i] = s16(i) / 32767.f; return 4;
        case VK_FORMAT_R16G16B16A16_UINT: for (int i = 0; i < 4; ++i) out[i] = u16(i); return 4;
        case VK_FORMAT_R16G16B16A16_SINT: for (int i = 0; i < 4; ++i) out[i] = s16(i); return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT: for (int i = 0; i < 4; ++i) out[i] = half_to_f(u16(i)); return 4;
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: out[0] = f32(0); return 1;
        case VK_FORMAT_D24_UNORM_S8_UINT: out[0] = (u32 & 0xFFFFFF) / 16777215.f; return 1;
        case VK_FORMAT_R32_UINT: out[0] = u32i(0); return 1;
        case VK_FORMAT_R32_SINT: out[0] = s32i(0); return 1;
        case VK_FORMAT_R32G32_SFLOAT: for (int i = 0; i < 2; ++i) out[i] = f32(i); return 2;
        case VK_FORMAT_R32G32_UINT: for (int i = 0; i < 2; ++i) out[i] = u32i(i); return 2;
        case VK_FORMAT_R32G32_SINT: for (int i = 0; i < 2; ++i) out[i] = s32i(i); return 2;
        case VK_FORMAT_R32G32B32A32_SFLOAT: for (int i = 0; i < 4; ++i) out[i] = f32(i); return 4;
        case VK_FORMAT_R32G32B32A32_UINT: for (int i = 0; i < 4; ++i) out[i] = u32i(i); return 4;
        case VK_FORMAT_R32G32B32A32_SINT: for (int i = 0; i < 4; ++i) out[i] = s32i(i); return 4;
        default: return 0;
    }
}

std::string rec_stats(const Rec& r, const uint8_t* data) {
    float mn[4], mx[4];
    double sum[4] = {0, 0, 0, 0};
    uint32_t fin[4] = {0, 0, 0, 0};
    for (int c = 0; c < 4; ++c) { mn[c] = std::numeric_limits<float>::infinity(); mx[c] = -mn[c]; }
    uint32_t nch = 0, zero = 0, same = 0, nan = 0, inf = 0;
    for (uint32_t s = 0; s < kSamples; ++s) {
        const uint8_t* p = data + s * r.stride;
        float v[4] = {0, 0, 0, 0};
        nch = decode(r.fmt, p, v);
        if (nch == 0) break;
        bool all_zero = true;
        for (uint32_t c = 0; c < nch; ++c) {
            if (std::isnan(v[c])) { ++nan; all_zero = false; continue; }
            if (std::isinf(v[c])) { ++inf; all_zero = false; continue; }
            if (v[c] != 0.0f) all_zero = false;
            mn[c] = std::min(mn[c], v[c]);
            mx[c] = std::max(mx[c], v[c]);
            sum[c] += v[c];
            ++fin[c];
        }
        if (all_zero) ++zero;
        if (s > 0 && std::memcmp(p, data, r.texel) == 0) ++same;
    }
    char stats[256];
    if (nch == 0) {
        std::snprintf(stats, sizeof(stats), "VkFormat %d not decoded, first texel %02x%02x%02x%02x%02x%02x%02x%02x",
                      static_cast<int>(r.fmt), data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7]);
    } else {
        int n = std::snprintf(stats, sizeof(stats), "zero=%u same=%u nan=%u inf=%u", zero, same + 1, nan, inf);
        static constexpr char kCh[4] = {'R', 'G', 'B', 'A'};
        for (uint32_t c = 0; c < nch && n > 0 && n < static_cast<int>(sizeof(stats)); ++c) {
            if (fin[c] == 0) {
                n += std::snprintf(stats + n, sizeof(stats) - n, " %c[-]", kCh[c]);
            } else {
                n += std::snprintf(stats + n, sizeof(stats) - n, " %c[%.4g..%.4g ~%.4g]", kCh[c], mn[c], mx[c],
                                   sum[c] / fin[c]);
            }
        }
    }
    return stats;
}

void log_rec(uint64_t frame, uint32_t idx, const Rec& r, const std::string& stats) {
    CYP_LOGI(kTag, "PROBE f=%llu #%u q=%llu tex=0x%llx fmt=%d %ux%u mip=%u layer=%u: %s | %s",
             static_cast<unsigned long long>(frame), idx, static_cast<unsigned long long>(r.submit_seq),
             static_cast<unsigned long long>(r.tex_id), static_cast<int>(r.fmt), r.w, r.h, r.mip, r.layer,
             stats.c_str(), r.what.c_str());
}

// Log folder: the parent of the shader dump folder (as for cyport_breadcrumbs_next_run); empty while unknown.
std::string log_dir() {
    std::string dir;
    {
        std::lock_guard dlock(g_dump_mtx);
        dir = g_debug_opts.dump_dir;
    }
    const size_t slash = dir.rfind('/');
    return slash != std::string::npos && slash > 0 ? dir.substr(0, slash) : std::string();
}

// Watches <log dir>/cyport_probe twice a second: takes its first line as the label, deletes the file and asks
// on_present for a probe.
void poll_thread() {
    std::string dir;
    for (int i = 0; i < 600 && dir.empty(); ++i) {  // the dump folder is configured while the runtime starts
        dir = log_dir();
        if (dir.empty()) std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if (dir.empty()) {
        CYP_LOGW(kTag, "PROBE: log folder unknown, %s is not watched", kCommandFile);
        return;
    }
    {
        std::lock_guard lock(g_req_mtx);
        g_dir = dir;
    }
    const std::string path = dir + "/" + kCommandFile;
    CYP_LOGI(kTag, "PROBE: on-demand frame probes: create %s (first line = label of the result)", path.c_str());
    for (uint32_t n = 0; n < kMaxOnDemand;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char line[96] = {};
        if (!std::fgets(line, sizeof(line), f)) line[0] = '\0';
        std::fclose(f);
        if (std::remove(path.c_str()) != 0) {
            CYP_LOGW(kTag, "PROBE: cannot delete %s (errno %d): on-demand probes stop", path.c_str(), errno);
            return;  // it would fire twice a second otherwise
        }
        std::string label;
        for (const char* p = line; *p && *p != '\n' && *p != '\r' && label.size() < 40; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if (std::isalnum(c) || c == '-' || c == '_') {
                label += static_cast<char>(c);
            } else if (!label.empty() && label.back() != '_') {
                label += '_';
            }
        }
        while (!label.empty() && label.back() == '_') label.pop_back();
        if (label.empty()) label = "probe";
        std::lock_guard lock(g_req_mtx);
        g_req_pending = true;
        g_req_label = label;
        ++n;
    }
    CYP_LOGW(kTag, "PROBE: %u on-demand probes done, %s is no longer watched", kMaxOnDemand, kCommandFile);
}

// One sample set of an on-demand probe for the dump file. `logged` = its "#" index in the log, ~0u = not logged (a
// compute snapshot with the statistics of the previous one). `data` empty = texels identical to the previous set of
// the texture (still listed, so that two dumps align set by set).
struct DumpRec {
    Rec rec;
    uint32_t logged = ~0u;
    std::vector<uint8_t> data;
};

// Runs on its own thread (a few MiB of text on /sdcard).
void write_dump(std::string path, uint64_t frame, std::string label, std::vector<DumpRec> recs) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        CYP_LOGW(kTag, "PROBE f=%llu: cannot write %s (errno %d)", static_cast<unsigned long long>(frame), path.c_str(),
                 errno);
        return;
    }
    std::fprintf(f, "# cyport frame probe dump: frame %llu, label %s, grid %ux%u, %zu sample sets in queue order\n",
                 static_cast<unsigned long long>(frame), label.c_str(), kGrid, kGrid, recs.size());
    std::fprintf(f, "# texel (i, j) of a set is image texel x = floor((2i+1)*w/%u), y = floor((2j+1)*h/%u)\n", 2 * kGrid,
                 2 * kGrid);
    std::fprintf(f, "# R <log #, - = unchanged compute snapshot> <submit seq> <tex id> <VkFormat> <w> <h> <mip> <layer> "
                 "| <where>\n# V <texel (0,0)> <texel (1,0)> ... row by row, channels comma-separated (= : unchanged)\n");
    std::string line;
    char b[64];
    for (const DumpRec& d : recs) {
        const Rec& r = d.rec;
        if (d.logged == ~0u) {
            std::fputs("R - ", f);
        } else {
            std::fprintf(f, "R %u ", d.logged);
        }
        std::fprintf(f, "%llu 0x%llx %d %u %u %u %u | %s\n", static_cast<unsigned long long>(r.submit_seq),
                     static_cast<unsigned long long>(r.tex_id), static_cast<int>(r.fmt), r.w, r.h, r.mip, r.layer,
                     r.what.c_str());
        if (d.data.empty()) {
            std::fputs("V =\n", f);
            continue;
        }
        line = "V";
        for (uint32_t s = 0; s < kSamples; ++s) {
            const uint8_t* p = d.data.data() + static_cast<size_t>(s) * r.stride;
            float c[4] = {0, 0, 0, 0};
            const uint32_t k = decode(r.fmt, p, c);
            line += ' ';
            if (k == 0) {
                std::snprintf(b, sizeof(b), "x%02x%02x%02x%02x", p[0], p[1], p[2], p[3]);
                line += b;
                continue;
            }
            for (uint32_t ch = 0; ch < k; ++ch) {
                std::snprintf(b, sizeof(b), ch ? ",%.4g" : "%.4g", c[ch]);
                line += b;
            }
        }
        line += '\n';
        std::fputs(line.c_str(), f);
    }
    std::fclose(f);
    CYP_LOGI(kTag, "PROBE f=%llu: %zu sample sets written to %s", static_cast<unsigned long long>(frame), recs.size(),
             path.c_str());
}

// Caller holds g_vk_cmd_mtx (cb_commit, right after a present). Arms a probe, or logs a finished one.
void on_present(uint64_t fnum, uint64_t total_draws) {
    static std::once_flag s_poll;
    std::call_once(s_poll, [] { std::thread(poll_thread).detach(); });
    std::lock_guard lock(g_mtx);
    const uint64_t draws = total_draws - g_prev_draws;
    g_prev_draws = total_draws;
    if (g_armed) {
        const uint64_t frame = g_frame.load(std::memory_order_relaxed);
        if (fnum < frame + 4) return;
        const uint64_t done = g_completed_seq.load(std::memory_order_acquire);
        bool ready = true;
        for (const Rec& r : g_recs) {
            if (r.submit_seq == 0 || r.submit_seq > done) ready = false;
        }
        if (!ready && fnum < frame + 120) return;
        std::vector<uint32_t> order(g_recs.size());
        for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
        // Queue order (submission sequence), recording order inside a command buffer.
        std::stable_sort(order.begin(), order.end(), [](uint32_t a, uint32_t b) {
            const uint64_t sa = g_recs[a].submit_seq ? g_recs[a].submit_seq : ~0ULL;
            const uint64_t sb = g_recs[b].submit_seq ? g_recs[b].submit_seq : ~0ULL;
            return sa < sb;
        });
        CYP_LOGI(kTag, "PROBE f=%llu: %zu sample sets (%ux%u texel grid each; zero/same/nan/inf = texel counts of %u; "
                 "channel ranges over finite values)", static_cast<unsigned long long>(frame), g_recs.size(), kGrid,
                 kGrid, kSamples);
        uint32_t n = 0, skipped = 0, unchanged = 0;
        std::unordered_map<uint64_t, std::string> last;  // (tex id, mip, layer) -> latest stats
        std::unordered_map<uint64_t, const uint8_t*> last_raw;  // (tex id, mip, layer) -> latest texels (dump)
        std::vector<DumpRec> dump;
        if (g_on_demand) dump.reserve(g_recs.size());
        for (uint32_t i : order) {
            const Rec& r = g_recs[i];
            if (r.submit_seq == 0 || r.submit_seq > done) {
                ++skipped;
                continue;
            }
            const uint8_t* data = static_cast<const uint8_t*>(g_buf.mapped) + static_cast<uint64_t>(i) * kRecBytes;
            const std::string st = rec_stats(r, data);
            std::string& prev = last[(r.tex_id << 16) ^ (static_cast<uint64_t>(r.mip) << 8) ^ r.layer];
            const bool same_snapshot = r.changes_only && prev == st;
            if (g_on_demand) {
                // The dump compares the texels themselves: equal statistics can hide a change at a few points.
                DumpRec d;
                d.rec = r;
                if (!same_snapshot) d.logged = n;
                const size_t bytes = static_cast<size_t>(kSamples) * r.stride;
                const uint8_t*& prev_raw = last_raw[(r.tex_id << 16) ^ (static_cast<uint64_t>(r.mip) << 8) ^ r.layer];
                if (!r.changes_only || !prev_raw || std::memcmp(prev_raw, data, bytes) != 0) {
                    d.data.assign(data, data + bytes);
                }
                prev_raw = data;
                dump.push_back(std::move(d));
            }
            if (same_snapshot) {
                ++unchanged;
                continue;
            }
            prev = st;
            log_rec(frame, n++, r, st);
        }
        CYP_LOGI(kTag, "PROBE f=%llu end (%u logged, %u unchanged compute snapshots, %u not submitted/completed in time)",
                 static_cast<unsigned long long>(frame), n, unchanged, skipped);
        if (g_on_demand) {
            std::string dir;
            {
                std::lock_guard rl(g_req_mtx);
                dir = g_dir;
            }
            char name[128];
            std::snprintf(name, sizeof(name), "/cyport_probe_f%llu_%s.txt", static_cast<unsigned long long>(frame),
                          g_label.c_str());
            std::thread(write_dump, dir + name, frame, g_label, std::move(dump)).detach();
        }
        g_on_demand = false;
        g_recs.clear();
        g_armed = false;
        g_frame.store(~0ULL, std::memory_order_relaxed);
        return;
    }
    const int64_t now = mono_now_ns();
    {
        // On demand: the next frame with any draws, outside the automatic schedule.
        bool req = false;
        std::string label;
        {
            std::lock_guard rl(g_req_mtx);
            if (g_req_pending && draws > 0) {
                req = true;
                label = g_req_label;
                g_req_pending = false;
            }
        }
        if (req) {
            g_on_demand = true;
            g_label = label;
            ++g_on_demand_n;
            g_armed = true;
            g_recs.clear();
            g_frame.store(fnum, std::memory_order_relaxed);
            CYP_LOGI(kTag, "PROBE: probing frame %llu on demand (\"%s\", %llu draws in the previous frame, on-demand probe "
                     "%u)", static_cast<unsigned long long>(fnum), label.c_str(), static_cast<unsigned long long>(draws),
                     g_on_demand_n);
            return;
        }
    }
    if (g_probes >= kMaxProbes || draws < kMinDraws || (g_last_ns != 0 && now - g_last_ns < kIntervalNs)) return;
    if (g_last_ns == 0) {
        g_last_ns = now;  // first heavy frame: let the scene settle for one interval
        return;
    }
    g_last_ns = now;
    ++g_probes;
    g_armed = true;
    g_recs.clear();
    g_frame.store(fnum, std::memory_order_relaxed);
    CYP_LOGI(kTag, "PROBE: probing frame %llu (%llu draws in the previous frame, probe %u/%u)",
             static_cast<unsigned long long>(fnum), static_cast<unsigned long long>(draws), g_probes, kMaxProbes);
}
}  // namespace frame_probe
