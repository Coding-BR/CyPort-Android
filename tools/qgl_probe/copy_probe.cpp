// copy_probe: the frame probe's image -> buffer sampling (runtime/graphics/metal/metal_runtime_frame_probe.inl),
// outside the game, on whatever Vulkan driver the phone loads for a shell process (the system driver). It measures
// what a number of "records" costs in time and memory, so the cost can be attributed to the region count, the layout
// transitions or the render passes in between.
//
//   copy_probe <records> <regions> [key=value ...]
//     fmt=97        VkFormat of the images (97 = R16G16B16A16_SFLOAT)
//     w=1280 h=720  image size
//     images=4      number of images the records cycle through
//     home=attach   layout the images rest in: attach | read | general | src (src = no transition around the copy)
//     pass=0        1 = an empty render pass (load + store) on the image before every record
//     split=0       records per command buffer (0 = all in one)
//     floor=1500    stop when system MemAvailable falls below this many MiB
//
// One record = barrier to TRANSFER_SRC, vkCmdCopyImageToBuffer with <regions> one-texel regions, barrier back, as
// frame_probe::record() does. Build and run: see docs/workarounds.md, item 20.
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

long read_kb(const char* path, const char* key) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, n) == 0) {
            v = std::strtol(line + n, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return v;
}
long rss_mib() { return read_kb("/proc/self/status", "VmRSS:") / 1024; }
long avail_mib() { return read_kb("/proc/meminfo", "MemAvailable:") / 1024; }

void mem(const char* what, double t0) {
    std::printf("  %-34s %8.1f ms | RSS %5ld MiB | MemAvailable %5ld MiB\n", what, now_ms() - t0, rss_mib(), avail_mib());
    std::fflush(stdout);
}

#define CHECK(call)                                                                 \
    do {                                                                            \
        const VkResult r_ = (call);                                                 \
        if (r_ != VK_SUCCESS) {                                                     \
            std::printf("FAILED %s -> %d\n", #call, static_cast<int>(r_));          \
            return 2;                                                               \
        }                                                                           \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: copy_probe <records> <regions> [fmt= w= h= images= home= pass= split= floor=]\n");
        return 1;
    }
    const uint32_t records = static_cast<uint32_t>(std::atoi(argv[1]));
    const uint32_t regions = static_cast<uint32_t>(std::atoi(argv[2]));
    uint32_t fmt = 97, w = 1280, h = 720, images = 4, pass = 0, split = 0, storage = 0, mips = 1, pools = 0, mutable_fmt = 0;
    uint32_t blit = 0;  // 1 = sample through an 8x8 staging image (nearest blit + one 8x8 copy region)
    long floor_mib = 1500;
    std::string home = "attach";
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "fmt") fmt = std::atoi(v.c_str());
        else if (k == "w") w = std::atoi(v.c_str());
        else if (k == "h") h = std::atoi(v.c_str());
        else if (k == "images") images = std::atoi(v.c_str());
        else if (k == "pass") pass = std::atoi(v.c_str());
        else if (k == "split") split = std::atoi(v.c_str());
        else if (k == "storage") storage = std::atoi(v.c_str());
        else if (k == "mips") mips = std::atoi(v.c_str());
        else if (k == "pools") pools = std::atoi(v.c_str());
        else if (k == "mutable") mutable_fmt = std::atoi(v.c_str());
        else if (k == "blit") blit = std::atoi(v.c_str());
        else if (k == "floor") floor_mib = std::atol(v.c_str());
        else if (k == "home") home = v;
    }
    const VkFormat format = static_cast<VkFormat>(fmt);
    const bool depth = fmt >= 124 && fmt <= 130;
    VkImageLayout home_layout = depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                      : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (home == "read") home_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (home == "general") home_layout = VK_IMAGE_LAYOUT_GENERAL;
    if (home == "src") home_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    if (pass && home != "attach") {
        std::printf("pass=1 needs home=attach\n");
        return 1;
    }
    const VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageAspectFlags bar_aspect =
        (fmt == 129 || fmt == 130) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : aspect;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t npd = 1;
    VkPhysicalDevice pd;
    vkEnumeratePhysicalDevices(inst, &npd, &pd);
    if (npd == 0) return 2;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    std::printf("device '%s' driverVersion 0x%x | %u records x %u regions, fmt %u %ux%u, %u images, home=%s pass=%u "
                "split=%u storage=%u mips=%u pools=%u mutable=%u blit=%u\n", props.deviceName, props.driverVersion, records,
                regions, fmt, w, h, images, home.c_str(), pass, split, storage, mips, pools, mutable_fmt, blit);
    {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(pd, format, &fp);
        std::printf("  fmt %u optimal tiling features 0x%x: blit src %d, blit dst %d, transfer src %d\n", fmt,
                    fp.optimalTilingFeatures, !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT),
                    !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT),
                    !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT));
        if (blit && (fp.optimalTilingFeatures & (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT)) !=
                        (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
            std::printf("  blit=1 is not possible for this format\n");
            return 4;
        }
    }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qf.data());
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qfi = i;
            break;
        }
    }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qfi, 0, &queue);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    auto mem_type = [&](uint32_t bits, VkMemoryPropertyFlags want) -> uint32_t {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
        }
        return 0;
    };

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qfi;
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
    auto new_cmd = [&]() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        if (pools) {  // pools=1: every command buffer from a pool of its own, as the runtime does
            VkCommandPool own = VK_NULL_HANDLE;
            vkCreateCommandPool(dev, &cpi, nullptr, &own);
            ai.commandPool = own;
        }
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer c = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(dev, &ai, &c);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi);
        return c;
    };

    const double t0 = now_ms();
    mem("start", t0);

    // Images, cleared and left in the home layout.
    std::vector<VkImage> img(images);
    std::vector<VkImageView> view(images);
    for (uint32_t i = 0; i < images; ++i) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = format;
        ii.extent = {w, h, 1};
        ii.mipLevels = mips;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                   (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        if (storage) ii.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        if (mutable_fmt) ii.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        CHECK(vkCreateImage(dev, &ii, nullptr, &img[i]));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, img[i], &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory m;
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &m));
        CHECK(vkBindImageMemory(dev, img[i], m, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = img[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {bar_aspect, 0, 1, 0, 1};
        CHECK(vkCreateImageView(dev, &vi, nullptr, &view[i]));
    }
    const VkDeviceSize buf_size = std::max<VkDeviceSize>(4096, static_cast<VkDeviceSize>(records) * regions * 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = buf_size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buf;
    CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
    {
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type(mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkDeviceMemory m;
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &m));
        CHECK(vkBindBufferMemory(dev, buf, m, 0));
    }

    // blit=1: the 8x8 staging image every record blits its grid into.
    const uint32_t kGrid = 8;
    VkImage stage = VK_NULL_HANDLE;
    if (blit) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = format;
        ii.extent = {kGrid, kGrid, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        CHECK(vkCreateImage(dev, &ii, nullptr, &stage));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, stage, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory m;
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &m));
        CHECK(vkBindImageMemory(dev, stage, m, 0));
    }

    VkRenderPass rp = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> fb(images, VK_NULL_HANDLE);
    if (pass) {
        VkAttachmentDescription ad{};
        ad.format = format;
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.initialLayout = home_layout;
        ad.finalLayout = home_layout;
        VkAttachmentReference ref{0, home_layout};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        if (depth) sp.pDepthStencilAttachment = &ref;
        else {
            sp.colorAttachmentCount = 1;
            sp.pColorAttachments = &ref;
        }
        VkRenderPassCreateInfo rpi{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpi.attachmentCount = 1;
        rpi.pAttachments = &ad;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sp;
        CHECK(vkCreateRenderPass(dev, &rpi, nullptr, &rp));
        for (uint32_t i = 0; i < images; ++i) {
            VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            fi.renderPass = rp;
            fi.attachmentCount = 1;
            fi.pAttachments = &view[i];
            fi.width = w;
            fi.height = h;
            fi.layers = 1;
            CHECK(vkCreateFramebuffer(dev, &fi, nullptr, &fb[i]));
        }
    }

    auto barrier = [&](VkCommandBuffer c, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags sa,
                       VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = image;
        ib.subresourceRange = {bar_aspect, 0, 1, 0, 1};
        ib.oldLayout = from;
        ib.newLayout = to;
        ib.srcAccessMask = sa;
        ib.dstAccessMask = da;
        vkCmdPipelineBarrier(c, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &ib);
    };
    auto submit_wait = [&](std::vector<VkCommandBuffer>& cs, const char* what) -> int {
        for (VkCommandBuffer c : cs) vkEndCommandBuffer(c);
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        vkCreateFence(dev, &fci, nullptr, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = static_cast<uint32_t>(cs.size());
        si.pCommandBuffers = cs.data();
        CHECK(vkQueueSubmit(queue, 1, &si, fence));
        long low = avail_mib();
        for (;;) {
            const VkResult r = vkWaitForFences(dev, 1, &fence, VK_TRUE, 20'000'000ULL);
            low = std::min(low, avail_mib());
            if (r == VK_SUCCESS) break;
            if (r != VK_TIMEOUT) {
                std::printf("FAILED wait -> %d\n", static_cast<int>(r));
                return 2;
            }
            if (low < floor_mib) {
                std::printf("ABORT while the GPU runs %s: MemAvailable %ld MiB is under the floor %ld\n", what, low, floor_mib);
                std::fflush(stdout);
                _Exit(3);
            }
        }
        std::printf("  lowest MemAvailable while the GPU ran %s: %ld MiB\n", what, low);
        vkDestroyFence(dev, fence, nullptr);
        return 0;
    };

    {
        std::vector<VkCommandBuffer> cs{new_cmd()};
        for (uint32_t i = 0; i < images; ++i) {
            barrier(cs[0], img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            const VkImageSubresourceRange range{bar_aspect, 0, 1, 0, 1};
            if (depth) {
                const VkClearDepthStencilValue dv{0.5f, 0};
                vkCmdClearDepthStencilImage(cs[0], img[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dv, 1, &range);
            } else {
                const VkClearColorValue cv{{0.25f, 0.5f, 0.75f, 1.0f}};
                vkCmdClearColorImage(cs[0], img[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &range);
            }
            barrier(cs[0], img[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, home_layout, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
        if (submit_wait(cs, "the image clears")) return 2;
        vkResetCommandPool(dev, pool, 0);
    }
    mem("images ready", t0);

    // The records.
    const uint32_t grid = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(regions)))));
    std::vector<VkBufferImageCopy> regs(regions);
    std::vector<VkCommandBuffer> cs{new_cmd()};
    const double t_rec = now_ms();
    uint32_t done = 0;
    for (uint32_t r = 0; r < records; ++r) {
        if (split && r && r % split == 0) cs.push_back(new_cmd());
        VkCommandBuffer c = cs.back();
        const uint32_t ix = r % images;
        if (pass) {
            VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
            bi.renderPass = rp;
            bi.framebuffer = fb[ix];
            bi.renderArea = {{0, 0}, {w, h}};
            vkCmdBeginRenderPass(c, &bi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(c);
        }
        for (uint32_t k = 0; k < regions; ++k) {
            const uint32_t i = k % grid, j = k / grid;
            VkBufferImageCopy& reg = regs[k];
            reg = {};
            reg.bufferOffset = (static_cast<VkDeviceSize>(r) * regions + k) * 16;
            reg.imageSubresource = {aspect, 0, 0, 1};
            reg.imageOffset = {static_cast<int32_t>(std::min(w - 1, (2 * i + 1) * w / (2 * grid))),
                               static_cast<int32_t>(std::min(h - 1, (2 * j + 1) * h / (2 * grid))), 0};
            reg.imageExtent = {1, 1, 1};
        }
        if (home_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            barrier(c, img[ix], home_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        }
        if (blit) {
            // The staging image is rewritten whole: its old contents (and layout) do not matter.
            barrier(c, stage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkImageBlit b{};
            b.srcSubresource = {aspect, 0, 0, 1};
            b.srcOffsets[1] = {static_cast<int32_t>(w), static_cast<int32_t>(h), 1};
            b.dstSubresource = {aspect, 0, 0, 1};
            b.dstOffsets[1] = {static_cast<int32_t>(kGrid), static_cast<int32_t>(kGrid), 1};
            vkCmdBlitImage(c, img[ix], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &b, VK_FILTER_NEAREST);
            barrier(c, stage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy one{};
            one.bufferOffset = static_cast<VkDeviceSize>(r) * regions * 16;
            one.imageSubresource = {aspect, 0, 0, 1};
            one.imageExtent = {kGrid, kGrid, 1};
            vkCmdCopyImageToBuffer(c, stage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &one);
        } else {
            vkCmdCopyImageToBuffer(c, img[ix], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, regions, regs.data());
        }
        if (home_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            barrier(c, img[ix], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, home_layout, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
        ++done;
        if (avail_mib() < floor_mib) {
            std::printf("STOP recording after %u records: MemAvailable is under the floor %ld MiB\n", done, floor_mib);
            break;
        }
    }
    std::printf("  recorded %u records in %.1f ms (%.3f ms each), %zu command buffer(s)\n", done, now_ms() - t_rec,
                done ? (now_ms() - t_rec) / done : 0.0, cs.size());
    mem("after recording", t0);
    const double t_run = now_ms();
    if (submit_wait(cs, "the records")) return 2;
    std::printf("  GPU ran them in %.1f ms (%.3f ms per record)\n", now_ms() - t_run, done ? (now_ms() - t_run) / done : 0.0);
    mem("after the GPU finished", t0);
    vkResetCommandPool(dev, pool, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
    mem("after the pool reset", t0);
    return 0;
}
