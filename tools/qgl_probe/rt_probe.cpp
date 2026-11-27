// rt_probe: what ray queries cost on a phone's Vulkan driver, outside the game.
//
// Why: the game's ray-traced effects can only be mapped to VK_KHR_ray_query (neither Turnip nor Qualcomm's driver has
// VK_KHR_ray_tracing_pipeline on the phones this was checked on). Before any of that is built, this measures on the
// real device whether acceleration structures build, how much memory and time they take, and how many milliseconds a
// full-screen pass of rays costs.
//
//   rt_probe [key=value ...]
//     driver=<path>   a driver package's .so (Turnip) to load instead of the system driver
//     w=1280 h=720    rays per pass = w * h
//     tris=200000     triangles per bottom-level structure (a field of boxes on a ground quad)
//     blas=4          distinct bottom-level structures
//     inst=1024       top-level instances (a square of tiles, cycling over the bottom-level structures)
//     opaque=1        0 = geometry without the OPAQUE flag: every candidate triangle goes through the shader's
//                     stand-in for an any-hit (alpha test) function
//     runs=20         passes per measurement (each its own submit; minimum and median are printed)
//     modes=7         which ray passes to run: 1 camera rays only, 2 camera + shadow, 4 camera + diffuse; the rest
//                     take a driver's second query apart: 8 the camera ray again where it hit, 16 the camera ray
//                     again for every pixel, 32 a shadow ray for every pixel
//     eyeh=80         camera height in tenths of a unit (roofs end at 6.0: below that the camera is among the boxes
//                     and its rays start inside the structure's bounds)
//     dump=0          1 = build one bottom-level structure, then print the bookkeeping Mesa's build left in the
//                     scratch buffer (which step a hung build stopped in) and exit
//     wgtest=0        N = instead of everything above, dispatch N work groups of wg_probe.comp and check every
//                     invocation's result on the CPU (wgsize=512 invocations per group, wgbar=1 with barrier()):
//                     whether the driver keeps per-invocation state apart when that many are alive at once.
//                     wgspin=1|2: one group (1 the first, 2 the last) works through barriers while the others
//                     spin on a flag it raises at the end, the way the work groups of Mesa's structure-build
//                     sort wait for each other; a hang shows as a stall of seconds and a lost device
//     bflags=6        VkBuildAccelerationStructureFlagsKHR of the bottom level: 1 allow update, 2 allow compaction,
//                     4 prefer fast trace, 8 prefer fast build
//     generic=0       1 = create every structure with VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR (the kind is
//                     then set by its build), as the runtime has to: Metal creates a structure from a size alone
//     asaddr=0        with a shader built by run_rt_probe.py --as-mode 2: 1 = take the top-level structure from
//                     its 64-bit device address instead of the descriptor (--as-mode 1 always does, 0 never)
//
// Exit code: 0 = measured, 2 = Vulkan returned an error, 3 = bad arguments or driver file, 4 = no ray query.
// Build and run: py -3 tools/qgl_probe/run_rt_probe.py [--turnip <libvulkan_freedreno.so>] [key=value ...]
// Nothing is destroyed at the end: the process exits.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

const uint32_t kShader[] = {
#include "rt_probe.spv.inc"
};
const uint32_t kWgShader[] = {
#include "wg_probe.spv.inc"
};
#ifndef WG_SHARED_WORDS  // run_rt_probe.py --wg-shared N gives the shader and this file the same value
#define WG_SHARED_WORDS 1024
#endif

void say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);  // the next call may crash inside the driver
}

#define CHECK(call)                                        \
    do {                                                   \
        const VkResult r_ = (call);                        \
        if (r_ != VK_SUCCESS) {                            \
            say("FAILED: %s -> VkResult %d", #call, r_);   \
            std::exit(2);                                  \
        }                                                  \
    } while (0)

// The probe is not linked against libvulkan: with driver=<path> there is no loader at all.
#define INSTANCE_FUNCS(X)                                                                                    \
    X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties2) X(GetPhysicalDeviceFeatures2)                \
    X(GetPhysicalDeviceMemoryProperties) X(EnumerateDeviceExtensionProperties) X(CreateDevice)               \
    X(GetDeviceProcAddr)
#define DEVICE_FUNCS(X)                                                                                      \
    X(GetDeviceQueue) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer)                   \
    X(EndCommandBuffer) X(QueueSubmit) X(QueueWaitIdle) X(CreateBuffer) X(GetBufferMemoryRequirements)       \
    X(AllocateMemory) X(BindBufferMemory) X(MapMemory) X(GetBufferDeviceAddress)                             \
    X(CreateAccelerationStructureKHR) X(GetAccelerationStructureBuildSizesKHR)                               \
    X(CmdBuildAccelerationStructuresKHR) X(GetAccelerationStructureDeviceAddressKHR) X(CreateShaderModule)   \
    X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateComputePipelines) X(CreateDescriptorPool)   \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CmdBindPipeline) X(CmdBindDescriptorSets)            \
    X(CmdPushConstants) X(CmdDispatch) X(CreateQueryPool) X(CmdResetQueryPool)                               \
    X(CmdWriteAccelerationStructuresPropertiesKHR) X(GetQueryPoolResults)
#define X(n) PFN_vk##n vk##n = nullptr;
INSTANCE_FUNCS(X)
DEVICE_FUNCS(X)
#undef X

// The parts of Android's hardware/hardware.h and hardware/hwvulkan.h needed to open a driver without the loader
// (LP64 layouts). A driver .so exports one symbol, the module "HMI"; its "vk0" device carries the entry points.
struct HwModule;
struct HwMethods {
    int (*open)(const HwModule* module, const char* id, void** device);
};
struct HwModule {
    uint32_t tag;  // 'HWMT'
    uint16_t module_api_version, hal_api_version;
    const char* id;  // "vulkan"
    const char* name;
    const char* author;
    HwMethods* methods;
};
struct HwVulkanDevice {
    uint32_t tag;  // 'HWDT'
    uint32_t version;
    void* module;
    uint64_t reserved[12];
    void* close;
    void* enumerate_instance_extension_properties;
    PFN_vkCreateInstance create_instance;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
};

bool g_generic_type = false;  // generic=1
VkDevice g_dev = VK_NULL_HANDLE;
VkQueue g_queue = VK_NULL_HANDLE;
VkCommandBuffer g_cb = VK_NULL_HANDLE;
VkPhysicalDeviceMemoryProperties g_mp{};

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Buf {
    VkBuffer buffer = VK_NULL_HANDLE;
    void* map = nullptr;
    VkDeviceAddress addr = 0;
};

Buf make_buf(VkDeviceSize size, VkBufferUsageFlags usage, bool mapped) {
    Buf b;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    CHECK(vkCreateBuffer(g_dev, &bci, nullptr, &b.buffer));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g_dev, b.buffer, &mr);
    const VkMemoryPropertyFlags want =
        mapped ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : 0;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < g_mp.memoryTypeCount && type == UINT32_MAX; ++i)
        if (((mr.memoryTypeBits >> i) & 1) && (g_mp.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == UINT32_MAX) {
        say("FAILED: no memory type for a buffer (bits 0x%x, mapped %d)", mr.memoryTypeBits, mapped);
        std::exit(2);
    }
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &fi;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory mem;
    CHECK(vkAllocateMemory(g_dev, &ai, nullptr, &mem));
    CHECK(vkBindBufferMemory(g_dev, b.buffer, mem, 0));
    if (mapped) CHECK(vkMapMemory(g_dev, mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = b.buffer;
    b.addr = vkGetBufferDeviceAddress(g_dev, &dai);
    return b;
}

// Records one command buffer, submits it and waits: the wall time of submit + execution.
template <typename F>
double run(F&& record) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    record(g_cb);
    CHECK(vkEndCommandBuffer(g_cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cb;
    const double t0 = now_ms();
    CHECK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(g_queue));
    return now_ms() - t0;
}

// As run(), but a failed submit or wait is returned instead of ending the probe (dump=1 looks at what a hung job
// left behind).
template <typename F>
VkResult run_soft(F&& record) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK(vkBeginCommandBuffer(g_cb, &bi));
    record(g_cb);
    CHECK(vkEndCommandBuffer(g_cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g_cb;
    const VkResult r = vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
    return r != VK_SUCCESS ? r : vkQueueWaitIdle(g_queue);
}

struct Stat {
    double min, median;
};
template <typename F>
Stat measure(uint32_t runs, F&& record) {
    std::vector<double> t;
    for (uint32_t i = 0; i < runs; ++i) t.push_back(run(record));
    std::sort(t.begin(), t.end());
    return {t.front(), t[t.size() / 2]};
}

struct Accel {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
};

Accel make_accel(VkAccelerationStructureTypeKHR type, VkDeviceSize size) {
    Accel a;
    const Buf storage = make_buf(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = storage.buffer;
    ci.size = size;
    ci.type = g_generic_type ? VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR : type;
    CHECK(vkCreateAccelerationStructureKHR(g_dev, &ci, nullptr, &a.handle));
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = a.handle;
    a.addr = vkGetAccelerationStructureDeviceAddressKHR(g_dev, &ai);
    return a;
}

uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// wgtest=<groups>: wg_probe.comp over groups * size invocations, every result recomputed here. 0 = all intact,
// 5 = some invocation's values were lost or mixed up.
int run_wg_test(uint32_t groups, uint32_t size, uint32_t barriers, uint32_t spin, uint32_t runs) {
    if (size == 0 || size > 1024) {
        say("wgsize must be 1..1024");
        return 3;
    }
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(kWgShader);
    smi.pCode = kWgShader;
    VkShaderModule sm;
    CHECK(vkCreateShaderModule(g_dev, &smi, nullptr, &sm));
    const VkDescriptorSetLayoutBinding bind[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 2;
    dli.pBindings = bind;
    VkDescriptorSetLayout dsl;
    CHECK(vkCreateDescriptorSetLayout(g_dev, &dli, nullptr, &dsl));
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(g_dev, &pli, nullptr, &layout));
    const uint32_t spec_data[3] = {size, barriers, spin};
    const VkSpecializationMapEntry spec_map[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    const VkSpecializationInfo spec{3, spec_map, sizeof(spec_data), spec_data};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = &spec;
    cpci.layout = layout;
    VkPipeline pipe;
    CHECK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    const size_t total = static_cast<size_t>(groups) * size;
    const Buf out = make_buf(total * 8 + 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);  // + the spin test's flag
    const Buf seed = make_buf(256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    auto* seeds = static_cast<uint32_t*>(seed.map);
    for (uint32_t i = 0; i < 256; ++i) seeds[i] = hash32(i + 77);
    const VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &dps;
    VkDescriptorPool dpool;
    CHECK(vkCreateDescriptorPool(g_dev, &dpi, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    CHECK(vkAllocateDescriptorSets(g_dev, &dai, &ds));
    const VkDescriptorBufferInfo bi[2] = {{out.buffer, 0, VK_WHOLE_SIZE}, {seed.buffer, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (uint32_t i = 0; i < 2; ++i) {
        wr[i].dstSet = ds;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(g_dev, 2, wr, 0, nullptr);

    uint64_t bad_fold = 0, bad_shared = 0, unwritten = 0;
    uint32_t first_bad = UINT32_MAX;
    double ms = 0;
    for (uint32_t r = 0; r < runs; ++r) {
        std::memset(out.map, 0xEE, total * 8);
        static_cast<uint32_t*>(out.map)[total * 2] = 0;
        ms = run([&](VkCommandBuffer cb) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
            vkCmdDispatch(cb, groups, 1, 1);
        });
        const auto* v = static_cast<const uint32_t*>(out.map);
        if (spin) {  // nothing to recompute: every invocation writing its mark means nobody waited forever
            const uint32_t worker = spin == 1 ? 0 : groups - 1;
            for (uint32_t gid = 0; gid < total; ++gid) {
                const uint32_t want = gid / size == worker ? 1u : 2u;
                if (v[gid * 2 + 1] == 0xEEEEEEEEu) ++unwritten;
                else if (v[gid * 2 + 1] != want) ++bad_shared;
            }
            continue;
        }
        for (uint32_t gid = 0; gid < total; ++gid) {
            uint32_t acc = seeds[gid & 255];
            for (uint32_t i = 0; i < 16; ++i) acc = acc * 31u + hash32(gid * 16u + i);
#ifdef WG_LIVE_MANY  // run_rt_probe.py --wg-live: wg_probe.comp's v_0 .. v_255
            for (uint32_t n = 0; n < 256; ++n) acc = acc * 31u + hash32(gid * 4099u + n);
#endif
            const uint32_t ngid = gid - gid % size + (gid % size + 1) % size;
            uint32_t shared = barriers ? (hash32(ngid * 16u) ^ hash32(ngid * 16u + 7u)) : 0u;
            if (barriers && WG_SHARED_WORDS >= 2 * size) shared += 3u * (hash32(ngid * 16u + 1u) ^ hash32(ngid * 16u + 9u));
            const bool f = v[gid * 2] != acc, s = v[gid * 2 + 1] != shared;
            if (v[gid * 2] == 0xEEEEEEEEu && v[gid * 2 + 1] == 0xEEEEEEEEu) ++unwritten;
            else bad_fold += f, bad_shared += s;
            if ((f || s) && first_bad == UINT32_MAX) first_bad = gid;
        }
    }
    say("work-group test: %u groups x %u invocations, %u bytes of shared memory each, barriers=%u, spin=%u, %u "
        "runs, last %.2f ms: %llu wrong folded values, %llu wrong shared-memory reads, %llu invocations wrote "
        "nothing%s",
        groups, size, WG_SHARED_WORDS * 4, barriers, spin, runs, ms, static_cast<unsigned long long>(bad_fold),
        static_cast<unsigned long long>(bad_shared), static_cast<unsigned long long>(unwritten),
        bad_fold || bad_shared || unwritten ? "" : " -> intact");
    if (first_bad != UINT32_MAX) say("    first wrong invocation: %u (group %u, local %u)", first_bad, first_bad / size, first_bad % size);
    return bad_fold || bad_shared || unwritten ? 5 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t w = 1280, h = 720, tris = 200000, nblas = 4, ninst = 1024, opaque = 1, runs = 20, modes = 7, asaddr = 0, generic = 0;
    uint32_t eyeh = 80, wgtest = 0, wgsize = 512, wgbar = 1, wgspin = 0, dump = 0;
    uint32_t bflags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    std::string driver;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const size_t eq = a.find('=');
        const std::string k = a.substr(0, eq), v = eq == std::string::npos ? "" : a.substr(eq + 1);
        uint32_t* dst = k == "w" ? &w : k == "h" ? &h : k == "tris" ? &tris : k == "blas" ? &nblas
                      : k == "inst" ? &ninst : k == "opaque" ? &opaque : k == "runs" ? &runs
                      : k == "modes" ? &modes : k == "bflags" ? &bflags : k == "asaddr" ? &asaddr : k == "generic" ? &generic
                      : k == "eyeh" ? &eyeh : k == "wgtest" ? &wgtest : k == "wgsize" ? &wgsize
                      : k == "wgbar" ? &wgbar : k == "wgspin" ? &wgspin : k == "dump" ? &dump : nullptr;
        if (k == "driver") driver = v;
        else if (dst) *dst = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else {
            say("unknown argument '%s' (driver= w= h= tris= blas= inst= opaque= runs= modes= bflags= asaddr= generic= "
                "eyeh=)", a.c_str());
            return 3;
        }
    }
    g_generic_type = generic != 0;
    if (!w || !h || tris < 12 || !nblas || !ninst || !runs) {
        say("w, h, blas, inst and runs must be at least 1, tris at least 12");
        return 3;
    }

    // ---- the driver's entry points ----
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    if (driver.empty()) {
        void* so = dlopen("libvulkan.so", RTLD_NOW);
        gipa = so ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(so, "vkGetInstanceProcAddr")) : nullptr;
        if (!gipa) {
            say("cannot load libvulkan.so: %s", dlerror());
            return 3;
        }
        create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    } else {
        void* so = dlopen(driver.c_str(), RTLD_NOW);
        const HwModule* mod = so ? static_cast<const HwModule*>(dlsym(so, "HMI")) : nullptr;
        if (!mod) {
            say("cannot load %s as a driver: %s", driver.c_str(), dlerror());
            return 3;
        }
        if (mod->tag != 0x48574d54u || !mod->id || std::strcmp(mod->id, "vulkan") != 0 || !mod->methods) {
            say("%s: HMI is not a Vulkan HAL module (tag 0x%x)", driver.c_str(), mod->tag);
            return 3;
        }
        void* dev = nullptr;
        const int rc = mod->methods->open(mod, "vk0", &dev);
        const HwVulkanDevice* hd = static_cast<const HwVulkanDevice*>(dev);
        if (rc != 0 || !hd || hd->tag != 0x48574454u) {
            say("%s: opening the HAL device failed (%d)", driver.c_str(), rc);
            return 3;
        }
        gipa = hd->get_instance_proc_addr;
        create_instance = hd->create_instance;
    }
    if (!gipa || !create_instance) {
        say("the driver gave no vkCreateInstance");
        return 3;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    CHECK(create_instance(&ici, nullptr, &inst));
#define X(n)                                                               \
    vk##n = reinterpret_cast<PFN_vk##n>(gipa(inst, "vk" #n));              \
    if (!vk##n) {                                                          \
        say("the driver has no vk" #n);                                    \
        return 2;                                                          \
    }
    INSTANCE_FUNCS(X)
#undef X
    uint32_t npd = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(inst, &npd, &pd);
    if (pd == VK_NULL_HANDLE) {
        say("no physical device");
        return 2;
    }

    VkPhysicalDeviceAccelerationStructurePropertiesKHR asp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    drv.pNext = &asp;
    VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    sgp.pNext = &drv;
    VkPhysicalDeviceSubgroupSizeControlProperties sgc{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    sgc.pNext = &sgp;
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &sgc;
    vkGetPhysicalDeviceProperties2(pd, &props);
    say("device: %s, api %u.%u.%u, driver '%s' %s", props.properties.deviceName,
        VK_API_VERSION_MAJOR(props.properties.apiVersion), VK_API_VERSION_MINOR(props.properties.apiVersion),
        VK_API_VERSION_PATCH(props.properties.apiVersion), drv.driverName, drv.driverInfo);
    // Turnip sizes its structure-build shaders by the subgroup: a wrong size here is one way those builds go wrong.
    say("subgroups: size %u (selectable %u..%u), compute shared memory %u KiB, work group up to %u invocations",
        sgp.subgroupSize, sgc.minSubgroupSize, sgc.maxSubgroupSize,
        props.properties.limits.maxComputeSharedMemorySize / 1024,
        props.properties.limits.maxComputeWorkGroupInvocations);

    const char* const wanted[] = {"VK_KHR_acceleration_structure", "VK_KHR_ray_query",
                                  "VK_KHR_deferred_host_operations", "VK_KHR_ray_tracing_pipeline",
                                  "VK_KHR_ray_tracing_position_fetch", "VK_EXT_opacity_micromap"};
    bool has[6] = {};
    {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
        for (const auto& e : ep)
            for (int i = 0; i < 6; ++i) has[i] |= std::strcmp(e.extensionName, wanted[i]) == 0;
    }
    say("extensions: acceleration_structure=%d ray_query=%d deferred_host_operations=%d | ray_tracing_pipeline=%d "
        "position_fetch=%d opacity_micromap=%d", has[0], has[1], has[2], has[3], has[4], has[5]);
    VkPhysicalDeviceRayQueryFeaturesKHR rqf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    asf.pNext = &rqf;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.pNext = &asf;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;
    if (has[0] && has[1]) vkGetPhysicalDeviceFeatures2(pd, &f2);
    say("features: accelerationStructure=%u rayQuery=%u bufferDeviceAddress=%u | limits: %llu primitives, %llu "
        "instances, scratch alignment %u", asf.accelerationStructure, rqf.rayQuery, f12.bufferDeviceAddress,
        static_cast<unsigned long long>(asp.maxPrimitiveCount), static_cast<unsigned long long>(asp.maxInstanceCount),
        asp.minAccelerationStructureScratchOffsetAlignment);
    if (!has[0] || !has[1] || !has[2] || !asf.accelerationStructure || !rqf.rayQuery || !f12.bufferDeviceAddress) {
        say("RESULT: this driver cannot run ray queries");
        return 4;
    }

    // ---- device: only what the workload needs ----
    VkPhysicalDeviceRayQueryFeaturesKHR e_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    e_rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR e_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    e_as.pNext = &e_rq;
    e_as.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceVulkan12Features e_12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    e_12.pNext = &e_as;
    e_12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures2 e_f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    e_f2.pNext = &e_12;
    e_f2.features.shaderInt64 = f2.features.shaderInt64;  // the shader packs the structure's address into a u64
    if (!f2.features.shaderInt64) {
        say("RESULT: no 64-bit integers in shaders");
        return 4;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &e_f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = wanted;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &g_dev));
#define X(n)                                                                    \
    vk##n = reinterpret_cast<PFN_vk##n>(vkGetDeviceProcAddr(g_dev, "vk" #n));   \
    if (!vk##n) {                                                               \
        say("the driver has no vk" #n);                                         \
        return 2;                                                               \
    }
    DEVICE_FUNCS(X)
#undef X
    vkGetPhysicalDeviceMemoryProperties(pd, &g_mp);
    vkGetDeviceQueue(g_dev, 0, 0, &g_queue);
    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(g_dev, &cpi, nullptr, &pool));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    CHECK(vkAllocateCommandBuffers(g_dev, &cai, &g_cb));

    if (wgtest) return run_wg_test(wgtest, wgsize, wgbar, wgspin, runs);

    // ---- geometry: boxes of random height on a grid of unit cells, then a ground quad ----
    const uint32_t boxes = tris / 12;
    const uint32_t side = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(boxes))));
    std::vector<float> vtx;
    std::vector<uint32_t> idx;
    vtx.reserve((boxes * 8 + 4) * 3);
    idx.reserve(boxes * 36 + 6);
    static const uint32_t kFace[6][4] = {{0, 1, 5, 4}, {2, 3, 7, 6}, {0, 2, 6, 4},   // -y +y -x: the order
                                         {1, 3, 7, 5}, {0, 1, 3, 2}, {4, 5, 7, 6}};  // +x -z +z rt_probe.comp expects
    for (uint32_t b = 0; b < boxes; ++b) {
        const float x = static_cast<float>(b % side), z = static_cast<float>(b / side);
        const float top = 0.5f + 5.5f * static_cast<float>(hash32(b) & 0xFFFF) / 65535.0f;
        const uint32_t base = b * 8;
        for (uint32_t c = 0; c < 8; ++c) {
            vtx.push_back(x + ((c & 1) ? 0.8f : 0.2f));
            vtx.push_back((c & 2) ? top : -0.5f);  // the bottom is below the ground: nothing coplanar with it
            vtx.push_back(z + ((c & 4) ? 0.8f : 0.2f));
        }
        for (const auto& f : kFace)
            for (uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) idx.push_back(base + f[k]);
    }
    const float s = static_cast<float>(side);
    const float ground[12] = {0, 0, 0, s, 0, 0, s, 0, s, 0, 0, s};
    vtx.insert(vtx.end(), ground, ground + 12);
    for (uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) idx.push_back(boxes * 8 + k);
    const uint32_t prims = boxes * 12 + 2;
    const VkBufferUsageFlags in_usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    const Buf vb = make_buf(vtx.size() * 4, in_usage, true), ib = make_buf(idx.size() * 4, in_usage, true);
    std::memcpy(vb.map, vtx.data(), vtx.size() * 4);
    std::memcpy(ib.map, idx.data(), idx.size() * 4);

    // ---- bottom level ----
    VkAccelerationStructureGeometryKHR bgeo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    bgeo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    bgeo.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
    bgeo.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    bgeo.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    bgeo.geometry.triangles.vertexData.deviceAddress = vb.addr;
    bgeo.geometry.triangles.vertexStride = 12;
    bgeo.geometry.triangles.maxVertex = boxes * 8 + 3;
    bgeo.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
    bgeo.geometry.triangles.indexData.deviceAddress = ib.addr;
    VkAccelerationStructureBuildGeometryInfoKHR bbi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bbi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bbi.flags = bflags;
    bbi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bbi.geometryCount = 1;
    bbi.pGeometries = &bgeo;
    VkAccelerationStructureBuildSizesInfoKHR bsz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(g_dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bbi, &prims, &bsz);

    // ---- top level: a square of tiles ----
    const uint32_t tiles = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(ninst))));
    const Buf instances = make_buf(ninst * sizeof(VkAccelerationStructureInstanceKHR), in_usage, true);
    VkAccelerationStructureGeometryKHR tgeo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tgeo.geometry.instances.data.deviceAddress = instances.addr;
    VkAccelerationStructureBuildGeometryInfoKHR tbi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    tbi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tbi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tbi.geometryCount = 1;
    tbi.pGeometries = &tgeo;
    VkAccelerationStructureBuildSizesInfoKHR tsz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(g_dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbi, &ninst, &tsz);

    const VkDeviceSize align = std::max<VkDeviceSize>(asp.minAccelerationStructureScratchOffsetAlignment, 1);
    const VkDeviceSize scratch_size = std::max(bsz.buildScratchSize, tsz.buildScratchSize) + align;
    const Buf scratch = make_buf(scratch_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dump != 0);
    const VkDeviceAddress scratch_addr = (scratch.addr + align - 1) / align * align;
    if (dump) {
        // Mesa's build keeps its bookkeeping at the start of the scratch buffer (src/vulkan/runtime/bvh/
        // vk_bvh_defines.h, vk_acceleration_structure.c): struct vk_ir_header (27 words), two key/id buffers of
        // 8 bytes per leaf, then the sort's per-pass counters (later reused by the tree builder). After a build
        // that hung, they tell which step stopped and where.
        std::memset(scratch.map, 0xA5, scratch_size);
        const Accel a = make_accel(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bsz.accelerationStructureSize);
        bbi.dstAccelerationStructure = a.handle;
        bbi.scratchData.deviceAddress = scratch_addr;
        const VkAccelerationStructureBuildRangeInfoKHR range{prims, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
        const double t0 = now_ms();
        const VkResult r = run_soft([&](VkCommandBuffer cb) { vkCmdBuildAccelerationStructuresKHR(cb, 1, &bbi, &ranges); });
        say("dump: bottom-level build of %u triangles -> VkResult %d after %.0f ms", prims, r, now_ms() - t0);
        const auto* w = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(scratch.map) + (scratch_addr - scratch.addr));
        say("  header: active leaves %u, internal nodes %u | tasks[0..1] %u %u, started %u, done %u, phase start %u, "
            "phase end %u, phase index %u, exit flag %u | dst node offset %u, dst leaf offset %u",
            w[6], w[8], w[11], w[12], w[13], w[14], w[15], w[16], w[17], w[18], w[19], w[20]);
        const uint32_t* buf[2] = {w + 27, w + 27 + prims * 2};
        for (int b = 0; b < 2; ++b) {
            uint32_t inversions = 0, untouched = 0;
            for (uint32_t i = 0; i < prims; ++i) {
                const uint32_t id = buf[b][i * 2], key = buf[b][i * 2 + 1];
                untouched += id == 0xA5A5A5A5u && key == 0xA5A5A5A5u;
                inversions += i > 0 && key < buf[b][i * 2 - 1];
            }
            say("  key buffer %d: %u of %u entries never written, %u places where the key goes down, first keys %08x "
                "%08x %08x %08x, last %08x", b, untouched, prims, inversions, buf[b][1], buf[b][3], buf[b][5], buf[b][7],
                buf[b][prims * 2 - 1]);
        }
        const uint32_t* c = w + 27 + prims * 4;
        say("  after the key buffers (sort counters ready/done per pass, then the tree builder's data): %u/%u %u/%u "
            "%u/%u %u/%u %u/%u %u/%u | raw %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[0], c[1], c[2], c[3], c[4],
            c[5], c[6], c[7], c[8], c[9], c[10], c[11]);
        return r == VK_SUCCESS ? 0 : 2;
    }

    const double mib = 1.0 / (1024.0 * 1024.0);
    std::vector<Accel> blas(nblas);
    std::vector<VkAccelerationStructureKHR> blas_handles;
    double blas_ms = 0;
    for (Accel& a : blas) {
        a = make_accel(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bsz.accelerationStructureSize);
        blas_handles.push_back(a.handle);
        bbi.dstAccelerationStructure = a.handle;
        bbi.scratchData.deviceAddress = scratch_addr;
        const VkAccelerationStructureBuildRangeInfoKHR range{prims, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
        blas_ms += run([&](VkCommandBuffer cb) { vkCmdBuildAccelerationStructuresKHR(cb, 1, &bbi, &ranges); });
    }
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    qpi.queryCount = nblas;
    VkQueryPool qpool;
    CHECK(vkCreateQueryPool(g_dev, &qpi, nullptr, &qpool));
    std::vector<uint64_t> compacted(nblas);  // stays 0 when the build did not allow compaction
    if (bflags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) {
        run([&](VkCommandBuffer cb) {
            vkCmdResetQueryPool(cb, qpool, 0, nblas);
            vkCmdWriteAccelerationStructuresPropertiesKHR(
                cb, nblas, blas_handles.data(), VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, 0);
        });
        CHECK(vkGetQueryPoolResults(g_dev, qpool, 0, nblas, nblas * 8, compacted.data(), 8,
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    }
    say("BLAS: %u triangles each: %.1f MiB as built, %.1f MiB after compaction, %.1f MiB scratch, build %.1f ms "
        "each (%u built, %.1f ms)", prims, bsz.accelerationStructureSize * mib, compacted[0] * mib,
        bsz.buildScratchSize * mib, blas_ms / nblas, nblas, blas_ms);

    auto* in = static_cast<VkAccelerationStructureInstanceKHR*>(instances.map);
    for (uint32_t i = 0; i < ninst; ++i) {
        VkAccelerationStructureInstanceKHR v{};
        v.transform.matrix[0][0] = v.transform.matrix[1][1] = v.transform.matrix[2][2] = 1.0f;
        v.transform.matrix[0][3] = static_cast<float>(i % tiles) * s;
        v.transform.matrix[2][3] = static_cast<float>(i / tiles) * s;
        v.instanceCustomIndex = i & 0xFFFFFF;
        v.mask = 0xFF;
        v.accelerationStructureReference = blas[i % nblas].addr;
        in[i] = v;
    }
    const Accel tlas = make_accel(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tsz.accelerationStructureSize);
    tbi.dstAccelerationStructure = tlas.handle;
    tbi.scratchData.deviceAddress = scratch_addr;
    const VkAccelerationStructureBuildRangeInfoKHR trange{ninst, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* tranges = &trange;
    const Stat tl = measure(runs, [&](VkCommandBuffer cb) { vkCmdBuildAccelerationStructuresKHR(cb, 1, &tbi, &tranges); });
    say("TLAS: %u instances (%.0f M triangles in the scene): %.2f MiB, full rebuild min %.2f / median %.2f ms", ninst,
        static_cast<double>(prims) * ninst / 1e6, tsz.accelerationStructureSize * mib, tl.min, tl.median);

    // ---- the ray pass ----
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(kShader);
    smi.pCode = kShader;
    VkShaderModule sm;
    CHECK(vkCreateShaderModule(g_dev, &smi, nullptr, &sm));
    const VkDescriptorSetLayoutBinding bind[3] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};  // --as-mode 4
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 3;
    dli.pBindings = bind;
    VkDescriptorSetLayout dsl;
    CHECK(vkCreateDescriptorSetLayout(g_dev, &dli, nullptr, &dsl));
    struct Push {
        float eye[4], fwd[4], right[4], up[4];
        uint32_t cfg[4];
        uint32_t as[4];
    } push{};
    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(g_dev, &pli, nullptr, &layout));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline pipe;
    const double tc = now_ms();
    CHECK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    say("ray-query compute pipeline compiled in %.0f ms", now_ms() - tc);

    const Buf out = make_buf(static_cast<VkDeviceSize>(w) * h * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    const VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 5},
                                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = dps;
    VkDescriptorPool dpool;
    CHECK(vkCreateDescriptorPool(g_dev, &dpi, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dpool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    CHECK(vkAllocateDescriptorSets(g_dev, &dai, &ds));
    VkWriteDescriptorSetAccelerationStructureKHR was{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    was.accelerationStructureCount = 1;
    was.pAccelerationStructures = &tlas.handle;
    const VkAccelerationStructureKHR four[4] = {tlas.handle, tlas.handle, tlas.handle, tlas.handle};
    VkWriteDescriptorSetAccelerationStructureKHR was4{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    was4.accelerationStructureCount = 4;
    was4.pAccelerationStructures = four;
    const VkDescriptorBufferInfo obi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                  {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    wr[2].pNext = &was4;
    wr[2].dstSet = ds;
    wr[2].dstBinding = 2;
    wr[2].descriptorCount = 4;
    wr[2].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    wr[0].pNext = &was;
    wr[0].dstSet = ds;
    wr[0].dstBinding = 0;
    wr[0].descriptorCount = 1;
    wr[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    wr[1].dstSet = ds;
    wr[1].dstBinding = 1;
    wr[1].descriptorCount = 1;
    wr[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[1].pBufferInfo = &obi;
    vkUpdateDescriptorSets(g_dev, 3, wr, 0, nullptr);

    // The camera stands above the roofs a quarter into the city and looks 15 degrees down along +z: near roofs and
    // streets at the bottom of the picture, the far tiles towards the top, sky in the top fifth.
    const float extent = static_cast<float>(tiles) * s, tan_half = std::tan(25.0f * 3.14159265f / 180.0f);
    const float pitch = 15.0f * 3.14159265f / 180.0f, cp = std::cos(pitch), sp = std::sin(pitch);
    const Push cam = {{extent * 0.5f, static_cast<float>(eyeh) * 0.1f, extent * 0.25f, 0},
                      {0, -sp, cp, 0},
                      {tan_half * static_cast<float>(w) / static_cast<float>(h), 0, 0, 0},
                      {0, cp * tan_half, sp * tan_half, 0},
                      {w, h, 0, boxes},
                      {asaddr, static_cast<uint32_t>(tlas.addr), static_cast<uint32_t>(tlas.addr >> 32), 0}};
    push = cam;
    const char* const names[6] = {"camera rays only",       "camera + shadow rays",   "camera + diffuse rays",
                                  "camera ray twice (hit)", "camera ray twice (all)", "camera + shadow (all)"};
    const double rays = static_cast<double>(w) * h;
    double base_ms = 0;
    say("ray pass %ux%u, opaque=%u, asaddr=%u, eye height %.1f, %u runs each:", w, h, opaque, asaddr,
        static_cast<double>(eyeh) * 0.1, runs);
    for (uint32_t mode = 0; mode < 6; ++mode) {
        if (!((modes >> mode) & 1)) continue;
        push.cfg[2] = mode;
        const auto pass = [&](VkCommandBuffer cb) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
            vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
        };
        std::memset(out.map, 0xFF, static_cast<size_t>(w) * h * 4);
        run(pass);  // warm-up: the first pass also pays for the GPU's clock ramp
        const Stat st = measure(runs, pass);
        uint64_t hit1 = 0, hit2 = 0, bad = 0;
        const auto* px = static_cast<const uint32_t*>(out.map);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            hit1 += px[i] & 1;
            hit2 += (px[i] >> 1) & 1;
            bad += px[i] > 3;
        }
        if (mode == 0) base_ms = st.median;
        std::printf("  %-22s min %7.2f / median %7.2f ms | camera hits %5.1f%%", names[mode], st.min, st.median,
                    100.0 * static_cast<double>(hit1) / rays);
        if (mode == 0) {
            std::printf(" | %.0f M rays/s", rays / st.median / 1000.0);
        } else {
            // Modes 1-3 trace the second ray where the camera ray hit, 4 and 5 for every pixel.
            const double extra = st.median - base_ms, second = mode >= 4 ? rays : static_cast<double>(hit1);
            std::printf(" | second ray hits %5.1f%% | second rays: +%.2f ms, %.0f M rays/s",
                        second > 0 ? 100.0 * static_cast<double>(hit2) / second : 0.0, extra,
                        extra > 0 ? second / extra / 1000.0 : 0.0);
        }
        std::printf("%s\n", bad ? " | UNWRITTEN OR CORRUPT PIXELS" : "");
        if (bad) say("    %llu of %.0f pixels hold a value the shader never writes", static_cast<unsigned long long>(bad), rays);
        std::fflush(stdout);
    }
    return 0;
}
