// gpu_clock_probe: does a request from an ordinary (non-root) process change the Adreno GPU clock?
//
// The clock cannot be read without root (sysfs under /sys/class/kgsl and /sys/kernel/gpu is closed to apps and to
// the adb shell), so the probe times a fixed ALU-bound compute dispatch (alu.comp) with GPU timestamps: at a fixed
// amount of work the dispatch time is inversely proportional to the shader clock. Each phase runs the dispatch either
// with idle gaps between runs (as a game frame leaves the GPU idle part of the time: the frequency governor then picks
// a lower level) or back to back (the governor ramps up), with one of the requests on or off:
//
//   none      nothing asked
//   pwrctrl   KGSL_PROP_PWRCTRL = 0: keep the GPU powered (what "GPU Turbo" did up to 0.1.235)
//   max       a KGSL power constraint "PWR_MAX" on a context of this process's own, refreshed by a tiny command
//             buffer (one CP_NOP) submitted every 20 ms; the kernel applies a context's constraint when a command
//             of that context is submitted and drops it again ~80 ms after the last one.
//
//   gpu_clock_probe <alu.spv> [phase...]     phase = gaps|full : none|pwrctrl|max   (default: a fixed list)
//
// Built and run by run.py next to this file (adb). Prints one line per phase: median / p10 / p90 dispatch time and the
// clock relative to the first phase.
#include <vulkan/vulkan.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CHECK(x)                                                              \
    do {                                                                      \
        VkResult r_ = (x);                                                    \
        if (r_ != VK_SUCCESS) {                                               \
            std::printf("%s failed: %d (line %d)\n", #x, (int)r_, __LINE__);  \
            std::exit(2);                                                     \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------- KGSL UAPI (linux msm_kgsl.h)
constexpr unsigned kKgslIocType = 0x09;
struct KgslProperty {  // struct kgsl_device_getproperty (GET- and SETPROPERTY)
    unsigned int type;
    void* value;
    size_t sizebytes;
};
struct KgslConstraint {  // struct kgsl_device_constraint
    unsigned int type;
    unsigned int context_id;
    void* data;
    size_t size;
};
struct KgslConstraintPwrlevel {  // struct kgsl_device_constraint_pwrlevel
    unsigned int level;
};
struct KgslDrawctxtCreate {  // struct kgsl_drawctxt_create
    unsigned int flags;
    unsigned int drawctxt_id;
};
struct KgslDrawctxtDestroy {
    unsigned int drawctxt_id;
};
struct KgslGpumemAllocId {  // struct kgsl_gpumem_alloc_id
    unsigned int id;
    unsigned int flags;
    size_t size;
    size_t mmapsize;
    unsigned long gpuaddr;
    unsigned long pad[2];
};
struct KgslGpumemFreeId {
    unsigned int id;
    unsigned int pad;
};
struct KgslCommandObject {  // struct kgsl_command_object
    uint64_t offset;
    uint64_t gpuaddr;
    uint64_t size;
    unsigned int flags;
    unsigned int id;
};
struct KgslGpuCommand {  // struct kgsl_gpu_command
    uint64_t flags;
    uint64_t cmdlist;
    unsigned int cmdsize;
    unsigned int numcmds;
    uint64_t objlist;
    unsigned int objsize;
    unsigned int numobjs;
    uint64_t synclist;
    unsigned int syncsize;
    unsigned int numsyncs;
    unsigned int context_id;
    unsigned int timestamp;
};
const unsigned long kIoctlSetProperty = _IOW(kKgslIocType, 0x32, KgslProperty);
const unsigned long kIoctlDrawctxtCreate = _IOWR(kKgslIocType, 0x13, KgslDrawctxtCreate);
const unsigned long kIoctlDrawctxtDestroy = _IOW(kKgslIocType, 0x14, KgslDrawctxtDestroy);
const unsigned long kIoctlGpumemAllocId = _IOWR(kKgslIocType, 0x34, KgslGpumemAllocId);
const unsigned long kIoctlGpumemFreeId = _IOWR(kKgslIocType, 0x35, KgslGpumemFreeId);
const unsigned long kIoctlGpuCommand = _IOWR(kKgslIocType, 0x4A, KgslGpuCommand);
constexpr unsigned kPropPwrctrl = 0x0E;
constexpr unsigned kPropPwrConstraint = 0x12;
constexpr unsigned kConstraintPwrlevel = 1;
constexpr unsigned kConstraintPwrMax = 1;
constexpr unsigned kContextNoGmemAlloc = 0x2;
constexpr unsigned kContextPreamble = 0x10;
constexpr unsigned kContextPwrConstraint = 0x800;
constexpr unsigned kCmdbatchSubmitIbList = 0x4;
constexpr unsigned kCmdlistIb = 0x1;

// PM4 type-7 packet header (freedreno adreno_pm4.xml): odd parity over the count and over the opcode.
unsigned odd_parity(unsigned v) {
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    return (0x9669u >> (v & 0xF)) & 1u;
}
uint32_t pkt7(unsigned opcode, unsigned count) {
    return 0x70000000u | (count & 0x7FFF) | (odd_parity(count) << 15) | ((opcode & 0x7F) << 16) |
           (odd_parity(opcode) << 23);
}
constexpr unsigned kCpNop = 0x10;

// The "max" request: own descriptor + context + one-NOP command buffer, refreshed from a thread.
struct MaxClock {
    int fd = -1;
    unsigned ctx = 0;
    unsigned bo = 0;
    uint64_t iova = 0;
    std::atomic<bool> run{false};
    std::thread th;
    unsigned submits = 0, failures = 0;
    int first_error = 0;

    bool start() {
        fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
        if (fd < 0) return say_err("open(/dev/kgsl-3d0)");
        // As the runtime (gpu_turbo.cpp): Turnip's flags + PWR_CONSTRAINT, lowest priority.
        KgslDrawctxtCreate cc{0x1 | kContextNoGmemAlloc | kContextPreamble | kContextPwrConstraint | (15u << 12), 0};
        if (ioctl(fd, kIoctlDrawctxtCreate, &cc) != 0) return say_err("IOCTL_KGSL_DRAWCTXT_CREATE");
        ctx = cc.drawctxt_id;
        KgslGpumemAllocId a{};
        a.size = 4096;
        if (ioctl(fd, kIoctlGpumemAllocId, &a) != 0) return say_err("IOCTL_KGSL_GPUMEM_ALLOC_ID");
        bo = a.id;
        iova = a.gpuaddr;
        void* map = mmap(nullptr, a.mmapsize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)a.id << 12);
        if (map == MAP_FAILED) return say_err("mmap of the command buffer");
        auto* w = static_cast<uint32_t*>(map);
        w[0] = pkt7(kCpNop, 0);
        munmap(map, a.mmapsize);
        // Who runs DCVS: level 2 (a percentage) is accepted only where the GMU firmware does (gk16 adreno.c), host
        // DCVS answers EINVAL. Then the real request, level 1 = PWR_MAX.
        KgslConstraintPwrlevel lvl{2};
        KgslConstraint c{kConstraintPwrlevel, ctx, &lvl, sizeof(lvl)};
        KgslProperty p{kPropPwrConstraint, &c, sizeof(c)};
        const int r2 = ioctl(fd, kIoctlSetProperty, &p) == 0 ? 0 : errno;
        std::printf("max: DCVS %s (level 2 -> %s)\n", r2 == 0 ? "in GMU firmware" : r2 == EINVAL ? "on the host" : "?",
                    r2 == 0 ? "accepted" : strerror(r2));
        lvl.level = kConstraintPwrMax;
        if (ioctl(fd, kIoctlSetProperty, &p) != 0) return say_err("IOCTL_KGSL_SETPROPERTY(PWR_CONSTRAINT)");
        std::printf("max: context %u, command buffer id %u at %#llx, header %#x\n", ctx, bo,
                    (unsigned long long)iova, pkt7(kCpNop, 0));
        if (!submit()) return false;  // the first one synchronously: an error shows here
        run = true;
        th = std::thread([this] {
            while (run.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                submit();
            }
        });
        return true;
    }
    bool submit() {
        KgslCommandObject obj{0, iova, 4, kCmdlistIb, bo};
        KgslGpuCommand gc{};
        gc.flags = kCmdbatchSubmitIbList | kContextPwrConstraint;
        gc.cmdlist = (uint64_t)(uintptr_t)&obj;
        gc.cmdsize = sizeof(obj);
        gc.numcmds = 1;
        gc.context_id = ctx;
        if (ioctl(fd, kIoctlGpuCommand, &gc) != 0) {
            if (!failures++) first_error = errno;
            if (failures == 1) std::printf("IOCTL_KGSL_GPU_COMMAND failed: %s (errno %d)\n", strerror(errno), errno);
            return false;
        }
        ++submits;
        return true;
    }
    void stop() {
        if (run.exchange(false)) th.join();
        if (fd >= 0) {
            if (bo) {
                KgslGpumemFreeId f{bo, 0};
                ioctl(fd, kIoctlGpumemFreeId, &f);
            }
            if (ctx) {
                KgslDrawctxtDestroy d{ctx};
                ioctl(fd, kIoctlDrawctxtDestroy, &d);
            }
            close(fd);
        }
        fd = -1;
        std::printf("max: %u submissions, %u failed\n", submits, failures);
    }
    static bool say_err(const char* what) {
        std::printf("%s failed: %s (errno %d)\n", what, strerror(errno), errno);
        return false;
    }
};

bool set_pwrctrl(unsigned value) {
    static int fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
    KgslProperty p{kPropPwrctrl, &value, sizeof(value)};
    if (fd < 0 || ioctl(fd, kIoctlSetProperty, &p) != 0) {
        std::printf("IOCTL_KGSL_SETPROPERTY(PWRCTRL=%u) failed: %s (errno %d)\n", value, strerror(errno), errno);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- Vulkan
struct Gpu {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkQueryPool qp = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    double ns_per_tick = 1;
    uint64_t ts_mask = ~0ull;
    uint32_t groups = 2048;

    void init(const std::vector<uint32_t>& spv) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        CHECK(vkCreateInstance(&ici, nullptr, &inst));
        uint32_t n = 1;
        vkEnumeratePhysicalDevices(inst, &n, &pd);
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        ns_per_tick = props.limits.timestampPeriod;
        std::printf("device: %s, timestamp period %.3f ns\n", props.deviceName, ns_per_tick);
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        uint32_t fam = 0;
        while (fam < nq && !(qf[fam].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++fam;
        if (qf[fam].timestampValidBits < 64) ts_mask = (1ull << qf[fam].timestampValidBits) - 1;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, fam, 0, &q);

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = 4096 * 4;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer buf = VK_NULL_HANDLE;
        CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        uint32_t type = 0;
        while (type < mp.memoryTypeCount && !(req.memoryTypeBits & (1u << type))) ++type;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        CHECK(vkBindBufferMemory(dev, buf, mem, 0));

        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 1;
        dl.pBindings = &b;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &dsl;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pcr;
        CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &ps;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorPool(dev, &dp, nullptr, &dpool));
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = dpool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &dsl;
        CHECK(vkAllocateDescriptorSets(dev, &da, &set));
        VkDescriptorBufferInfo dbi{buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr.dstSet = set;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = sm;
        cp.stage.pName = "main";
        cp.layout = layout;
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe));

        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = fam;
        CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        CHECK(vkAllocateCommandBuffers(dev, &ca, &cmd));
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = 2;
        CHECK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    }

    void record(uint32_t iters) {
        CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qp, 0, 2);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        struct {
            uint32_t iters;
            float m, c;
        } pc{iters, 0.9999f, 0.0001f};
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        vkCmdDispatch(cmd, groups, 1, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK(vkEndCommandBuffer(cmd));
    }

    // One run of the recorded dispatch; its GPU time in ms.
    double run_once() {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        CHECK(vkQueueSubmit(q, 1, &si, fence));
        CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        CHECK(vkResetFences(dev, 1, &fence));
        uint64_t ts[2] = {};
        CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double((ts[1] - ts[0]) & ts_mask) * ns_per_tick * 1e-6;
    }
};

std::vector<uint32_t> read_spv(const char* path) {
    std::vector<uint32_t> w;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::printf("cannot open %s\n", path);
        std::exit(3);
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    w.resize(size / 4);
    if (std::fread(w.data(), 4, w.size(), f) != w.size()) std::exit(3);
    std::fclose(f);
    return w;
}

struct Stats {
    double med, p10, p90;
    size_t n;
};
Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))]; };
    return {at(0.5), at(0.1), at(0.9), v.size()};
}

using Clock = std::chrono::steady_clock;

// Runs one phase: `settle` seconds unmeasured (the governor reacts), then `measure` seconds measured.
Stats phase(Gpu& g, bool gaps, double settle, double measure, double* busy_out) {
    std::vector<double> t;
    double busy_ms = 0;
    const auto start = Clock::now();
    const auto measure_from = start + std::chrono::duration<double>(settle);
    const auto end = measure_from + std::chrono::duration<double>(measure);
    while (Clock::now() < end) {
        const double ms = g.run_once();
        if (Clock::now() >= measure_from) {
            t.push_back(ms);
            busy_ms += ms;
        }
        // A game frame of 33 ms with ~5 ms of work leaves the GPU idle most of the time.
        if (gaps) std::this_thread::sleep_for(std::chrono::milliseconds(28));
    }
    *busy_out = busy_ms / (measure * 1000.0);
    return stats(t);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::printf("usage: gpu_clock_probe <alu.spv> [gaps|full:none|pwrctrl|max ...]\n");
        return 3;
    }
    std::vector<std::string> phases;
    for (int i = 2; i < argc; ++i) phases.push_back(argv[i]);
    if (phases.empty()) {
        phases = {"gaps:none", "gaps:max", "gaps:none", "gaps:pwrctrl", "full:none", "full:max", "full:none"};
    }
    Gpu g;
    g.init(read_spv(argv[1]));

    // Calibration: about 5 ms per dispatch once the GPU has ramped up (back-to-back runs for a second).
    uint32_t iters = 256;
    g.record(iters);
    for (auto until = Clock::now() + std::chrono::seconds(1); Clock::now() < until;) g.run_once();
    for (int k = 0; k < 4; ++k) {
        double ms = 0;
        for (int r = 0; r < 5; ++r) ms += g.run_once() / 5;
        iters = std::max<uint32_t>(16, uint32_t(iters * 5.0 / std::max(ms, 0.01)));
        g.record(iters);
    }
    std::printf("calibrated: %u iterations x %u groups of 64\n", iters, g.groups);

    double ref = 0;
    for (const std::string& ph : phases) {
        const size_t colon = ph.find(':');
        const std::string load = ph.substr(0, colon), req = colon == std::string::npos ? "none" : ph.substr(colon + 1);
        MaxClock mc;
        bool ok = true;
        if (req == "max") ok = mc.start();
        if (req == "pwrctrl") ok = set_pwrctrl(0);
        double busy = 0;
        const Stats s = phase(g, load == "gaps", 2.0, 5.0, &busy);
        if (req == "max") mc.stop();
        if (req == "pwrctrl") set_pwrctrl(1);
        if (ref == 0) ref = s.med;
        std::printf("%-14s %s median %6.3f ms  p10 %6.3f  p90 %6.3f  n=%zu  GPU busy %3.0f%%  clock x%.2f of the first\n",
                    ph.c_str(), ok ? "  " : "!!", s.med, s.p10, s.p90, s.n, busy * 100, ref / s.med);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return 0;
}
