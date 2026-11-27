#include "vk_rt_selftest.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

#include "../../core/logger.hpp"
#include "vk_context.hpp"

namespace cyport::gfx::vk {
namespace {

constexpr const char* kTag = "CYP_VK";
// Part of the cache key: a new test (other sizes, other checks) tests every driver again.
constexpr int kTestVersion = 1;

const uint32_t kRtSelftestSpv[] = {
#include "rt_selftest.spv.inc"
};

constexpr uint32_t kGrid = 68;          // quads per side of the bottom-level grid: 2 * 68 * 68 = 9248 triangles
constexpr uint32_t kInstances = 9000;   // top-level instances (above 8192 as well)
constexpr uint32_t kRays = 2 * kInstances;

// Steps the test process reports through the progress file, one byte each, and how long each may take (ms). The
// process start, the driver load and the shader compile of the first step are the slow part of a healthy run.
struct Step {
    char code;
    const char* what;
    int budget_ms;
};
constexpr Step kSteps[] = {
    {'S', "device creation", 10000},
    {'B', "bottom-level structure build (9248 triangles)", 4000},
    {'T', "top-level structure build (9000 instances)", 4000},
    {'Q', "ray query dispatch (18000 rays)", 4000},
};

std::string file_identity(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return path + ":missing";
    char b[96];
    std::snprintf(b, sizeof(b), ":%lld:%lld", static_cast<long long>(st.st_size),
                  static_cast<long long>(st.st_mtime));
    return path + b;
}

std::string driver_key(const VkDriverConfig& d) {
    std::string key = "v" + std::to_string(kTestVersion) + " ";
    if (!d.driver_lib.empty()) return key + "custom " + file_identity(d.driver_dir + "/" + d.driver_lib);
    key += "system";
#ifdef __ANDROID__
    char fp[PROP_VALUE_MAX] = {};
    __system_property_get("ro.build.fingerprint", fp);
    key += std::string(" ") + fp;
#endif
    // The vendor driver changes with system updates, which also change the fingerprint; its file is added in case a
    // driver update comes without one.
    for (const char* p : {"/vendor/lib64/hw/vulkan.adreno.so", "/vendor/lib64/egl/libvulkan_adreno.so"}) {
        if (::access(p, F_OK) == 0) key += " " + file_identity(p);
    }
    return key;
}

// --- Test process --------------------------------------------------------------------------------------------------
int g_pipe_wr = -1;  // the progress file, O_APPEND

void say(const char* s) {
    size_t n = std::strlen(s);
    while (n > 0) {
        const ssize_t w = ::write(g_pipe_wr, s, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        s += w;
        n -= static_cast<size_t>(w);
    }
}

[[noreturn]] void child_exit(const char* verdict) {
    say(verdict);
    say("\n");
    CYP_LOGI(kTag, "Ray tracing self-test process: %s", verdict);
    flush_log();  // _exit skips the logger's queue (logcat of ":rtselftest")
    ::_exit(0);
}

struct Accel {
    VkAllocatedBuffer buf{};
    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
    VkDeviceAddress addr = 0;
};

// Builds one structure in its own submission (VkContext::end_one_time_commands waits for the queue to go idle).
bool build_accel(VkContext& ctx, VkAccelerationStructureTypeKHR type, const VkAccelerationStructureGeometryKHR& geo,
                 uint32_t prims, Accel& out) {
    const VkDevice dev = ctx.device();
    VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bi.type = type;
    bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bi.geometryCount = 1;
    bi.pGeometries = &geo;
    VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &prims, &sz);
    if (sz.accelerationStructureSize == 0) return false;
    if (!ctx.create_buffer(sz.accelerationStructureSize,
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out.buf)) {
        return false;
    }
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = out.buf.buffer;
    ci.size = sz.accelerationStructureSize;
    ci.type = type;
    if (vkCreateAccelerationStructureKHR(dev, &ci, nullptr, &out.as) != VK_SUCCESS) return false;
    const VkDeviceSize align = ctx.accel_scratch_alignment();
    VkAllocatedBuffer scratch{};
    if (!ctx.create_buffer(sz.buildScratchSize + align,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, scratch) ||
        scratch.device_address == 0) {
        return false;
    }
    bi.dstAccelerationStructure = out.as;
    bi.scratchData.deviceAddress = (scratch.device_address + align - 1) / align * align;
    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = prims;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    VkCommandBuffer cmd = ctx.begin_one_time_commands();
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &bi, &ranges);
    ctx.end_one_time_commands(cmd);
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    ai.accelerationStructure = out.as;
    out.addr = vkGetAccelerationStructureDeviceAddressKHR(dev, &ai);
    return out.addr != 0;
}

[[noreturn]] void child_main(const VkDriverConfig& driver) {
    // A driver crash in here ends this process quietly (no tombstone, no crash count against the app); the game
    // sees the process gone and names the step it died in. The log of this process goes to logcat (":rtselftest").
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGABRT, SIGFPE, SIGTRAP, SIGSYS, SIGPIPE}) ::signal(sig, SIG_DFL);
    VkContext ctx;
    ctx.set_ray_query_requested(true, /*on_turnip=*/true);
    if (!ctx.init(nullptr, 0, 0, &driver)) child_exit("F device: VkContext::init failed");
    if (!driver.driver_lib.empty() && ctx.driver_label() == "system") {
        child_exit("X device: the custom driver did not load, the system driver answered");
    }
    if (!ctx.supports_ray_query()) child_exit("N the driver offers no usable VK_KHR_ray_query");
    const VkDevice dev = ctx.device();

    // Pipeline first: its compile belongs to the device step's budget.
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 2;
    dlci.pBindings = binds;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl) != VK_SUCCESS) child_exit("F set layout");
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) != VK_SUCCESS) child_exit("F pipeline layout");
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kRtSelftestSpv);
    smci.pCode = kRtSelftestSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) child_exit("F shader module");
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) {
        child_exit("F the ray query shader does not compile");
    }

    // Bottom level: a kGrid x kGrid grid of quads over [0,1]^2 at z = 0.
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const uint32_t nv = (kGrid + 1) * (kGrid + 1), ntri = 2 * kGrid * kGrid;
    VkAllocatedBuffer vb{}, ib{}, instb{}, outb{};
    if (!ctx.create_buffer(nv * 12, input, host, vb) || !vb.mapped || !vb.device_address ||
        !ctx.create_buffer(ntri * 12, input, host, ib) || !ib.mapped || !ib.device_address ||
        !ctx.create_buffer(kInstances * sizeof(VkAccelerationStructureInstanceKHR), input, host, instb) ||
        !instb.mapped || !instb.device_address ||
        !ctx.create_buffer(kRays * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, outb) || !outb.mapped) {
        child_exit("F buffers");
    }
    auto* v = static_cast<float*>(vb.mapped);
    for (uint32_t y = 0; y <= kGrid; ++y) {
        for (uint32_t x = 0; x <= kGrid; ++x) {
            float* p = v + 3 * (y * (kGrid + 1) + x);
            p[0] = static_cast<float>(x) / kGrid;
            p[1] = static_cast<float>(y) / kGrid;
            p[2] = 0.0f;
        }
    }
    auto* idx = static_cast<uint32_t*>(ib.mapped);
    for (uint32_t y = 0, k = 0; y < kGrid; ++y) {
        for (uint32_t x = 0; x < kGrid; ++x) {
            const uint32_t a = y * (kGrid + 1) + x, b = a + 1, c = a + kGrid + 1, d = c + 1;
            const uint32_t q[6] = {a, b, d, a, d, c};
            for (uint32_t e : q) idx[k++] = e;
        }
    }
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geo.geometry.triangles = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    geo.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    geo.geometry.triangles.vertexData.deviceAddress = vb.device_address;
    geo.geometry.triangles.vertexStride = 12;
    geo.geometry.triangles.maxVertex = nv - 1;
    geo.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
    geo.geometry.triangles.indexData.deviceAddress = ib.device_address;
    say("B");
    Accel blas;
    if (!build_accel(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geo, ntri, blas)) {
        child_exit("F bottom-level structure: creation failed");
    }

    // Top level: instance i at x + 4 i, custom index i.
    auto* inst = static_cast<VkAccelerationStructureInstanceKHR*>(instb.mapped);
    for (uint32_t i = 0; i < kInstances; ++i) {
        VkAccelerationStructureInstanceKHR& in = inst[i];
        std::memset(&in, 0, sizeof(in));
        in.transform.matrix[0][0] = in.transform.matrix[1][1] = in.transform.matrix[2][2] = 1.0f;
        in.transform.matrix[0][3] = 4.0f * static_cast<float>(i);
        in.instanceCustomIndex = i;
        in.mask = 0xFF;
        in.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        in.accelerationStructureReference = blas.addr;
    }
    VkAccelerationStructureGeometryKHR tgeo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tgeo.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    tgeo.geometry.instances.data.deviceAddress = instb.device_address;
    say("T");
    Accel tlas;
    if (!build_accel(ctx, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tgeo, kInstances, tlas)) {
        child_exit("F top-level structure: creation failed");
    }

    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) != VK_SUCCESS) child_exit("F descriptor pool");
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(dev, &dsai, &set) != VK_SUCCESS) child_exit("F descriptor set");
    VkWriteDescriptorSetAccelerationStructureKHR was{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    was.accelerationStructureCount = 1;
    was.pAccelerationStructures = &tlas.as;
    VkDescriptorBufferInfo obi{outb.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].pNext = &was;
    w[0].dstSet = w[1].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &obi;
    vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    std::memset(outb.mapped, 0, kRays * 4);

    say("Q");
    VkCommandBuffer cmd = ctx.begin_one_time_commands();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    const uint32_t pc[4] = {kRays, kInstances, 0, 0};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, (kRays + 63) / 64, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    ctx.end_one_time_commands(cmd);

    const auto* res = static_cast<const uint32_t*>(outb.mapped);
    uint32_t right = 0, wrong = 0, miss = 0, none = 0;
    for (uint32_t r = 0; r < kRays; ++r) {
        right += res[r] == 1u;
        wrong += res[r] == 2u;
        miss += res[r] == 3u;
        none += res[r] == 0u;
    }
    char verdict[160];
    std::snprintf(verdict, sizeof(verdict), "%c %u of %u rays hit their instance (%u wrong hits, %u misses, %u not "
                  "written)", right == kRays ? 'P' : 'F', right, kRays, wrong, miss, none);
    child_exit(verdict);
}

int64_t now_ms() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}

}  // namespace

[[noreturn]] void run_rt_selftest_child(const VkDriverConfig& driver, const std::string& progress_file) {
    g_pipe_wr = ::open(progress_file.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
    if (g_pipe_wr < 0) ::_exit(1);  // the game names it: the process ended before it said who it is
    char pid_line[32];
    std::snprintf(pid_line, sizeof(pid_line), "%d\n", static_cast<int>(::getpid()));
    say(pid_line);
    child_main(driver);
}

RtSelftestResult run_rt_selftest(const VkDriverConfig& driver, const std::string& cache_file,
                                 const RtSelftestSpawnFn& spawn) {
    RtSelftestResult out;
    const std::string key = driver_key(driver);
    {
        std::ifstream in(cache_file);
        std::string line;
        while (std::getline(in, line)) {
            const size_t t1 = line.find('\t');
            const size_t t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
            if (t2 == std::string::npos || line.compare(0, t1, key) != 0 || t1 != key.size()) continue;
            out.usable = line.compare(t1 + 1, t2 - t1 - 1, "pass") == 0;
            out.from_cache = out.conclusive = true;
            out.detail = line.substr(t2 + 1);
        }
        if (out.from_cache) return out;
    }

    if (!spawn) {
        out.detail = "no way to start a test process in this build";
        CYP_LOGI(kTag, "Ray tracing self-test (%s): FAIL - %s (inconclusive)", key.c_str(), out.detail.c_str());
        return out;
    }
    // The test process appends to this file; the game reads it as it grows.
    const std::string progress = cache_file + ".progress";
    const int fd = ::open(progress.c_str(), O_RDONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        out.detail = "progress file " + progress + ": " + std::strerror(errno);
        CYP_LOGI(kTag, "Ray tracing self-test (%s): FAIL - %s (inconclusive)", key.c_str(), out.detail.c_str());
        return out;
    }
    const int64_t t0 = now_ms();
    if (!spawn(driver.driver_dir, driver.driver_lib, progress)) {
        ::close(fd);
        ::unlink(progress.c_str());
        out.detail = "the test process could not be started";
        CYP_LOGI(kTag, "Ray tracing self-test (%s): FAIL - %s (inconclusive)", key.c_str(), out.detail.c_str());
        return out;
    }

    // Follow the steps; the current one has kSteps[step].budget_ms from its start (the first one from the request
    // to start the process). The process is not our child: it is watched by its pid (same app, same uid).
    size_t step = 0;
    int64_t step_start = t0;
    pid_t pid = 0;
    std::string head;  // "<pid>" until its newline
    std::string text;  // the verdict line after the step bytes
    bool done = false, timed_out = false, ended = false;
    while (!done) {
        char buf[256];
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n > 0) {
            for (ssize_t i = 0; i < n && !done; ++i) {
                const char c = buf[i];
                if (pid == 0) {
                    if (c != '\n') {
                        head += c;
                    } else {
                        pid = static_cast<pid_t>(std::atoi(head.c_str()));
                        if (pid <= 0) pid = -1;  // garbage: no process to watch, the deadline still applies
                    }
                    continue;
                }
                if (!text.empty() || (c != 'B' && c != 'T' && c != 'Q')) {
                    if (c == '\n') {
                        done = true;
                        break;
                    }
                    text += c;
                    continue;
                }
                while (step + 1 < std::size(kSteps) && kSteps[step].code != c) ++step;
                step_start = now_ms();
            }
            continue;
        }
        if (ended) break;  // gone, and everything it wrote before that has been read
        if (pid > 0 && ::kill(pid, 0) != 0 && errno == ESRCH) {
            ended = true;  // one more read for bytes written right before the end
            continue;
        }
        if (now_ms() - step_start >= kSteps[step].budget_ms) {
            timed_out = true;
            break;
        }
        ::usleep(10 * 1000);
    }
    if (timed_out && pid > 0) ::kill(pid, SIGKILL);
    ::close(fd);
    ::unlink(progress.c_str());
    const int64_t took = now_ms() - t0;

    char b[256];
    if (timed_out && pid == 0) {
        std::snprintf(b, sizeof(b), "the test process did not start within %d ms", kSteps[0].budget_ms);
        out.detail = b;
    } else if (timed_out) {
        std::snprintf(b, sizeof(b), "%s did not finish within %d ms (test process stopped)", kSteps[step].what,
                      kSteps[step].budget_ms);
        out.detail = b;
        out.conclusive = step > 0;  // a stuck driver load / instance says nothing about ray tracing
    } else if (!done) {
        std::snprintf(b, sizeof(b), "the test process ended during %s (its crash, if any, is in logcat)",
                      kSteps[step].what);
        out.detail = b;
        out.conclusive = step > 0;
    } else {
        const char kind = text.empty() ? 'F' : text[0];
        out.detail = text.size() > 2 ? text.substr(2) : text;
        out.usable = kind == 'P';
        out.conclusive = kind != 'X';  // X: the requested driver did not load, nothing was tested
    }
    std::snprintf(b, sizeof(b), " [%lld ms]", static_cast<long long>(took));
    out.detail += b;
    if (out.conclusive) {
        std::ofstream o(cache_file, std::ios::app);
        o << key << '\t' << (out.usable ? "pass" : "fail") << '\t' << out.detail << '\n';
    }
    CYP_LOGI(kTag, "Ray tracing self-test (%s): %s - %s%s", key.c_str(), out.usable ? "PASS" : "FAIL",
             out.detail.c_str(), out.conclusive ? "" : " (inconclusive, tested again next run)");
    return out;
}

}  // namespace cyport::gfx::vk
