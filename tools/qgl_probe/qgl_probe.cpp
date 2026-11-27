// qgl_probe: compiles translated SPIR-V with the phone's Vulkan driver outside the game.
//
// Why: Qualcomm's proprietary driver crashes inside its shader compiler (libllvm-qgl.so) on some of the SPIR-V the
// translator produces, and inside the app such a crash costs a full start per attempt. This runs from `adb shell`
// in a fraction of a second, so a shader can be cut down (by hand or with spirv-reduce) until the construct that
// breaks the compiler is left.
//
// Build and run: py -3 tools/qgl_probe/run_probe.py ...   (see that script)
//   qgl_probe info
//   qgl_probe gfx  <vs.spv> <fs.spv> [colors=37,37] [depth=130]
//   qgl_probe comp <cs.spv>
// Exit code: 0 = pipeline created, 2 = Vulkan returned an error, 139 (SIGSEGV) etc. = the driver crashed.
//
// The pipeline layout mirrors metal_runtime.cpp's shared bindless layout (8 bindings, 168 bytes of push constants):
// the shaders reference those bindings, and a different layout would be a different compile.
#include <vulkan/vulkan.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

void say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);  // the next call may crash: everything said so far must be out
}

std::vector<uint32_t> read_spv(const char* path) {
    std::vector<uint32_t> w;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        say("cannot open %s", path);
        std::exit(3);
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    w.resize(static_cast<size_t>(n) / 4);
    if (std::fread(w.data(), 4, w.size(), f) != w.size() || w.empty() || w[0] != 0x07230203u) {
        say("%s is not a SPIR-V binary", path);
        std::exit(3);
    }
    std::fclose(f);
    return w;
}

struct StageInput {
    uint32_t location;
    VkFormat format;
};

// Input variables with a Location: one vertex attribute each, typed like the variable.
std::vector<StageInput> vertex_inputs(const std::vector<uint32_t>& spv) {
    std::map<uint32_t, uint32_t> location, ptr_to, vec_of, vec_n, int_signed;
    std::map<uint32_t, bool> is_float;
    std::vector<std::pair<uint32_t, uint32_t>> inputs;  // variable id, pointer type
    for (size_t i = 5; i < spv.size();) {
        const uint32_t op = spv[i] & 0xFFFF, len = spv[i] >> 16;
        if (len == 0) break;
        const uint32_t* a = &spv[i + 1];
        if (op == 71 && len >= 4 && a[1] == 30) location[a[0]] = a[2];  // OpDecorate Location
        if (op == 22) is_float[a[0]] = true;                           // OpTypeFloat
        if (op == 21) int_signed[a[0]] = a[2];                         // OpTypeInt
        if (op == 23) { vec_of[a[0]] = a[1]; vec_n[a[0]] = a[2]; }     // OpTypeVector
        if (op == 32) ptr_to[a[0]] = a[2];                             // OpTypePointer
        if (op == 59 && a[2] == 1) inputs.emplace_back(a[1], a[0]);    // OpVariable, Input
        i += len;
    }
    std::vector<StageInput> out;
    for (const auto& [var, ptr] : inputs) {
        const auto loc = location.find(var);
        if (loc == location.end()) continue;  // a built-in
        uint32_t t = ptr_to[ptr], n = 1;
        if (vec_of.count(t)) { n = vec_n[t]; t = vec_of[t]; }
        static const VkFormat f[4] = {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
                                      VK_FORMAT_R32G32B32A32_SFLOAT};
        static const VkFormat u[4] = {VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32_UINT,
                                      VK_FORMAT_R32G32B32A32_UINT};
        static const VkFormat s[4] = {VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32_SINT,
                                      VK_FORMAT_R32G32B32A32_SINT};
        n = n < 1 ? 1 : (n > 4 ? 4 : n);
        out.push_back({loc->second, is_float.count(t) ? f[n - 1] : (int_signed[t] ? s[n - 1] : u[n - 1])});
    }
    return out;
}

std::vector<uint32_t> parse_list(const char* s) {
    std::vector<uint32_t> v;
    while (s && *s) {
        v.push_back(static_cast<uint32_t>(std::strtoul(s, const_cast<char**>(&s), 10)));
        if (*s == ',') ++s;
    }
    return v;
}

#define CHECK(call)                                        \
    do {                                                   \
        const VkResult r_ = (call);                        \
        if (r_ != VK_SUCCESS) {                            \
            say("FAILED: %s -> VkResult %d", #call, r_);   \
            std::exit(2);                                  \
        }                                                  \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        say("usage: qgl_probe info | gfx <vs.spv> <fs.spv> [colors=37,37] [depth=130] | comp <cs.spv>");
        return 3;
    }
    const std::string mode = argv[1];

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    vkEnumeratePhysicalDevices(inst, &n, &pd);
    if (pd == VK_NULL_HANDLE) {
        say("no physical device");
        return 2;
    }
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    drv.pNext = &sg;
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &drv;
    vkGetPhysicalDeviceProperties2(pd, &props);
    // Stages: 0x1 vertex, 0x10 fragment, 0x20 compute. Operations: 0x1 basic, 0x2 vote, 0x4 arithmetic, 0x8 ballot,
    // 0x10 shuffle, 0x20 shuffle relative, 0x40 clustered, 0x80 quad.
    say("subgroups: size %u, stages 0x%x, operations 0x%x, quad ops in all stages %u", sg.subgroupSize,
        sg.supportedStages, sg.supportedOperations, sg.quadOperationsInAllStages);
    say("device: %s, api %u.%u.%u, driver '%s' %s", props.properties.deviceName,
        VK_API_VERSION_MAJOR(props.properties.apiVersion), VK_API_VERSION_MINOR(props.properties.apiVersion),
        VK_API_VERSION_PATCH(props.properties.apiVersion), drv.driverName, drv.driverInfo);

    // Every feature the driver has, as the runtime's shaders need a good part of them (64-bit integers, buffer
    // device addresses, descriptor indexing, scalar layout, ...).
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.pNext = &f13;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    say("features: int64=%u bda=%u descIndexing=%u runtimeArray=%u scalarLayout=%u vulkanMemoryModel=%u "
        "maxPush=%u", f2.features.shaderInt64, f12.bufferDeviceAddress, f12.descriptorIndexing,
        f12.runtimeDescriptorArray, f12.scalarBlockLayout, f12.vulkanMemoryModel,
        props.properties.limits.maxPushConstantsSize);
    if (mode == "info") return 0;

    // VK_KHR_shader_maximal_reconvergence (newer than the NDK's headers): a feature struct with one VkBool32.
    struct MaxReconvFeatures {
        VkStructureType sType;
        void* pNext;
        VkBool32 shaderMaximalReconvergence;
    } mrf{static_cast<VkStructureType>(1000434000), nullptr, VK_TRUE};
    const char* dev_exts[1] = {"VK_KHR_shader_maximal_reconvergence"};
    bool has_mr = false;
    {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
        for (const auto& e : ep) has_mr |= std::strcmp(e.extensionName, dev_exts[0]) == 0;
    }
    if (has_mr) f13.pNext = &mrf;
    say("maximal reconvergence extension: %s", has_mr ? "enabled" : "not available");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = has_mr ? 1 : 0;
    dci.ppEnabledExtensionNames = dev_exts;
    VkDevice dev = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));

    // The shared bindless layout of metal_runtime.cpp.
    constexpr uint32_t kSlots = 65536, kSamplers = 1024;  // kMaxBindlessTextures, kMaxBindlessSamplers
    const VkDescriptorType types[8] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
                                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                       VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER};
    VkDescriptorSetLayoutBinding b[8]{};
    VkDescriptorBindingFlags bf[8];
    for (uint32_t i = 0; i < 8; ++i) {
        b[i].binding = i;
        b[i].descriptorType = types[i];
        b[i].descriptorCount = types[i] == VK_DESCRIPTOR_TYPE_SAMPLER ? kSamplers : kSlots;
        b[i].stageFlags = VK_SHADER_STAGE_ALL;
        bf[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bfci.bindingCount = 8;
    bfci.pBindingFlags = bf;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.pNext = &bfci;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dslci.bindingCount = 8;
    dslci.pBindings = b;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_ALL, 0, 168};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout));

    auto module_of = [&](const char* path) {
        const std::vector<uint32_t> spv = read_spv(path);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule m = VK_NULL_HANDLE;
        say("module %s (%zu words)...", path, spv.size());
        CHECK(vkCreateShaderModule(dev, &smci, nullptr, &m));
        return m;
    };

    if (mode == "comp" && argc >= 3) {
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module_of(argv[2]);
        cpci.stage.pName = "main";
        cpci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        say("vkCreateComputePipelines...");
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
        say("OK");
        return 0;
    }
    if ((mode == "selftest" || mode == "sgtest" || mode == "wftest") && argc >= 3) {
        // Runs selftest.comp three times in one command buffer with different push constants and compares what the
        // GPU saw and computed with the same values computed here.
        uint32_t qfi = 0;
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpi.queueFamilyIndex = qfi;
        VkCommandPool pool = VK_NULL_HANDLE;
        CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &pool));
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        struct Buf {
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            void* map = nullptr;
            uint64_t bda = 0;
        };
        auto make = [&](VkDeviceSize size) {
            Buf r;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            CHECK(vkCreateBuffer(dev, &bci, nullptr, &r.buf));
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev, r.buf, &req);
            uint32_t type = UINT32_MAX;
            const VkMemoryPropertyFlags want =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
                    type = i;
                    break;
                }
            }
            VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.pNext = &fi;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = type;
            CHECK(vkAllocateMemory(dev, &mai, nullptr, &r.mem));
            CHECK(vkBindBufferMemory(dev, r.buf, r.mem, 0));
            CHECK(vkMapMemory(dev, r.mem, 0, VK_WHOLE_SIZE, 0, &r.map));
            std::memset(r.map, 0, size);
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            ai.buffer = r.buf;
            r.bda = vkGetBufferDeviceAddress(dev, &ai);
            return r;
        };
        Buf out = make(8192), table = make(64), data = make(4096), sink = make(64), nullb = make(1 << 20);
        auto* tbl = static_cast<uint64_t*>(table.map);
        auto* dat = static_cast<uint32_t*>(data.map);
        for (uint32_t i = 0; i < 1024; ++i) dat[i] = 0xD0000000u + i;
        tbl[0] = 0x1111111111111111ull;
        tbl[1] = data.bda;
        static_cast<uint32_t*>(nullb.map)[5] = 0xAB5EC0DEu;  // what a redirected load at offset 20 must read
        say("addresses: out %#llx table %#llx data %#llx sink %#llx null %#llx",
            (unsigned long long)out.bda, (unsigned long long)table.bda, (unsigned long long)data.bda,
            (unsigned long long)sink.bda, (unsigned long long)nullb.bda);

        VkDescriptorSetLayoutBinding sb{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 1;
        sl.pBindings = &sb;
        VkDescriptorSetLayout tsl = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorSetLayout(dev, &sl, nullptr, &tsl));
        VkPipelineLayoutCreateInfo tpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        tpl.setLayoutCount = 1;
        tpl.pSetLayouts = &tsl;
        tpl.pushConstantRangeCount = 1;
        tpl.pPushConstantRanges = &pcr;  // 168 bytes, VK_SHADER_STAGE_ALL, as in the runtime
        VkPipelineLayout tlayout = VK_NULL_HANDLE;
        CHECK(vkCreatePipelineLayout(dev, &tpl, nullptr, &tlayout));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &tsl;
        VkDescriptorSet dset = VK_NULL_HANDLE;
        CHECK(vkAllocateDescriptorSets(dev, &dai, &dset));
        VkDescriptorBufferInfo dbi{out.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr.dstSet = dset;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module_of(argv[2]);
        cpci.stage.pName = "main";
        cpci.layout = tlayout;
        VkPipeline pipe = VK_NULL_HANDLE;
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(cmd, &bi));
        if (mode == "sgtest" || mode == "wftest") {
            // One 4x4x4 workgroup; every thread reports its subgroup and what the subgroup operations gave it.
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tlayout, 0, 1, &dset, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
            CHECK(vkEndCommandBuffer(cmd));
            VkQueue q = VK_NULL_HANDLE;
            vkGetDeviceQueue(dev, qfi, 0, &q);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
            CHECK(vkQueueWaitIdle(q));
            const auto* w = static_cast<const uint32_t*>(out.map);
            if (mode == "wftest" && argc >= 4 && std::strcmp(argv[3], "raw") == 0) {
                for (uint32_t li : {0u, 16u, 31u, 32u, 40u, 47u, 48u, 63u}) {
                    const uint32_t* t = w + li * 16;
                    say("thread %2u (key %u): %s, %u iteration(s), ballot %08x%08x", li, t[3],
                        t[15] == 0xD0D0u ? "ran" : "DID NOT RUN", t[0], t[2], t[1]);
                }
                return 0;
            }
            if (mode == "wftest") {
                // Per group of 16 threads: iterations until the group left the loop and the ballot it saw then.
                int wrong = 0;
                for (uint32_t li = 0; li < 64; ++li) {
                    const uint32_t* t = w + li * 16;
                    const uint32_t key = li / 16;
                    const uint64_t want = ~0ull << (16 * key);
                    const uint64_t got = (static_cast<uint64_t>(t[2]) << 32) | t[1];
                    const bool ok = t[15] == 0xD0D0u && t[0] == key + 1 && got == want;
                    if (!ok) ++wrong;
                    if (li % 16 == 0 || !ok) {
                        say("thread %2u (group %u): %u iteration(s), ballot %016llx%s", li, key, t[0],
                            (unsigned long long)got, ok ? "" : "  <-- WRONG");
                        if (!ok && wrong > 6) break;
                    }
                }
                say(wrong ? "waterfall loop: WRONG for %d thread(s)" : "waterfall loop: correct (%d wrong)", wrong);
                return wrong ? 4 : 0;
            }
            say("thread: size lane nsub sgid | ballot.x ballot.y | bfirst-1000 b(0)-2000 firstLane shuffle-3000 "
                "b(first)-4000 b(32)-5000 | or add");
            for (uint32_t li = 0; li < 64; ++li) {
                const uint32_t* t = w + li * 16;
                if (t[15] != 0xD0D0u) {
                    say("%2u: did not run", li);
                    continue;
                }
                say("%2u: %3u %3u %2u %2u | %08x %08x | %3d %3d %3u %3d %3d %3d | %08x %u", li, t[0], t[1], t[2], t[3],
                    t[4], t[5], (int)t[6] - 1000, (int)t[7] - 2000, t[8], (int)t[9] - 3000, (int)t[12] - 4000,
                    (int)t[13] - 5000, t[10], t[11]);
            }
            return 0;
        }
        uint64_t pcs[3][21];
        for (uint32_t k = 0; k < 3; ++k) {
            for (uint32_t i = 0; i < 21; ++i) pcs[k][i] = 0xA000000000000000ull + (uint64_t(k) << 32) + i * 0x101u;
            pcs[k][3] = 0x0000004012345678ull + k;      // split / guard test value (a valid address shape)
            pcs[k][4] = table.bda;
            pcs[k][5] = 0x00000040FFFFFFF0ull + k;      // add with carry into the high word
            pcs[k][6] = 0x20 + k;
            pcs[k][7] = 7 + k * 100;                    // element index
            pcs[k][8] = sink.bda;
            pcs[k][9] = k;
            pcs[k][10] = nullb.bda;
            pcs[k][11] = k == 1 ? data.bda : (k == 0 ? 0x14ull : 0x492492490014ull);  // nil, valid, wild
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdPushConstants(cmd, tlayout, VK_SHADER_STAGE_ALL, 0, 168, pcs[k]);
            if (k == 0) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tlayout, 0, 1, &dset, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
        }
        CHECK(vkEndCommandBuffer(cmd));
        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, qfi, 0, &q);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        say("submit...");
        CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        CHECK(vkQueueWaitIdle(q));

        const auto* v = static_cast<const uint64_t*>(out.map);
        int bad = 0;
        auto expect = [&](uint32_t k, uint32_t slot, uint64_t want, const char* what) {
            const uint64_t got = v[k * 64 + slot];
            if (got != want) {
                ++bad;
                say("  MISMATCH dispatch %u, %s: got %#llx, expected %#llx", k, what, (unsigned long long)got,
                    (unsigned long long)want);
            }
        };
        for (uint32_t k = 0; k < 3; ++k) {
            char name[48];
            for (uint32_t i = 0; i < 21; ++i) {
                std::snprintf(name, sizeof(name), "push constant member %u (offset %u)", i, i * 8);
                expect(k, i, pcs[k][i], name);
            }
            const uint64_t m3 = pcs[k][3];
            expect(k, 21, m3 & 0xFFFFFFFFu, "low word of u64 (bitcast)");
            expect(k, 22, m3 >> 32, "high word of u64 (bitcast)");
            expect(k, 23, m3 + 1, "u64 rebuilt from two words");
            expect(k, 24, 1, "guard condition for a valid address");
            expect(k, 25, data.bda, "address loaded from memory");
            expect(k, 26, dat[0], "load through that address");
            expect(k, 27, dat[3], "load at +12");
            expect(k, 28, pcs[k][5] + pcs[k][6], "u64 add with carry");
            expect(k, 29, pcs[k][5] * 24, "u64 multiply");
            expect(k, 30, pcs[k][5] << 3, "u64 shift left");
            expect(k, 31, dat[7 + k * 100], "indexed load (address + index * 4)");
            const uint64_t g = pcs[k][11];
            const bool ok = g >= 0x80000 && g < (1ull << 40);
            expect(k, 32, ok ? g : nullb.bda + (g & 0x7FFFF), "guarded address");
            expect(k, 33, ok ? dat[0] : 0xAB5EC0DEu, "load through the guarded address");
            expect(k, 34, m3 & 0xFFFFFFFFu, "low word by convert");
            expect(k, 35, m3 >> 32, "high word by shift + convert");
            expect(k, 36, m3 + 1, "u64 rebuilt by shift + or");
            const uint64_t sum = pcs[k][5] + pcs[k][6];
            expect(k, 37, sum & 0xFFFFFFFFu, "low word of a computed u64 (bitcast)");
            expect(k, 38, sum >> 32, "high word of a computed u64 (bitcast)");
            expect(k, 39, m3, "u64 from two converted words (bitcast join)");
            expect(k, 40, data.bda & 0xFFFFFFFFu, "low word of a u64 loaded from memory (bitcast)");
            if (static_cast<const uint32_t*>(sink.map)[k] != 0xC0FFEEu + k) {
                ++bad;
                say("  MISMATCH dispatch %u, store through an address: got %#x", k,
                    static_cast<const uint32_t*>(sink.map)[k]);
            }
        }
        say(bad ? "selftest: %d mismatch(es)" : "selftest: all checks passed (%d mismatches)", bad);
        return bad ? 4 : 0;
    }
    if (mode != "gfx" || argc < 4) {
        say("bad arguments");
        return 3;
    }

    std::vector<uint32_t> colors = {VK_FORMAT_R8G8B8A8_UNORM};
    uint32_t depth = VK_FORMAT_D32_SFLOAT_S8_UINT;
    for (int i = 4; i < argc; ++i) {
        if (std::strncmp(argv[i], "colors=", 7) == 0) colors = parse_list(argv[i] + 7);
        if (std::strncmp(argv[i], "depth=", 6) == 0) depth = static_cast<uint32_t>(std::atoi(argv[i] + 6));
    }

    std::vector<VkAttachmentDescription> atts;
    std::vector<VkAttachmentReference> refs;
    for (uint32_t c : colors) {
        VkAttachmentDescription a{};
        a.format = static_cast<VkFormat>(c);
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        refs.push_back({static_cast<uint32_t>(atts.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
        atts.push_back(a);
    }
    VkAttachmentReference dref{static_cast<uint32_t>(atts.size()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    if (depth != 0) {
        VkAttachmentDescription a{};
        a.format = static_cast<VkFormat>(depth);
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        atts.push_back(a);
    }
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = static_cast<uint32_t>(refs.size());
    sub.pColorAttachments = refs.data();
    sub.pDepthStencilAttachment = depth != 0 ? &dref : nullptr;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = static_cast<uint32_t>(atts.size());
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    CHECK(vkCreateRenderPass(dev, &rpci, nullptr, &rp));

    const std::vector<uint32_t> vs_words = read_spv(argv[2]);
    const std::vector<StageInput> ins = vertex_inputs(vs_words);
    std::vector<VkVertexInputAttributeDescription> attrs;
    for (const StageInput& in : ins) attrs.push_back({in.location, 0, in.format, 0});
    VkVertexInputBindingDescription bind{0, 64, VK_VERTEX_INPUT_RATE_VERTEX};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = attrs.empty() ? 0 : 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
    vi.pVertexAttributeDescriptions = attrs.data();
    say("vertex inputs: %zu, colors: %zu, depth format %u", attrs.size(), colors.size(), depth);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = module_of(argv[2]);
    stages[0].pName = "main";
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = module_of(argv[3]);
    stages[1].pName = "main";

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = depth != 0;
    ds.depthWriteEnable = depth != 0;
    ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
    std::vector<VkPipelineColorBlendAttachmentState> cba(colors.size());
    for (auto& c : cba) c.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = static_cast<uint32_t>(cba.size());
    cb.pAttachments = cba.data();
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;

    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = layout;
    gp.renderPass = rp;
    VkPipeline p = VK_NULL_HANDLE;
    say("vkCreateGraphicsPipelines...");
    CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, &p));
    say("OK");
    return 0;
}
