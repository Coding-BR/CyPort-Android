// qgl_probe: compiles translated SPIR-V with the phone's Vulkan driver outside the game.
//
// Why: Qualcomm's proprietary driver crashes inside its shader compiler (libllvm-qgl.so) on some of the SPIR-V the
// translator produces, and inside the app such a crash costs a full start per attempt. This runs from `adb shell`
// in a fraction of a second, so a shader can be cut down (by hand or with spirv-reduce) until the construct that
// breaks the compiler is left.
//
// It also measures what the driver's compiler made of a shader (docs/runtime-audit.md, phase 4: "нужен замер
// инструкций"): with VK_KHR_pipeline_executable_properties every pipeline is created with statistics capture and
// one STATS line per executable is printed (Turnip: instruction count, registers, waves, sync bits, preamble size;
// Qualcomm: what its driver reports). tools/qgl_probe/shader_stats.py runs it over corpus directories and compares.
//
// Build and run: py -3 tools/qgl_probe/run_probe.py ...   (see that script)
//   qgl_probe [driver=<driver.so>] [ir=<dir>] info
//   qgl_probe [driver=...] [ir=...] gfx  <vs.spv> <fs.spv> [colors=37,37] [depth=130]
//   qgl_probe [driver=...] [ir=...] comp <cs.spv> [<cs.spv> ...]
//   qgl_probe [driver=...] [ir=...] fs   <fs.spv> [<fs.spv> ...] [depth=130]
// driver=  a driver package's .so (Turnip) opened without the loader, as the runtime's custom driver hook does;
//          default: the system driver through libvulkan.so.
// ir=      also write the driver's internal representations (Turnip: NIR and ir3 disassembly) to <dir>.
// fs       a fragment shader alone: the vertex shader is generated (vec4 attribute -> output per FS input, so the
//          driver cannot fold the varyings into constants), color attachments follow the FS outputs (float ->
//          R16G16B16A16_SFLOAT, uint -> R32G32B32A32_UINT, Index 1 -> dual-source blending on attachment 0).
// With several files every one is compiled in turn: "BEGIN <file>" before it (a driver crash names the culprit),
// then "OK <file>" or "FAILED <file> VkResult n" and its STATS lines.
// Exit code: 0 = pipeline(s) created, 2 = Vulkan returned an error, 139 (SIGSEGV) etc. = the driver crashed.
//
// The pipeline layout mirrors metal_runtime.cpp's shared bindless layout (8 bindings, 168 bytes of push constants):
// the shaders reference those bindings, and a different layout would be a different compile.
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// The probe is not linked against libvulkan: with driver=<path> there is no loader at all (as in rt_probe.cpp).
#define INSTANCE_FUNCS(X)                                                                                    \
    X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties2) X(GetPhysicalDeviceFeatures2)                \
    X(GetPhysicalDeviceMemoryProperties) X(EnumerateDeviceExtensionProperties) X(CreateDevice)               \
    X(GetDeviceProcAddr)
#define DEVICE_FUNCS(X)                                                                                      \
    X(GetDeviceQueue) X(CreateCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer)                   \
    X(EndCommandBuffer) X(QueueSubmit) X(QueueWaitIdle) X(CreateBuffer) X(GetBufferMemoryRequirements)       \
    X(AllocateMemory) X(BindBufferMemory) X(MapMemory) X(GetBufferDeviceAddress) X(CreateShaderModule)       \
    X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(CreatePipelineLayout) X(CreateComputePipelines)    \
    X(CreateGraphicsPipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(AllocateDescriptorSets)          \
    X(UpdateDescriptorSets) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch)   \
    X(CreateRenderPass) X(DestroyRenderPass) X(CmdDispatchIndirect) X(ResetCommandPool) X(CmdPipelineBarrier)   \
    X(CreateQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults) X(ResetCommandBuffer)
// VK_KHR_pipeline_executable_properties: null when the driver lacks it (no STATS lines then).
#define STATS_FUNCS(X)                                                                                       \
    X(GetPipelineExecutablePropertiesKHR) X(GetPipelineExecutableStatisticsKHR)                              \
    X(GetPipelineExecutableInternalRepresentationsKHR)
#define X(n) PFN_vk##n vk##n = nullptr;
INSTANCE_FUNCS(X)
DEVICE_FUNCS(X)
STATS_FUNCS(X)
#undef X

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

// The parts of Android's hardware/hardware.h and hardware/hwvulkan.h needed to open a driver without the loader
// (LP64 layouts, as in rt_probe.cpp). A driver .so exports one symbol, the module "HMI"; its "vk0" device carries the
// entry points.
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

// vkGetInstanceProcAddr and vkCreateInstance of the system loader or of a driver file. False with a message.
bool open_driver(const std::string& driver, PFN_vkGetInstanceProcAddr& gipa, PFN_vkCreateInstance& create) {
    if (driver.empty()) {
        void* so = dlopen("libvulkan.so", RTLD_NOW);
        gipa = so ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(so, "vkGetInstanceProcAddr")) : nullptr;
        if (!gipa) {
            say("cannot load libvulkan.so: %s", dlerror());
            return false;
        }
        create = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    } else {
        void* so = dlopen(driver.c_str(), RTLD_NOW);
        const HwModule* mod = so ? static_cast<const HwModule*>(dlsym(so, "HMI")) : nullptr;
        if (!mod) {
            say("cannot load %s as a driver: %s", driver.c_str(), dlerror());
            return false;
        }
        if (mod->tag != 0x48574d54u || !mod->id || std::strcmp(mod->id, "vulkan") != 0 || !mod->methods) {
            say("%s: HMI is not a Vulkan HAL module (tag 0x%x)", driver.c_str(), mod->tag);
            return false;
        }
        void* dev = nullptr;
        const int rc = mod->methods->open(mod, "vk0", &dev);
        const HwVulkanDevice* hd = static_cast<const HwVulkanDevice*>(dev);
        if (rc != 0 || !hd || hd->tag != 0x48574454u) {
            say("%s: opening the HAL device failed (%d)", driver.c_str(), rc);
            return false;
        }
        gipa = hd->get_instance_proc_addr;
        create = hd->create_instance;
    }
    if (!gipa || !create) {
        say("the driver gave no vkCreateInstance");
        return false;
    }
    return true;
}

// The file name without directories: labels of STATS lines and ir= files.
std::string base_name(const char* path) {
    const char* s = std::strrchr(path, '/');
    return s ? s + 1 : path;
}

// One line per executable of the pipeline: "STATS\t<label>\t<executable>\t<name>=<value>\t...". With ir_dir, the
// driver's internal representations go to <ir_dir>/<label>.<executable index>.<name>.txt.
void print_stats(VkDevice dev, VkPipeline p, const std::string& label, const std::string& ir_dir) {
    if (!vkGetPipelineExecutablePropertiesKHR || !vkGetPipelineExecutableStatisticsKHR) return;
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = p;
    uint32_t ne = 0;
    if (vkGetPipelineExecutablePropertiesKHR(dev, &pi, &ne, nullptr) != VK_SUCCESS) return;
    std::vector<VkPipelineExecutablePropertiesKHR> ep(ne, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    vkGetPipelineExecutablePropertiesKHR(dev, &pi, &ne, ep.data());
    for (uint32_t e = 0; e < ne; ++e) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = p;
        ei.executableIndex = e;
        uint32_t ns = 0;
        vkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> st(ns, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        vkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, st.data());
        std::string line = "STATS\t" + label + "\t" + ep[e].name + " (subgroup " +
                           std::to_string(ep[e].subgroupSize) + ")";
        for (const auto& s : st) {
            char v[64];
            switch (s.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                    std::snprintf(v, sizeof(v), "%u", s.value.b32);
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                    std::snprintf(v, sizeof(v), "%lld", static_cast<long long>(s.value.i64));
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                    std::snprintf(v, sizeof(v), "%llu", static_cast<unsigned long long>(s.value.u64));
                    break;
                default:
                    std::snprintf(v, sizeof(v), "%g", s.value.f64);
                    break;
            }
            line += std::string("\t") + s.name + "=" + v;
        }
        say("%s", line.c_str());
        if (ir_dir.empty() || !vkGetPipelineExecutableInternalRepresentationsKHR) continue;
        uint32_t nr = 0;
        vkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, nullptr);
        std::vector<VkPipelineExecutableInternalRepresentationKHR> ir(
            nr, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        vkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, ir.data());  // sizes
        std::vector<std::vector<char>> data(nr);
        for (uint32_t r = 0; r < nr; ++r) {
            data[r].resize(ir[r].dataSize + 1, 0);
            ir[r].pData = data[r].data();
        }
        vkGetPipelineExecutableInternalRepresentationsKHR(dev, &ei, &nr, ir.data());
        for (uint32_t r = 0; r < nr; ++r) {
            std::string name = ir[r].name;
            for (char& c : name) c = (c == ' ' || c == '/') ? '_' : c;
            const std::string path = ir_dir + "/" + label + "." + std::to_string(e) + "." + name + ".txt";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(data[r].data(), 1, ir[r].isText ? std::strlen(data[r].data()) : ir[r].dataSize, f);
                std::fclose(f);
            }
        }
    }
}

// The user-defined Input or Output variables of a shader: location, Index decoration, whether the type is a uint
// vector (the translator's interface variables are all 4-vectors of f32 or u32; see fs mode).
struct IoVar {
    uint32_t location = 0, index = 0;
    bool is_uint = false;
};
std::vector<IoVar> io_vars(const std::vector<uint32_t>& spv, uint32_t storage_class) {
    std::map<uint32_t, uint32_t> location, index, ptr_to, vec_of;
    std::map<uint32_t, bool> is_int;
    std::vector<std::pair<uint32_t, uint32_t>> vars;  // variable id, pointer type
    for (size_t i = 5; i < spv.size();) {
        const uint32_t op = spv[i] & 0xFFFF, len = spv[i] >> 16;
        if (len == 0) break;
        const uint32_t* a = &spv[i + 1];
        if (op == 71 && len >= 4 && a[1] == 30) location[a[0]] = a[2];  // OpDecorate Location
        if (op == 71 && len >= 4 && a[1] == 32) index[a[0]] = a[2];     // OpDecorate Index
        if (op == 21) is_int[a[0]] = true;                              // OpTypeInt
        if (op == 23) vec_of[a[0]] = a[1];                              // OpTypeVector
        if (op == 32) ptr_to[a[0]] = a[2];                              // OpTypePointer
        if (op == 59 && a[2] == storage_class) vars.emplace_back(a[1], a[0]);
        i += len;
    }
    std::vector<IoVar> out;
    for (const auto& [var, ptr] : vars) {
        const auto loc = location.find(var);
        if (loc == location.end()) continue;  // a built-in
        uint32_t t = ptr_to[ptr];
        if (vec_of.count(t)) t = vec_of[t];
        IoVar v;
        v.location = loc->second;
        v.index = index.count(var) ? index[var] : 0;
        v.is_uint = is_int.count(t) != 0;
        out.push_back(v);
    }
    return out;
}

// A vertex shader for a fragment shader measured alone: vec4 attribute 0 -> Position, and for every FS input at
// location L an attribute at L + 1 of the same type copied to output L. Values come from attributes, not
// constants, so the driver's varying linking cannot fold them into the FS.
std::vector<uint32_t> make_passthrough_vs(const std::vector<IoVar>& fs_inputs) {
    enum : uint32_t { kVoid = 1, kFn, kF32, kV4f, kU32, kV4u, kInF, kOutF, kInU, kOutU, kMain, kLabel, kFirst };
    uint32_t next = kFirst;
    const uint32_t pos_in = next++, pos_out = next++;
    struct Pair {
        uint32_t in, out, load, location;
        bool is_uint;
    };
    std::vector<Pair> pairs;
    for (const IoVar& v : fs_inputs) pairs.push_back({next++, next++, 0, v.location, v.is_uint});
    const uint32_t pos_load = next++;
    for (Pair& p : pairs) p.load = next++;

    std::vector<uint32_t> w = {0x07230203u, 0x00010000u, 0, next, 0};
    auto op = [&](uint32_t code, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(args.size() + 1) << 16) | code);
        w.insert(w.end(), args);
    };
    op(17, {1});     // OpCapability Shader
    op(14, {0, 1});  // OpMemoryModel Logical GLSL450
    std::vector<uint32_t> ep = {0, kMain, 0x6E69616Du, 0};  // Vertex, %main, "main"
    ep.push_back(pos_in);
    ep.push_back(pos_out);
    for (const Pair& p : pairs) {
        ep.push_back(p.in);
        ep.push_back(p.out);
    }
    w.push_back((static_cast<uint32_t>(ep.size() + 1) << 16) | 15);  // OpEntryPoint
    w.insert(w.end(), ep.begin(), ep.end());
    op(71, {pos_in, 30, 0});   // Location 0
    op(71, {pos_out, 11, 0});  // BuiltIn Position
    for (const Pair& p : pairs) {
        op(71, {p.in, 30, p.location + 1});
        op(71, {p.out, 30, p.location});
    }
    op(19, {kVoid});
    op(33, {kFn, kVoid});
    op(22, {kF32, 32});
    op(23, {kV4f, kF32, 4});
    op(21, {kU32, 32, 0});
    op(23, {kV4u, kU32, 4});
    op(32, {kInF, 1, kV4f});
    op(32, {kOutF, 3, kV4f});
    op(32, {kInU, 1, kV4u});
    op(32, {kOutU, 3, kV4u});
    op(59, {kInF, pos_in, 1});
    op(59, {kOutF, pos_out, 3});
    for (const Pair& p : pairs) {
        op(59, {p.is_uint ? kInU : kInF, p.in, 1});
        op(59, {p.is_uint ? kOutU : kOutF, p.out, 3});
    }
    op(54, {kVoid, kMain, 0, kFn});  // OpFunction
    op(248, {kLabel});
    op(61, {kV4f, pos_load, pos_in});  // OpLoad
    op(62, {pos_out, pos_load});       // OpStore
    for (const Pair& p : pairs) {
        op(61, {p.is_uint ? kV4u : kV4f, p.load, p.in});
        op(62, {p.out, p.load});
    }
    op(253, {});  // OpReturn
    op(56, {});   // OpFunctionEnd
    return w;
}

}  // namespace

int main(int raw_argc, char** raw_argv) {
    // driver= and ir= may stand anywhere; the rest keeps its order (argv[1] = mode).
    std::string driver, ir_dir;
    std::vector<char*> args;
    for (int i = 0; i < raw_argc; ++i) {
        if (i > 0 && std::strncmp(raw_argv[i], "driver=", 7) == 0) {
            driver = raw_argv[i] + 7;
        } else if (i > 0 && std::strncmp(raw_argv[i], "ir=", 3) == 0) {
            ir_dir = raw_argv[i] + 3;
        } else {
            args.push_back(raw_argv[i]);
        }
    }
    const int argc = static_cast<int>(args.size());
    char** argv = args.data();
    if (argc < 2) {
        say("usage: qgl_probe [driver=<so>] [ir=<dir>] info | gfx <vs.spv> <fs.spv> [colors=37,37] [depth=130] | "
            "comp <cs.spv>... | fs <fs.spv>... [depth=130]");
        return 3;
    }
    const std::string mode = argv[1];

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    if (!open_driver(driver, gipa, create_instance)) return 3;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    CHECK(create_instance(&ici, nullptr, &inst));
#define X(n)                                                  \
    vk##n = reinterpret_cast<PFN_vk##n>(gipa(inst, "vk" #n)); \
    if (!vk##n) {                                             \
        say("the driver has no vk" #n);                       \
        return 2;                                             \
    }
    INSTANCE_FUNCS(X)
#undef X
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
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    pef.pipelineExecutableInfo = VK_TRUE;
    std::vector<const char*> dev_exts;
    bool has_mr = false, has_pe = false;
    {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ep(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, ep.data());
        for (const auto& e : ep) {
            has_mr |= std::strcmp(e.extensionName, "VK_KHR_shader_maximal_reconvergence") == 0;
            has_pe |= std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0;
        }
    }
    void** tail = &f13.pNext;
    if (has_mr) {
        dev_exts.push_back("VK_KHR_shader_maximal_reconvergence");
        *tail = &mrf;
        tail = &mrf.pNext;
    }
    if (has_pe) {
        dev_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        *tail = &pef;
    }
    say("maximal reconvergence extension: %s; pipeline statistics: %s", has_mr ? "enabled" : "not available",
        has_pe ? "enabled" : "not available");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    VkDevice dev = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(pd, &dci, nullptr, &dev));
#define X(n)                                                           \
    vk##n = reinterpret_cast<PFN_vk##n>(vkGetDeviceProcAddr(dev, "vk" #n)); \
    if (!vk##n) {                                                      \
        say("the driver has no vk" #n);                                \
        return 2;                                                      \
    }
    DEVICE_FUNCS(X)
#undef X
    if (has_pe) {
#define X(n) vk##n = reinterpret_cast<PFN_vk##n>(vkGetDeviceProcAddr(dev, "vk" #n));
        STATS_FUNCS(X)
#undef X
    }
    // Pipelines are created with statistics (and, with ir=, internal representations) captured.
    const VkPipelineCreateFlags capture =
        has_pe ? (VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                  (ir_dir.empty() ? 0 : VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR))
               : 0;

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

    auto module_of_words = [&](const std::vector<uint32_t>& spv) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size() * 4;
        smci.pCode = spv.data();
        VkShaderModule m = VK_NULL_HANDLE;
        CHECK(vkCreateShaderModule(dev, &smci, nullptr, &m));
        return m;
    };
    auto module_of = [&](const char* path) {
        const std::vector<uint32_t> spv = read_spv(path);
        say("module %s (%zu words)...", path, spv.size());
        return module_of_words(spv);
    };

    if (mode == "comp" && argc >= 3) {
        // One pipeline per file; a failure moves on to the next file.
        int failed = 0;
        for (int i = 2; i < argc; ++i) {
            say("BEGIN %s", argv[i]);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.flags = capture;
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module = module_of_words(read_spv(argv[i]));
            cpci.stage.pName = "main";
            cpci.layout = layout;
            VkPipeline p = VK_NULL_HANDLE;
            const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p);
            if (r != VK_SUCCESS) {
                say("FAILED %s VkResult %d", argv[i], r);
                ++failed;
            } else {
                say("OK %s", argv[i]);
                print_stats(dev, p, base_name(argv[i]), ir_dir);
                vkDestroyPipeline(dev, p, nullptr);
            }
            vkDestroyShaderModule(dev, cpci.stage.module, nullptr);
        }
        return failed ? 2 : 0;
    }
    if (mode == "fs" && argc >= 3) {
        // Fragment shaders alone, each with a generated pass-through vertex shader (make_passthrough_vs).
        uint32_t depth = VK_FORMAT_D32_SFLOAT_S8_UINT;
        std::vector<const char*> files;
        for (int i = 2; i < argc; ++i) {
            if (std::strncmp(argv[i], "depth=", 6) == 0) {
                depth = static_cast<uint32_t>(std::atoi(argv[i] + 6));
            } else {
                files.push_back(argv[i]);
            }
        }
        int failed = 0;
        for (const char* file : files) {
            say("BEGIN %s", file);
            const std::vector<uint32_t> fs_words = read_spv(file);
            const std::vector<IoVar> ins = io_vars(fs_words, 1), outs = io_vars(fs_words, 3);
            bool bad_loc = false;
            for (const IoVar& v : ins) bad_loc |= v.location + 1 >= 32;
            if (bad_loc) {
                say("FAILED %s: an input location over 30 (no attribute for it)", file);
                ++failed;
                continue;
            }
            // Color attachments 0..max output location; Index 1 = the second source of attachment 0.
            int max_loc = -1;
            bool dual = false;
            std::map<uint32_t, bool> uint_at;
            for (const IoVar& v : outs) {
                max_loc = std::max(max_loc, static_cast<int>(v.location));
                dual |= v.index == 1;
                if (v.index == 0) uint_at[v.location] = v.is_uint;
            }
            std::vector<VkAttachmentDescription> atts;
            std::vector<VkAttachmentReference> refs;
            for (int c = 0; c <= max_loc; ++c) {
                VkAttachmentDescription a{};
                a.format = uint_at[c] ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R16G16B16A16_SFLOAT;
                a.samples = VK_SAMPLE_COUNT_1_BIT;
                a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                a.initialLayout = a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                refs.push_back({static_cast<uint32_t>(atts.size()), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
                atts.push_back(a);
            }
            VkAttachmentReference dref{static_cast<uint32_t>(atts.size()),
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
            if (depth != 0) {
                VkAttachmentDescription a{};
                a.format = static_cast<VkFormat>(depth);
                a.samples = VK_SAMPLE_COUNT_1_BIT;
                a.loadOp = a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                a.storeOp = a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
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

            // Attribute 0 = position, attribute L + 1 = the value of FS input L.
            std::vector<VkVertexInputAttributeDescription> attrs;
            attrs.push_back({0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0});
            for (const IoVar& v : ins) {
                attrs.push_back({v.location + 1, 0,
                                 v.is_uint ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT,
                                 static_cast<uint32_t>(attrs.size()) * 16});
            }
            VkVertexInputBindingDescription bind{0, static_cast<uint32_t>(attrs.size()) * 16,
                                                 VK_VERTEX_INPUT_RATE_VERTEX};
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi.vertexBindingDescriptionCount = 1;
            vi.pVertexBindingDescriptions = &bind;
            vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
            vi.pVertexAttributeDescriptions = attrs.data();

            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = module_of_words(make_passthrough_vs(ins));
            stages[0].pName = "main";
            stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = module_of_words(fs_words);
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
            std::vector<VkPipelineColorBlendAttachmentState> cba(refs.size());
            for (auto& c : cba) c.colorWriteMask = 0xF;
            if (dual && !cba.empty()) {
                cba[0].blendEnable = VK_TRUE;
                cba[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                cba[0].dstColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
                cba[0].colorBlendOp = VK_BLEND_OP_ADD;
                cba[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                cba[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
                cba[0].alphaBlendOp = VK_BLEND_OP_ADD;
            }
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = static_cast<uint32_t>(cba.size());
            cb.pAttachments = cba.data();
            const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dy.dynamicStateCount = 2;
            dy.pDynamicStates = dyn;
            VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gp.flags = capture;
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
            const VkResult r = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, &p);
            if (r != VK_SUCCESS) {
                say("FAILED %s VkResult %d", file, r);
                ++failed;
            } else {
                say("OK %s (%zu inputs, %d colors%s)", file, ins.size(), max_loc + 1, dual ? ", dual source" : "");
                print_stats(dev, p, base_name(file), ir_dir);
                vkDestroyPipeline(dev, p, nullptr);
            }
            vkDestroyShaderModule(dev, stages[0].module, nullptr);
            vkDestroyShaderModule(dev, stages[1].module, nullptr);
            vkDestroyRenderPass(dev, rp, nullptr);
        }
        return failed ? 2 : 0;
    }
    if ((mode == "selftest" || mode == "sgtest" || mode == "wftest" || mode == "wgcount" || mode == "cbuf") &&
        argc >= 3) {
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
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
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
        Buf out = make(mode == "wgcount" ? (8u << 20) : 8192), table = make(64), data = make(4096), sink = make(64),
            nullb = make(1 << 20);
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

        if (mode == "wgcount") {
            // wg_extra.comp over local sizes x group counts, direct and indirect: exactly x*y*z workgroups, each
            // once, none outside NumWorkgroups (docs/runtime-audit.md S15).
            struct Local {
                uint32_t x, y, z;
            };
            // The Qualcomm driver ran an extra row for 8x4x1 (2026-12-01): the small 2D/3D shapes below find where
            // that starts and ends (fewer than 64 invocations = less than one wave). The last row: the other
            // threadgroup sizes the game's hot dispatches use (GPU top lists of the 0.1.23x logs).
            const Local locals[] = {{8, 8, 1}, {64, 1, 1}, {16, 16, 1}, {4, 4, 4}, {32, 1, 1}, {8, 4, 1},
                                    {1, 1, 1}, {4, 8, 1}, {16, 2, 1}, {2, 16, 1}, {4, 4, 1}, {8, 2, 1},
                                    {2, 8, 1}, {4, 4, 2}, {4, 2, 4}, {2, 2, 2}, {8, 1, 1}, {16, 1, 1},
                                    {1, 32, 1}, {4, 2, 1}, {16, 4, 1}, {8, 8, 2}, {32, 2, 1}, {8, 16, 1},
                                    {256, 1, 1}, {8, 8, 8}, {512, 1, 1}, {6, 1, 1}, {16, 16, 4}, {32, 32, 1},
                                    {2, 2, 32}, {8, 4, 2}, {8, 4, 4}};
            const bool print_all = argc >= 4 && std::strcmp(argv[3], "all") == 0;
            const uint32_t xs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 31, 33, 45, 63, 65,
                                   90, 99, 127, 197, 255, 511, 1023};
            const uint32_t ys[] = {1, 2, 3, 5, 7, 8, 9, 15, 17, 33, 45, 65, 90, 135};
            const uint32_t zs[] = {1, 2, 3};
            const VkShaderModule sm = module_of(argv[2]);
            VkCommandPool wpool = VK_NULL_HANDLE;
            CHECK(vkCreateCommandPool(dev, &cpi, nullptr, &wpool));
            // One command buffer, reset with the pool before each dispatch: a pool reset does not free buffers, and
            // Turnip ran out (VK_ERROR_MEMORY_MAP_FAILED) after ~30 000 allocated ones.
            VkCommandBufferAllocateInfo wai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            wai.commandPool = wpool;
            wai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            wai.commandBufferCount = 1;
            VkCommandBuffer wcmd = VK_NULL_HANDLE;
            CHECK(vkAllocateCommandBuffers(dev, &wai, &wcmd));
            VkQueue q = VK_NULL_HANDLE;
            vkGetDeviceQueue(dev, qfi, 0, &q);
            Buf ind = make(64);
            auto* o = static_cast<uint32_t*>(out.map);
            uint64_t runs = 0, bad = 0;
            for (const Local& l : locals) {
                const uint32_t sc[3] = {l.x, l.y, l.z};
                const VkSpecializationMapEntry me[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
                VkSpecializationInfo spi{3, me, sizeof(sc), sc};
                VkComputePipelineCreateInfo wci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                wci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                wci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                wci.stage.module = sm;
                wci.stage.pName = "main";
                wci.stage.pSpecializationInfo = &spi;
                wci.layout = tlayout;
                VkPipeline wp = VK_NULL_HANDLE;
                CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &wci, nullptr, &wp));
                uint64_t local_bad = 0, local_runs = 0;
                uint64_t bad_by[2][2] = {};  // [indirect][group count y odd]
                for (uint32_t gz : zs) {
                    for (uint32_t gy : ys) {
                        for (uint32_t gx : xs) {
                            const uint64_t groups = uint64_t(gx) * gy * gz;
                            if (groups * 4 + 32 > (8u << 20)) continue;
                            for (int indirect = 0; indirect < 2; ++indirect) {
                                std::memset(o, 0, 32 + groups * 4);
                                const uint32_t args3[3] = {gx, gy, gz};
                                std::memcpy(ind.map, args3, sizeof(args3));
                                CHECK(vkResetCommandPool(dev, wpool, 0));
                                VkCommandBufferBeginInfo wbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                                wbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                                CHECK(vkBeginCommandBuffer(wcmd, &wbi));
                                vkCmdBindPipeline(wcmd, VK_PIPELINE_BIND_POINT_COMPUTE, wp);
                                vkCmdBindDescriptorSets(wcmd, VK_PIPELINE_BIND_POINT_COMPUTE, tlayout, 0, 1, &dset, 0,
                                                        nullptr);
                                if (indirect) {
                                    vkCmdDispatchIndirect(wcmd, ind.buf, 0);
                                } else {
                                    vkCmdDispatch(wcmd, gx, gy, gz);
                                }
                                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                                mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                                vkCmdPipelineBarrier(wcmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                                CHECK(vkEndCommandBuffer(wcmd));
                                VkSubmitInfo wsi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                wsi.commandBufferCount = 1;
                                wsi.pCommandBuffers = &wcmd;
                                CHECK(vkQueueSubmit(q, 1, &wsi, VK_NULL_HANDLE));
                                CHECK(vkQueueWaitIdle(q));
                                ++local_runs;
                                const uint64_t inv = groups * l.x * l.y * l.z;
                                uint64_t twice = 0, missing = 0;
                                for (uint64_t g = 0; g < groups; ++g) {
                                    const uint32_t h = o[8 + g];
                                    if (h == 0) ++missing;
                                    if (h > 1) ++twice;
                                }
                                const bool ok = o[0] == groups && o[1] == 0 && o[5] == inv && twice == 0 &&
                                                missing == 0 && o[2] == gx - 1 && o[3] == gy - 1 && o[4] == gz - 1;
                                if (!ok) {
                                    ++local_bad;
                                    ++bad_by[indirect][gy & 1];
                                    if (print_all || bad + local_bad <= 20) {
                                        say("  WRONG local %ux%ux%u, %s %ux%ux%u: %u workgroups ran (want %llu), %u "
                                            "outside, max id %u,%u,%u, invocations %u (want %llu), %llu missing, "
                                            "%llu more than once",
                                            l.x, l.y, l.z, indirect ? "indirect" : "direct", gx, gy, gz, o[0],
                                            (unsigned long long)groups, o[1], o[2], o[3], o[4], o[5],
                                            (unsigned long long)inv, (unsigned long long)missing,
                                            (unsigned long long)twice);
                                    }
                                }
                            }
                        }
                    }
                }
                say("local %ux%ux%u: %llu dispatches, %llu wrong (direct: %llu with an even y count, %llu odd; "
                    "indirect: %llu even, %llu odd)",
                    l.x, l.y, l.z, (unsigned long long)local_runs, (unsigned long long)local_bad,
                    (unsigned long long)bad_by[0][0], (unsigned long long)bad_by[0][1],
                    (unsigned long long)bad_by[1][0], (unsigned long long)bad_by[1][1]);
                runs += local_runs;
                bad += local_bad;
                vkDestroyPipeline(dev, wp, nullptr);
            }
            say(bad ? "wgcount: %llu of %llu dispatches WRONG" : "wgcount: all %llu dispatches exact (%llu wrong)",
                (unsigned long long)(bad ? bad : runs), (unsigned long long)(bad ? runs : bad));
            return bad ? 4 : 0;
        }

        if (mode == "cbuf" && argc >= 4) {
            // docs/dxvk-vkd3d-review.md item 3: the same constant reads through a buffer pointer (BDA, what the
            // translator emits for every cbuffer) and through a UBO descriptor (vkd3d-proton: up to ~15 % on the
            // Qualcomm driver). cbuf_bda.comp / cbuf_ubo.comp, timed with GPU timestamps, median of 9 runs each.
            Buf cdata = make(64 * 1024), big = make(64u << 20);
            auto* f = static_cast<float*>(cdata.map);
            for (uint32_t i = 0; i < 16 * 1024; ++i) f[i] = 0.999f + static_cast<float>(i % 7) * 1e-4f;
            VkDescriptorSetLayoutBinding cb[2] = {
                {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
            VkDescriptorSetLayoutCreateInfo csl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            csl.bindingCount = 2;
            csl.pBindings = cb;
            VkDescriptorSetLayout cdsl = VK_NULL_HANDLE;
            CHECK(vkCreateDescriptorSetLayout(dev, &csl, nullptr, &cdsl));
            VkPipelineLayoutCreateInfo cpl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            cpl.setLayoutCount = 1;
            cpl.pSetLayouts = &cdsl;
            cpl.pushConstantRangeCount = 1;
            cpl.pPushConstantRanges = &pcr;
            VkPipelineLayout clayout = VK_NULL_HANDLE;
            CHECK(vkCreatePipelineLayout(dev, &cpl, nullptr, &clayout));
            VkDescriptorPoolSize cps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}};
            VkDescriptorPoolCreateInfo cdpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            cdpi.maxSets = 1;
            cdpi.poolSizeCount = 2;
            cdpi.pPoolSizes = cps;
            VkDescriptorPool cpool = VK_NULL_HANDLE;
            CHECK(vkCreateDescriptorPool(dev, &cdpi, nullptr, &cpool));
            VkDescriptorSetAllocateInfo cdai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            cdai.descriptorPool = cpool;
            cdai.descriptorSetCount = 1;
            cdai.pSetLayouts = &cdsl;
            VkDescriptorSet cset = VK_NULL_HANDLE;
            CHECK(vkAllocateDescriptorSets(dev, &cdai, &cset));
            VkDescriptorBufferInfo cbi[2] = {{big.buf, 0, VK_WHOLE_SIZE}, {cdata.buf, 0, 64 * 1024}};
            VkWriteDescriptorSet cw[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
            for (int i = 0; i < 2; ++i) {
                cw[i].dstSet = cset;
                cw[i].dstBinding = static_cast<uint32_t>(i);
                cw[i].descriptorCount = 1;
                cw[i].descriptorType = cb[i].descriptorType;
                cw[i].pBufferInfo = &cbi[i];
            }
            vkUpdateDescriptorSets(dev, 2, cw, 0, nullptr);
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            vkGetPhysicalDeviceProperties2(pd, &props2);
            const VkPhysicalDeviceProperties& props = props2.properties;
            VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpi.queryCount = 2;
            VkQueryPool qp = VK_NULL_HANDLE;
            CHECK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
            VkQueue q = VK_NULL_HANDLE;
            vkGetDeviceQueue(dev, qfi, 0, &q);
            VkCommandBufferAllocateInfo ccai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ccai.commandPool = pool;
            ccai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ccai.commandBufferCount = 1;
            VkCommandBuffer ccmd = VK_NULL_HANDLE;
            CHECK(vkAllocateCommandBuffers(dev, &ccai, &ccmd));
            const char* names[2] = {"BDA (buffer pointer)", "UBO (descriptor)"};
            double med[2] = {0, 0};
            float first[2][4] = {};
            for (int k = 0; k < 2; ++k) {
                VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                ci.stage.module = module_of(argv[2 + k]);
                ci.stage.pName = "main";
                ci.layout = clayout;
                VkPipeline cp = VK_NULL_HANDLE;
                CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &cp));
                std::vector<double> ms;
                for (int run = 0; run < 10; ++run) {  // run 0 = warm-up, not counted
                    CHECK(vkResetCommandBuffer(ccmd, 0));
                    VkCommandBufferBeginInfo cbb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    CHECK(vkBeginCommandBuffer(ccmd, &cbb));
                    vkCmdResetQueryPool(ccmd, qp, 0, 2);
                    vkCmdBindPipeline(ccmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
                    vkCmdBindDescriptorSets(ccmd, VK_PIPELINE_BIND_POINT_COMPUTE, clayout, 0, 1, &cset, 0, nullptr);
                    const uint64_t pc_bda = cdata.bda;
                    vkCmdPushConstants(ccmd, clayout, pcr.stageFlags, 0, sizeof(pc_bda), &pc_bda);
                    vkCmdWriteTimestamp(ccmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                    vkCmdDispatch(ccmd, 4096, 1, 1);  // 4096 x 64 threads, 16 B out each = 4 MiB
                    vkCmdWriteTimestamp(ccmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                    CHECK(vkEndCommandBuffer(ccmd));
                    VkSubmitInfo csi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    csi.commandBufferCount = 1;
                    csi.pCommandBuffers = &ccmd;
                    CHECK(vkQueueSubmit(q, 1, &csi, VK_NULL_HANDLE));
                    CHECK(vkQueueWaitIdle(q));
                    uint64_t ts[2] = {};
                    CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                    if (run > 0) ms.push_back(static_cast<double>(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6);
                }
                std::sort(ms.begin(), ms.end());
                med[k] = ms[ms.size() / 2];
                std::memcpy(first[k], big.map, sizeof(first[k]));
                say("%s: median %.3f ms (min %.3f, max %.3f), out[0] = %g %g %g %g", names[k], med[k], ms.front(),
                    ms.back(), first[k][0], first[k][1], first[k][2], first[k][3]);
                vkDestroyPipeline(dev, cp, nullptr);
            }
            const bool same = std::memcmp(first[0], first[1], sizeof(first[0])) == 0;
            say("cbuf: UBO / BDA = %.3f (%s); results %s", med[1] / med[0],
                med[1] < med[0] ? "UBO faster" : "UBO not faster", same ? "identical" : "DIFFER");
            return same ? 0 : 4;
        }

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
    gp.flags = capture;
    VkPipeline p = VK_NULL_HANDLE;
    say("vkCreateGraphicsPipelines...");
    CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, nullptr, &p));
    say("OK");
    print_stats(dev, p, base_name(argv[3]), ir_dir);
    return 0;
}
