#include <android/log.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <jni.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define VK_USE_PLATFORM_ANDROID_KHR
#include <vulkan/vulkan.h>

#include "probe_assets.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "CyPortProbe", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "CyPortProbe", __VA_ARGS__)

namespace {

// --- Mach-O 64-bit minimal structs for Gate 1 probe ---
constexpr uint32_t kMhMagic64 = 0xFEEDFACF;
constexpr uint32_t kLcSymtab = 0x2;
constexpr uint32_t kLcSegment64 = 0x19;

struct MachHeader64 {
    uint32_t magic;
    uint32_t cputype;
    uint32_t cpusubtype;
    uint32_t filetype;
    uint32_t ncmds;
    uint32_t sizeofcmds;
    uint32_t flags;
    uint32_t reserved;
};

struct LoadCommand {
    uint32_t cmd;
    uint32_t cmdsize;
};

struct SegmentCommand64 {
    uint32_t cmd;
    uint32_t cmdsize;
    char segname[16];
    uint64_t vmaddr;
    uint64_t vmsize;
    uint64_t fileoff;
    uint64_t filesize;
    uint32_t maxprot;
    uint32_t initprot;
    uint32_t nsects;
    uint32_t flags;
};

struct SymtabCommand {
    uint32_t cmd;
    uint32_t cmdsize;
    uint32_t symoff;
    uint32_t nsyms;
    uint32_t stroff;
    uint32_t strsize;
};

struct Nlist64 {
    uint32_t n_strx;
    uint8_t n_type;
    uint8_t n_sect;
    uint16_t n_desc;
    uint64_t n_value;
};

struct HostApi {
    int (*host_add)(int a, int b);
    int (*host_spawn_and_run)(int (*fn)(int), int arg);
};

int host_add_impl(int a, int b) {
    return a + b;
}

int host_spawn_and_run_impl(int (*fn)(int), int arg) {
    int out = -1;
    std::thread t([&]() { out = fn(arg); });
    t.join();
    return out;
}

std::string read_proc_attr_current() {
    std::ifstream f("/proc/self/attr/current");
    std::string s;
    if (f) {
        std::getline(f, s, '\0');
    }
    return s.empty() ? "<unknown>" : s;
}

uintptr_t page_align_down(uintptr_t v, size_t ps) {
    return v & ~(static_cast<uintptr_t>(ps) - 1);
}

uintptr_t page_align_up(uintptr_t v, size_t ps) {
    return (v + ps - 1) & ~(static_cast<uintptr_t>(ps) - 1);
}

int mach_prot_to_posix(uint32_t p) {
    int out = 0;
    if (p & 1) out |= PROT_READ;
    if (p & 2) out |= PROT_WRITE;
    if (p & 4) out |= PROT_EXEC;
    return out;
}

void run_gate1_execmem(std::ostringstream& os) {
    os << "=== GATE 1: ExecMem / W^X / Mach-O Mapping Probe ===\n";
    const size_t ps = static_cast<size_t>(getpagesize());
    utsname un{};
    uname(&un);
    os << "uid=" << getuid() << " pagesize=" << ps << " kernel=" << un.release
       << " arch=" << un.machine << "\n";
    os << "selinux_context=" << read_proc_attr_current() << "\n";

    // Test A: Anonymous mmap + mprotect(PROT_READ | PROT_EXEC)
    {
        void* mem = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) {
            os << "[Test A] anon mmap RW FAILED: errno=" << errno << " (" << strerror(errno) << ")\n";
        } else {
            // ARM64: mov w0, #42 (0x52800540); ret (0xD65F03C0)
            uint32_t* code = static_cast<uint32_t*>(mem);
            code[0] = 0x52800540u;
            code[1] = 0xD65F03C0u;
            if (mprotect(mem, ps, PROT_READ | PROT_EXEC) != 0) {
                os << "[Test A] anon mprotect RX FAILED: errno=" << errno << " (" << strerror(errno) << ")\n";
            } else {
                __builtin___clear_cache(static_cast<char*>(mem), static_cast<char*>(mem) + 8);
                using Fn = int (*)();
                Fn fn = reinterpret_cast<Fn>(mem);
                int r1 = fn();
                int r2 = -1;
                std::thread t([&]() { r2 = fn(); });
                t.join();
                os << "[Test A] anon mmap+mprotect RX: PASS (direct=" << r1 << ", pthread=" << r2 << ")\n";
            }
            munmap(mem, ps);
        }
    }

    // Test B: memfd_create + mmap RX
    {
        int fd = static_cast<int>(syscall(__NR_memfd_create, "cyport_probe", 1U /*MFD_CLOEXEC*/));
        if (fd < 0) {
            os << "[Test B] memfd_create FAILED: errno=" << errno << " (" << strerror(errno) << ")\n";
        } else {
            if (ftruncate(fd, static_cast<off_t>(ps)) != 0) {
                os << "[Test B] ftruncate FAILED: errno=" << errno << "\n";
            } else {
                void* rw = mmap(nullptr, ps, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                void* rx = mmap(nullptr, ps, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
                if (rw == MAP_FAILED || rx == MAP_FAILED) {
                    os << "[Test B] memfd dual mmap FAILED: errno=" << errno << " (" << strerror(errno) << ")\n";
                } else {
                    uint32_t* code = static_cast<uint32_t*>(rw);
                    code[0] = 0x52800A80u; // mov w0, #84
                    code[1] = 0xD65F03C0u; // ret
                    __builtin___clear_cache(static_cast<char*>(rx), static_cast<char*>(rx) + 8);
                    int r = reinterpret_cast<int (*)()>(rx)();
                    os << "[Test B] memfd dual-map RW+RX: PASS (ret=" << r << ")\n";
                }
                if (rw != MAP_FAILED) munmap(rw, ps);
                if (rx != MAP_FAILED) munmap(rx, ps);
            }
            close(fd);
        }
    }

    // Test C: Check 0x100000000 (4 GiB) reservation hint
    {
        void* hint = reinterpret_cast<void*>(0x100000000ULL);
        void* p = mmap(hint, 64 * 1024 * 1024ULL, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            os << "[Test C] 64MB mmap at 0x100000000 hint FAILED: errno=" << errno << "\n";
        } else {
            os << "[Test C] 64MB mmap hint=0x100000000 -> got " << p
               << (p == hint ? " (EXACT MATCH!)" : " (relocated)") << "\n";
            munmap(p, 64 * 1024 * 1024ULL);
        }
    }

    // Test D: Load real ARM64 Mach-O guest.dylib from kGuestMachO
    {
        if (kGuestMachOSize < sizeof(MachHeader64)) {
            os << "[Test D] Guest Mach-O too small\n";
            return;
        }
        const auto* hdr = reinterpret_cast<const MachHeader64*>(kGuestMachO);
        if (hdr->magic != kMhMagic64) {
            os << "[Test D] Invalid Mach-O magic\n";
            return;
        }
        std::vector<SegmentCommand64> segs;
        const SymtabCommand* symtab = nullptr;
        size_t pos = sizeof(MachHeader64);
        for (uint32_t i = 0; i < hdr->ncmds; ++i) {
            const auto* lc = reinterpret_cast<const LoadCommand*>(kGuestMachO + pos);
            if (lc->cmd == kLcSegment64) {
                const auto* sc = reinterpret_cast<const SegmentCommand64*>(kGuestMachO + pos);
                segs.push_back(*sc);
            } else if (lc->cmd == kLcSymtab) {
                symtab = reinterpret_cast<const SymtabCommand*>(kGuestMachO + pos);
            }
            pos += lc->cmdsize;
        }

        uint64_t min_vm = UINT64_MAX;
        uint64_t max_vm = 0;
        for (const auto& s : segs) {
            if (s.vmsize == 0) continue;
            if (s.vmaddr < min_vm) min_vm = s.vmaddr;
            if (s.vmaddr + s.vmsize > max_vm) max_vm = s.vmaddr + s.vmsize;
        }
        min_vm = page_align_down(min_vm, ps);
        max_vm = page_align_up(max_vm, ps);
        size_t span = static_cast<size_t>(max_vm - min_vm);

        void* base_ptr = mmap(nullptr, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base_ptr == MAP_FAILED) {
            os << "[Test D] Mach-O reserve mmap FAILED: errno=" << errno << "\n";
            return;
        }
        uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);

        bool map_ok = true;
        for (const auto& s : segs) {
            if (s.vmsize == 0) continue;
            uintptr_t seg_start = base + static_cast<uintptr_t>(page_align_down(s.vmaddr - min_vm, ps));
            uintptr_t seg_end = base + static_cast<uintptr_t>(page_align_up((s.vmaddr - min_vm) + s.vmsize, ps));
            size_t seg_len = seg_end - seg_start;
            if (mprotect(reinterpret_cast<void*>(seg_start), seg_len, PROT_READ | PROT_WRITE) != 0) {
                os << "[Test D] mprotect RW failed for " << s.segname << " errno=" << errno << "\n";
                map_ok = false;
                break;
            }
            if (s.filesize > 0 && s.fileoff + s.filesize <= kGuestMachOSize) {
                std::memcpy(
                    reinterpret_cast<void*>(base + static_cast<uintptr_t>(s.vmaddr - min_vm)),
                    kGuestMachO + s.fileoff,
                    static_cast<size_t>(s.filesize));
            }
            int final_prot = mach_prot_to_posix(s.initprot);
            if (mprotect(reinterpret_cast<void*>(seg_start), seg_len, final_prot) != 0) {
                os << "[Test D] mprotect final (" << final_prot << ") failed for " << s.segname
                   << " errno=" << errno << "\n";
                map_ok = false;
                break;
            }
            if (final_prot & PROT_EXEC) {
                __builtin___clear_cache(reinterpret_cast<char*>(seg_start), reinterpret_cast<char*>(seg_end));
            }
        }

        uint64_t entry_vm = UINT64_MAX;
        if (map_ok && symtab != nullptr) {
            const auto* syms = reinterpret_cast<const Nlist64*>(kGuestMachO + symtab->symoff);
            const char* strs = reinterpret_cast<const char*>(kGuestMachO + symtab->stroff);
            for (uint32_t i = 0; i < symtab->nsyms; ++i) {
                const char* name = strs + syms[i].n_strx;
                if (std::strcmp(name, "__start_guest") == 0) {
                    entry_vm = syms[i].n_value;
                    break;
                }
            }
        }

        if (map_ok && entry_vm != UINT64_MAX) {
            using GuestFn = int (*)(const HostApi*, int);
            auto fn = reinterpret_cast<GuestFn>(base + static_cast<uintptr_t>(entry_vm - min_vm));
            HostApi api{host_add_impl, host_spawn_and_run_impl};
            int res = fn(&api, 10);
            os << "[Test D] Real ARM64 Mach-O execution: " << (res == 174 ? "PASS" : "MISMATCH")
               << " (result=" << res << ", expected=174, span=" << span << ")\n";
        } else {
            os << "[Test D] FAILED (map_ok=" << map_ok << ", entry_vm=" << entry_vm << ")\n";
        }
        munmap(base_ptr, span);
    }
    os << "\n";
}

const char* format_name(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
        case VK_FORMAT_R8G8B8A8_SRGB: return "R8G8B8A8_SRGB";
        case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_SRGB: return "B8G8R8A8_SRGB";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "R16G16B16A16_SFLOAT";
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return "B10G11R11_UFLOAT_PACK32";
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "A2B10G10R10_UNORM_PACK32";
        case VK_FORMAT_R32_SFLOAT: return "R32_SFLOAT";
        case VK_FORMAT_D32_SFLOAT: return "D32_SFLOAT";
        case VK_FORMAT_D24_UNORM_S8_UINT: return "D24_UNORM_S8_UINT";
        case VK_FORMAT_D32_SFLOAT_S8_UINT: return "D32_SFLOAT_S8_UINT";
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return "BC1_RGBA_UNORM";
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return "BC1_RGBA_SRGB";
        case VK_FORMAT_BC3_UNORM_BLOCK: return "BC3_UNORM";
        case VK_FORMAT_BC3_SRGB_BLOCK: return "BC3_SRGB";
        case VK_FORMAT_BC4_UNORM_BLOCK: return "BC4_UNORM";
        case VK_FORMAT_BC5_UNORM_BLOCK: return "BC5_UNORM";
        case VK_FORMAT_BC6H_UFLOAT_BLOCK: return "BC6H_UFLOAT";
        case VK_FORMAT_BC7_UNORM_BLOCK: return "BC7_UNORM";
        case VK_FORMAT_BC7_SRGB_BLOCK: return "BC7_SRGB";
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK: return "ASTC_4x4_UNORM";
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK: return "ASTC_4x4_SRGB";
        case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK: return "ETC2_R8G8B8A8_UNORM";
        default: return "UNKNOWN";
    }
}

void run_gate3_vulkan(ANativeWindow* window, std::ostringstream& os) {
    os << "=== GATE 3: Vulkan Probe (GPU / Extensions / Formats / Triangle) ===\n";

    uint32_t inst_ver = 0;
    if (vkEnumerateInstanceVersion) {
        vkEnumerateInstanceVersion(&inst_ver);
    }
    os << "Instance apiVersion: " << VK_VERSION_MAJOR(inst_ver) << "."
       << VK_VERSION_MINOR(inst_ver) << "." << VK_VERSION_PATCH(inst_ver) << "\n";

    const char* inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "CyPortProbe";
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = inst_exts;

    VkInstance instance = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ici, nullptr, &instance);
    if (res != VK_SUCCESS) {
        app_info.apiVersion = VK_API_VERSION_1_1;
        res = vkCreateInstance(&ici, nullptr, &instance);
    }
    if (res != VK_SUCCESS) {
        os << "vkCreateInstance FAILED: " << res << "\n";
        return;
    }

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        os << "No Vulkan physical devices found\n";
        vkDestroyInstance(instance, nullptr);
        return;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance, &gpu_count, gpus.data());
    VkPhysicalDevice gpu = gpus[0];

    VkPhysicalDeviceDriverProperties drv_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties vk12_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties vk13_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    drv_props.pNext = &vk12_props;
    vk12_props.pNext = &vk13_props;
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &drv_props;
    vkGetPhysicalDeviceProperties2(gpu, &props2);

    const auto& p = props2.properties;
    os << "GPU: " << p.deviceName << " (vendor=0x" << std::hex << p.vendorID
       << ", device=0x" << p.deviceID << std::dec << ")\n";
    os << "Device apiVersion: " << VK_VERSION_MAJOR(p.apiVersion) << "."
       << VK_VERSION_MINOR(p.apiVersion) << "." << VK_VERSION_PATCH(p.apiVersion) << "\n";
    os << "Driver: " << drv_props.driverName << " | " << drv_props.driverInfo
       << " (driverVersion=0x" << std::hex << p.driverVersion << std::dec << ")\n";

    os << "Limits:\n"
       << "  maxImageDimension2D=" << p.limits.maxImageDimension2D << "\n"
       << "  maxBoundDescriptorSets=" << p.limits.maxBoundDescriptorSets << "\n"
       << "  maxPerStageDescriptorSampledImages=" << p.limits.maxPerStageDescriptorSampledImages << "\n"
       << "  maxDescriptorSetSampledImages=" << p.limits.maxDescriptorSetSampledImages << "\n"
       << "  maxPushConstantsSize=" << p.limits.maxPushConstantsSize << "\n"
       << "  maxComputeWorkGroupInvocations=" << p.limits.maxComputeWorkGroupInvocations << "\n"
       << "  maxMemoryAllocationCount=" << p.limits.maxMemoryAllocationCount << "\n"
       << "  maxSamplerAnisotropy=" << p.limits.maxSamplerAnisotropy << "\n"
       << "  timestampPeriod(ns)=" << p.limits.timestampPeriod << "\n";

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);
    os << "Memory Heaps (" << mem_props.memoryHeapCount << "):\n";
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        os << "  Heap[" << i << "]: " << (mem_props.memoryHeaps[i].size / (1024 * 1024))
           << " MiB flags=0x" << std::hex << mem_props.memoryHeaps[i].flags << std::dec << "\n";
    }

    VkPhysicalDeviceVulkan12Features vk12_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features vk13_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    vk12_feat.pNext = &vk13_feat;
    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &vk12_feat;
    vkGetPhysicalDeviceFeatures2(gpu, &feat2);
    os << "Key Features:\n"
       << "  textureCompressionBC=" << feat2.features.textureCompressionBC << "\n"
       << "  textureCompressionASTC_LDR=" << feat2.features.textureCompressionASTC_LDR << "\n"
       << "  multiDrawIndirect=" << feat2.features.multiDrawIndirect << "\n"
       << "  samplerAnisotropy=" << feat2.features.samplerAnisotropy << "\n"
       << "  descriptorIndexing=" << vk12_feat.descriptorIndexing << "\n"
       << "  timelineSemaphore=" << vk12_feat.timelineSemaphore << "\n"
       << "  bufferDeviceAddress=" << vk12_feat.bufferDeviceAddress << "\n"
       << "  scalarBlockLayout=" << vk12_feat.scalarBlockLayout << "\n"
       << "  dynamicRendering=" << vk13_feat.dynamicRendering << "\n"
       << "  synchronization2=" << vk13_feat.synchronization2 << "\n";

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &ext_count, exts.data());
    os << "Device Extensions (" << ext_count << "):\n";
    for (const auto& e : exts) {
        os << "  " << e.extensionName << " (v" << e.specVersion << ")\n";
    }

    const VkFormat check_fmts[] = {
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_B8G8R8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
        VK_FORMAT_BC3_UNORM_BLOCK,
        VK_FORMAT_BC3_SRGB_BLOCK,
        VK_FORMAT_BC4_UNORM_BLOCK,
        VK_FORMAT_BC5_UNORM_BLOCK,
        VK_FORMAT_BC6H_UFLOAT_BLOCK,
        VK_FORMAT_BC7_UNORM_BLOCK,
        VK_FORMAT_BC7_SRGB_BLOCK,
        VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
        VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    };
    os << "Format Support (optimalTilingFeatures):\n";
    for (VkFormat fmt : check_fmts) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(gpu, fmt, &fp);
        bool sampled = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
        bool att = (fp.optimalTilingFeatures & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
        os << "  " << format_name(fmt) << ": sampled=" << sampled << " attachment=" << att
           << " flags=0x" << std::hex << fp.optimalTilingFeatures << std::dec << "\n";
    }

    // Create Surface + Device + Swapchain + Triangle Render Test
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = window;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (vkCreateAndroidSurfaceKHR(instance, &sci, nullptr, &surface) != VK_SUCCESS) {
        os << "vkCreateAndroidSurfaceKHR FAILED\n";
        vkDestroyInstance(instance, nullptr);
        return;
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qf_count, qfs.data());
    uint32_t gfx_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &present);
        if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
            gfx_qf = i;
            break;
        }
    }
    if (gfx_qf == UINT32_MAX) {
        os << "No graphics+present queue family\n";
        vkDestroySurfaceKHR(instance, surface, nullptr);
        vkDestroyInstance(instance, nullptr);
        return;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = gfx_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;
    const char* dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(gpu, &dci, nullptr, &device) != VK_SUCCESS) {
        os << "vkCreateDevice FAILED\n";
        vkDestroySurfaceKHR(instance, surface, nullptr);
        vkDestroyInstance(instance, nullptr);
        return;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, gfx_qf, 0, &queue);

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, &caps);
    uint32_t sfmt_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &sfmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> sfmts(sfmt_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, &sfmt_count, sfmts.data());
    VkSurfaceFormatKHR chosen_fmt = sfmts[0];
    for (const auto& sf : sfmts) {
        if (sf.format == VK_FORMAT_R8G8B8A8_UNORM || sf.format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen_fmt = sf;
            break;
        }
    }

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = static_cast<uint32_t>(ANativeWindow_getWidth(window));
        extent.height = static_cast<uint32_t>(ANativeWindow_getHeight(window));
    }

    VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swci.surface = surface;
    swci.minImageCount = std::max(caps.minImageCount, 2u);
    if (caps.maxImageCount > 0) swci.minImageCount = std::min(swci.minImageCount, caps.maxImageCount);
    swci.imageFormat = chosen_fmt.format;
    swci.imageColorSpace = chosen_fmt.colorSpace;
    swci.imageExtent = extent;
    swci.imageArrayLayers = 1;
    swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    swci.preTransform = caps.currentTransform;
    swci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    swci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swci.clipped = VK_TRUE;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    if (vkCreateSwapchainKHR(device, &swci, nullptr, &swapchain) != VK_SUCCESS) {
        os << "vkCreateSwapchainKHR FAILED\n";
        vkDestroyDevice(device, nullptr);
        vkDestroySurfaceKHR(instance, surface, nullptr);
        vkDestroyInstance(instance, nullptr);
        return;
    }

    uint32_t img_count = 0;
    vkGetSwapchainImagesKHR(device, swapchain, &img_count, nullptr);
    std::vector<VkImage> imgs(img_count);
    vkGetSwapchainImagesKHR(device, swapchain, &img_count, imgs.data());

    std::vector<VkImageView> views(img_count);
    for (uint32_t i = 0; i < img_count; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = imgs[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = chosen_fmt.format;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device, &ivci, nullptr, &views[i]);
    }

    VkAttachmentDescription att{};
    att.format = chosen_fmt.format;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference att_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &att_ref;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    VkRenderPass rp = VK_NULL_HANDLE;
    vkCreateRenderPass(device, &rpci, nullptr, &rp);

    VkShaderModuleCreateInfo vsmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    vsmci.codeSize = kTriVertSpvSize;
    vsmci.pCode = reinterpret_cast<const uint32_t*>(kTriVertSpv);
    VkShaderModule vsm = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &vsmci, nullptr, &vsm);

    VkShaderModuleCreateInfo fsmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    fsmci.codeSize = kTriFragSpvSize;
    fsmci.pCode = reinterpret_cast<const uint32_t*>(kTriFragSpv);
    VkShaderModule fsm = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &fsmci, nullptr, &fsm);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vsm;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fsm;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, extent};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vkCreatePipelineLayout(device, &plci, nullptr, &pl);

    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.layout = pl;
    gpci.renderPass = rp;
    VkPipeline pipeline = VK_NULL_HANDLE;
    vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline);

    std::vector<VkFramebuffer> fbs(img_count);
    for (uint32_t i = 0; i < img_count; ++i) {
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &views[i];
        fbci.width = extent.width;
        fbci.height = extent.height;
        fbci.layers = 1;
        vkCreateFramebuffer(device, &fbci, nullptr, &fbs[i]);
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = gfx_qf;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &cbai, &cmd);

    VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore img_avail = VK_NULL_HANDLE, render_done = VK_NULL_HANDLE;
    vkCreateSemaphore(device, &smci, nullptr, &img_avail);
    vkCreateSemaphore(device, &smci, nullptr, &render_done);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fci, nullptr, &fence);

    const int kFrames = 60;
    auto t0 = std::chrono::steady_clock::now();
    bool render_ok = true;
    for (int f = 0; f < kFrames; ++f) {
        uint32_t img_idx = 0;
        if (vkAcquireNextImageKHR(device, swapchain, UINT64_MAX, img_avail, VK_NULL_HANDLE, &img_idx) != VK_SUCCESS) {
            render_ok = false;
            break;
        }
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bi);

        VkClearValue clr{{{0.05f, 0.06f, 0.10f, 1.0f}}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp;
        rpbi.framebuffer = fbs[img_idx];
        rpbi.renderArea = {{0, 0}, extent};
        rpbi.clearValueCount = 1;
        rpbi.pClearValues = &clr;

        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);

        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail;
        si.pWaitDstStageMask = &wait_stage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &render_done;

        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &fence);

        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_done;
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain;
        pi.pImageIndices = &img_idx;
        vkQueuePresentKHR(queue, &pi);
    }
    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    os << "[Triangle Render Test] " << (render_ok ? "PASS" : "FAIL")
       << " frames=" << kFrames << " extent=" << extent.width << "x" << extent.height
       << " total_ms=" << total_ms << " avg_ms=" << (total_ms / kFrames) << "\n";

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, fence, nullptr);
    vkDestroySemaphore(device, render_done, nullptr);
    vkDestroySemaphore(device, img_avail, nullptr);
    vkDestroyCommandPool(device, cmd_pool, nullptr);
    for (auto fb : fbs) vkDestroyFramebuffer(device, fb, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, pl, nullptr);
    vkDestroyShaderModule(device, fsm, nullptr);
    vkDestroyShaderModule(device, vsm, nullptr);
    vkDestroyRenderPass(device, rp, nullptr);
    for (auto iv : views) vkDestroyImageView(device, iv, nullptr);
    vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(instance, surface, nullptr);
    vkDestroyInstance(instance, nullptr);
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_cyport_android_probe_ProbeActivity_runProbes(
    JNIEnv* env,
    jclass /*cls*/,
    jobject surface,
    jstring report_path_j) {
    const char* path_c = env->GetStringUTFChars(report_path_j, nullptr);
    std::string report_path = path_c ? path_c : "";
    if (path_c) env->ReleaseStringUTFChars(report_path_j, path_c);

    ANativeWindow* window = ANativeWindow_fromSurface(env, surface);

    std::ostringstream os;
    run_gate1_execmem(os);
    if (window) {
        run_gate3_vulkan(window, os);
        ANativeWindow_release(window);
    } else {
        os << "ANativeWindow_fromSurface returned null\n";
    }

    std::string full = os.str();
    LOGI("%s", full.c_str());

    if (!report_path.empty()) {
        std::ofstream out(report_path, std::ios::trunc);
        if (out) {
            out << full;
        } else {
            LOGE("Failed to write report to %s", report_path.c_str());
        }
    }

    // Return compact summary for on-screen UI
    std::ostringstream ui;
    std::istringstream lines(full);
    std::string line;
    int shown = 0;
    while (std::getline(lines, line)) {
        if (line.rfind("===", 0) == 0 || line.rfind("[Test", 0) == 0 ||
            line.rfind("[Triangle", 0) == 0 || line.rfind("GPU:", 0) == 0 ||
            line.rfind("Driver:", 0) == 0 || line.rfind("Device api", 0) == 0 ||
            line.rfind("uid=", 0) == 0 || line.rfind("selinux", 0) == 0 ||
            line.rfind("  textureCompression", 0) == 0 || line.rfind("  Heap[", 0) == 0 ||
            line.rfind("  dynamicRendering", 0) == 0) {
            ui << line << "\n";
            ++shown;
        }
    }
    ui << "\nFull report saved to:\n" << report_path << "\n";
    return env->NewStringUTF(ui.str().c_str());
}
