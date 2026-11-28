#include "cp2077_cvars.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include "../core/logger.hpp"

namespace cyport::game::cvars {
namespace {

constexpr const char* kTag = "CYP_CVAR";

// Offsets from the image base (vmaddr - 0x100000000) in the game build this runtime targets. attach() compares
// the constructor's instruction words first: another build gets no offsets at all.
constexpr uintptr_t kCtorOff = 0x12BE4A4;  // config variable base constructor (stores vtable, name, group, flags)
constexpr uint32_t kCtorWords[7] = {0xD0032DE8, 0x91066108, 0xA9000808, 0xA901FC1F,
                                    0xF9000801, 0x3900A003, 0xD65F03C0};
constexpr uintptr_t kSystemSlotOff = 0x77A6A08;  // GOT slot -> global that holds the config system (0x1012c2468)
constexpr uintptr_t kVtBool = 0x781CE78;
constexpr uintptr_t kVtFloat = 0x781CDF8;
constexpr uintptr_t kVtInt = 0x78278C8;
// vtable slot 4 ("set from string") of the three types: identifies variables of a derived class by their setter.
constexpr uintptr_t kSetBool = 0xF9654C;
constexpr uintptr_t kSetFloat = 0xF9163C;
constexpr uintptr_t kSetInt = 0x104E490;

constexpr size_t kOffName = 0x08;
constexpr size_t kOffGroup = 0x10;
constexpr size_t kOffBool = 0x29;
constexpr size_t kOffNum = 0x2C;
constexpr size_t kOffMin = 0x30;
constexpr size_t kOffMax = 0x34;
constexpr size_t kOffRanged = 0x3C;
constexpr size_t kVarSize = 0x40;

struct Entry {
    uintptr_t var = 0;
    Type type = Type::Unknown;
    bool overridden = false;
    Mode mode = Mode::Absolute;
    float arg = 0.0f;
    float applied = 0.0f;  // what the override wrote (after the variable's own range clamp)
    float game = 0.0f;     // the game's value under the override
    uint32_t rewrites = 0;
};

std::mutex g_mtx;
uintptr_t g_base = 0;
size_t g_span = 0;
bool g_usable = false;
bool g_enforcer_started = false;
std::unordered_map<std::string, Entry> g_vars;  // "group/name" -> resolved variable
std::unordered_set<std::string> g_missing;      // logged once each

bool in_image(uintptr_t p, size_t n) { return p >= g_base && n <= g_span && p - g_base <= g_span - n; }

// Reads memory that may not be mapped (the registry lives on the game's heap): never faults.
bool peek(uintptr_t addr, void* out, size_t n) {
    struct iovec local{out, n};
    struct iovec remote{reinterpret_cast<void*>(addr), n};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == static_cast<ssize_t>(n);
}

bool image_str_eq(uintptr_t p, const char* expect) {
    const size_t n = std::strlen(expect) + 1;
    return in_image(p, n) && std::memcmp(reinterpret_cast<const char*>(p), expect, n) == 0;
}

uint32_t fnv1a(uint32_t h, const char* s) {
    for (; *s; ++s) h = (h ^ static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(*s)))) * 0x01000193u;
    return h;
}

// The config system object, or 0 while the game has not created it yet.
uintptr_t config_system() {
    uintptr_t global = 0, sys = 0;
    if (!peek(g_base + kSystemSlotOff, &global, sizeof(global)) || !in_image(global, sizeof(uintptr_t))) return 0;
    if (!peek(global, &sys, sizeof(sys))) return 0;
    return sys;
}

// Walks the registry (hash map at config system + 0x10, layout from the game's insert at 0x1012bf114):
//   +0x00 u32* buckets   +0x08 u32 size   +0x0C u32 bucket count   +0x10 entries   +0x1C u32 entry stride
//   entry: +0x00 u32 next (-1 = end)   +0x04 u32 hash   +0x08 u32 key (the same hash)   +0x10 variable
uintptr_t find_var(const char* group, const char* name, const char** why) {
    const uintptr_t sys = config_system();
    if (!sys) {
        *why = "the game has not created its config system yet";
        return 0;
    }
    uintptr_t reg = 0;
    struct {
        uint64_t buckets;
        uint32_t size;
        uint32_t nbuckets;
        uint64_t entries;
        uint32_t pad;
        uint32_t stride;
    } map{};
    if (!peek(sys + 0x10, &reg, sizeof(reg)) || !peek(reg, &map, sizeof(map)) || map.nbuckets == 0 ||
        map.nbuckets > (1u << 24) || map.stride < 0x18 || map.stride > 0x100) {
        *why = "the registry does not look like the expected hash map";
        return 0;
    }
    const uint32_t hash = fnv1a(fnv1a(0x811C9DC5u, group), name);
    uint32_t idx = 0xFFFFFFFFu;
    if (!peek(map.buckets + 4ull * (hash % map.nbuckets), &idx, sizeof(idx))) {
        *why = "the registry's bucket array is not readable";
        return 0;
    }
    for (uint32_t steps = 0; idx != 0xFFFFFFFFu && steps < 65536; ++steps) {
        const uintptr_t e = map.entries + static_cast<uint64_t>(idx) * map.stride;
        uint32_t hdr[3];
        uintptr_t var = 0;
        if (!peek(e, hdr, sizeof(hdr))) break;
        if (hdr[1] == hash && hdr[2] == hash && peek(e + 0x10, &var, sizeof(var)) && in_image(var, kVarSize) &&
            image_str_eq(*reinterpret_cast<const uintptr_t*>(var + kOffName), name) &&
            image_str_eq(*reinterpret_cast<const uintptr_t*>(var + kOffGroup), group)) {
            return var;
        }
        idx = hdr[0];
    }
    *why = "no variable with this group and name is registered";
    return 0;
}

Type detect_type(uintptr_t var, uintptr_t* vtable_off) {
    const uintptr_t vt = *reinterpret_cast<const uintptr_t*>(var);
    *vtable_off = vt - g_base;
    if (vt == g_base + kVtBool) return Type::Bool;
    if (vt == g_base + kVtFloat) return Type::Float;
    if (vt == g_base + kVtInt) return Type::Int;
    if (!in_image(vt, 0x30)) return Type::Unknown;
    const uintptr_t setter = *reinterpret_cast<const uintptr_t*>(vt + 0x20);
    if (setter == g_base + kSetBool) return Type::Bool;
    if (setter == g_base + kSetFloat) return Type::Float;
    if (setter == g_base + kSetInt) return Type::Int;
    return Type::Unknown;
}

const char* type_name(Type t) {
    switch (t) {
        case Type::Bool: return "bool";
        case Type::Int: return "int";
        case Type::Float: return "float";
        default: return "unknown";
    }
}

float read_value(const Entry& e) {
    switch (e.type) {
        case Type::Bool: return *reinterpret_cast<const volatile uint8_t*>(e.var + kOffBool) ? 1.0f : 0.0f;
        case Type::Int: return static_cast<float>(*reinterpret_cast<const volatile int32_t*>(e.var + kOffNum));
        case Type::Float: return *reinterpret_cast<const volatile float*>(e.var + kOffNum);
        default: return 0.0f;
    }
}

// Same clamp as the game's own setters (0x100f9163c): only when the variable was declared with a range.
void write_value(const Entry& e, float v) {
    const bool ranged = *reinterpret_cast<const uint8_t*>(e.var + kOffRanged) == 1;
    switch (e.type) {
        case Type::Bool:
            *reinterpret_cast<volatile uint8_t*>(e.var + kOffBool) = v != 0.0f ? 1 : 0;
            break;
        case Type::Int: {
            int32_t i = static_cast<int32_t>(v < 0 ? v - 0.5f : v + 0.5f);
            if (ranged) {
                const int32_t lo = *reinterpret_cast<const int32_t*>(e.var + kOffMin);
                const int32_t hi = *reinterpret_cast<const int32_t*>(e.var + kOffMax);
                if (i < lo) i = lo;
                if (i > hi) i = hi;
            }
            *reinterpret_cast<volatile int32_t*>(e.var + kOffNum) = i;
            break;
        }
        case Type::Float: {
            if (ranged) {
                const float lo = *reinterpret_cast<const float*>(e.var + kOffMin);
                const float hi = *reinterpret_cast<const float*>(e.var + kOffMax);
                if (v < lo) v = lo;
                if (v > hi) v = hi;
            }
            *reinterpret_cast<volatile float*>(e.var + kOffNum) = v;
            break;
        }
        default:
            break;
    }
}

float target_of(const Entry& e) { return e.mode == Mode::Scale ? e.game * e.arg : e.arg; }

Entry* lookup_locked(const char* group, const char* name, Type hint) {
    if (!g_usable || !group || !name) return nullptr;
    const std::string key = std::string(group) + "/" + name;
    if (auto it = g_vars.find(key); it != g_vars.end()) return &it->second;
    const char* why = "";
    const uintptr_t var = find_var(group, name, &why);
    if (!var) {
        // "Not created yet" is a matter of time, not a missing variable: nothing to remember.
        if (config_system() != 0 && g_missing.insert(key).second) {
            CYP_LOGW(kTag, "Config variable %s not available: %s", key.c_str(), why);
        }
        return nullptr;
    }
    Entry e;
    e.var = var;
    uintptr_t vt_off = 0;
    e.type = detect_type(var, &vt_off);
    if (e.type == Type::Unknown) {
        if (hint == Type::Unknown) {
            if (g_missing.insert(key).second) {
                CYP_LOGW(kTag, "Config variable %s has an unlisted type (vtable at image+0x%llx): left alone",
                         key.c_str(), static_cast<unsigned long long>(vt_off));
            }
            return nullptr;
        }
        e.type = hint;
        CYP_LOGI(kTag, "Config variable %s: vtable at image+0x%llx is not one of the three listed types, treated "
                 "as %s (the caller's type)", key.c_str(), static_cast<unsigned long long>(vt_off), type_name(hint));
    }
    e.game = read_value(e);
    return &g_vars.emplace(key, e).first->second;
}

// The game writes these variables itself when its settings are applied (boot, the options menu). An overridden
// variable that no longer holds our value was set by the game: that value is the new base of the override.
void enforcer_main() {
    for (;;) {
        usleep(500 * 1000);
        std::lock_guard lock(g_mtx);
        for (auto& [key, e] : g_vars) {
            if (!e.overridden) continue;
            const float cur = read_value(e);
            if (cur == e.applied) continue;
            e.game = cur;
            write_value(e, target_of(e));
            e.applied = read_value(e);
            if (++e.rewrites == 1 || e.rewrites % 50 == 0) {
                CYP_LOGI(kTag, "Config variable %s: the game set %g, override %g written again (%u time(s))",
                         key.c_str(), static_cast<double>(cur), static_cast<double>(e.applied), e.rewrites);
            }
        }
    }
}

// --- Command file -------------------------------------------------------------------------------------------
// "<log dir>/cyport_cvars.txt": one command per line, applied when the game's config system exists and again
// whenever the file changes. It is how a variable gets tried out from adb while the game runs (echo a line into
// the file, read the answer in the log) and it doubles as a place for overrides no preset covers.
//   set   Group/Sub/Name value [b|i|f]     the value itself
//   scale Group/Sub/Name factor [b|i|f]    the game's own value times factor
//   reset Group/Sub/Name                   back to the game's value
//   get   Group/Sub/Name [b|i|f]           print the value
// The optional letter is the type to assume for a variable of an unlisted class. '#' and ';' start a comment.
Type type_from_letter(const char* s) {
    switch (s ? s[0] : '\0') {
        case 'b': return Type::Bool;
        case 'i': return Type::Int;
        case 'f': return Type::Float;
        default: return Type::Unknown;
    }
}

void run_command_line(const char* line) {
    char verb[16] = "", path[160] = "", a[32] = "", b[8] = "";
    const int n = std::sscanf(line, "%15s %159s %31s %7s", verb, path, a, b);
    if (n < 2 || verb[0] == '#' || verb[0] == ';') return;
    char* slash = std::strrchr(path, '/');
    if (!slash || slash == path || slash[1] == '\0') {
        CYP_LOGW(kTag, "Command file: '%s' is not Group/Name", path);
        return;
    }
    *slash = '\0';
    const char* group = path;
    const char* name = slash + 1;
    if (std::strcmp(verb, "reset") == 0) {
        if (!reset(group, name)) CYP_LOGI(kTag, "Command file: %s/%s has no override to reset", group, name);
    } else if (std::strcmp(verb, "get") == 0) {
        const Value v = get(group, name, type_from_letter(n >= 3 ? a : nullptr));
        if (v.found) {
            CYP_LOGI(kTag, "Command file: %s/%s (%s) = %g%s", group, name, type_name(v.type),
                     static_cast<double>(v.current), v.overridden ? " (overridden)" : "");
        } else {
            CYP_LOGW(kTag, "Command file: %s/%s not available", group, name);
        }
    } else if ((std::strcmp(verb, "set") == 0 || std::strcmp(verb, "scale") == 0) && n >= 3) {
        char* end = nullptr;
        const float value = std::strtof(a, &end);
        if (end == a) {
            CYP_LOGW(kTag, "Command file: '%s' is not a number (%s %s/%s)", a, verb, group, name);
            return;
        }
        if (!set(group, name, type_from_letter(n >= 4 ? b : nullptr), verb[1] == 'c' ? Mode::Scale : Mode::Absolute,
                 value)) {
            CYP_LOGW(kTag, "Command file: %s %s/%s failed (variable not available)", verb, group, name);
        }
    } else {
        CYP_LOGW(kTag, "Command file: unknown command '%s'", verb);
    }
}

void command_file_main(std::string path) {
    int64_t seen_mtime_ns = -1;
    off_t seen_size = -1;
    for (;;) {
        usleep(500 * 1000);
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            seen_mtime_ns = -1;
            seen_size = -1;
            continue;
        }
        const int64_t mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL + st.st_mtim.tv_nsec;
        if (mtime_ns == seen_mtime_ns && st.st_size == seen_size) continue;
        if (!ready()) continue;  // the game has no config system yet: the file is read once it has
        seen_mtime_ns = mtime_ns;
        seen_size = st.st_size;
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        CYP_LOGI(kTag, "Command file %s (%lld bytes):", path.c_str(), static_cast<long long>(st.st_size));
        char line[256];
        while (std::fgets(line, sizeof(line), f)) run_command_line(line);
        std::fclose(f);
    }
}

}  // namespace

void attach(uintptr_t image_base, size_t image_span, const char* command_file) {
    std::lock_guard lock(g_mtx);
    g_base = image_base;
    g_span = image_span;
    g_usable = false;
    if (!in_image(image_base + kCtorOff, sizeof(kCtorWords)) || !in_image(image_base + kSystemSlotOff, 8)) {
        CYP_LOGW(kTag, "Config variables: the image (%p, span 0x%zx) does not reach the expected offsets; in-game "
                 "graphics presets are off", reinterpret_cast<void*>(image_base), image_span);
        return;
    }
    if (std::memcmp(reinterpret_cast<const void*>(image_base + kCtorOff), kCtorWords, sizeof(kCtorWords)) != 0) {
        const auto* w = reinterpret_cast<const uint32_t*>(image_base + kCtorOff);
        CYP_LOGW(kTag, "Config variables: the constructor at image+0x%llx is %08x %08x %08x ..., not the known game "
                 "build's; in-game graphics presets are off",
                 static_cast<unsigned long long>(kCtorOff), w[0], w[1], w[2]);
        return;
    }
    g_usable = true;
    CYP_LOGI(kTag, "Config variables: game build recognised (image %p, %zu MiB); the registry is read on demand",
             reinterpret_cast<void*>(image_base), image_span >> 20);
    if (command_file && command_file[0] != '\0') {
        std::thread(command_file_main, std::string(command_file)).detach();
        CYP_LOGI(kTag, "Config variables: commands are read from %s (set / scale / reset / get Group/Name ...)",
                 command_file);
    }
}

bool ready() {
    std::lock_guard lock(g_mtx);
    return g_usable && config_system() != 0;
}

Value get(const char* group, const char* name, Type hint) {
    std::lock_guard lock(g_mtx);
    Value v;
    const Entry* e = lookup_locked(group, name, hint);
    if (!e) return v;
    v.found = true;
    v.type = e->type;
    v.current = read_value(*e);
    v.overridden = e->overridden;
    v.game = e->overridden ? e->game : v.current;
    return v;
}

bool set(const char* group, const char* name, Type hint, Mode mode, float arg) {
    std::lock_guard lock(g_mtx);
    Entry* e = lookup_locked(group, name, hint);
    if (!e) return false;
    const float cur = read_value(*e);
    if (!e->overridden || cur != e->applied) e->game = cur;  // first override, or the game changed it meanwhile
    e->overridden = true;
    e->mode = mode;
    e->arg = arg;
    write_value(*e, target_of(*e));
    e->applied = read_value(*e);
    CYP_LOGI(kTag, "Config variable %s/%s (%s) = %g (game value %g%s)", group, name, type_name(e->type),
             static_cast<double>(e->applied), static_cast<double>(e->game),
             mode == Mode::Scale ? ", scaled" : "");
    if (!g_enforcer_started) {
        g_enforcer_started = true;
        std::thread(enforcer_main).detach();
    }
    return true;
}

bool reset(const char* group, const char* name) {
    std::lock_guard lock(g_mtx);
    if (!g_usable || !group || !name) return false;
    const auto it = g_vars.find(std::string(group) + "/" + name);
    if (it == g_vars.end() || !it->second.overridden) return false;
    Entry& e = it->second;
    // If the game wrote its own value after our last check, that value stays.
    if (read_value(e) == e.applied) write_value(e, e.game);
    e.overridden = false;
    CYP_LOGI(kTag, "Config variable %s/%s back to the game's value %g", group, name,
             static_cast<double>(read_value(e)));
    return true;
}

}  // namespace cyport::game::cvars
