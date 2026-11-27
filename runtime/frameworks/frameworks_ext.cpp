#include "frameworks_ext.hpp"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"

namespace cyport::frameworks {
namespace {

constexpr const char* kTag = "CYP_EXT";

struct AppleCFConstStr {
    void* isa;
    uint64_t flags;
    const char* str;
    uint64_t length;
};

AppleCFConstStr* make_cf_const(const char* s) {
    auto* o = new AppleCFConstStr{objc::lookup_class("NSString"), 0x7c8, s, std::strlen(s)};
    return o;
}

struct CFMutableArr : objc::ObjcObject {
    std::vector<void*> items;
};
struct CFMutableData : objc::ObjcObject {
    std::vector<uint8_t> bytes;
};
struct CFDictShim : objc::ObjcObject {
    std::unordered_map<std::string, void*> kv;
};

struct CFCallBacks {
    int64_t version;
    void* callbacks[5];
};
CFCallBacks g_dummy_callbacks{};

uint8_t g_ns_rect_zero[32] = {};
uint8_t g_ns_exception_ehtype[32] = {};
uint8_t g_cg_color_black[32] = {};
uint8_t g_cg_colorspace_pq[32] = {};

// CoreFoundation missing helpers
void* cf_retain(void* obj) {
    objc::retain_object(static_cast<objc::ObjcObject*>(obj));
    return obj;
}
void* cf_data_create(void*, const uint8_t* bytes, long len) {
    auto* cls = objc::lookup_class("NSData");
    auto* d = static_cast<CFMutableData*>(objc::alloc_object(cls, sizeof(CFMutableData)));
    new (&d->bytes) std::vector<uint8_t>();
    if (bytes && len > 0) d->bytes.assign(bytes, bytes + len);
    return d;
}
const uint8_t* cf_data_get_ptr(CFMutableData* d) {
    return (d && !d->bytes.empty()) ? d->bytes.data() : nullptr;
}
long cf_data_get_len(CFMutableData* d) {
    return d ? static_cast<long>(d->bytes.size()) : 0;
}
uint64_t cf_data_type_id() { return 10; }
uint64_t cf_dict_type_id() { return 11; }
uint64_t cf_number_type_id() { return 12; }
uint64_t cf_get_type_id(objc::ObjcObject* obj) {
    if (!obj || !obj->isa || !obj->isa->name) return 0;
    std::string n(obj->isa->name);
    if (n.find("Data") != std::string::npos) return 10;
    if (n.find("Dict") != std::string::npos) return 11;
    if (n.find("Number") != std::string::npos) return 12;
    return 1;
}
const void* cf_dict_get_value(CFDictShim* d, const void* key) {
    if (!d || !key) return nullptr;
    auto* kstr = static_cast<const AppleCFConstStr*>(key);
    std::string k = (kstr->str) ? kstr->str : "";
    auto it = d->kv.find(k);
    return (it != d->kv.end()) ? it->second : nullptr;
}
void* cf_array_create_mutable(void*, long, void*) {
    auto* cls = objc::lookup_class("NSMutableArray");
    auto* a = static_cast<CFMutableArr*>(objc::alloc_object(cls, sizeof(CFMutableArr)));
    new (&a->items) std::vector<void*>();
    return a;
}
void cf_array_append(CFMutableArr* a, const void* val) {
    if (a) a->items.push_back(const_cast<void*>(val));
}
void* cf_locale_preferred_langs() {
    auto* a = static_cast<CFMutableArr*>(cf_array_create_mutable(nullptr, 1, nullptr));
    a->items.push_back(make_cf_const("en-US"));
    return a;
}
uint32_t cf_bundle_version_number(void*) { return 0x02508000u; }
long cf_string_max_size_for_enc(long len, uint32_t) { return len * 4 + 4; }
long cf_string_get_bytes(void* s, uint64_t loc, uint64_t len, uint32_t, uint8_t, bool, uint8_t* buf, long max_len, long* used) {
    if (!s) return 0;
    const char* p = reinterpret_cast<const char* (*)(void*, objc::SEL)>(objc::cyp_objc_msgSend)(
        s, objc::register_selector("UTF8String"));
    if (!p) return 0;
    size_t slen = std::strlen(p);
    size_t take = (loc < slen) ? std::min<size_t>(len, slen - loc) : 0;
    if (buf && max_len > 0) {
        size_t cp = std::min<size_t>(take, static_cast<size_t>(max_len));
        std::memcpy(buf, p + loc, cp);
        if (used) *used = static_cast<long>(cp);
    } else if (used) {
        *used = static_cast<long>(take);
    }
    return static_cast<long>(take);
}

// libcurl offline stubs
struct CurlEasyStub {
    std::string url;
    long http_code = 0;
};
void* curl_easy_init_shim() { return new CurlEasyStub(); }
void curl_easy_cleanup_shim(CurlEasyStub* c) { delete c; }
int curl_easy_setopt_shim(CurlEasyStub*, int, ...) { return 0; }
int curl_easy_perform_shim(CurlEasyStub*) { return 7 /* CURLE_COULDNT_CONNECT */; }
extern "C" int cyp_curl_easy_getinfo_arg(CurlEasyStub*, int, void* out) {
    if (out) *static_cast<long*>(out) = 0;
    return 0;
}
#if defined(__aarch64__)
extern "C" int cyp_curl_easy_getinfo(CurlEasyStub*, int, ...);
__asm__(
    ".text\n"
    ".align 2\n"
    ".global cyp_curl_easy_getinfo\n"
    "cyp_curl_easy_getinfo:\n"
    "  ldr x2, [sp]\n"
    "  b cyp_curl_easy_getinfo_arg\n"
);
#endif
const char* curl_easy_strerror_shim(int) { return "Offline in CyPort-Android"; }
void* curl_multi_init_shim() { return reinterpret_cast<void*>(1); }
int curl_multi_cleanup_shim(void*) { return 0; }
int curl_multi_add_handle_shim(void*, void*) { return 0; }
int curl_multi_remove_handle_shim(void*, void*) { return 0; }
int curl_multi_perform_shim(void*, int* running) { if (running) *running = 0; return 0; }
void* curl_multi_info_read_shim(void*, int* msgs) { if (msgs) *msgs = 0; return nullptr; }
void* curl_slist_append_shim(void* l, const char*) { return l ? l : reinterpret_cast<void*>(1); }
void curl_slist_free_all_shim(void*) {}

}  // namespace

void register_extended_framework_shims(loader::SymbolResolver& resolver) {
    // CoreFoundation
    auto reg_cf = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("CoreFoundation", name, reinterpret_cast<void*>(ptr));
    };
    reg_cf("_CFRetain", &cf_retain);
    reg_cf("_CFDataCreate", &cf_data_create);
    reg_cf("_CFDataGetBytePtr", &cf_data_get_ptr);
    reg_cf("_CFDataGetLength", &cf_data_get_len);
    reg_cf("_CFDataGetTypeID", &cf_data_type_id);
    reg_cf("_CFDictionaryGetTypeID", &cf_dict_type_id);
    reg_cf("_CFDictionaryGetValue", &cf_dict_get_value);
    reg_cf("_CFNumberGetTypeID", &cf_number_type_id);
    reg_cf("_CFNumberGetValue", +[](void*, int, void* out) -> bool { if (out) *static_cast<int64_t*>(out) = 0; return true; });
    reg_cf("_CFGetTypeID", &cf_get_type_id);
    reg_cf("_CFArrayCreateMutable", &cf_array_create_mutable);
    reg_cf("_CFArrayAppendValue", &cf_array_append);
    reg_cf("_CFLocaleCopyPreferredLanguages", &cf_locale_preferred_langs);
    reg_cf("_CFBundleGetVersionNumber", &cf_bundle_version_number);
    reg_cf("_CFStringGetMaximumSizeForEncoding", &cf_string_max_size_for_enc);
    reg_cf("_CFStringGetBytes", &cf_string_get_bytes);
    reg_cf("_CFStringCreateWithCharacters", +[](void*, const uint16_t*, long) -> void* { return make_cf_const(""); });
    reg_cf("_CFStringCompare", +[](void*, void*, uint64_t) -> long { return 0; });
    reg_cf("_CFURLCreateFromFileSystemRepresentation", +[](void*, const uint8_t* p, long n, bool) -> void* {
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        return make_cf_const(strdup(s.c_str()));
    });
    reg_cf("_CFURLCreateDataAndPropertiesFromResource", +[](void*, void*, void**, void**, void*, int32_t*) -> bool { return false; });
    reg_cf("_CFStreamCreateBoundPair", +[](void*, void** r, void** w, long) { if (r) *r = nullptr; if (w) *w = nullptr; });
    reg_cf("_kCFTypeArrayCallBacks", &g_dummy_callbacks);
    reg_cf("_kCFTypeDictionaryKeyCallBacks", &g_dummy_callbacks);
    reg_cf("_kCFTypeDictionaryValueCallBacks", &g_dummy_callbacks);
    reg_cf("_kCFCopyStringDictionaryKeyCallBacks", &g_dummy_callbacks);
    reg_cf("_OBJC_EHTYPE_$_NSException", g_ns_exception_ehtype);

    // Foundation string constants & geometry helpers
    auto reg_fd = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("Foundation", name, reinterpret_cast<void*>(ptr));
    };
    for (const char* s : {
             "_NSBundleDidLoadNotification", "_NSBundleResourceRequestLowDiskSpaceNotification",
             "_NSDebugDescriptionErrorKey", "_NSFilePathErrorKey", "_NSHelpAnchorErrorKey",
             "_NSLocalizedDescriptionKey", "_NSLocalizedFailureErrorKey", "_NSLocalizedFailureReasonErrorKey",
             "_NSLocalizedRecoveryOptionsErrorKey", "_NSLocalizedRecoverySuggestionErrorKey",
             "_NSProcessInfoPowerStateDidChangeNotification", "_NSProcessInfoThermalStateDidChangeNotification",
             "_NSRecoveryAttempterErrorKey", "_NSStringEncodingErrorKey", "_NSURLErrorKey", "_NSUnderlyingErrorKey"}) {
        reg_fd(s, new void*(make_cf_const(s + 1)));
    }
    reg_fd("_NSZeroRect", g_ns_rect_zero);
    reg_fd("_NSEqualSizes", +[](double w1, double h1, double w2, double h2) -> bool { return w1 == w2 && h1 == h2; });
    reg_fd("_NSIsEmptyRect", +[](double, double, double w, double h) -> bool { return w <= 0 || h <= 0; });
    reg_fd("_NSPointInRect", +[](double px, double py, double rx, double ry, double rw, double rh) -> bool {
        return px >= rx && px <= rx + rw && py >= ry && py <= ry + rh;
    });

    // AppKit constants
    auto reg_ak = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("AppKit", name, reinterpret_cast<void*>(ptr));
    };
    for (const char* s : {
             "_NSApplicationDidChangeScreenParametersNotification", "_NSApplicationDidResignActiveNotification",
             "_NSFontAttributeName", "_NSForegroundColorAttributeName", "_NSImageHintInterpolation",
             "_NSWindowDidBecomeKeyNotification", "_NSWindowDidResignKeyNotification",
             "_NSWindowDidResizeNotification", "_NSWindowWillCloseNotification", "_NSWindowWillExitFullScreenNotification"}) {
        reg_ak(s, new void*(make_cf_const(s + 1)));
    }
    reg_ak("_NSRectFill", +[](double, double, double, double) {});

    // CoreGraphics remaining constants/funcs
    auto reg_cg = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("CoreGraphics", name, reinterpret_cast<void*>(ptr));
    };
    static void* g_cg_color_black_ptr = g_cg_color_black;
    static void* g_cg_colorspace_pq_ptr = g_cg_colorspace_pq;
    reg_cg("_kCGColorBlack", &g_cg_color_black_ptr);
    reg_cg("_kCGColorSpaceITUR_2100_PQ", &g_cg_colorspace_pq_ptr);
    reg_cg("_kCGDisplayShowDuplicateLowResolutionModes", new void*(make_cf_const("kCGDisplayShowDuplicateLowResolutionModes")));
    reg_cg("_CGColorGetConstantColor", +[](void*) -> void* { return g_cg_color_black; });
    reg_cg("_CGColorSpaceCreateWithName", +[](void*) -> void* { return g_cg_colorspace_pq; });
    reg_cg("_CGColorSpaceRelease", +[](void*) {});
    reg_cg("_CGColorSpaceCopyICCData", +[](void*) -> void* { return nullptr; });
    reg_cg("_CGDisplayIOServicePort", +[](uint32_t) -> uint32_t { return 0; });
    reg_cg("_CGDisplayModeGetIOFlags", +[](void*) -> uint32_t { return 0x7u; });
    reg_cg("_CGDisplayModeIsUsableForDesktopGUI", +[](void*) -> bool { return true; });
    reg_cg("_CGEventSourceCreate", +[](int32_t) -> void* { return reinterpret_cast<void*>(1); });
    reg_cg("_CGEventSourceSetLocalEventsSuppressionInterval", +[](void*, double) {});

    // IOKit remaining funcs
    auto reg_io = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("IOKit", name, reinterpret_cast<void*>(ptr));
    };
    reg_io("_IOServiceGetMatchingService", +[](uint32_t, void*) -> uint32_t { return 0; });
    reg_io("_IORegistryEntryIDMatching", +[](uint64_t) -> void* { return nullptr; });
    reg_io("_IORegistryEntryCreateCFProperty", +[](uint32_t, void*, void*, uint32_t) -> void* { return nullptr; });
    reg_io("_IORegistryEntrySearchCFProperty", +[](uint32_t, const char*, void*, void*, uint32_t) -> void* { return nullptr; });
    reg_io("_IONotificationPortCreate", +[](uint32_t) -> void* { return reinterpret_cast<void*>(1); });
    reg_io("_IONotificationPortDestroy", +[](void*) {});
    reg_io("_IONotificationPortSetDispatchQueue", +[](void*, void*) {});
    reg_io("_IOServiceAddInterestNotification", +[](void*, uint32_t, const char*, void*, void*, uint32_t*) -> int { return 0; });
    reg_io("_IODisplayCreateInfoDictionary", +[](uint32_t, uint32_t) -> void* { return nullptr; });
    reg_io("_IODisplayGetFloatParameter", +[](uint32_t, uint32_t, void*, float*) -> int { return -1; });

    // libcurl (offline-safe)
    auto reg_curl = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("libcurl.4.dylib", name, reinterpret_cast<void*>(ptr));
    };
    reg_curl("_curl_global_init_mem", +[](long, void*, void*, void*, void*, void*) -> int { return 0; });
    reg_curl("_curl_global_cleanup", +[]() {});
    reg_curl("_curl_easy_init", &curl_easy_init_shim);
    reg_curl("_curl_easy_cleanup", &curl_easy_cleanup_shim);
    reg_curl("_curl_easy_setopt", &curl_easy_setopt_shim);
    reg_curl("_curl_easy_perform", &curl_easy_perform_shim);
#if defined(__aarch64__)
    reg_curl("_curl_easy_getinfo", &cyp_curl_easy_getinfo);
#else
    reg_curl("_curl_easy_getinfo", &cyp_curl_easy_getinfo_arg);
#endif
    reg_curl("_curl_easy_strerror", &curl_easy_strerror_shim);
    reg_curl("_curl_multi_init", &curl_multi_init_shim);
    reg_curl("_curl_multi_cleanup", &curl_multi_cleanup_shim);
    reg_curl("_curl_multi_add_handle", &curl_multi_add_handle_shim);
    reg_curl("_curl_multi_remove_handle", &curl_multi_remove_handle_shim);
    reg_curl("_curl_multi_perform", &curl_multi_perform_shim);
    reg_curl("_curl_multi_info_read", &curl_multi_info_read_shim);
    reg_curl("_curl_slist_append", &curl_slist_append_shim);
    reg_curl("_curl_slist_free_all", &curl_slist_free_all_shim);

    // SystemConfiguration & Security & CommonCrypto (offline-safe)
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilityCreateWithAddress",
                                          reinterpret_cast<void*>(+[](void*, const void*) -> void* { return reinterpret_cast<void*>(1); }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilityCreateWithName",
                                          reinterpret_cast<void*>(+[](void*, const char*) -> void* { return reinterpret_cast<void*>(1); }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilityGetFlags",
                                          reinterpret_cast<void*>(+[](void*, uint32_t* flags) -> bool { if (flags) *flags = 0; return true; }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilitySetCallback",
                                          reinterpret_cast<void*>(+[](void*, void*, void*) -> bool { return false; }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilityScheduleWithRunLoop",
                                          reinterpret_cast<void*>(+[](void*, void*, void*) -> bool { return false; }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilityUnscheduleFromRunLoop",
                                          reinterpret_cast<void*>(+[](void*, void*, void*) -> bool { return true; }));
    resolver.register_host_library_symbol("SystemConfiguration", "_SCNetworkReachabilitySetDispatchQueue",
                                          reinterpret_cast<void*>(+[](void*, void*) -> bool { return false; }));

    resolver.register_host_symbol("_CCRandomGenerateBytes", reinterpret_cast<void*>(+[](void* bytes, size_t count) -> int32_t {
        if (!bytes && count > 0) return -4300;
        auto* out = static_cast<uint8_t*>(bytes);
        size_t got = 0;
        int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            while (got < count) {
                ssize_t n = ::read(fd, out + got, count - got);
                if (n <= 0) break;
                got += static_cast<size_t>(n);
            }
            ::close(fd);
        }
        while (got < count) {
            out[got] = static_cast<uint8_t>(static_cast<uint64_t>(::clock()) ^ (got * 0x9E3779B97F4A7C15ULL));
            ++got;
        }
        return 0;
    }));
    resolver.register_host_symbol("_CCCrypt", reinterpret_cast<void*>(
        +[](uint32_t, uint32_t, uint32_t, const void*, size_t, const void*, const void*, size_t, void*, size_t, size_t* moved) -> int32_t {
            if (moved) *moved = 0;
            return -4304;  // kCCUnimplemented
        }));

    auto reg_sec = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("Security", name, reinterpret_cast<void*>(ptr));
    };
    static void* g_sec_kSecAttrLabel = make_cf_const("labl");
    static void* g_sec_kSecClass = make_cf_const("class");
    static void* g_sec_kSecClassIdentity = make_cf_const("idnt");
    static void* g_sec_kSecImportItemIdentity = make_cf_const("identity");
    static void* g_sec_kSecMatchLimit = make_cf_const("mLim");
    static void* g_sec_kSecMatchLimitAll = make_cf_const("mLmA");
    static void* g_sec_kSecMatchPolicy = make_cf_const("mPol");
    static void* g_sec_kSecReturnRef = make_cf_const("r_Ref");
    reg_sec("_kSecAttrLabel", &g_sec_kSecAttrLabel);
    reg_sec("_kSecClass", &g_sec_kSecClass);
    reg_sec("_kSecClassIdentity", &g_sec_kSecClassIdentity);
    reg_sec("_kSecImportItemIdentity", &g_sec_kSecImportItemIdentity);
    reg_sec("_kSecMatchLimit", &g_sec_kSecMatchLimit);
    reg_sec("_kSecMatchLimitAll", &g_sec_kSecMatchLimitAll);
    reg_sec("_kSecMatchPolicy", &g_sec_kSecMatchPolicy);
    reg_sec("_kSecReturnRef", &g_sec_kSecReturnRef);
    reg_sec("_SecCertificateGetTypeID", +[]() -> unsigned long { return 300u; });
    reg_sec("_SecCertificateCreateWithData", +[](const void*, const void*) -> void* { return nullptr; });
    reg_sec("_SecCertificateCopyCommonName", +[](const void*, const void** out) -> int32_t { if (out) *out = nullptr; return -25300; });
    reg_sec("_SecCertificateCopyLongDescription", +[](const void*, const void*, const void** err) -> void* { if (err) *err = nullptr; return nullptr; });
    reg_sec("_SecIdentityCopyCertificate", +[](const void*, const void** out) -> int32_t { if (out) *out = nullptr; return -25300; });
    reg_sec("_SecItemCopyMatching", +[](const void*, void** res) -> int32_t { if (res) *res = nullptr; return -25300; });
    reg_sec("_SecPolicyCreateSSL", +[](uint8_t, const void*) -> void* { return reinterpret_cast<void*>(1); });
    reg_sec("_SecTrustGetCertificateCount", +[](const void*) -> long { return 0; });
    reg_sec("_SecTrustGetCertificateAtIndex", +[](const void*, long) -> const void* { return nullptr; });
    reg_sec("_SecTrustSetAnchorCertificates", +[](const void*, const void*) -> int32_t { return 0; });
    reg_sec("_SecTrustSetAnchorCertificatesOnly", +[](const void*, uint8_t) -> int32_t { return 0; });
    reg_sec("_SecTrustCopyPublicKey", +[](const void*) -> void* { return nullptr; });
    reg_sec("_SecTrustEvaluate", +[](const void*, uint32_t* res) -> int32_t { if (res) *res = 5u; return 0; });
    reg_sec("_SSLCreateContext", +[](const void*, int, int) -> void* { return reinterpret_cast<void*>(1); });
    reg_sec("_SSLClose", +[](void*) -> int32_t { return 0; });
    reg_sec("_SSLSetIOFuncs", +[](void*, void*, void*) -> int32_t { return 0; });
    reg_sec("_SSLSetConnection", +[](void*, const void*) -> int32_t { return 0; });
    reg_sec("_SSLSetPeerDomainName", +[](void*, const char*, size_t) -> int32_t { return 0; });
    reg_sec("_SSLSetPeerID", +[](void*, const void*, size_t) -> int32_t { return 0; });
    reg_sec("_SSLSetProtocolVersionMin", +[](void*, int) -> int32_t { return 0; });
    reg_sec("_SSLSetProtocolVersionMax", +[](void*, int) -> int32_t { return 0; });
    reg_sec("_SSLSetSessionOption", +[](void*, int, uint8_t) -> int32_t { return 0; });
    reg_sec("_SSLSetALPNProtocols", +[](void*, const void*) -> int32_t { return 0; });
    reg_sec("_SSLCopyALPNProtocols", +[](void*, void** arr) -> int32_t { if (arr) *arr = cf_array_create_mutable(nullptr, 0, nullptr); return 0; });
    reg_sec("_SSLSetCertificate", +[](void*, const void*) -> int32_t { return 0; });
    reg_sec("_SSLSetEnabledCiphers", +[](void*, const uint16_t*, size_t) -> int32_t { return 0; });
    reg_sec("_SSLGetNumberSupportedCiphers", +[](void*, size_t* num) -> int32_t { if (num) *num = 1; return 0; });
    reg_sec("_SSLGetSupportedCiphers", +[](void*, uint16_t* c, size_t* num) -> int32_t { if (c && num && *num >= 1) c[0] = 0xC02Fu; if (num) *num = 1; return 0; });
    reg_sec("_SSLGetSessionState", +[](void*, int* st) -> int32_t { if (st) *st = 3; return 0; });
    reg_sec("_SSLGetNegotiatedCipher", +[](void*, uint16_t* c) -> int32_t { if (c) *c = 0; return 0; });
    reg_sec("_SSLGetNegotiatedProtocolVersion", +[](void*, int* p) -> int32_t { if (p) *p = 0; return 0; });
    reg_sec("_SSLGetBufferedReadSize", +[](void*, size_t* sz) -> int32_t { if (sz) *sz = 0; return 0; });
    reg_sec("_SSLCopyPeerTrust", +[](void*, void** t) -> int32_t { if (t) *t = nullptr; return -9800; });
    reg_sec("_SSLHandshake", +[](void*) -> int32_t { return -9806; });
    reg_sec("_SSLRead", +[](void*, void*, size_t, size_t* p) -> int32_t { if (p) *p = 0; return -9806; });
    reg_sec("_SSLWrite", +[](void*, const void*, size_t, size_t* p) -> int32_t { if (p) *p = 0; return -9806; });
    resolver.register_host_symbol("_DNSServiceRegister", reinterpret_cast<void*>(
        +[](void** sd, uint32_t, uint32_t, const char*, const char*, const char*, const char*, uint16_t, uint16_t, const void*, void*, void*) -> int32_t {
            if (sd) *sd = nullptr;
            return -65563;
        }));
    resolver.register_host_symbol("_DNSServiceRefDeallocate", reinterpret_cast<void*>(+[](void*) {}));

    // QuartzCore & Metal constants
    static uint64_t g_ca_const = 0;
    resolver.register_host_library_symbol("QuartzCore", "_kCAFilterLinear", &g_ca_const);
    resolver.register_host_library_symbol("QuartzCore", "_kCAGravityResizeAspect", &g_ca_const);
    // Seconds on the mach_absolute_time clock (CLOCK_MONOTONIC here). Was a constant 0.0: any frame pacing
    // or delta-time logic built on it saw time standing still.
    resolver.register_host_library_symbol("QuartzCore", "_CACurrentMediaTime",
                                          reinterpret_cast<void*>(+[]() -> double {
                                              timespec ts{};
                                              clock_gettime(CLOCK_MONOTONIC, &ts);
                                              return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
                                          }));
    resolver.register_host_library_symbol("QuartzCore", "_CAFrameRateRangeMake",
                                          reinterpret_cast<void*>(+[](float min, float max, float pref) {
                                              struct Range { float a, b, c; };
                                              return Range{min, max, pref};
                                          }));

    // libbz2
    resolver.register_host_library_symbol("libbz2.1.0.dylib", "_BZ2_bzDecompressInit",
                                          reinterpret_cast<void*>(+[](void*, int, int) -> int { return -5 /* BZ_MEM_ERROR */; }));
    resolver.register_host_library_symbol("libbz2.1.0.dylib", "_BZ2_bzDecompress",
                                          reinterpret_cast<void*>(+[](void*) -> int { return -5; }));
    resolver.register_host_library_symbol("libbz2.1.0.dylib", "_BZ2_bzDecompressEnd",
                                          reinterpret_cast<void*>(+[](void*) -> int { return 0; }));
}

}  // namespace cyport::frameworks
