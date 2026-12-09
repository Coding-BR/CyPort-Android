#include "frameworks_ext.hpp"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <limits>
#include <mutex>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"
#include "frameworks_core.hpp"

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
// _OBJC_EHTYPE_$_NSException: objc4's objc_ehtype_t {vtable, name, cls}, which sits where the C++ personality expects
// a std::type_info {vptr, __type_name}. ___objc_personality_v0 is __gxx_personality_v0 (objc_runtime.cpp), which calls
// can_catch() on this "type" when a C++ exception unwinds through a @catch (NSException *) clause (the Wwise
// AVAudioEngine sink has four). The vptr is therefore a real host __class_type_info vtable: its can_catch() compares
// type_info identity / name, and the name pointer below is no C++ type's, so the answer is "no" for every C++
// exception, as objc4's EHTYPE answers for non-ObjC exceptions. No ObjC exception is ever thrown here
// (objc_exception_throw is not provided). Until the runtime audit of 2026-11-30 this was 32 zero bytes: a null vptr,
// harmless only because the personality never got as far as a catch clause.
struct ObjcEhType {
    const void* vtable;
    const char* name;
    void* cls;
};
struct NSExceptionEhTypeTag {};  // non-polymorphic class: typeid() is a __cxxabiv1::__class_type_info
ObjcEhType g_ns_exception_ehtype{};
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
// true the first time (what, value) comes by: "logged once" for values that are no objects (encodings, number types,
// option flags).
bool first_time(const char* what, uint64_t value) {
    static std::mutex s_mtx;
    static std::unordered_set<std::string> s_seen;
    char key[48];
    std::snprintf(key, sizeof(key), "%p:%llx", static_cast<const void*>(what), static_cast<unsigned long long>(value));
    std::lock_guard lock(s_mtx);
    return s_seen.size() < 1024 && s_seen.insert(key).second;
}

// "game vm 0x..." or the host address of a shim's caller, for log lines.
std::string caller_text(const void* caller) {
    char text[48];
    if (const uint64_t vm = objc::game_vm_address(caller)) {
        std::snprintf(text, sizeof(text), "game vm 0x%llx", static_cast<unsigned long long>(vm));
    } else {
        std::snprintf(text, sizeof(text), "%p", caller);
    }
    return text;
}

// Type ids: this runtime's own numbering (data / dictionary / number are what the game's _CF*GetTypeID imports return).
constexpr uint64_t kTypeIdString = 7, kTypeIdData = 10, kTypeIdDictionary = 11, kTypeIdNumber = 12,
                   kTypeIdArray = 19, kTypeIdBoolean = 21, kTypeIdOther = 1;
uint64_t cf_data_type_id() { return kTypeIdData; }
uint64_t cf_dict_type_id() { return kTypeIdDictionary; }
uint64_t cf_number_type_id() { return kTypeIdNumber; }
// CFGetTypeID by what the object is. Until the runtime audit of 2026-11-30 it searched the class name for "Data" /
// "Dict" / "Number" after reading an isa from whatever it was given (a string said 1, kCFBooleanTrue read a byte).
uint64_t cf_get_type_id(const void* obj) {
    switch (cf_kind_of(obj)) {
        case CfKind::kNull: return 0;
        case CfKind::kString: return kTypeIdString;
        case CfKind::kData: return kTypeIdData;
        case CfKind::kDictionary: return kTypeIdDictionary;
        case CfKind::kNumber: return kTypeIdNumber;
        case CfKind::kArray: return kTypeIdArray;
        case CfKind::kBoolean: return kTypeIdBoolean;
        case CfKind::kOther: break;
    }
    cf_log_once_per_class("CFGetTypeID of an object of no CF type known here (returns 1)", obj,
                          __builtin_return_address(0));
    return kTypeIdOther;
}
// Keys go through cf_dictionary_key like every other dictionary shim; this read any key as a constant string's
// +16 char pointer before the runtime audit of 2026-11-30.
const void* cf_dict_get_value(void* d, const void* key) {
    if (!d || !key) return nullptr;
    if (cf_kind_of(d) != CfKind::kDictionary) {
        cf_log_once_per_class("CFDictionaryGetValue on a non-dictionary (returns NULL)", d, __builtin_return_address(0));
        return nullptr;
    }
    const auto* dict = static_cast<const CFDictShim*>(d);
    auto it = dict->kv.find(cf_dictionary_key(key));
    return (it != dict->kv.end()) ? it->second : nullptr;
}

// --- CFNumberGetValue -----------------------------------------------------------------------------------------------
// Integer result with C semantics: float sources truncate toward zero and clamp at the limits, integer sources
// wrap; false unless the value came through exactly.
template <typename T>
bool convert_int(const CfNumberValue& v, T* r) {
    using L = std::numeric_limits<T>;
    if (v.is_float) {
        const double d = v.f;
        const double hi = std::ldexp(1.0, L::digits);  // first value above L::max(); L::min() == -hi
        if (std::isnan(d)) {
            *r = 0;
            return false;
        }
        if (d >= hi) {
            *r = L::max();
            return false;
        }
        if (d < -hi) {
            *r = L::min();
            return false;
        }
        *r = static_cast<T>(d);
        return static_cast<double>(*r) == d;
    }
    if (v.is_unsigned) {
        const auto u = static_cast<uint64_t>(v.i);
        *r = static_cast<T>(u);
        return u <= static_cast<uint64_t>(L::max());
    }
    *r = static_cast<T>(v.i);
    return v.i >= static_cast<int64_t>(L::min()) && v.i <= static_cast<int64_t>(L::max());
}
template <typename F>
bool convert_float(const CfNumberValue& v, F* r) {
    const double lim = std::ldexp(1.0, 63);
    if (v.is_float) {
        *r = static_cast<F>(v.f);
        return std::isnan(v.f) || static_cast<double>(*r) == v.f;
    }
    if (v.is_unsigned) {
        const auto u = static_cast<uint64_t>(v.i);
        *r = static_cast<F>(u);
        return static_cast<double>(*r) < 2.0 * lim && static_cast<uint64_t>(*r) == u;
    }
    *r = static_cast<F>(v.i);
    return static_cast<double>(*r) < lim && static_cast<double>(*r) >= -lim && static_cast<int64_t>(*r) == v.i;
}
template <typename T>
bool store_number(void* out, const CfNumberValue& v, bool (*convert)(const CfNumberValue&, T*)) {
    T r{};
    const bool exact = convert(v, &r);
    if (out) std::memcpy(out, &r, sizeof(r));
    return exact;
}

// CFNumberGetValue(number, theType, valuePtr): converts to theType and writes exactly that type's size; false when
// the conversion is lossy or out of range (CF then passes back an approximation, as here). Until the runtime audit of
// 2026-11-30 it wrote an int64 0 whatever the number and type (8 bytes into a 4-byte kCFNumberSInt32Type or
// kCFNumberFloatType variable) and returned true.
bool cf_number_get_value(void* number, long type, void* out) {
    CfNumberValue v;
    const bool is_number = cf_number_value(number, &v);
    if (!is_number) {
        cf_log_once_per_class("CFNumberGetValue on a non-number (passes back 0, returns false)", number,
                              __builtin_return_address(0));
    }
    bool exact = false;
    switch (type) {
        case 1:   // kCFNumberSInt8Type
        case 7:   // kCFNumberCharType
            exact = store_number<int8_t>(out, v, &convert_int<int8_t>);
            break;
        case 2:   // kCFNumberSInt16Type
        case 8:   // kCFNumberShortType
            exact = store_number<int16_t>(out, v, &convert_int<int16_t>);
            break;
        case 3:   // kCFNumberSInt32Type
        case 9:   // kCFNumberIntType
            exact = store_number<int32_t>(out, v, &convert_int<int32_t>);
            break;
        case 4:   // kCFNumberSInt64Type
        case 10:  // kCFNumberLongType (LP64)
        case 11:  // kCFNumberLongLongType
        case 14:  // kCFNumberCFIndexType
        case 15:  // kCFNumberNSIntegerType
            exact = store_number<int64_t>(out, v, &convert_int<int64_t>);
            break;
        case 5:   // kCFNumberFloat32Type
        case 12:  // kCFNumberFloatType
            exact = store_number<float>(out, v, &convert_float<float>);
            break;
        case 6:   // kCFNumberFloat64Type
        case 13:  // kCFNumberDoubleType
        case 16:  // kCFNumberCGFloatType (double on 64-bit)
            exact = store_number<double>(out, v, &convert_float<double>);
            break;
        default:
            if (first_time("CFNumberGetValue type", static_cast<uint64_t>(type))) {
                CYP_LOGW(kTag, "CFNumberGetValue: unknown CFNumberType %ld (nothing written, returns false), called "
                         "from %s", type, caller_text(__builtin_return_address(0)).c_str());
            }
            return false;
    }
    return is_number && exact;
}

// --- CFString ---------------------------------------------------------------------------------------------------
// CFStringCompare(a, b, compareOptions): kCFCompareLessThan / EqualTo / GreaterThan (-1 / 0 / 1) over UTF-16 units,
// the order of CF's non-localized compare. Honoured: kCFCompareCaseInsensitive (1), kCFCompareNumerically (64: digit
// runs compare by value) and kCFCompareForcedOrdering (512: strings equal under those still get an order).
// kCFCompareBackwards (4) and kCFCompareAnchored (8) do not apply to a whole-string compare and CF ignores them too.
// kCFCompareNonliteral (16), kCFCompareLocalized (32), kCFCompareDiacriticInsensitive (128),
// kCFCompareWidthInsensitive (256) and unknown bits are logged once per combination and compared literally. Until
// the runtime audit of 2026-11-30 every pair compared equal.
uint32_t fold_case(uint32_t c) {
    if (c < 0x80) return (c >= 'A' && c <= 'Z') ? c + 32 : c;
    if (c >= 0xD800 && c <= 0xDFFF) return c;
    return static_cast<uint32_t>(std::towlower(static_cast<wint_t>(c)));
}
int compare_utf16(const std::u16string& x, const std::u16string& y, bool fold, bool numeric) {
    auto is_digit = [](char16_t c) { return c >= u'0' && c <= u'9'; };
    size_t i = 0, j = 0;
    while (i < x.size() && j < y.size()) {
        if (numeric && is_digit(x[i]) && is_digit(y[j])) {
            size_t a = i, b = j;
            while (i < x.size() && is_digit(x[i])) ++i;
            while (j < y.size() && is_digit(y[j])) ++j;
            while (a + 1 < i && x[a] == u'0') ++a;  // leading zeros do not count
            while (b + 1 < j && y[b] == u'0') ++b;
            if (i - a != j - b) return (i - a) < (j - b) ? -1 : 1;
            for (; a < i; ++a, ++b) {
                if (x[a] != y[b]) return x[a] < y[b] ? -1 : 1;
            }
            continue;
        }
        uint32_t c = x[i], d = y[j];
        if (fold) {
            c = fold_case(c);
            d = fold_case(d);
        }
        if (c != d) return c < d ? -1 : 1;
        ++i;
        ++j;
    }
    if (i < x.size()) return 1;
    if (j < y.size()) return -1;
    return 0;
}
long cf_string_compare(void* a, void* b, uint64_t flags) {
    constexpr uint64_t kCaseInsensitive = 1, kBackwards = 4, kAnchored = 8, kNumerically = 64, kForcedOrdering = 512;
    if (const uint64_t other = flags & ~(kCaseInsensitive | kBackwards | kAnchored | kNumerically | kForcedOrdering)) {
        if (first_time("CFStringCompare flags", flags)) {
            CYP_LOGW(kTag, "CFStringCompare: options 0x%llx include 0x%llx, which are not implemented (compared "
                     "literally), called from %s", static_cast<unsigned long long>(flags),
                     static_cast<unsigned long long>(other), caller_text(__builtin_return_address(0)).c_str());
        }
    }
    const std::u16string x = cf_string_utf16(a), y = cf_string_utf16(b);
    const bool fold = (flags & kCaseInsensitive) != 0, numeric = (flags & kNumerically) != 0;
    int r = compare_utf16(x, y, fold, numeric);
    if (r == 0 && (flags & kForcedOrdering) && (fold || numeric)) r = compare_utf16(x, y, false, false);
    return r;
}

// CFStringCreateWithCharacters(alloc, chars, numChars): a new string with those UTF-16 units. Returned an immortal
// empty constant before the runtime audit of 2026-11-30.
void* cf_string_create_with_characters(void*, const char16_t* chars, long num_chars) {
    return cf_make_string(utf16_to_utf8(chars, num_chars > 0 ? static_cast<size_t>(num_chars) : 0));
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
    const char* requested = std::getenv("CYPORT_GAME_LOCALE");
    const char* locale = requested && std::strcmp(requested, "pt-BR") == 0 ? "pt-BR" : "en-US";
    if (first_time("CFLocaleCopyPreferredLanguages", 0)) {
        CYP_LOGI(kTag, "CFLocale preferred game language: %s", locale);
    }
    a->items.push_back(make_cf_const(locale));
    return a;
}
uint32_t cf_bundle_version_number(void*) { return 0x02508000u; }
long cf_string_max_size_for_enc(long len, uint32_t) { return len * 4 + 4; }
// CFStringGetBytes(string, range, encoding, lossByte, isExternalRepresentation, buffer, maxBufLen, usedBufLen):
// converts the UTF-16 units in range, returns how many were converted and puts the byte count in *usedBufLen. With
// buffer NULL it only measures (maxBufLen ignored); otherwise it stops before a character that does not fit. A
// character the encoding cannot hold becomes lossByte, or ends the conversion when lossByte is 0. Encodings: UTF-8,
// ASCII, ISO Latin 1, UTF-16 (kCFStringEncodingUnicode in host order, with a BOM when isExternalRepresentation; BE;
// LE). Any other is logged once and converted as UTF-8. Until the runtime audit of 2026-11-30 it copied UTF-8 bytes at
// byte offsets whatever the encoding.
long cf_string_get_bytes(void* s, long loc, long len, uint32_t enc, uint8_t loss_byte, bool external, uint8_t* buf,
                         long max_len, long* used) {
    const std::u16string u = cf_string_utf16(s);
    const long size = static_cast<long>(u.size());
    if (loc < 0 || len < 0 || loc > size || len > size - loc) {
        if (first_time("CFStringGetBytes range", 0)) {
            CYP_LOGW(kTag, "CFStringGetBytes: range {%ld, %ld} outside a string of %ld UTF-16 units (clamped; CF "
                     "raises), called from %s", loc, len, size, caller_text(__builtin_return_address(0)).c_str());
        }
        loc = std::min(std::max(loc, 0L), size);
        len = std::min(std::max(len, 0L), size - loc);
    }
    enum class Out { kUtf8, kAscii, kLatin1, kUtf16Le, kUtf16Be };
    Out mode = Out::kUtf8;
    bool bom = false;
    switch (enc) {
        case 0x08000100: mode = Out::kUtf8; break;                     // kCFStringEncodingUTF8
        case 0x0600: mode = Out::kAscii; break;                        // kCFStringEncodingASCII
        case 0x0201: mode = Out::kLatin1; break;                       // kCFStringEncodingISOLatin1
        case 0x0100: mode = Out::kUtf16Le; bom = external; break;     // kCFStringEncodingUnicode / UTF16, host order
        case 0x10000100: mode = Out::kUtf16Be; break;                  // kCFStringEncodingUTF16BE
        case 0x14000100: mode = Out::kUtf16Le; break;                  // kCFStringEncodingUTF16LE
        default:
            if (first_time("CFStringGetBytes encoding", enc)) {
                CYP_LOGW(kTag, "CFStringGetBytes: encoding 0x%x not implemented (converted as UTF-8), called from %s",
                         enc, caller_text(__builtin_return_address(0)).c_str());
            }
            break;
    }
    const size_t cap = buf ? static_cast<size_t>(std::max(max_len, 0L)) : SIZE_MAX;
    size_t out_n = 0;
    auto put = [&](const uint8_t* bytes, size_t n) {
        if (n > cap - out_n) return false;
        if (buf) std::memcpy(buf + out_n, bytes, n);
        out_n += n;
        return true;
    };
    long i = loc;
    const long end = loc + len;
    const uint8_t bom_bytes[2] = {0xFF, 0xFE};  // little-endian host
    if (!bom || put(bom_bytes, 2)) {
        while (i < end) {
            const char16_t c = u[static_cast<size_t>(i)];
            uint8_t bytes[4];
            size_t n = 0;
            long units = 1;
            switch (mode) {
                case Out::kUtf8: {
                    uint32_t cp = c;
                    const bool high = c >= 0xD800 && c <= 0xDBFF;
                    const char16_t next = i + 1 < end ? u[static_cast<size_t>(i + 1)] : 0;
                    if (high && next >= 0xDC00 && next <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (next - 0xDC00);
                        units = 2;
                    } else if (c >= 0xD800 && c <= 0xDFFF) {
                        break;  // unpaired surrogate: no UTF-8 for it (n stays 0)
                    }
                    if (cp < 0x80) {
                        bytes[n++] = static_cast<uint8_t>(cp);
                    } else if (cp < 0x800) {
                        bytes[n++] = static_cast<uint8_t>(0xC0 | (cp >> 6));
                        bytes[n++] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        bytes[n++] = static_cast<uint8_t>(0xE0 | (cp >> 12));
                        bytes[n++] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F));
                        bytes[n++] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
                    } else {
                        bytes[n++] = static_cast<uint8_t>(0xF0 | (cp >> 18));
                        bytes[n++] = static_cast<uint8_t>(0x80 | ((cp >> 12) & 0x3F));
                        bytes[n++] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F));
                        bytes[n++] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                case Out::kAscii:
                    if (c < 0x80) bytes[n++] = static_cast<uint8_t>(c);
                    break;
                case Out::kLatin1:
                    if (c < 0x100) bytes[n++] = static_cast<uint8_t>(c);
                    break;
                case Out::kUtf16Le:
                    bytes[n++] = static_cast<uint8_t>(c & 0xFF);
                    bytes[n++] = static_cast<uint8_t>(c >> 8);
                    break;
                case Out::kUtf16Be:
                    bytes[n++] = static_cast<uint8_t>(c >> 8);
                    bytes[n++] = static_cast<uint8_t>(c & 0xFF);
                    break;
            }
            if (n == 0) {  // not representable in this encoding
                if (loss_byte == 0) break;
                bytes[n++] = loss_byte;
            }
            if (!put(bytes, n)) break;
            i += units;
        }
    }
    if (used) *used = static_cast<long>(out_n);
    return i - loc;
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
    reg_cf("_CFNumberGetValue", &cf_number_get_value);
    reg_cf("_CFGetTypeID", &cf_get_type_id);
    reg_cf("_CFArrayCreateMutable", &cf_array_create_mutable);
    reg_cf("_CFArrayAppendValue", &cf_array_append);
    reg_cf("_CFLocaleCopyPreferredLanguages", &cf_locale_preferred_langs);
    reg_cf("_CFBundleGetVersionNumber", &cf_bundle_version_number);
    reg_cf("_CFStringGetMaximumSizeForEncoding", &cf_string_max_size_for_enc);
    reg_cf("_CFStringGetBytes", &cf_string_get_bytes);
    reg_cf("_CFStringCreateWithCharacters", &cf_string_create_with_characters);
    reg_cf("_CFStringCompare", &cf_string_compare);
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
    g_ns_exception_ehtype.vtable = *reinterpret_cast<const void* const*>(&typeid(NSExceptionEhTypeTag));
    g_ns_exception_ehtype.name = "NSException";
    g_ns_exception_ehtype.cls = objc::lookup_class("NSException");  // nil: no NSException class in this runtime
    reg_cf("_OBJC_EHTYPE_$_NSException", &g_ns_exception_ehtype);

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
