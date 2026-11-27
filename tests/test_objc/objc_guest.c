#include <stdint.h>
#include <stddef.h>

extern int strcmp(const char* a, const char* b);
extern int strncmp(const char* a, const char* b, size_t n);

typedef void* id;
typedef const char* SEL;
typedef struct { double x, y, w, h; } NSRect;

// Apple 24-byte DarwinString (_LIBCPP_ABI_ALTERNATE_STRING_LAYOUT)
typedef struct {
    union {
        struct { char data[23]; uint8_t size; } s;
        struct { char* data; size_t size; size_t cap; } l;
    };
} DarwinString;

extern void* objc_lookUpClass(const char* name);
extern SEL sel_registerName(const char* name);
extern id objc_msgSend(id self, SEL op, ...);
extern void objc_release(id obj);

// Direct mangled imports from libc++.1.dylib
extern DarwinString* _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc(DarwinString*, const char*);
extern DarwinString* _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc(DarwinString*, const char*);
extern void _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev(DarwinString*);
extern DarwinString _ZNSt3__19to_stringEi(int);

static const char* dstr_cstr(const DarwinString* ds) {
    return (ds->s.size & 0x80u) ? ds->l.data : ds->s.data;
}
static size_t dstr_len(const DarwinString* ds) {
    return (ds->s.size & 0x80u) ? ds->l.size : ds->s.size;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;

    // 1. NSString + nil messaging
    id cls_str = objc_lookUpClass("NSString");
    id ns = ((id(*)(id, SEL, const char*))objc_msgSend)(cls_str, sel_registerName("stringWithUTF8String:"), "Cyberpunk2077");
    if (!ns) return -1;
    uint64_t len = ((uint64_t(*)(id, SEL))objc_msgSend)(ns, sel_registerName("length"));
    const char* utf8 = ((const char*(*)(id, SEL))objc_msgSend)(ns, sel_registerName("UTF8String"));
    if (len != 13 || strcmp(utf8, "Cyberpunk2077") != 0) return -2;

    uint64_t nil_len = ((uint64_t(*)(id, SEL))objc_msgSend)((id)0, sel_registerName("length"));
    if (nil_len != 0) return -3;

    // 2. NSScreen NSRect return (d0..d3 HFA preservation through objc_msgSend)
    id cls_scr = objc_lookUpClass("NSScreen");
    id scr = ((id(*)(id, SEL))objc_msgSend)(cls_scr, sel_registerName("mainScreen"));
    NSRect r = ((NSRect(*)(id, SEL))objc_msgSend)(scr, sel_registerName("frame"));
    if ((int)r.w != 1920 || (int)r.h != 1080) return -4;

    // 3. NSProcessInfo
    id cls_pi = objc_lookUpClass("NSProcessInfo");
    id pi = ((id(*)(id, SEL))objc_msgSend)(cls_pi, sel_registerName("processInfo"));
    uint64_t ncpu = ((uint64_t(*)(id, SEL))objc_msgSend)(pi, sel_registerName("processorCount"));
    if (ncpu != 8) return -5;

    // 4. Apple 24-byte DarwinString (short -> long transition) + to_string
    DarwinString ds = {0};
    _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6assignEPKc(&ds, "Night");
    _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKc(&ds, "City_Android_Native_Runtime_2077");
    if (dstr_len(&ds) != 37 || strncmp(dstr_cstr(&ds), "NightCity_Android", 17) != 0) return -6;

    DarwinString num = _ZNSt3__19to_stringEi(2077);
    if (strcmp(dstr_cstr(&num), "2077") != 0) return -7;

    _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev(&num);
    _ZNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEED1Ev(&ds);
    objc_release(ns);

    return 2077;
}
