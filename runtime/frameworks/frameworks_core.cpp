#include "frameworks_core.hpp"

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../audio/audio_shim.hpp"
#include "../core/device_info.hpp"
#include "../core/logger.hpp"
#include "../darwin/thread_policy.hpp"
#include "../objc/objc_runtime.hpp"

extern "C" void* darwin_Block_copy(void* blk);
extern "C" void darwin_Block_release(void* blk);
extern "C" void darwin_dispatch_drain_main_queue();
extern "C" void darwin_dispatch_set_main_queue_waker(void (*waker)());

namespace cyport::frameworks {
namespace {

constexpr const char* kTag = "CYP_FW";

DisplayConfig g_display{};
std::string g_bundle_dir = "/Applications/Cyberpunk 2077/Cyberpunk2077.app";
std::string g_docs_dir = "/tmp";

struct NSRect {
    double x, y, w, h;
};
struct NSSize {
    double w, h;
};
struct NSPoint {
    double x, y;
};

// --- Minimal CoreFoundation / Foundation backing objects ---
struct CFStringObj : objc::ObjcObject {
    std::string utf8;
};

struct CFDataObj : objc::ObjcObject {
    std::vector<uint8_t> bytes;
};

struct CFArrayObj : objc::ObjcObject {
    std::vector<void*> items;
};

struct CFDictObj : objc::ObjcObject {
    std::unordered_map<std::string, void*> kv;
};

struct CFNumberObj : objc::ObjcObject {
    int64_t i64 = 0;
    double f64 = 0.0;
    bool is_float = false;
};

objc::ObjcClass* g_cls_nsstring = nullptr;
objc::ObjcClass* g_cls_nsdata = nullptr;
objc::ObjcClass* g_cls_nsmutable_data = nullptr;
objc::ObjcClass* g_cls_nsarray = nullptr;
objc::ObjcClass* g_cls_nsmutable_array = nullptr;
objc::ObjcClass* g_cls_nsdict = nullptr;
objc::ObjcClass* g_cls_nsmutable_dict = nullptr;
objc::ObjcClass* g_cls_nsnumber = nullptr;
objc::ObjcClass* g_cls_cfboolean = nullptr;           // __NSCFBoolean (kCFBooleanTrue / False)
objc::ObjcClass* g_cls_const_integer_number = nullptr;  // NSConstantIntegerNumber (the game's @123 literals)
objc::ObjcClass* g_cls_nsurl = nullptr;
objc::ObjcClass* g_cls_nserror = nullptr;
objc::ObjcClass* g_cls_nsprocessinfo = nullptr;
objc::ObjcClass* g_cls_nsfilemanager = nullptr;
objc::ObjcClass* g_cls_nsnotification_center = nullptr;
objc::ObjcClass* g_cls_nsapp = nullptr;
objc::ObjcClass* g_cls_nsscreen = nullptr;
objc::ObjcClass* g_cls_nswindow = nullptr;
objc::ObjcClass* g_cls_nsview = nullptr;
objc::ObjcClass* g_cls_nscursor = nullptr;
objc::ObjcClass* g_cls_nsworkspace = nullptr;
objc::ObjcClass* g_cls_cametallayer = nullptr;

objc::ObjcObject* g_shared_app = nullptr;
objc::ObjcObject* g_process_info = nullptr;
objc::ObjcObject* g_file_manager = nullptr;
objc::ObjcObject* g_notif_center = nullptr;
objc::ObjcObject* g_app_delegate = nullptr;
objc::ObjcObject* g_main_run_loop = nullptr;
std::atomic<bool> g_should_quit{false};
std::atomic<uint64_t> g_run_loop_max_ms{0};

struct NSTimerObj : objc::ObjcObject {
    double interval_sec = 0.0;
    void* target = nullptr;
    objc::SEL selector = nullptr;
    void* user_info = nullptr;
    bool repeats = false;
    bool valid = true;
    int64_t next_fire_ms = 0;
};

struct NotifEntry {
    void* observer = nullptr;
    objc::SEL sel = nullptr;
    void* block = nullptr;
    void* token = nullptr;
    std::string name;
    void* object = nullptr;
};

std::mutex g_timer_mtx;
std::vector<NSTimerObj*> g_timers;
std::mutex g_notif_mtx;
std::vector<NotifEntry> g_notif_entries;

int64_t now_steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void pump_virtual_gamepad();
void deliver_pending_window_events();

// One main run loop iteration: main-queue blocks, controller handlers, due NSTimers. AppKit drains an autorelease
// pool around every run loop iteration; what the callbacks autorelease dies here.
void tick_run_loop_timers() {
    objc::AutoreleasePoolScope pool;
    darwin_dispatch_drain_main_queue();
    pump_virtual_gamepad();
    deliver_pending_window_events();
    std::vector<NSTimerObj*> due;
    int64_t now = now_steady_ms();
    {
        std::lock_guard lock(g_timer_mtx);
        for (NSTimerObj* t : g_timers) {
            if (t && t->valid && now >= t->next_fire_ms) {
                due.push_back(t);
                if (t->repeats) {
                    int64_t step = static_cast<int64_t>(t->interval_sec * 1000.0);
                    t->next_fire_ms = now + (step > 0 ? step : 16);
                } else {
                    t->valid = false;
                }
            }
        }
    }
    for (NSTimerObj* t : due) {
        if (t->target && t->selector) {
            objc::cyp_objc_msgSend(t->target, t->selector, t);
        }
    }
}

// NSApp run sleeps until something for the main run loop arrives instead of polling every 4 ms (audit 5 Ch6,
// 0.1.192). Every source tick_run_loop_timers handles wakes it: main-queue dispatch_async (darwin_dispatch
// waker), virtual gamepad state, window / focus / resize events, a new NSTimer, quit. Due timers bound the wait;
// kRunLoopMaxWaitMs bounds it too, so a source that forgets to wake is late by at most that much, not lost.
constexpr int64_t kRunLoopMaxWaitMs = 50;
std::mutex g_wake_mtx;
std::condition_variable g_wake_cv;
bool g_wake_flag = false;
std::atomic<uint64_t> g_run_loop_waits{0}, g_run_loop_wakes{0};

void wake_main_run_loop() {
    {
        std::lock_guard lock(g_wake_mtx);
        g_wake_flag = true;
    }
    g_wake_cv.notify_one();
}

// Waits at most cap_ms, less if an NSTimer comes due sooner; returns at once if a wake-up came since the last wait.
void wait_main_run_loop(int64_t cap_ms) {
    int64_t wait_ms = cap_ms;
    {
        const int64_t now = now_steady_ms();
        std::lock_guard lock(g_timer_mtx);
        for (const NSTimerObj* t : g_timers) {
            if (t && t->valid) wait_ms = std::min(wait_ms, t->next_fire_ms - now);
        }
    }
    std::unique_lock lock(g_wake_mtx);
    if (wait_ms > 0 && !g_wake_flag) {
        g_run_loop_waits.fetch_add(1, std::memory_order_relaxed);
        if (g_wake_cv.wait_for(lock, std::chrono::milliseconds(wait_ms), [] { return g_wake_flag; })) {
            g_run_loop_wakes.fetch_add(1, std::memory_order_relaxed);
        }
    }
    g_wake_flag = false;
}

// CFConstantString layout emitted by Apple Clang
struct AppleCFConstantString {
    void* isa;
    uint64_t flags;
    const char* str;  // 8-bit: chars; UTF-16: const char16_t*
    uint64_t length;  // in chars / UTF-16 units
};
constexpr uint64_t kCFConst8Bit = 0x7c8;
constexpr uint64_t kCFConstUtf16 = 0x7d0;

// Pointer that can be an object at all: not a small integer or tagged value, 8-byte aligned (top byte ignored, as
// objc_msgSend does). Checked before an isa is read from something the game passed in.
bool plausible_object(const void* p) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p) & 0x00FFFFFFFFFFFFFFULL;
    return u >= 0x10000ULL && (u & 0x7ULL) == 0;
}

// Constant strings share the NSString isa with host CFStringObj: the game's __cfstring literals bind
// ___CFConstantStringClassReference to g_cls_nsstring, and frameworks_ext's make_cf_const (AppKit/CF
// constants such as NSWindowDidBecomeKeyNotification) uses the same class. They are told apart by the
// Apple layout's info word at +8: 0x7c8 (8-bit) / 0x7d0 (UTF-16). That value never starts a valid
// libc++ std::string (short mode would mean size 100 > 22; long mode has the low bit set).
bool is_host_nsstring(const objc::ObjcObject* obj) {
    if (obj->isa != g_cls_nsstring) return false;
    const uint64_t info = reinterpret_cast<const AppleCFConstantString*>(obj)->flags;
    return info != kCFConst8Bit && info != kCFConstUtf16;
}

std::string extract_cfstring(void* cfstr) { return cf_string_utf8(cfstr); }

CFStringObj* make_nsstring(const std::string& s) {
    auto* o = static_cast<CFStringObj*>(objc::alloc_object(g_cls_nsstring, sizeof(CFStringObj)));
    new (&o->utf8) std::string(s);
    return o;
}

// --- NSNotification / NSNotificationCenter posting ---
struct NSNotificationObj : objc::ObjcObject {
    void* name;
    void* object;
    void* user_info;
};
objc::ObjcClass* g_cls_notification = nullptr;

bool object_responds(void* obj, const char* sel) {
    if (!obj) return false;
    for (auto* c = static_cast<objc::ObjcObject*>(obj)->isa; c; c = c->superclass) {
        if (c->methods.count(sel)) return true;
    }
    return false;
}

NSNotificationObj* make_notification(void* name, void* object, void* user_info) {
    auto* n = static_cast<NSNotificationObj*>(objc::alloc_object(g_cls_notification, sizeof(NSNotificationObj)));
    n->name = name;
    n->object = object;
    n->user_info = user_info;
    return n;
}

// --- AppKit mouse / keyboard events (touch scheme, docs/touch_controls.md) ---
// The game pumps events itself (0x104eb974c): [NSApp nextEventMatchingMask:~0 untilDate:distantPast ...] until nil,
// [NSApp sendEvent:] for each. Its GameView (first responder, content view of the GameWindow) implements the
// handlers and reads only these NSEvent fields (disassembly, 2026-12-03): mouse* / *MouseDragged: locationInWindow,
// deltaX, deltaY; scrollWheel: scrollingDeltaX / Y; keyDown: / keyUp: keyCode, modifierFlags; flagsChanged: type
// (== 12), keyCode, modifierFlags (Shift 1<<17 = keys 56 / 60, Control 1<<18 = 59 / 62, Option 1<<19 = 58 / 61,
// Command 1<<20 = 55, Caps Lock 1<<16 = 57). Coordinates are view points with the origin bottom-left; the view and
// the window cover the screen the game sees (g_display), and screen = window coordinates.
enum NSEventType : uint64_t {
    kEvLeftMouseDown = 1, kEvLeftMouseUp = 2, kEvRightMouseDown = 3, kEvRightMouseUp = 4, kEvMouseMoved = 5,
    kEvLeftMouseDragged = 6, kEvRightMouseDragged = 7, kEvKeyDown = 10, kEvKeyUp = 11, kEvFlagsChanged = 12,
    kEvScrollWheel = 22, kEvOtherMouseDown = 25, kEvOtherMouseUp = 26, kEvOtherMouseDragged = 27,
};

struct NSEventObj : objc::ObjcObject {
    uint64_t type;
    double x, y;      // locationInWindow
    double dx, dy;    // deltaX / deltaY
    double sdx, sdy;  // scrollingDeltaX / Y
    uint64_t flags;   // modifierFlags
    uint16_t key_code;
    int64_t button;   // buttonNumber
    double timestamp;
};

struct PendingInputEvent {
    uint64_t type = 0;
    double x = 0.0, y = 0.0, dx = 0.0, dy = 0.0, sdx = 0.0, sdy = 0.0;
    uint64_t flags = 0;
    uint16_t key_code = 0;
    int64_t button = 0;
};

objc::ObjcClass* g_cls_nsevent = nullptr;
std::atomic<void*> g_event_view{nullptr};       // -[NSWindow setContentView:]: mouse events go here
std::atomic<void*> g_first_responder{nullptr};  // -[NSWindow makeFirstResponder:]: key events go here
std::atomic<int> g_cursor_mode{kCursorUnknown};

std::mutex g_input_mtx;
std::vector<PendingInputEvent> g_input_queue;  // FIFO, popped from the front (short: coalesced, capped)
size_t g_input_head = 0;
double g_cursor_x = -1.0, g_cursor_y = -1.0;   // < 0: not placed yet (centre)
uint32_t g_mouse_buttons = 0;                  // bit MouseButton
uint64_t g_modifier_flags = 0;
constexpr size_t kInputQueueCap = 512;
std::atomic<uint64_t> g_input_pushed{0}, g_input_delivered{0}, g_input_dropped{0};

double view_w() { return static_cast<double>(g_display.width); }
double view_h() { return static_cast<double>(g_display.height); }

// Caller holds g_input_mtx.
void cursor_place_default_locked() {
    if (g_cursor_x < 0.0) {
        g_cursor_x = view_w() * 0.5;
        g_cursor_y = view_h() * 0.5;
    }
}

NSPoint current_mouse_location() {
    std::lock_guard lock(g_input_mtx);
    cursor_place_default_locked();
    return {g_cursor_x, g_cursor_y};
}

double event_timestamp() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Caller holds g_input_mtx. Consecutive moves / scrolls of one kind merge (AppKit coalesces mouse moves too).
void input_enqueue_locked(const PendingInputEvent& e, bool coalesce) {
    if (coalesce && g_input_queue.size() > g_input_head) {
        PendingInputEvent& last = g_input_queue.back();
        if (last.type == e.type) {
            last.dx += e.dx;
            last.dy += e.dy;
            last.sdx += e.sdx;
            last.sdy += e.sdy;
            last.x = e.x;
            last.y = e.y;
            last.flags = e.flags;
            return;
        }
    }
    if (g_input_queue.size() - g_input_head >= kInputQueueCap) {
        g_input_dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (g_input_head > 0 && g_input_head == g_input_queue.size()) {
        g_input_queue.clear();
        g_input_head = 0;
    }
    g_input_queue.push_back(e);
    g_input_pushed.fetch_add(1, std::memory_order_relaxed);
}

uint64_t move_type_locked() {
    if (g_mouse_buttons & (1u << kMouseLeft)) return kEvLeftMouseDragged;
    if (g_mouse_buttons & (1u << kMouseRight)) return kEvRightMouseDragged;
    if (g_mouse_buttons & (1u << kMouseOther)) return kEvOtherMouseDragged;
    return kEvMouseMoved;
}

void enqueue_move_locked(double dx, double dy) {
    PendingInputEvent e;
    e.type = move_type_locked();
    e.x = g_cursor_x;
    e.y = g_cursor_y;
    e.dx = dx;
    e.dy = dy;
    e.flags = g_modifier_flags;
    e.button = (e.type == kEvRightMouseDragged) ? 1 : (e.type == kEvOtherMouseDragged ? 2 : 0);
    input_enqueue_locked(e, true);
}

// The modifier bit of a modifier key code, 0 for any other key.
uint64_t modifier_bit(uint16_t key) {
    switch (key) {
        case 56: case 60: return 1ull << 17;  // Shift (left / right)
        case 59: case 62: return 1ull << 18;  // Control
        case 58: case 61: return 1ull << 19;  // Option
        case 55: case 54: return 1ull << 20;  // Command
        case 57: return 1ull << 16;           // Caps Lock
        default: return 0;
    }
}

const char* event_selector(uint64_t type) {
    switch (type) {
        case kEvLeftMouseDown: return "mouseDown:";
        case kEvLeftMouseUp: return "mouseUp:";
        case kEvRightMouseDown: return "rightMouseDown:";
        case kEvRightMouseUp: return "rightMouseUp:";
        case kEvMouseMoved: return "mouseMoved:";
        case kEvLeftMouseDragged: return "mouseDragged:";
        case kEvRightMouseDragged: return "rightMouseDragged:";
        case kEvKeyDown: return "keyDown:";
        case kEvKeyUp: return "keyUp:";
        case kEvFlagsChanged: return "flagsChanged:";
        case kEvScrollWheel: return "scrollWheel:";
        case kEvOtherMouseDown: return "otherMouseDown:";
        case kEvOtherMouseUp: return "otherMouseUp:";
        case kEvOtherMouseDragged: return "otherMouseDragged:";
        default: return nullptr;
    }
}

// Next queued event as an NSEvent, nullptr when none matches `mask`. Objects come from a ring that is never freed:
// the game handles each event inside -sendEvent: and keeps none, so a slot is free again long before it comes round.
void* input_next_event(uint64_t mask, bool dequeue) {
    if (!g_cls_nsevent) return nullptr;
    PendingInputEvent e;
    {
        std::lock_guard lock(g_input_mtx);
        if (g_input_head >= g_input_queue.size()) return nullptr;
        e = g_input_queue[g_input_head];
        if (e.type < 64 && !(mask & (1ull << e.type))) return nullptr;
        if (dequeue) ++g_input_head;
    }
    constexpr size_t kRing = 128;
    static NSEventObj* s_ring[kRing] = {};
    static size_t s_next = 0;  // main thread only (the game's event pump)
    NSEventObj*& slot = s_ring[s_next++ % kRing];
    if (!slot) slot = static_cast<NSEventObj*>(objc::alloc_object(g_cls_nsevent, sizeof(NSEventObj)));
    slot->type = e.type;
    slot->x = e.x;
    slot->y = e.y;
    slot->dx = e.dx;
    slot->dy = e.dy;
    slot->sdx = e.sdx;
    slot->sdy = e.sdy;
    slot->flags = e.flags;
    slot->key_code = e.key_code;
    slot->button = e.button;
    slot->timestamp = event_timestamp();
    return slot;
}

// -[NSApplication sendEvent:]: what AppKit's window would do with it. Mouse events go to the content view (the
// GameView fills the window), key events and flagsChanged: to the first responder.
void nsapp_sendEvent(objc::ObjcObject*, objc::SEL, void* ev) {
    if (!ev || !g_cls_nsevent || static_cast<objc::ObjcObject*>(ev)->isa != g_cls_nsevent) return;
    auto* e = static_cast<NSEventObj*>(ev);
    const char* sel = event_selector(e->type);
    const bool key = e->type == kEvKeyDown || e->type == kEvKeyUp || e->type == kEvFlagsChanged;
    void* target = nullptr;
    if (key) target = g_first_responder.load(std::memory_order_acquire);
    if (!target || (sel && !object_responds(target, sel))) target = g_event_view.load(std::memory_order_acquire);
    if (!sel || !target || !object_responds(target, sel)) {
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
            CYP_LOGW(kTag, "AppKit sendEvent: type %llu (%s) dropped: no view that implements it (view=%p)",
                     static_cast<unsigned long long>(e->type), sel ? sel : "?", target);
        }
        return;
    }
    g_input_delivered.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 40) {
        CYP_LOGI(kTag, "AppKit event -> %p %s loc=(%.0f,%.0f) d=(%.1f,%.1f) scroll=(%.1f,%.1f) key=%u flags=0x%llx",
                 target, sel, e->x, e->y, e->dx, e->dy, e->sdx, e->sdy, e->key_code,
                 static_cast<unsigned long long>(e->flags));
    }
    objc::cyp_objc_msgSend(target, objc::register_selector(sel), ev);
}

// Deliver a notification to NSNotificationCenter observers whose name/object filter matches
// (empty name / nil object = any). Observers are called on the posting thread, outside the lock.
size_t post_notification(NSNotificationObj* n) {
    if (!n) return 0;
    const std::string name = extract_cfstring(n->name);
    std::vector<NotifEntry> hits;
    {
        std::lock_guard lock(g_notif_mtx);
        for (const NotifEntry& e : g_notif_entries) {
            if (!e.name.empty() && e.name != name) continue;
            if (e.object && e.object != n->object) continue;
            hits.push_back(e);
        }
    }
    for (const NotifEntry& e : hits) {
        if (e.observer && e.sel) {
            objc::cyp_objc_msgSend(e.observer, e.sel, n);
        } else if (e.block) {
            auto fn = *reinterpret_cast<void (**)(void*, void*)>(static_cast<uint8_t*>(e.block) + 0x10);
            if (fn) fn(e.block, n);
        }
    }
    return hits.size();
}

// --- Key-window state (AppKit focus) ---
// On macOS a window ordered front with makeKeyAndOrderFront: becomes the key window of the active app and
// AppKit then sends windowDidBecomeKey: to its delegate + posts NSWindowDidBecomeKeyNotification, and reports
// NSWindowOcclusionStateVisible via windowDidChangeOcclusionState:. CP2077 depends on these: GameWindowDelegate
// sets GameWindow.m_isActive, GameWindowController (observer of the notification) calls the engine's focus
// handler (0x103c4b1e4 -> 0x103e9dce4), which drives the Wwise "window focus" RTPC (1.0 focused, 0 when
// background-muted). Without them the game believed it was never focused and Wwise mixed silence.
// Delivered from the main run loop (as AppKit does from its event loop), not inside makeKeyAndOrderFront:.
std::atomic<void*> g_key_window_pending{nullptr};
std::atomic<void*> g_key_window{nullptr};
std::atomic<bool> g_window_occluded{false};
std::atomic<int> g_focus_change_pending{0};  // +1 become key / -1 resign key (Android resume / pause)

void send_window_event(void* w, const char* delegate_sel, const char* note_name) {
    void* delegate = objc::cyp_objc_msgSend(w, objc::register_selector("delegate"));
    NSNotificationObj* n = make_notification(make_nsstring(note_name), w, nullptr);
    const bool to_delegate = object_responds(delegate, delegate_sel);
    if (to_delegate) objc::cyp_objc_msgSend(delegate, objc::register_selector(delegate_sel), n);
    const size_t observers = post_notification(n);
    CYP_LOGI(kTag, "AppKit: %s window=%p delegate=%p (delegate %s, %zu observer(s))", note_name, w, delegate,
             to_delegate ? "notified" : "does not implement it", observers);
}

// Screen size change asked for while the game runs (request_display_resize: the in-game "widescreen" switch):
// (width << 32) | height, 0 = none. Delivered on the main run loop like the focus events: the screen the game sees
// (NSScreen / NSWindow / NSView frame, CGDisplay mode) takes the new size, then the game is told the way AppKit
// tells an app whose display mode or window size changed.
std::atomic<uint64_t> g_display_resize_pending{0};

void deliver_pending_window_events() {
    if (const uint64_t rs = g_display_resize_pending.exchange(0, std::memory_order_acq_rel)) {
        const uint32_t nw = static_cast<uint32_t>(rs >> 32), nh = static_cast<uint32_t>(rs);
        const uint32_t ow = g_display.width, oh = g_display.height;
        g_display.width = nw;
        g_display.height = nh;
        NSNotificationObj* n = make_notification(make_nsstring("NSApplicationDidChangeScreenParametersNotification"),
                                                 nullptr, nullptr);
        const size_t observers = post_notification(n);
        CYP_LOGI(kTag, "Display resized %ux%u -> %ux%u: NSApplicationDidChangeScreenParametersNotification to %zu "
                 "observer(s); the game has to set its drawable size itself", ow, oh, nw, nh, observers);
        if (void* w = g_key_window.load(std::memory_order_acquire)) {
            send_window_event(w, "windowDidResize:", "NSWindowDidResizeNotification");
            send_window_event(w, "windowDidChangeScreen:", "NSWindowDidChangeScreenNotification");
        }
    }
    if (void* w = g_key_window_pending.exchange(nullptr, std::memory_order_acq_rel)) {
        void* prev = g_key_window.exchange(w, std::memory_order_acq_rel);
        if (prev != w) {
            if (prev) send_window_event(prev, "windowDidResignKey:", "NSWindowDidResignKeyNotification");
            g_window_occluded.store(false, std::memory_order_relaxed);
            send_window_event(w, "windowDidChangeOcclusionState:", "NSWindowDidChangeOcclusionStateNotification");
            send_window_event(w, "windowDidBecomeKey:", "NSWindowDidBecomeKeyNotification");
        }
    }
    const int change = g_focus_change_pending.exchange(0, std::memory_order_acq_rel);
    void* w = g_key_window.load(std::memory_order_acquire);
    if (!change || !w) return;
    const bool active = change > 0;
    g_window_occluded.store(!active, std::memory_order_relaxed);
    if (active) {
        send_window_event(w, "windowDidChangeOcclusionState:", "NSWindowDidChangeOcclusionStateNotification");
        send_window_event(w, "windowDidBecomeKey:", "NSWindowDidBecomeKeyNotification");
    } else {
        send_window_event(w, "windowDidResignKey:", "NSWindowDidResignKeyNotification");
        send_window_event(w, "windowDidChangeOcclusionState:", "NSWindowDidChangeOcclusionStateNotification");
    }
}

// --- CF C API ---
void* cf_string_create_cstr(void*, const char* cstr, uint32_t) {
    return make_nsstring(cstr ? cstr : "");
}
void* cf_string_create_bytes(void*, const uint8_t* bytes, long num_bytes, uint32_t, bool) {
    if (!bytes || num_bytes <= 0) return make_nsstring("");
    return make_nsstring(std::string(reinterpret_cast<const char*>(bytes), static_cast<size_t>(num_bytes)));
}
// UTF-8 copies of UTF-16 constant strings for CFStringGetCStringPtr / -UTF8String: made once per constant (constants
// are immortal), never freed.
const char* utf16_constant_as_utf8(const AppleCFConstantString* c) {
    static std::mutex s_mtx;
    static std::unordered_map<const void*, std::string> s_copies;
    std::lock_guard lock(s_mtx);
    auto it = s_copies.find(c);
    if (it == s_copies.end()) it = s_copies.emplace(c, cf_string_utf8(c)).first;
    return it->second.c_str();
}
const char* cf_string_get_cstr_ptr(void* s) {
    if (!s) return "";
    if (!cf_is_string(s)) {
        cf_log_once_per_class("CFStringGetCStringPtr / -UTF8String on a non-string (returns \"\")", s,
                              __builtin_return_address(0));
        return "";
    }
    auto* obj = static_cast<objc::ObjcObject*>(s);
    if (is_host_nsstring(obj)) return static_cast<CFStringObj*>(obj)->utf8.c_str();
    auto* cstr = static_cast<AppleCFConstantString*>(s);
    if (cstr->flags == kCFConstUtf16) return utf16_constant_as_utf8(cstr);
    return cstr->str ? cstr->str : "";
}
// CFString lengths are UTF-16 units (Apple); this was the UTF-8 byte count, so any non-ASCII string looked longer.
long cf_string_get_length(void* s) {
    return static_cast<long>(cf_string_utf16(s).size());
}
bool cf_string_get_cstr(void* s, char* buf, long buf_sz, uint32_t) {
    std::string str = extract_cfstring(s);
    if (!buf || buf_sz <= 0 || static_cast<long>(str.size() + 1) > buf_sz) return false;
    std::memcpy(buf, str.c_str(), str.size() + 1);
    return true;
}

// callbacks: NULL = the array does not own its values; anything else is kCFTypeArrayCallBacks here, and the array
// retains every value until it is released itself. Until 0.1.144 the values were never retained: the game builds
// its array of acceleration structure geometry descriptors this way and drops its own references, so the first
// -objectAtIndex: afterwards returned freed memory (crash in objc_msgSend, logs 165455 / 165642).
void* cf_array_create(void*, const void** vals, long count, void* callbacks) {
    auto* arr = static_cast<CFArrayObj*>(objc::alloc_object(g_cls_nsarray, sizeof(CFArrayObj)));
    new (&arr->items) std::vector<void*>();
    if (vals && count > 0) {
        arr->items.reserve(static_cast<size_t>(count));
        for (long i = 0; i < count; ++i) {
            arr->items.push_back(const_cast<void*>(vals[i]));
            if (callbacks) objc::retain_object(static_cast<objc::ObjcObject*>(const_cast<void*>(vals[i])));
        }
    }
    if (callbacks) {
        objc::set_object_dtor(arr, +[](objc::ObjcObject* o) {
            auto* a = static_cast<CFArrayObj*>(o);
            for (void* v : a->items) objc::release_object(static_cast<objc::ObjcObject*>(v));
            a->items.~vector();
        });
    }
    return arr;
}
long cf_array_get_count(void* arr_raw) {
    auto* arr = static_cast<CFArrayObj*>(arr_raw);
    return arr ? static_cast<long>(arr->items.size()) : 0;
}
const void* cf_array_get_value(void* arr_raw, long idx) {
    auto* arr = static_cast<CFArrayObj*>(arr_raw);
    if (!arr || idx < 0 || static_cast<size_t>(idx) >= arr->items.size()) return nullptr;
    return arr->items[static_cast<size_t>(idx)];
}

// Dictionary keys: cf_dictionary_key (string contents; numbers by value; other objects by identity, logged). Until
// the runtime audit of 2026-11-30 every key went through extract_cfstring, which read any non-string as a constant
// string (its +16 / +24 words as a char pointer and a length).
void* cf_dict_create(void*, const void** keys, const void** vals, long count, void*, void*) {
    auto* d = static_cast<CFDictObj*>(objc::alloc_object(g_cls_nsdict, sizeof(CFDictObj)));
    new (&d->kv) std::unordered_map<std::string, void*>();
    for (long i = 0; i < count; ++i) {
        if (keys && keys[i]) {
            d->kv[cf_dictionary_key(keys[i])] = vals ? const_cast<void*>(vals[i]) : nullptr;
        }
    }
    return d;
}
bool cf_dict_get_value_if_present(void* dict_raw, const void* key, const void** out_val) {
    auto* d = static_cast<CFDictObj*>(dict_raw);
    if (!d || !key) return false;
    auto it = d->kv.find(cf_dictionary_key(key));
    if (it == d->kv.end()) return false;
    if (out_val) *out_val = it->second;
    return true;
}

void cf_release(void* obj) {
    objc::release_object(static_cast<objc::ObjcObject*>(obj));
}

// --- NSString / NSData / NSArray / NSProcessInfo / NSApplication / NSScreen / NSWindow ObjC IMPs ---
void* nsstr_stringWithUTF8String(objc::ObjcClass*, objc::SEL, const char* s) {
    return make_nsstring(s ? s : "");
}
void* nsstr_stringWithCStringEncoding(objc::ObjcClass*, objc::SEL, const char* s, uint64_t /*enc*/) {
    return make_nsstring(s ? s : "");
}
void* nsstr_initWithUTF8String(objc::ObjcObject* self, objc::SEL, const char* s) {
    if (!self) return nullptr;
    auto* o = static_cast<CFStringObj*>(self);
    new (&o->utf8) std::string(s ? s : "");
    return o;
}
void* nsstr_initWithCStringEncoding(objc::ObjcObject* self, objc::SEL, const char* s, uint64_t /*enc*/) {
    return nsstr_initWithUTF8String(self, nullptr, s);
}
const char* nsstr_UTF8String(objc::ObjcObject* self, objc::SEL) {
    return cf_string_get_cstr_ptr(self);
}
bool nsstr_getFileSystemRepresentation(objc::ObjcObject* self, objc::SEL, char* buf, unsigned long max_len) {
    std::string s = extract_cfstring(self);
    if (!buf || max_len == 0 || s.size() + 1 > max_len) return false;
    std::memcpy(buf, s.c_str(), s.size() + 1);
    return true;
}
uint64_t nsstr_length(objc::ObjcObject* self, objc::SEL) {
    return extract_cfstring(self).size();
}
uint64_t nsstr_lengthOfBytesUsingEncoding(objc::ObjcObject* self, objc::SEL, uint64_t /*enc*/) {
    return extract_cfstring(self).size();
}
bool nsstr_isEqualToString(objc::ObjcObject* self, objc::SEL, void* other) {
    if (!other) return false;
    return extract_cfstring(self) == extract_cfstring(other);
}
bool nsstr_hasPrefix(objc::ObjcObject* self, objc::SEL, void* prefix) {
    std::string a = extract_cfstring(self);
    std::string p = extract_cfstring(prefix);
    return a.size() >= p.size() && a.compare(0, p.size(), p) == 0;
}
bool nsstr_hasSuffix(objc::ObjcObject* self, objc::SEL, void* suffix) {
    std::string a = extract_cfstring(self);
    std::string s = extract_cfstring(suffix);
    return a.size() >= s.size() && a.compare(a.size() - s.size(), s.size(), s) == 0;
}
void* nsstr_stringByAppendingString(objc::ObjcObject* self, objc::SEL, void* other) {
    return make_nsstring(extract_cfstring(self) + extract_cfstring(other));
}
void* nsstr_stringByAppendingPathComponent(objc::ObjcObject* self, objc::SEL, void* comp) {
    std::string a = extract_cfstring(self);
    std::string b = extract_cfstring(comp);
    if (!a.empty() && a.back() != '/' && !b.empty() && b.front() != '/') a += '/';
    return make_nsstring(a + b);
}
void* nsstr_stringByDeletingLastPathComponent(objc::ObjcObject* self, objc::SEL) {
    std::string a = extract_cfstring(self);
    while (a.size() > 1 && a.back() == '/') a.pop_back();
    auto pos = a.rfind('/');
    if (pos == std::string::npos) return make_nsstring("");
    if (pos == 0) return make_nsstring("/");
    return make_nsstring(a.substr(0, pos));
}
void* nsstr_lastPathComponent(objc::ObjcObject* self, objc::SEL) {
    std::string a = extract_cfstring(self);
    while (a.size() > 1 && a.back() == '/') a.pop_back();
    auto pos = a.rfind('/');
    if (pos == std::string::npos) return make_nsstring(a);
    return make_nsstring(a.substr(pos + 1));
}
void* nsstr_pathExtension(objc::ObjcObject* self, objc::SEL) {
    std::string a = extract_cfstring(self);
    auto slash = a.rfind('/');
    std::string base = (slash == std::string::npos) ? a : a.substr(slash + 1);
    auto dot = base.rfind('.');
    if (dot == std::string::npos || dot == 0) return make_nsstring("");
    return make_nsstring(base.substr(dot + 1));
}
void* nsstr_stringByDeletingPathExtension(objc::ObjcObject* self, objc::SEL) {
    std::string a = extract_cfstring(self);
    auto slash = a.rfind('/');
    auto dot = a.rfind('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return make_nsstring(a);
    return make_nsstring(a.substr(0, dot));
}

void* nsdata_dataWithBytes(objc::ObjcClass*, objc::SEL, const void* bytes, size_t len) {
    auto* d = static_cast<CFDataObj*>(objc::alloc_object(g_cls_nsdata, sizeof(CFDataObj)));
    new (&d->bytes) std::vector<uint8_t>();
    if (bytes && len > 0) {
        const auto* p = static_cast<const uint8_t*>(bytes);
        d->bytes.assign(p, p + len);
    }
    return d;
}
const void* nsdata_bytes(CFDataObj* self, objc::SEL) {
    return self && !self->bytes.empty() ? self->bytes.data() : nullptr;
}
size_t nsdata_length(CFDataObj* self, objc::SEL) {
    return self ? self->bytes.size() : 0;
}

void* nsarr_count(CFArrayObj* self, objc::SEL) {
    return reinterpret_cast<void*>(self ? self->items.size() : 0);
}
void* nsarr_objectAtIndex(CFArrayObj* self, objc::SEL, size_t idx) {
    return (self && idx < self->items.size()) ? self->items[idx] : nullptr;
}
void* nsarr_cls_array(objc::ObjcClass* cls, objc::SEL) {
    auto* arr = static_cast<CFArrayObj*>(objc::alloc_object(cls ? cls : g_cls_nsarray, sizeof(CFArrayObj)));
    new (&arr->items) std::vector<void*>();
    return arr;
}
void* nsarr_init(CFArrayObj* self, objc::SEL) {
    if (self) new (&self->items) std::vector<void*>();
    return self;
}
void nsarr_addObject(CFArrayObj* self, objc::SEL, void* obj) {
    if (self && obj) self->items.push_back(obj);
}
void nsarr_removeObject(CFArrayObj* self, objc::SEL, void* obj) {
    if (!self) return;
    auto& v = self->items;
    v.erase(std::remove(v.begin(), v.end(), obj), v.end());
}
void nsarr_removeAll(CFArrayObj* self, objc::SEL) {
    if (self) self->items.clear();
}

void* nsdict_cls_dict(objc::ObjcClass* cls, objc::SEL) {
    auto* d = static_cast<CFDictObj*>(objc::alloc_object(cls ? cls : g_cls_nsdict, sizeof(CFDictObj)));
    new (&d->kv) std::unordered_map<std::string, void*>();
    return d;
}
void* nsdict_init(CFDictObj* self, objc::SEL) {
    if (self) new (&self->kv) std::unordered_map<std::string, void*>();
    return self;
}
void* nsdict_objectForKey(CFDictObj* self, objc::SEL, void* key) {
    if (!self || !key) return nullptr;
    auto it = self->kv.find(cf_dictionary_key(key));
    return (it != self->kv.end()) ? it->second : nullptr;
}
void nsdict_setObjectForKey(CFDictObj* self, objc::SEL, void* val, void* key) {
    if (!self || !key) return;
    std::string k = cf_dictionary_key(key);
    if (val) self->kv[k] = val;
    else self->kv.erase(k);
}

void nsnc_addObserver(objc::ObjcObject*, objc::SEL, void* observer, objc::SEL sel, void* name, void* obj) {
    if (!observer || !sel) return;
    std::lock_guard lock(g_notif_mtx);
    g_notif_entries.push_back({observer, sel, nullptr, nullptr, name ? extract_cfstring(name) : "", obj});
}
void* nsnc_addObserverForName(objc::ObjcObject*, objc::SEL, void* name, void* obj, void*, void* block) {
    auto* tok = objc::alloc_object(objc::lookup_class("NSObject"), sizeof(objc::ObjcObject));
    std::lock_guard lock(g_notif_mtx);
    g_notif_entries.push_back({nullptr, nullptr, block, tok, name ? extract_cfstring(name) : "", obj});
    return tok;
}
void nsnc_removeObserver(objc::ObjcObject*, objc::SEL, void* obs) {
    if (!obs) return;
    std::lock_guard lock(g_notif_mtx);
    g_notif_entries.erase(
        std::remove_if(g_notif_entries.begin(), g_notif_entries.end(),
                       [obs](const NotifEntry& e) { return e.observer == obs || e.token == obs; }),
        g_notif_entries.end());
}

void* nstimer_scheduled(objc::ObjcClass* cls, objc::SEL, double ti, void* target, objc::SEL selector, void* user_info, bool repeats) {
    auto* t = static_cast<NSTimerObj*>(objc::alloc_object(cls, sizeof(NSTimerObj)));
    t->interval_sec = ti;
    t->target = target;
    t->selector = selector;
    t->user_info = user_info;
    t->repeats = repeats;
    t->valid = true;
    int64_t step = static_cast<int64_t>(ti * 1000.0);
    t->next_fire_ms = now_steady_ms() + (step > 0 ? step : 1);
    {
        std::lock_guard lock(g_timer_mtx);
        g_timers.push_back(t);
    }
    wake_main_run_loop();  // a timer due sooner than the current wait
    CYP_LOGI(kTag, "NSTimer scheduled: ti=%.4f target=%p sel=%s repeats=%d",
             ti, target, selector ? selector : "?", repeats ? 1 : 0);
    return t;
}

void* nspi_processInfo(objc::ObjcClass*, objc::SEL) {
    if (!g_process_info) g_process_info = objc::alloc_object(g_cls_nsprocessinfo, sizeof(objc::ObjcObject));
    return g_process_info;
}
extern "C" uint64_t darwin_reported_memory_override();  // darwin_sysctl_env.cpp: 0 = no override

uint64_t nspi_physicalMemory(objc::ObjcObject*, objc::SEL) {
    // The launcher's "memory the game sees" (same value as sysctl hw.memsize then). Otherwise 10 GiB as it has always
    // been on 12 GB phones, but never more than the device has: a 6 or 8 GB phone was told 10 GiB here while hw.memsize
    // said its real size.
    if (const uint64_t forced = darwin_reported_memory_override()) return forced;
    constexpr uint64_t kCap = 10ULL * 1024 * 1024 * 1024;
    const uint64_t ram = device::info().ram_bytes;
    return ram ? std::min(kCap, ram) : kCap;
}
// The CPU count the game is told everywhere (docs/runtime-audit.md D4c: the system's, or the launcher's experiment).
uint64_t nspi_processorCount(objc::ObjcObject*, objc::SEL) {
    return static_cast<uint64_t>(darwin_reported_cpu_count());
}
struct NSOperatingSystemVersion {
    int64_t majorVersion;
    int64_t minorVersion;
    int64_t patchVersion;
};
NSOperatingSystemVersion nspi_operatingSystemVersion(objc::ObjcObject*, objc::SEL) {
    return {15, 5, 0};
}
void* nspi_operatingSystemVersionString(objc::ObjcObject*, objc::SEL) {
    // The macOS version the game is told, with the phone's real Android release after it.
    static const std::string s_text = "Version 15.5 (CyPort-Android Android " +
                                      (device::info().android_release.empty() ? std::string("?")
                                                                              : device::info().android_release) + ")";
    return make_nsstring(s_text.c_str());
}

void* nsfm_defaultManager(objc::ObjcClass*, objc::SEL) {
    if (!g_file_manager) g_file_manager = objc::alloc_object(g_cls_nsfilemanager, sizeof(objc::ObjcObject));
    return g_file_manager;
}
void* nsnc_defaultCenter(objc::ObjcClass*, objc::SEL) {
    if (!g_notif_center) g_notif_center = objc::alloc_object(g_cls_nsnotification_center, sizeof(objc::ObjcObject));
    return g_notif_center;
}
void* nsapp_sharedApplication(objc::ObjcClass*, objc::SEL) {
    if (!g_shared_app) g_shared_app = objc::alloc_object(g_cls_nsapp, sizeof(objc::ObjcObject));
    return g_shared_app;
}
void nsapp_setDelegate(objc::ObjcObject*, objc::SEL, objc::ObjcObject* del) {
    g_app_delegate = del;
}
objc::ObjcObject* nsapp_delegate(objc::ObjcObject*, objc::SEL) {
    return g_app_delegate;
}
bool nsapp_setActivationPolicy(objc::ObjcObject*, objc::SEL, int64_t) { return true; }
void nsapp_activateIgnoringOtherApps(objc::ObjcObject*, objc::SEL, bool) {}
void nsapp_finishLaunching(objc::ObjcObject*, objc::SEL) {
    if (g_app_delegate) {
        // NSApplicationDelegate methods are optional: AppKit only sends the ones the delegate implements
        // (GameApplicationDelegate has no applicationWillFinishLaunching:, which logged as unimplemented).
        objc::SEL will_sel = objc::register_selector("applicationWillFinishLaunching:");
        const bool has_will = reinterpret_cast<bool (*)(void*, objc::SEL, objc::SEL)>(objc::cyp_objc_msgSend)(
            g_app_delegate, objc::register_selector("respondsToSelector:"), will_sel);
        if (has_will) objc::cyp_objc_msgSend(g_app_delegate, will_sel, g_shared_app);
        objc::SEL did_sel = objc::register_selector("applicationDidFinishLaunching:");
        CYP_LOGI(kTag, "Invoking [delegate applicationDidFinishLaunching:]");
        objc::cyp_objc_msgSend(g_app_delegate, did_sel, g_shared_app);
        CYP_LOGI(kTag, "Returned from [delegate applicationDidFinishLaunching:]");
    }
}
void nsapp_run(objc::ObjcObject* self, objc::SEL sel) {
    CYP_LOGI(kTag, "nsapp_run entered");
    nsapp_finishLaunching(self, sel);
    int64_t start_ms = now_steady_ms();
    uint64_t max_ms = g_run_loop_max_ms.load(std::memory_order_relaxed);
    CYP_LOGI(kTag, "nsapp_run loop start (should_quit=%d, max_ms=%llu)",
             g_should_quit.load() ? 1 : 0, static_cast<unsigned long long>(max_ms));
    darwin_dispatch_set_main_queue_waker(&wake_main_run_loop);
    int64_t stats_ms = start_ms;
    uint64_t ticks = 0;
    while (!g_should_quit.load(std::memory_order_relaxed)) {
        tick_run_loop_timers();
        ++ticks;
        const int64_t now = now_steady_ms();
        int64_t cap = kRunLoopMaxWaitMs;
        if (max_ms > 0) {
            const int64_t left = static_cast<int64_t>(max_ms) - (now - start_ms);
            if (left <= 0) break;
            cap = std::min(cap, left);
        }
        if (now - stats_ms >= 60000) {
            const uint64_t waits = g_run_loop_waits.exchange(0, std::memory_order_relaxed);
            const uint64_t wakes = g_run_loop_wakes.exchange(0, std::memory_order_relaxed);
            CYP_LOGI(kTag, "Main run loop %.0fs (Ch6): %llu ticks, %llu waits, %llu ended by a wake-up, rest by a "
                     "timer or the %lld ms cap", (now - stats_ms) / 1000.0, static_cast<unsigned long long>(ticks),
                     static_cast<unsigned long long>(waits), static_cast<unsigned long long>(wakes),
                     static_cast<long long>(kRunLoopMaxWaitMs));
            stats_ms = now;
            ticks = 0;
        }
        wait_main_run_loop(cap);
    }
    darwin_dispatch_set_main_queue_waker(nullptr);
    CYP_LOGI(kTag, "nsapp_run exited (should_quit=%d)", g_should_quit.load() ? 1 : 0);
}
void nsapp_terminate(objc::ObjcObject*, objc::SEL sel, void*) {
    CYP_LOGW(kTag, "nsapp_terminate called via selector %s", sel ? sel : "?");
    g_should_quit.store(true, std::memory_order_relaxed);
    wake_main_run_loop();
}
// The game calls this in a loop until nil (0x104eb974c) with untilDate = distantPast: never waits. The run loop
// sources are serviced once per pump, on the first call (no event handed out since the last nil).
void* nsapp_nextEventMatchingMask(objc::ObjcObject*, objc::SEL, uint64_t mask, void*, void*, bool dequeue) {
    static bool s_mid_pump = false;  // main thread only
    if (!s_mid_pump) tick_run_loop_timers();
    void* ev = input_next_event(mask, dequeue);
    s_mid_pump = ev != nullptr;
    return ev;
}

// The one screen, its +[NSScreen screens] array and its -deviceDescription are made once and live for ever, as AppKit
// keeps them while the screen set does not change. Until the runtime audit of 2026-11-30 -screens and
// -deviceDescription built new objects on every call that nobody released (+0 results, never autoreleased), and the
// main screen was created without a guard against two threads asking at once. Function-local statics: initialised
// once even when threads race.
void* nsscreen_mainScreen(objc::ObjcClass*, objc::SEL) {
    static objc::ObjcObject* const s_screen = objc::alloc_object(g_cls_nsscreen, sizeof(objc::ObjcObject));
    return s_screen;
}
void* nsscreen_screens(objc::ObjcClass*, objc::SEL) {
    static void* const s_screens = [] {
        const void* arr[1] = {nsscreen_mainScreen(nullptr, nullptr)};
        return cf_array_create(nullptr, arr, 1, nullptr);
    }();
    return s_screens;
}
NSRect nsscreen_frame(objc::ObjcObject*, objc::SEL) {
    return {0.0, 0.0, static_cast<double>(g_display.width), static_cast<double>(g_display.height)};
}
double nsscreen_backingScaleFactor(objc::ObjcObject*, objc::SEL) {
    return g_display.scale_factor;
}
int64_t nsscreen_maximumFramesPerSecond(objc::ObjcObject*, objc::SEL) {
    return static_cast<int64_t>(g_display.refresh_hz);
}

void* nsurl_fileURLWithPath(objc::ObjcClass*, objc::SEL, void* path) {
    return make_nsstring(extract_cfstring(path));
}
void* nsurl_path(objc::ObjcObject* self, objc::SEL) {
    return self;
}

void* nsbundle_bundlePath(objc::ObjcObject*, objc::SEL) {
    return make_nsstring(g_bundle_dir);
}

// --- CoreGraphics Display Shims ---
uint32_t cg_main_display_id() {
    return 1;
}
uint32_t cg_get_active_display_list(uint32_t max_displays, uint32_t* displays, uint32_t* count) {
    if (displays && max_displays >= 1) displays[0] = 1;
    if (count) *count = 1;
    return 0;
}
NSRect cg_display_bounds(uint32_t) {
    return {0.0, 0.0, static_cast<double>(g_display.width), static_cast<double>(g_display.height)};
}
size_t cg_display_pixels_wide(uint32_t) { return g_display.width; }
size_t cg_display_pixels_high(uint32_t) { return g_display.height; }
bool cg_display_is_builtin(uint32_t) { return true; }
bool cg_display_is_in_mirror_set(uint32_t) { return false; }
// Built-in display vendor / model: the GPU's Vulkan vendor and model code (device_info.cpp), as these always were for
// the Adreno 825 (0x5143 Qualcomm, 0x825). Vulkan is up before the game starts (pipeline warm-up), so 0 is not seen.
uint32_t cg_display_vendor(uint32_t) { return device::gpu_vendor_id() & 0xFFFFu; }
uint32_t cg_display_model(uint32_t) { return device::gpu_model_code(); }
uint32_t cg_display_serial(uint32_t) { return 1; }
void* cg_display_copy_mode(uint32_t) { return reinterpret_cast<void*>(1); }
void* cg_display_copy_all_modes(uint32_t, void*) {
    const void* modes[1] = {reinterpret_cast<void*>(1)};
    return cf_array_create(nullptr, modes, 1, nullptr);
}
size_t cg_mode_get_width(void*) { return g_display.width; }
size_t cg_mode_get_height(void*) { return g_display.height; }
double cg_mode_get_refresh(void*) { return g_display.refresh_hz; }
void cg_mode_release(void*) {}
// The GameView's ClipCursor / UnLockCursor: (0x10458ebcc) disassociate the mouse in gameplay (the mouse turns the
// camera, the cursor stays put) and associate it in menus. The touch scheme reads this to pick its layout.
int cg_associate_mouse(bool connected) {
    const int mode = connected ? kCursorFree : kCursorLocked;
    if (g_cursor_mode.exchange(mode, std::memory_order_acq_rel) != mode) {
        CYP_LOGI(kTag, "CGAssociateMouseAndMouseCursorPosition(%d): cursor %s", connected ? 1 : 0,
                 connected ? "free (menu)" : "locked (gameplay)");
    }
    return 0;
}
// Quartz global display coordinates: origin top-left. The game warps the cursor to the window centre when it locks it.
int cg_warp_mouse(NSPoint p) {
    std::lock_guard lock(g_input_mtx);
    g_cursor_x = std::clamp(p.x, 0.0, view_w());
    g_cursor_y = std::clamp(view_h() - p.y, 0.0, view_h());
    return 0;
}

// --- IOKit / NSLog / Globals ---
uint32_t g_io_main_port = 0;
void* g_cf_allocator_default = nullptr;
// kCFBooleanTrue / kCFBooleanFalse: real objects of class __NSCFBoolean (an NSNumber subclass, as on Apple: NSNumber
// methods, CFGetTypeID, CFNumberGetValue work on them). Each sits kStaticObjPrefix bytes into zeroed storage, where
// alloc_object's header would be: retain / release / autorelease find no header magic there and leave the object
// alone, so the booleans are immortal like Apple's. Until the runtime audit of 2026-11-30 kCFBooleanTrue pointed to a
// lone byte 1 (its "isa" was whatever followed it in memory) and kCFBooleanFalse was not exported.
constexpr size_t kStaticObjPrefix = 64;  // >= the 32-byte host object header
alignas(16) uint8_t g_cf_boolean_storage[2][kStaticObjPrefix + sizeof(CFNumberObj)] = {};
void* g_cf_boolean_true_ptr = nullptr;   // the values of the _kCFBooleanTrue / _kCFBooleanFalse globals
void* g_cf_boolean_false_ptr = nullptr;
AppleCFConstantString g_ns_default_runloop_mode = {nullptr, 0x7c8, "kCFRunLoopDefaultMode", 21};
AppleCFConstantString g_ns_common_modes = {nullptr, 0x7c8, "kCFRunLoopCommonModes", 21};
AppleCFConstantString g_ns_event_tracking_mode = {nullptr, 0x7c8, "NSEventTrackingRunLoopMode", 26};
AppleCFConstantString g_cocoa_err = {nullptr, 0x7c8, "NSCocoaErrorDomain", 18};
AppleCFConstantString g_posix_err = {nullptr, 0x7c8, "NSPOSIXErrorDomain", 18};
AppleCFConstantString g_osstatus_err = {nullptr, 0x7c8, "NSOSStatusErrorDomain", 21};
AppleCFConstantString g_mach_err = {nullptr, 0x7c8, "NSMachErrorDomain", 17};
AppleCFConstantString g_gc_ctrl_conn = {nullptr, 0x7c8, "GCControllerDidConnectNotification", 34};
AppleCFConstantString g_gc_ctrl_disc = {nullptr, 0x7c8, "GCControllerDidDisconnectNotification", 37};
alignas(16) uint8_t g_empty_nsarray_storage[64] = {};
void* g_empty_nsarray_ptr = g_empty_nsarray_storage;

void darwin_nslog(void* fmt, ...) {
    std::string s = extract_cfstring(fmt);
    CYP_LOGI(kTag, "[NSLog] %s", s.c_str());
}

void* foundation_temp_dir() { return make_nsstring(g_docs_dir + "/tmp/"); }

// --- GameController.framework: one virtual controller fed by the Android on-screen pad ---
// CP2077 never polls -value. -[GameApplicationDelegate setupController:] (0x100030c5c) installs
// -setValueChangedHandler: blocks on every extendedGamepad element (buttons/dpad/triggers/sticks) and
// forwards (value, pressed) / (x, y) to its InputPatternManager. Controllers come from
// +[GCController controllers] at startup (0x100032114) plus GCControllerDidConnectNotification;
// -productCategory is compared against _GCProductCategoryDualSense/DualShock4/XboxOne for glyphs.
// On macOS the handlers run on the controller's handlerQueue (main queue): here they fire from the
// main run loop pump (tick_run_loop_timers), never from the Android UI thread.
enum GcSlot : int {
    kSlotA, kSlotB, kSlotX, kSlotY, kSlotLB, kSlotRB, kSlotL3, kSlotR3, kSlotMenu, kSlotOptions, kSlotHome,
    kSlotLT, kSlotRT,
    kSlotPadBase,  // 3 pads (dpad, left stick, right stick) x {up, down, left, right, xAxis, yAxis}
    kSlotCount = kSlotPadBase + 3 * 6,
};
enum GcKind : int { kGcButton = 1, kGcAxis, kGcPad };

struct GCElementObj : objc::ObjcObject {
    int kind;
    int slot;                // button/axis: value slot; pad: pad index 0..2
    void* value_handler;     // Block_copy'd, atomically swapped
    void* pressed_handler;
    GCElementObj* parts[6];  // pad only: up, down, left, right, xAxis, yAxis
    const char* name;
    void* gamepad;
};
struct GCGamepadObj : objc::ObjcObject {
    GCElementObj* buttons[kSlotPadBase];  // indexed by GcSlot (A..RT)
    GCElementObj* pads[3];                // dpad, leftThumbstick, rightThumbstick
    void* value_handler;
    void* controller;
};
struct GCControllerObj : objc::ObjcObject {
    GCGamepadObj* gamepad;
    int64_t player_index;
    void* handler_queue;
};

std::mutex g_gp_mtx;
VirtualGamepadState g_gp_pending;
std::atomic<uint32_t> g_gp_seq{0};
uint32_t g_gp_seen_seq = 0;
std::atomic<float> g_gp_values[kSlotCount];  // state last delivered to the game (what -value reports)
GCControllerObj* g_vctrl = nullptr;

constexpr float kAnalogPressedThreshold = 0.25f;

float gp_slot_value(int slot) {
    return (slot >= 0 && slot < kSlotCount) ? g_gp_values[slot].load(std::memory_order_relaxed) : 0.0f;
}

void gp_compute(const VirtualGamepadState& s, float out[kSlotCount]) {
    auto bit = [&](uint32_t b) { return ((s.buttons >> b) & 1u) ? 1.0f : 0.0f; };
    auto c1 = [](float v) { return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v); };
    auto c01 = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
    static constexpr uint32_t kMap[] = {kVgpA, kVgpB, kVgpX, kVgpY, kVgpLeftShoulder, kVgpRightShoulder,
                                        kVgpLeftThumbstickButton, kVgpRightThumbstickButton,
                                        kVgpMenu, kVgpOptions, kVgpHome};
    for (int i = 0; i < 11; ++i) out[i] = bit(kMap[i]);
    out[kSlotLT] = c01(s.lt);
    out[kSlotRT] = c01(s.rt);
    const float px[3] = {bit(kVgpDpadRight) - bit(kVgpDpadLeft), c1(s.lx), c1(s.rx)};
    const float py[3] = {bit(kVgpDpadUp) - bit(kVgpDpadDown), c1(s.ly), c1(s.ry)};
    for (int p = 0; p < 3; ++p) {
        float* o = out + kSlotPadBase + p * 6;
        o[0] = py[p] > 0.0f ? py[p] : 0.0f;
        o[1] = py[p] < 0.0f ? -py[p] : 0.0f;
        o[2] = px[p] < 0.0f ? -px[p] : 0.0f;
        o[3] = px[p] > 0.0f ? px[p] : 0.0f;
        o[4] = px[p];
        o[5] = py[p];
    }
}

void* gc_block_invoke(void* blk) {
    return blk ? *reinterpret_cast<void**>(static_cast<uint8_t*>(blk) + 0x10) : nullptr;
}

// Block signatures (Apple GameController headers):
//   GCControllerButtonValueChangedHandler   void (^)(GCControllerButtonInput*, float value, BOOL pressed)
//   GCControllerAxisValueChangedHandler     void (^)(GCControllerAxisInput*, float value)
//   GCControllerDirectionPadValueChangedHandler void (^)(GCControllerDirectionPad*, float x, float y)
//   GCExtendedGamepadValueChangedHandler    void (^)(GCExtendedGamepad*, GCControllerElement*)
using GcButtonFn = void (*)(void*, void*, float, bool);
using GcAxisFn = void (*)(void*, void*, float);
using GcPadFn = void (*)(void*, void*, float, float);
using GcGamepadFn = void (*)(void*, void*, void*);

void gc_set_handler(void** slot, void* block, const char* what, const char* elem) {
    void* copy = block ? darwin_Block_copy(block) : nullptr;
    void* old = __atomic_exchange_n(slot, copy, __ATOMIC_ACQ_REL);
    if (old) darwin_Block_release(old);
    CYP_LOGI(kTag, "GameController: %s %s on %s", what, block ? "set" : "cleared", elem ? elem : "?");
}

void gc_fire_gamepad(GCElementObj* e) {
    if (!g_vctrl || !g_vctrl->gamepad) return;
    void* blk = __atomic_load_n(&g_vctrl->gamepad->value_handler, __ATOMIC_ACQUIRE);
    if (auto fn = reinterpret_cast<GcGamepadFn>(gc_block_invoke(blk))) fn(blk, g_vctrl->gamepad, e);
}

void gc_fire_button(GCElementObj* e, float ov, float nv) {
    if (!e) return;
    const bool was = ov > kAnalogPressedThreshold, now = nv > kAnalogPressedThreshold;
    void* blk = __atomic_load_n(&e->value_handler, __ATOMIC_ACQUIRE);
    if (auto fn = reinterpret_cast<GcButtonFn>(gc_block_invoke(blk))) fn(blk, e, nv, now);
    if (was != now) {
        void* pblk = __atomic_load_n(&e->pressed_handler, __ATOMIC_ACQUIRE);
        if (auto fn = reinterpret_cast<GcButtonFn>(gc_block_invoke(pblk))) fn(pblk, e, nv, now);
    }
    gc_fire_gamepad(e);
}

void pump_virtual_gamepad() {
    if (!g_vctrl || !g_vctrl->gamepad) return;
    const uint32_t seq = g_gp_seq.load(std::memory_order_acquire);
    if (seq == g_gp_seen_seq) return;
    // The game's handlers index its 4 player slots with -playerIndex and abort() on anything else
    // (0x101903a4c: cmp x1,#4; b.hs abort). -assignControllerToPlayers sets it once the input system is up
    // (main-queue block from the 0x100030aa0 waiter). Until then the state stays pending, not dropped.
    const int64_t player = g_vctrl->player_index;
    if (player < 0 || player >= 4) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true)) {
            CYP_LOGW(kTag, "Virtual gamepad: input held, game has not assigned a player index yet (playerIndex=%lld)",
                     static_cast<long long>(player));
        }
        return;
    }
    static thread_local bool s_in_pump = false;  // a handler that pumps the run loop must not recurse
    if (s_in_pump) return;
    s_in_pump = true;
    VirtualGamepadState st;
    {
        std::lock_guard lock(g_gp_mtx);
        st = g_gp_pending;
    }
    g_gp_seen_seq = seq;
    float nv[kSlotCount], ov[kSlotCount];
    gp_compute(st, nv);
    // Publish the whole snapshot first: a handler may read -value of other elements.
    for (int i = 0; i < kSlotCount; ++i) ov[i] = g_gp_values[i].exchange(nv[i], std::memory_order_relaxed);
    GCGamepadObj* gp = g_vctrl->gamepad;
    for (int s = 0; s < kSlotPadBase; ++s) {
        if (nv[s] != ov[s]) gc_fire_button(gp->buttons[s], ov[s], nv[s]);
    }
    for (int p = 0; p < 3; ++p) {
        GCElementObj* pad = gp->pads[p];
        const int base = kSlotPadBase + p * 6;
        for (int k = 0; k < 4; ++k) {
            if (nv[base + k] != ov[base + k]) gc_fire_button(pad->parts[k], ov[base + k], nv[base + k]);
        }
        for (int k = 4; k < 6; ++k) {
            if (nv[base + k] == ov[base + k]) continue;
            GCElementObj* ax = pad->parts[k];
            void* blk = __atomic_load_n(&ax->value_handler, __ATOMIC_ACQUIRE);
            if (auto fn = reinterpret_cast<GcAxisFn>(gc_block_invoke(blk))) fn(blk, ax, nv[base + k]);
        }
        if (nv[base + 4] != ov[base + 4] || nv[base + 5] != ov[base + 5]) {
            void* blk = __atomic_load_n(&pad->value_handler, __ATOMIC_ACQUIRE);
            if (auto fn = reinterpret_cast<GcPadFn>(gc_block_invoke(blk))) fn(blk, pad, nv[base + 4], nv[base + 5]);
            gc_fire_gamepad(pad);
        }
    }
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 24) {
        CYP_LOGI(kTag, "Virtual gamepad -> game: buttons=0x%x L=(%.2f,%.2f) R=(%.2f,%.2f) LT=%.2f RT=%.2f",
                 st.buttons, st.lx, st.ly, st.rx, st.ry, st.lt, st.rt);
    }
    s_in_pump = false;
}

void register_virtual_game_controller() {
    objc::ObjcClass* nsobj = objc::lookup_class("NSObject");
    objc::ObjcClass* cls_ctrl = objc::lookup_class("GCController");
    objc::ObjcClass* cls_elem = objc::register_class("GCControllerElement", nsobj, sizeof(GCElementObj));
    objc::ObjcClass* cls_btn = objc::register_class("GCControllerButtonInput", cls_elem, sizeof(GCElementObj));
    objc::ObjcClass* cls_axis = objc::register_class("GCControllerAxisInput", cls_elem, sizeof(GCElementObj));
    objc::ObjcClass* cls_pad = objc::register_class("GCControllerDirectionPad", cls_elem, sizeof(GCElementObj));
    objc::ObjcClass* cls_profile = objc::register_class("GCPhysicalInputProfile", nsobj, sizeof(GCGamepadObj));
    objc::ObjcClass* cls_gp = objc::register_class("GCExtendedGamepad", cls_profile, sizeof(GCGamepadObj));
    if (!cls_ctrl || !cls_btn || !cls_axis || !cls_pad || !cls_gp) {
        CYP_LOGE(kTag, "GameController: class registration failed, virtual controller disabled");
        return;
    }
    for (auto& v : g_gp_values) v.store(0.0f, std::memory_order_relaxed);

    auto new_elem = [](objc::ObjcClass* cls, int kind, int slot, const char* name, void* gp) {
        auto* e = static_cast<GCElementObj*>(objc::alloc_object(cls, sizeof(GCElementObj)));
        e->kind = kind;
        e->slot = slot;
        e->name = name;
        e->gamepad = gp;
        return e;
    };
    auto* gp = static_cast<GCGamepadObj*>(objc::alloc_object(cls_gp, sizeof(GCGamepadObj)));
    static const char* kButtonNames[kSlotPadBase] = {
        "buttonA", "buttonB", "buttonX", "buttonY", "leftShoulder", "rightShoulder",
        "leftThumbstickButton", "rightThumbstickButton", "buttonMenu", "buttonOptions", "buttonHome",
        "leftTrigger", "rightTrigger"};
    for (int s = 0; s < kSlotPadBase; ++s) gp->buttons[s] = new_elem(cls_btn, kGcButton, s, kButtonNames[s], gp);
    static const char* kPadNames[3] = {"dpad", "leftThumbstick", "rightThumbstick"};
    static const char* kPartNames[3][6] = {
        {"dpad.up", "dpad.down", "dpad.left", "dpad.right", "dpad.xAxis", "dpad.yAxis"},
        {"leftThumbstick.up", "leftThumbstick.down", "leftThumbstick.left", "leftThumbstick.right",
         "leftThumbstick.xAxis", "leftThumbstick.yAxis"},
        {"rightThumbstick.up", "rightThumbstick.down", "rightThumbstick.left", "rightThumbstick.right",
         "rightThumbstick.xAxis", "rightThumbstick.yAxis"}};
    for (int p = 0; p < 3; ++p) {
        GCElementObj* pad = new_elem(cls_pad, kGcPad, p, kPadNames[p], gp);
        const int base = kSlotPadBase + p * 6;
        for (int k = 0; k < 4; ++k) pad->parts[k] = new_elem(cls_btn, kGcButton, base + k, kPartNames[p][k], gp);
        for (int k = 4; k < 6; ++k) pad->parts[k] = new_elem(cls_axis, kGcAxis, base + k, kPartNames[p][k], gp);
        gp->pads[p] = pad;
    }
    auto* ctrl = static_cast<GCControllerObj*>(objc::alloc_object(cls_ctrl, sizeof(GCControllerObj)));
    ctrl->gamepad = gp;
    ctrl->player_index = -1;  // GCControllerPlayerIndexUnset
    gp->controller = ctrl;
    g_vctrl = ctrl;

    using objc::IMP;
    // GCControllerElement / ButtonInput / AxisInput
    objc::register_method(cls_elem, "localizedName", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return make_nsstring(e && e->name ? e->name : "");
    }));
    objc::register_method(cls_elem, "unmappedLocalizedName", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return make_nsstring(e && e->name ? e->name : "");
    }));
    objc::register_method(cls_elem, "sfSymbolsName", reinterpret_cast<IMP>(+[](GCElementObj*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(cls_elem, "collection", reinterpret_cast<IMP>(+[](GCElementObj*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(cls_elem, "isBoundToSystemGesture", reinterpret_cast<IMP>(+[](GCElementObj*, objc::SEL) -> bool { return false; }));
    objc::register_method(cls_elem, "isAnalog", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> bool {
        if (!e) return false;
        if (e->kind == kGcButton) return e->slot == kSlotLT || e->slot == kSlotRT || e->slot >= kSlotPadBase + 6;
        return e->kind == kGcAxis ? e->slot >= kSlotPadBase + 6 : e->slot > 0;
    }));
    objc::register_method(cls_btn, "value", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> float {
        return e ? gp_slot_value(e->slot) : 0.0f;
    }));
    objc::register_method(cls_btn, "isPressed", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> bool {
        return e && gp_slot_value(e->slot) > kAnalogPressedThreshold;
    }));
    objc::register_method(cls_btn, "isTouched", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> bool {
        return e && gp_slot_value(e->slot) > 0.0f;
    }));
    objc::register_method(cls_btn, "setValueChangedHandler:", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL, void* blk) {
        if (e) gc_set_handler(&e->value_handler, blk, "valueChangedHandler", e->name);
    }));
    objc::register_method(cls_btn, "valueChangedHandler", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return e ? __atomic_load_n(&e->value_handler, __ATOMIC_ACQUIRE) : nullptr;
    }));
    objc::register_method(cls_btn, "setPressedChangedHandler:", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL, void* blk) {
        if (e) gc_set_handler(&e->pressed_handler, blk, "pressedChangedHandler", e->name);
    }));
    objc::register_method(cls_btn, "pressedChangedHandler", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return e ? __atomic_load_n(&e->pressed_handler, __ATOMIC_ACQUIRE) : nullptr;
    }));
    objc::register_method(cls_axis, "value", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> float {
        return e ? gp_slot_value(e->slot) : 0.0f;
    }));
    objc::register_method(cls_axis, "setValueChangedHandler:", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL, void* blk) {
        if (e) gc_set_handler(&e->value_handler, blk, "valueChangedHandler", e->name);
    }));
    objc::register_method(cls_axis, "valueChangedHandler", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return e ? __atomic_load_n(&e->value_handler, __ATOMIC_ACQUIRE) : nullptr;
    }));
    // GCControllerDirectionPad
    static const char* kPartSels[6] = {"up", "down", "left", "right", "xAxis", "yAxis"};
    static const IMP kPartImps[6] = {
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[0] : nullptr; }),
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[1] : nullptr; }),
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[2] : nullptr; }),
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[3] : nullptr; }),
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[4] : nullptr; }),
        reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* { return e ? e->parts[5] : nullptr; }),
    };
    for (int k = 0; k < 6; ++k) objc::register_method(cls_pad, kPartSels[k], kPartImps[k]);
    objc::register_method(cls_pad, "setValueChangedHandler:", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL, void* blk) {
        if (e) gc_set_handler(&e->value_handler, blk, "valueChangedHandler", e->name);
    }));
    objc::register_method(cls_pad, "valueChangedHandler", reinterpret_cast<IMP>(+[](GCElementObj* e, objc::SEL) -> void* {
        return e ? __atomic_load_n(&e->value_handler, __ATOMIC_ACQUIRE) : nullptr;
    }));

    // GCExtendedGamepad (also returned as -physicalInputProfile; not a GCDualSenseGamepad, so the
    // game skips the adaptive-trigger / touchpad paths).
    static const char* kGpSels[kSlotPadBase] = {
        "buttonA", "buttonB", "buttonX", "buttonY", "leftShoulder", "rightShoulder",
        "leftThumbstickButton", "rightThumbstickButton", "buttonMenu", "buttonOptions", "buttonHome",
        "leftTrigger", "rightTrigger"};
#define CYP_GP_BTN(i) reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->buttons[i] : nullptr; })
    static const IMP kGpImps[kSlotPadBase] = {
        CYP_GP_BTN(0), CYP_GP_BTN(1), CYP_GP_BTN(2), CYP_GP_BTN(3), CYP_GP_BTN(4), CYP_GP_BTN(5), CYP_GP_BTN(6),
        CYP_GP_BTN(7), CYP_GP_BTN(8), CYP_GP_BTN(9), CYP_GP_BTN(10), CYP_GP_BTN(11), CYP_GP_BTN(12)};
#undef CYP_GP_BTN
    for (int s = 0; s < kSlotPadBase; ++s) objc::register_method(cls_gp, kGpSels[s], kGpImps[s]);
    objc::register_method(cls_gp, "dpad", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->pads[0] : nullptr; }));
    objc::register_method(cls_gp, "leftThumbstick", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->pads[1] : nullptr; }));
    objc::register_method(cls_gp, "rightThumbstick", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->pads[2] : nullptr; }));
    objc::register_method(cls_gp, "controller", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->controller : nullptr; }));
    objc::register_method(cls_gp, "device", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* { return g ? g->controller : nullptr; }));
    objc::register_method(cls_gp, "setValueChangedHandler:", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL, void* blk) {
        if (g) gc_set_handler(&g->value_handler, blk, "valueChangedHandler", "extendedGamepad");
    }));
    objc::register_method(cls_gp, "valueChangedHandler", reinterpret_cast<IMP>(+[](GCGamepadObj* g, objc::SEL) -> void* {
        return g ? __atomic_load_n(&g->value_handler, __ATOMIC_ACQUIRE) : nullptr;
    }));
    objc::register_method(cls_gp, "lastEventTimestamp", reinterpret_cast<IMP>(+[](GCGamepadObj*, objc::SEL) -> double {
        return static_cast<double>(now_steady_ms()) / 1000.0;
    }));
    objc::register_method(cls_gp, "hasRemappedElements", reinterpret_cast<IMP>(+[](GCGamepadObj*, objc::SEL) -> bool { return false; }));

    // GCController
    objc::register_class_method(cls_ctrl, "controllers", reinterpret_cast<IMP>(+[](objc::ObjcClass*, objc::SEL) -> void* {
        const void* items[1] = {g_vctrl};
        return cf_array_create(nullptr, items, g_vctrl ? 1 : 0, nullptr);
    }));
    objc::register_class_method(cls_ctrl, "current", reinterpret_cast<IMP>(+[](objc::ObjcClass*, objc::SEL) -> void* { return g_vctrl; }));
    objc::register_class_method(cls_ctrl, "shouldMonitorBackgroundEvents", reinterpret_cast<IMP>(+[](objc::ObjcClass*, objc::SEL) -> bool { return true; }));
    objc::register_class_method(cls_ctrl, "setShouldMonitorBackgroundEvents:", reinterpret_cast<IMP>(+[](objc::ObjcClass*, objc::SEL, bool) {}));
    objc::register_method(cls_ctrl, "extendedGamepad", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL) -> void* { return c ? c->gamepad : nullptr; }));
    objc::register_method(cls_ctrl, "physicalInputProfile", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL) -> void* { return c ? c->gamepad : nullptr; }));
    objc::register_method(cls_ctrl, "microGamepad", reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(cls_ctrl, "productCategory", reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> void* {
        static void* s_cat = make_nsstring("Xbox One");  // == GCProductCategoryXboxOne
        return s_cat;
    }));
    objc::register_method(cls_ctrl, "vendorName", reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> void* {
        static void* s_name = make_nsstring("CyPort-Android Virtual Controller");
        return s_name;
    }));
    objc::register_method(cls_ctrl, "playerIndex", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL) -> int64_t {
        return c ? c->player_index : -1;
    }));
    objc::register_method(cls_ctrl, "setPlayerIndex:", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL, int64_t idx) {
        if (c) c->player_index = idx;
        CYP_LOGI(kTag, "GameController: setPlayerIndex:%lld", static_cast<long long>(idx));
    }));
    objc::register_method(cls_ctrl, "isAttachedToDevice", reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> bool { return true; }));
    objc::register_method(cls_ctrl, "isSnapshot", reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> bool { return false; }));
    objc::register_method(cls_ctrl, "handlerQueue", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL) -> void* { return c ? c->handler_queue : nullptr; }));
    objc::register_method(cls_ctrl, "setHandlerQueue:", reinterpret_cast<IMP>(+[](GCControllerObj* c, objc::SEL, void* q) {
        if (c) c->handler_queue = q;
        if (q) CYP_LOGW(kTag, "GameController: custom handlerQueue %p ignored, handlers run on the main run loop", q);
    }));
    for (const char* nil_sel : {"haptics", "light", "motion", "battery"}) {
        objc::register_method(cls_ctrl, nil_sel, reinterpret_cast<IMP>(+[](GCControllerObj*, objc::SEL) -> void* { return nullptr; }));
    }
    CYP_LOGI(kTag, "GameController: virtual controller %p (extendedGamepad %p) registered", ctrl, gp);
}

// Whether `obj` (already checked by plausible_object) is an instance of `cls` or of a subclass. Superclass links sit
// at +8 in both the host ObjcClass and a guest class_t, so guest subclasses of the host classes are found too.
bool instance_of(const void* obj, const objc::ObjcClass* cls) {
    if (!cls) return false;
    const objc::ObjcClass* c = static_cast<const objc::ObjcObject*>(obj)->isa;
    for (int depth = 0; c && depth < 16; ++depth) {
        if (c == cls) return true;
        if (!plausible_object(c)) return false;
        c = c->superclass;
    }
    return false;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

}  // namespace

// --- CoreFoundation object helpers (frameworks_core.hpp) ---------------------------------------------------------
std::u16string utf8_to_utf16(std::string_view s) {
    static constexpr uint32_t kMinOfLength[5] = {0, 0, 0x80, 0x800, 0x10000};  // overlong forms are invalid
    std::u16string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const auto lead = static_cast<uint8_t>(s[i]);
        uint32_t cp = lead;
        size_t n = 1;
        if (lead >= 0x80) {
            n = (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 0;
            bool ok = n != 0 && i + n <= s.size();
            if (ok) {
                cp = lead & (0x7F >> n);
                for (size_t k = 1; k < n && ok; ++k) {
                    const auto cont = static_cast<uint8_t>(s[i + k]);
                    ok = (cont & 0xC0) == 0x80;
                    cp = (cp << 6) | (cont & 0x3F);
                }
                ok = ok && cp >= kMinOfLength[n] && cp <= 0x10FFFF && (cp < 0xD800 || cp > 0xDFFF);
            }
            if (!ok) {  // one U+FFFD per bad byte, resynchronising on the next one
                out.push_back(u'�');
                ++i;
                continue;
            }
        }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
        } else {
            out.push_back(static_cast<char16_t>(cp));
        }
        i += n;
    }
    return out;
}

std::string utf16_to_utf8(const char16_t* u, size_t n) {
    std::string out;
    if (!u) return out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t cp = u[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n && u[i + 1] >= 0xDC00 && u[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (u[i + 1] - 0xDC00);
            ++i;
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        append_utf8(out, cp);
    }
    return out;
}

void cf_log_once_per_class(const char* what, const void* obj, const void* caller) {
    struct PairHash {
        size_t operator()(const std::pair<const void*, const void*>& p) const noexcept {
            return std::hash<const void*>{}(p.first) * 31 ^ std::hash<const void*>{}(p.second);
        }
    };
    static std::mutex s_mtx;
    static std::unordered_set<std::pair<const void*, const void*>, PairHash> s_seen;
    const bool is_obj = obj && plausible_object(obj);
    const objc::ObjcClass* cls = is_obj ? objc::object_class(obj) : nullptr;
    // nil and non-object pointers each share one key per message
    const void* key = !obj ? nullptr : is_obj ? static_cast<const void*>(cls) : reinterpret_cast<const void*>(1);
    {
        std::lock_guard lock(s_mtx);
        if (s_seen.size() >= 1024 || !s_seen.insert({what, key}).second) return;
    }
    const char* cls_name = !obj ? "<nil>" : !is_obj ? "<not an object>" : (cls && cls->name) ? cls->name : "<no class>";
    char thread[32] = "?";
    pthread_getname_np(pthread_self(), thread, sizeof(thread));
    if (const uint64_t vm = objc::game_vm_address(caller)) {
        CYP_LOGW(kTag, "%s: object %p of class %s, called from game vm 0x%llx, thread %d '%s' (logged once per class)",
                 what, obj, cls_name, static_cast<unsigned long long>(vm), static_cast<int>(gettid()), thread);
    } else {
        CYP_LOGW(kTag, "%s: object %p of class %s, called from %p, thread %d '%s' (logged once per class)", what, obj,
                 cls_name, caller, static_cast<int>(gettid()), thread);
    }
}

bool cf_is_string(const void* obj) {
    return obj && plausible_object(obj) && instance_of(obj, g_cls_nsstring);
}

std::string cf_string_utf8(const void* s) {
    if (!s) return {};
    if (!cf_is_string(s)) {
        cf_log_once_per_class("CFString / NSString contents of a non-string (read as \"\")", s,
                              __builtin_return_address(0));
        return {};
    }
    const auto* obj = static_cast<const objc::ObjcObject*>(s);
    if (is_host_nsstring(obj)) return static_cast<const CFStringObj*>(obj)->utf8;
    const auto* c = static_cast<const AppleCFConstantString*>(s);
    if (!c->str || c->length >= (1u << 24)) return {};
    if (c->flags == kCFConstUtf16) return utf16_to_utf8(reinterpret_cast<const char16_t*>(c->str), c->length);
    return std::string(c->str, c->length);
}

std::u16string cf_string_utf16(const void* s) {
    if (s && cf_is_string(s) && !is_host_nsstring(static_cast<const objc::ObjcObject*>(s))) {
        const auto* c = static_cast<const AppleCFConstantString*>(s);
        if (c->flags == kCFConstUtf16 && c->str && c->length < (1u << 24)) {
            return std::u16string(reinterpret_cast<const char16_t*>(c->str), c->length);
        }
    }
    return utf8_to_utf16(cf_string_utf8(s));
}

void* cf_make_string(const std::string& utf8) { return make_nsstring(utf8); }

std::string cf_dictionary_key(const void* key) {
    if (cf_is_string(key)) return cf_string_utf8(key);
    // NSNumber keys compare by value in Foundation (-isEqual:): @1 and @1.0 are the same key.
    char buf[40];
    CfNumberValue v;
    if (cf_number_value(key, &v)) {
        if (v.is_unsigned) {
            std::snprintf(buf, sizeof(buf), "\x02%llu", static_cast<unsigned long long>(v.i));
        } else if (!v.is_float) {
            std::snprintf(buf, sizeof(buf), "\x02%lld", static_cast<long long>(v.i));
        } else if (v.f == static_cast<double>(static_cast<long long>(v.f)) && std::abs(v.f) < 9.0e18) {
            std::snprintf(buf, sizeof(buf), "\x02%lld", static_cast<long long>(v.f));
        } else {
            std::snprintf(buf, sizeof(buf), "\x02%.17g", v.f);
        }
        return buf;
    }
    cf_log_once_per_class("Dictionary key that is neither a string nor a number (keyed by identity)", key,
                          __builtin_return_address(0));
    std::snprintf(buf, sizeof(buf), "\x01%p", key);
    return buf;
}

CfKind cf_kind_of(const void* obj) {
    if (!obj) return CfKind::kNull;
    if (!plausible_object(obj)) return CfKind::kOther;
    if (instance_of(obj, g_cls_nsstring)) return CfKind::kString;
    if (instance_of(obj, g_cls_cfboolean)) return CfKind::kBoolean;  // before NSNumber, its superclass
    if (instance_of(obj, g_cls_nsnumber) || instance_of(obj, g_cls_const_integer_number)) return CfKind::kNumber;
    if (instance_of(obj, g_cls_nsdata)) return CfKind::kData;
    if (instance_of(obj, g_cls_nsarray)) return CfKind::kArray;
    if (instance_of(obj, g_cls_nsdict)) return CfKind::kDictionary;
    return CfKind::kOther;
}

bool cf_number_value(const void* obj, CfNumberValue* out) {
    if (!obj || !out || !plausible_object(obj)) return false;
    if (instance_of(obj, g_cls_nsnumber)) {  // NSNumber and __NSCFBoolean
        const auto* n = static_cast<const CFNumberObj*>(obj);
        *out = CfNumberValue{n->i64, n->f64, n->is_float, false};
        return true;
    }
    if (instance_of(obj, g_cls_const_integer_number)) {
        // Clang's layout for an @123 literal (objc constant literals): {isa, @encode of the type, long long value}.
        struct ConstantIntegerNumber {
            void* isa;
            const char* encoding;
            long long value;
        };
        const auto* c = static_cast<const ConstantIntegerNumber*>(obj);
        const char e = c->encoding ? c->encoding[0] : 'q';
        const bool is_unsigned = e == 'C' || e == 'S' || e == 'I' || e == 'L' || e == 'Q';
        const double f = is_unsigned ? static_cast<double>(static_cast<uint64_t>(c->value))
                                     : static_cast<double>(c->value);
        *out = CfNumberValue{c->value, f, false, is_unsigned};
        return true;
    }
    return false;
}

void set_app_focused(bool focused) {
    g_focus_change_pending.store(focused ? 1 : -1, std::memory_order_release);
    wake_main_run_loop();
}

void request_display_resize(uint32_t width, uint32_t height) {
    if (width < 160 || height < 90) return;
    g_display_resize_pending.store((static_cast<uint64_t>(width) << 32) | height, std::memory_order_release);
    wake_main_run_loop();
}

void set_virtual_gamepad_state(const VirtualGamepadState& st) {
    {
        std::lock_guard lock(g_gp_mtx);
        g_gp_pending = st;
    }
    g_gp_seq.fetch_add(1, std::memory_order_release);
    wake_main_run_loop();
}

VirtualGamepadState current_virtual_gamepad_state() {
    std::lock_guard lock(g_gp_mtx);
    return g_gp_pending;
}

void push_mouse_move_relative(float dx, float dy) {
    // A zero move is allowed: the touch scheme sends one now and then so the game re-checks its cursor lock.
    if (!std::isfinite(dx) || !std::isfinite(dy)) return;
    {
        std::lock_guard lock(g_input_mtx);
        cursor_place_default_locked();
        // Locked (gameplay): the cursor stays where the game warped it, only the deltas count.
        if (g_cursor_mode.load(std::memory_order_relaxed) != kCursorLocked) {
            g_cursor_x = std::clamp(g_cursor_x + dx, 0.0, view_w());
            g_cursor_y = std::clamp(g_cursor_y - dy, 0.0, view_h());
        }
        enqueue_move_locked(dx, dy);
    }
    wake_main_run_loop();
}

void push_mouse_move_absolute(float nx, float ny) {
    if (!std::isfinite(nx) || !std::isfinite(ny)) return;
    {
        std::lock_guard lock(g_input_mtx);
        cursor_place_default_locked();
        const double x = std::clamp(static_cast<double>(nx), 0.0, 1.0) * view_w();
        const double y = (1.0 - std::clamp(static_cast<double>(ny), 0.0, 1.0)) * view_h();
        const double dx = x - g_cursor_x, dy = g_cursor_y - y;  // deltaY: + = down
        g_cursor_x = x;
        g_cursor_y = y;
        enqueue_move_locked(dx, dy);
    }
    wake_main_run_loop();
}

void push_mouse_button(int button, bool down) {
    if (button < kMouseLeft || button > kMouseOther) return;
    {
        std::lock_guard lock(g_input_mtx);
        cursor_place_default_locked();
        const uint32_t bit = 1u << button;
        if (((g_mouse_buttons & bit) != 0) == down) return;
        g_mouse_buttons = down ? (g_mouse_buttons | bit) : (g_mouse_buttons & ~bit);
        PendingInputEvent e;
        static constexpr uint64_t kDown[3] = {kEvLeftMouseDown, kEvRightMouseDown, kEvOtherMouseDown};
        static constexpr uint64_t kUp[3] = {kEvLeftMouseUp, kEvRightMouseUp, kEvOtherMouseUp};
        e.type = down ? kDown[button] : kUp[button];
        e.x = g_cursor_x;
        e.y = g_cursor_y;
        e.flags = g_modifier_flags;
        e.button = button;
        input_enqueue_locked(e, false);
    }
    wake_main_run_loop();
}

void push_mouse_scroll(float dx, float dy) {
    if (!std::isfinite(dx) || !std::isfinite(dy) || (dx == 0.0f && dy == 0.0f)) return;
    {
        std::lock_guard lock(g_input_mtx);
        cursor_place_default_locked();
        PendingInputEvent e;
        e.type = kEvScrollWheel;
        e.x = g_cursor_x;
        e.y = g_cursor_y;
        e.sdx = dx;
        e.sdy = dy;
        e.flags = g_modifier_flags;
        input_enqueue_locked(e, true);
    }
    wake_main_run_loop();
}

void push_key(uint16_t key, bool down) {
    {
        std::lock_guard lock(g_input_mtx);
        cursor_place_default_locked();
        PendingInputEvent e;
        e.x = g_cursor_x;
        e.y = g_cursor_y;
        e.key_code = key;
        if (const uint64_t bit = modifier_bit(key)) {
            const uint64_t flags = down ? (g_modifier_flags | bit) : (g_modifier_flags & ~bit);
            if (flags == g_modifier_flags) return;
            g_modifier_flags = flags;
            e.type = kEvFlagsChanged;
        } else {
            e.type = down ? kEvKeyDown : kEvKeyUp;
        }
        e.flags = g_modifier_flags;
        input_enqueue_locked(e, false);
    }
    wake_main_run_loop();
}

int cursor_mode() { return g_cursor_mode.load(std::memory_order_acquire); }

void set_display_config(const DisplayConfig& cfg) { g_display = cfg; }
DisplayConfig get_display_config() { return g_display; }
void set_app_paths(const std::string& bundle_dir, const std::string& docs_dir) {
    g_bundle_dir = bundle_dir;
    g_docs_dir = docs_dir;
}
void set_run_loop_max_ms(uint64_t max_ms) { g_run_loop_max_ms.store(max_ms, std::memory_order_relaxed); }
void request_app_quit() {
    g_should_quit.store(true, std::memory_order_relaxed);
    wake_main_run_loop();
}

void register_framework_shims(loader::SymbolResolver& resolver) {
    objc::ObjcClass* nsobj = objc::lookup_class("NSObject");

    // Register core ObjC classes
    g_cls_nsstring = objc::register_class("NSString", nsobj, sizeof(CFStringObj));
    objc::register_class_method(g_cls_nsstring, "stringWithUTF8String:", reinterpret_cast<objc::IMP>(&nsstr_stringWithUTF8String));
    objc::register_class_method(g_cls_nsstring, "stringWithCString:encoding:", reinterpret_cast<objc::IMP>(&nsstr_stringWithCStringEncoding));
    objc::register_method(g_cls_nsstring, "initWithUTF8String:", reinterpret_cast<objc::IMP>(&nsstr_initWithUTF8String));
    objc::register_method(g_cls_nsstring, "initWithCString:encoding:", reinterpret_cast<objc::IMP>(&nsstr_initWithCStringEncoding));
    objc::register_method(g_cls_nsstring, "UTF8String", reinterpret_cast<objc::IMP>(&nsstr_UTF8String));
    objc::register_method(g_cls_nsstring, "fileSystemRepresentation", reinterpret_cast<objc::IMP>(&nsstr_UTF8String));
    objc::register_method(g_cls_nsstring, "cStringUsingEncoding:", reinterpret_cast<objc::IMP>(&nsstr_UTF8String));
    objc::register_method(g_cls_nsstring, "getFileSystemRepresentation:maxLength:", reinterpret_cast<objc::IMP>(&nsstr_getFileSystemRepresentation));
    objc::register_method(g_cls_nsstring, "length", reinterpret_cast<objc::IMP>(&nsstr_length));
    objc::register_method(g_cls_nsstring, "lengthOfBytesUsingEncoding:", reinterpret_cast<objc::IMP>(&nsstr_lengthOfBytesUsingEncoding));
    objc::register_method(g_cls_nsstring, "isEqualToString:", reinterpret_cast<objc::IMP>(&nsstr_isEqualToString));
    objc::register_method(g_cls_nsstring, "hasPrefix:", reinterpret_cast<objc::IMP>(&nsstr_hasPrefix));
    objc::register_method(g_cls_nsstring, "hasSuffix:", reinterpret_cast<objc::IMP>(&nsstr_hasSuffix));
    objc::register_method(g_cls_nsstring, "stringByAppendingString:", reinterpret_cast<objc::IMP>(&nsstr_stringByAppendingString));
    objc::register_method(g_cls_nsstring, "stringByAppendingPathComponent:", reinterpret_cast<objc::IMP>(&nsstr_stringByAppendingPathComponent));
    objc::register_method(g_cls_nsstring, "stringByDeletingLastPathComponent", reinterpret_cast<objc::IMP>(&nsstr_stringByDeletingLastPathComponent));
    objc::register_method(g_cls_nsstring, "lastPathComponent", reinterpret_cast<objc::IMP>(&nsstr_lastPathComponent));
    objc::register_method(g_cls_nsstring, "pathExtension", reinterpret_cast<objc::IMP>(&nsstr_pathExtension));
    objc::register_method(g_cls_nsstring, "stringByDeletingPathExtension", reinterpret_cast<objc::IMP>(&nsstr_stringByDeletingPathExtension));
    objc::register_method(g_cls_nsstring, "substringWithRange:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, uint64_t loc, uint64_t len) -> void* {
        std::string s = extract_cfstring(self);
        if (loc >= s.size()) return make_nsstring("");
        return make_nsstring(s.substr(static_cast<size_t>(loc), static_cast<size_t>(len)));
    }));
    objc::register_method(g_cls_nsstring, "stringByTrimmingCharactersInSet:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void*) -> void* {
        std::string s = extract_cfstring(self);
        const char* ws = " \t\n\r\f\v";
        auto first = s.find_first_not_of(ws);
        if (first == std::string::npos) return make_nsstring("");
        auto last = s.find_last_not_of(ws);
        return make_nsstring(s.substr(first, last - first + 1));
    }));

    g_cls_nsdata = objc::register_class("NSData", nsobj, sizeof(CFDataObj));
    objc::register_class_method(g_cls_nsdata, "dataWithBytes:length:", reinterpret_cast<objc::IMP>(&nsdata_dataWithBytes));
    objc::register_method(g_cls_nsdata, "bytes", reinterpret_cast<objc::IMP>(&nsdata_bytes));
    objc::register_method(g_cls_nsdata, "length", reinterpret_cast<objc::IMP>(&nsdata_length));
    g_cls_nsmutable_data = objc::register_class("NSMutableData", g_cls_nsdata, sizeof(CFDataObj));

    g_cls_nsarray = objc::register_class("NSArray", nsobj, sizeof(CFArrayObj));
    objc::register_class_method(g_cls_nsarray, "array", reinterpret_cast<objc::IMP>(&nsarr_cls_array));
    objc::register_method(g_cls_nsarray, "init", reinterpret_cast<objc::IMP>(&nsarr_init));
    objc::register_method(g_cls_nsarray, "count", reinterpret_cast<objc::IMP>(&nsarr_count));
    objc::register_method(g_cls_nsarray, "objectAtIndex:", reinterpret_cast<objc::IMP>(&nsarr_objectAtIndex));
    objc::register_method(g_cls_nsarray, "objectAtIndexedSubscript:", reinterpret_cast<objc::IMP>(&nsarr_objectAtIndex));
    objc::register_method(g_cls_nsarray, "firstObject", reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL) -> void* {
        return (s && !s->items.empty()) ? s->items.front() : nullptr;
    }));
    objc::register_method(g_cls_nsarray, "lastObject", reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL) -> void* {
        return (s && !s->items.empty()) ? s->items.back() : nullptr;
    }));
    objc::register_method(g_cls_nsarray, "containsObject:", reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL, void* obj) -> bool {
        return s && std::find(s->items.begin(), s->items.end(), obj) != s->items.end();
    }));
    objc::register_method(g_cls_nsarray, "indexOfObject:", reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL, void* obj) -> uint64_t {
        if (!s) return INT64_MAX;  // NSNotFound
        auto it = std::find(s->items.begin(), s->items.end(), obj);
        return it == s->items.end() ? static_cast<uint64_t>(INT64_MAX) : static_cast<uint64_t>(it - s->items.begin());
    }));
    objc::register_method(g_cls_nsarray, "countByEnumeratingWithState:objects:count:",
        reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL, void* state_raw, void**, size_t) -> size_t {
            struct FastEnumState {
                unsigned long state;
                void** itemsPtr;
                unsigned long* mutationsPtr;
                unsigned long extra[5];
            };
            auto* st = static_cast<FastEnumState*>(state_raw);
            if (!s || !st || st->state != 0 || s->items.empty()) return 0;
            static unsigned long s_mut = 1;
            st->state = 1;
            st->itemsPtr = s->items.data();
            st->mutationsPtr = &s_mut;
            return s->items.size();
        }));
    struct CFEnumeratorObj : objc::ObjcObject {
        CFArrayObj* arr = nullptr;
        size_t idx = 0;
    };
    static objc::ObjcClass* cls_nsenum = objc::register_class("NSEnumerator", nsobj, sizeof(CFEnumeratorObj));
    objc::register_method(cls_nsenum, "nextObject", reinterpret_cast<objc::IMP>(+[](CFEnumeratorObj* e, objc::SEL) -> void* {
        if (!e || !e->arr || e->idx >= e->arr->items.size()) return nullptr;
        return e->arr->items[e->idx++];
    }));
    objc::register_method(cls_nsenum, "allObjects", reinterpret_cast<objc::IMP>(+[](CFEnumeratorObj* e, objc::SEL) -> void* {
        auto* out = static_cast<CFArrayObj*>(objc::alloc_object(g_cls_nsarray, sizeof(CFArrayObj)));
        new (&out->items) std::vector<void*>();
        if (e && e->arr && e->idx < e->arr->items.size()) {
            out->items.assign(e->arr->items.begin() + static_cast<ptrdiff_t>(e->idx), e->arr->items.end());
            e->idx = e->arr->items.size();
        }
        return out;
    }));
    objc::register_method(g_cls_nsarray, "objectEnumerator", reinterpret_cast<objc::IMP>(+[](CFArrayObj* s, objc::SEL) -> void* {
        auto* e = static_cast<CFEnumeratorObj*>(objc::alloc_object(cls_nsenum, sizeof(CFEnumeratorObj)));
        e->arr = s;
        e->idx = 0;
        return e;
    }));
    g_cls_nsmutable_array = objc::register_class("NSMutableArray", g_cls_nsarray, sizeof(CFArrayObj));
    objc::register_class_method(g_cls_nsmutable_array, "array", reinterpret_cast<objc::IMP>(&nsarr_cls_array));
    objc::register_class_method(g_cls_nsmutable_array, "arrayWithCapacity:", reinterpret_cast<objc::IMP>(&nsarr_cls_array));
    objc::register_method(g_cls_nsmutable_array, "addObject:", reinterpret_cast<objc::IMP>(&nsarr_addObject));
    objc::register_method(g_cls_nsmutable_array, "removeObject:", reinterpret_cast<objc::IMP>(&nsarr_removeObject));
    objc::register_method(g_cls_nsmutable_array, "removeAllObjects", reinterpret_cast<objc::IMP>(&nsarr_removeAll));

    g_cls_nsdict = objc::register_class("NSDictionary", nsobj, sizeof(CFDictObj));
    objc::register_class_method(g_cls_nsdict, "dictionary", reinterpret_cast<objc::IMP>(&nsdict_cls_dict));
    objc::register_class_method(g_cls_nsdict, "dictionaryWithObjects:forKeys:count:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* cls, objc::SEL, void* const* vals, void* const* keys, uint64_t count) -> void* {
            auto* d = static_cast<CFDictObj*>(nsdict_cls_dict(cls, nullptr));
            for (uint64_t i = 0; i < count; ++i) {
                if (keys && vals && keys[i] && vals[i]) d->kv[cf_dictionary_key(keys[i])] = vals[i];
            }
            return d;
        }));
    objc::register_method(g_cls_nsdict, "init", reinterpret_cast<objc::IMP>(&nsdict_init));
    objc::register_method(g_cls_nsdict, "count", reinterpret_cast<objc::IMP>(+[](CFDictObj* self, objc::SEL) -> uint64_t {
        return self ? self->kv.size() : 0;
    }));
    objc::register_method(g_cls_nsdict, "objectForKey:", reinterpret_cast<objc::IMP>(&nsdict_objectForKey));
    objc::register_method(g_cls_nsdict, "objectForKeyedSubscript:", reinterpret_cast<objc::IMP>(&nsdict_objectForKey));
    g_cls_nsmutable_dict = objc::register_class("NSMutableDictionary", g_cls_nsdict, sizeof(CFDictObj));
    objc::register_class_method(g_cls_nsmutable_dict, "dictionary", reinterpret_cast<objc::IMP>(&nsdict_cls_dict));
    objc::register_class_method(g_cls_nsmutable_dict, "dictionaryWithCapacity:", reinterpret_cast<objc::IMP>(&nsdict_cls_dict));
    objc::register_method(g_cls_nsmutable_dict, "setObject:forKey:", reinterpret_cast<objc::IMP>(&nsdict_setObjectForKey));
    g_cls_nsnumber = objc::register_class("NSNumber", nsobj, sizeof(CFNumberObj));
    objc::register_class_method(g_cls_nsnumber, "numberWithInt:", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL, int v) -> void* {
        auto* n = static_cast<CFNumberObj*>(objc::alloc_object(c ? c : g_cls_nsnumber, sizeof(CFNumberObj)));
        n->i64 = v; n->f64 = static_cast<double>(v); n->is_float = false; return n;
    }));
    objc::register_class_method(g_cls_nsnumber, "numberWithUnsignedInt:", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL, uint32_t v) -> void* {
        auto* n = static_cast<CFNumberObj*>(objc::alloc_object(c ? c : g_cls_nsnumber, sizeof(CFNumberObj)));
        n->i64 = static_cast<int64_t>(v); n->f64 = static_cast<double>(v); n->is_float = false; return n;
    }));
    objc::register_class_method(g_cls_nsnumber, "numberWithInteger:", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL, int64_t v) -> void* {
        auto* n = static_cast<CFNumberObj*>(objc::alloc_object(c ? c : g_cls_nsnumber, sizeof(CFNumberObj)));
        n->i64 = v; n->f64 = static_cast<double>(v); n->is_float = false; return n;
    }));
    objc::register_method(g_cls_nsnumber, "intValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> int { return n ? static_cast<int>(n->i64) : 0; }));
    objc::register_method(g_cls_nsnumber, "unsignedIntValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> uint32_t { return n ? static_cast<uint32_t>(n->i64) : 0; }));
    objc::register_method(g_cls_nsnumber, "integerValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> int64_t { return n ? n->i64 : 0; }));
    objc::register_method(g_cls_nsnumber, "unsignedIntegerValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> uint64_t { return n ? static_cast<uint64_t>(n->i64) : 0; }));
    objc::register_method(g_cls_nsnumber, "doubleValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> double { return n ? n->f64 : 0.0; }));
    objc::register_method(g_cls_nsnumber, "floatValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> float { return n ? static_cast<float>(n->f64) : 0.0f; }));
    objc::register_method(g_cls_nsnumber, "boolValue", reinterpret_cast<objc::IMP>(+[](CFNumberObj* n, objc::SEL) -> bool {
        return n && (n->is_float ? n->f64 != 0.0 : n->i64 != 0);
    }));
    g_cls_cfboolean = objc::register_class("__NSCFBoolean", g_cls_nsnumber, sizeof(CFNumberObj));
    for (int b = 0; b < 2; ++b) {
        auto* obj = new (g_cf_boolean_storage[b] + kStaticObjPrefix) CFNumberObj{};
        obj->isa = g_cls_cfboolean;
        obj->i64 = b;
        obj->f64 = b;
        (b ? g_cf_boolean_true_ptr : g_cf_boolean_false_ptr) = obj;
    }
    g_cls_nsurl = objc::register_class("NSURL", nsobj, sizeof(CFStringObj));
    objc::register_class_method(g_cls_nsurl, "fileURLWithPath:", reinterpret_cast<objc::IMP>(&nsurl_fileURLWithPath));
    objc::register_method(g_cls_nsurl, "path", reinterpret_cast<objc::IMP>(&nsurl_path));

    g_cls_nserror = objc::register_class("NSError", nsobj);
    g_cls_nsprocessinfo = objc::register_class("NSProcessInfo", nsobj);
    objc::register_class_method(g_cls_nsprocessinfo, "processInfo", reinterpret_cast<objc::IMP>(&nspi_processInfo));
    objc::register_method(g_cls_nsprocessinfo, "physicalMemory", reinterpret_cast<objc::IMP>(&nspi_physicalMemory));
    objc::register_method(g_cls_nsprocessinfo, "processorCount", reinterpret_cast<objc::IMP>(&nspi_processorCount));
    objc::register_method(g_cls_nsprocessinfo, "activeProcessorCount", reinterpret_cast<objc::IMP>(&nspi_processorCount));
    objc::register_method(g_cls_nsprocessinfo, "operatingSystemVersion", reinterpret_cast<objc::IMP>(&nspi_operatingSystemVersion));
    objc::register_method(g_cls_nsprocessinfo, "operatingSystemVersionString", reinterpret_cast<objc::IMP>(&nspi_operatingSystemVersionString));

    g_cls_nsfilemanager = objc::register_class("NSFileManager", nsobj);
    objc::register_class_method(g_cls_nsfilemanager, "defaultManager", reinterpret_cast<objc::IMP>(&nsfm_defaultManager));

    g_cls_nsnotification_center = objc::register_class("NSNotificationCenter", nsobj);
    objc::register_class_method(g_cls_nsnotification_center, "defaultCenter", reinterpret_cast<objc::IMP>(&nsnc_defaultCenter));
    objc::register_method(g_cls_nsnotification_center, "addObserver:selector:name:object:", reinterpret_cast<objc::IMP>(&nsnc_addObserver));
    objc::register_method(g_cls_nsnotification_center, "addObserverForName:object:queue:usingBlock:", reinterpret_cast<objc::IMP>(&nsnc_addObserverForName));
    objc::register_method(g_cls_nsnotification_center, "removeObserver:", reinterpret_cast<objc::IMP>(&nsnc_removeObserver));
    objc::register_method(g_cls_nsnotification_center, "removeObserver:name:object:", reinterpret_cast<objc::IMP>(&nsnc_removeObserver));

    g_cls_nsapp = objc::register_class("NSApplication", nsobj);
    objc::register_class_method(g_cls_nsapp, "sharedApplication", reinterpret_cast<objc::IMP>(&nsapp_sharedApplication));
    objc::register_method(g_cls_nsapp, "setDelegate:", reinterpret_cast<objc::IMP>(&nsapp_setDelegate));
    objc::register_method(g_cls_nsapp, "delegate", reinterpret_cast<objc::IMP>(&nsapp_delegate));
    objc::register_method(g_cls_nsapp, "setActivationPolicy:", reinterpret_cast<objc::IMP>(&nsapp_setActivationPolicy));
    objc::register_method(g_cls_nsapp, "activateIgnoringOtherApps:", reinterpret_cast<objc::IMP>(&nsapp_activateIgnoringOtherApps));
    objc::register_method(g_cls_nsapp, "finishLaunching", reinterpret_cast<objc::IMP>(&nsapp_finishLaunching));
    objc::register_method(g_cls_nsapp, "run", reinterpret_cast<objc::IMP>(&nsapp_run));
    objc::register_method(g_cls_nsapp, "terminate:", reinterpret_cast<objc::IMP>(&nsapp_terminate));
    objc::register_method(g_cls_nsapp, "stop:", reinterpret_cast<objc::IMP>(&nsapp_terminate));
    objc::register_method(g_cls_nsapp, "nextEventMatchingMask:untilDate:inMode:dequeue:", reinterpret_cast<objc::IMP>(&nsapp_nextEventMatchingMask));
    {
        static uint64_t s_pres_opts = 0;
        static objc::ObjcObject* s_main_win = nullptr;
        objc::register_method(g_cls_nsapp, "presentationOptions", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> uint64_t { return s_pres_opts; }));
        objc::register_method(g_cls_nsapp, "setPresentationOptions:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t opts) { s_pres_opts = opts; }));
        objc::register_method(g_cls_nsapp, "mainWindow", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* { return s_main_win; }));
        objc::register_method(g_cls_nsapp, "keyWindow", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* { return s_main_win; }));
        objc::register_method(g_cls_nsapp, "setMainMenu:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
        objc::register_method(g_cls_nsapp, "sendEvent:", reinterpret_cast<objc::IMP>(&nsapp_sendEvent));
    }
    g_shared_app = objc::alloc_object(g_cls_nsapp, sizeof(objc::ObjcObject));

    g_cls_nsscreen = objc::register_class("NSScreen", nsobj);
    objc::register_class_method(g_cls_nsscreen, "mainScreen", reinterpret_cast<objc::IMP>(&nsscreen_mainScreen));
    objc::register_class_method(g_cls_nsscreen, "screens", reinterpret_cast<objc::IMP>(&nsscreen_screens));
    objc::register_method(g_cls_nsscreen, "frame", reinterpret_cast<objc::IMP>(&nsscreen_frame));
    objc::register_method(g_cls_nsscreen, "visibleFrame", reinterpret_cast<objc::IMP>(&nsscreen_frame));
    objc::register_method(g_cls_nsscreen, "backingScaleFactor", reinterpret_cast<objc::IMP>(&nsscreen_backingScaleFactor));
    objc::register_method(g_cls_nsscreen, "maximumFramesPerSecond", reinterpret_cast<objc::IMP>(&nsscreen_maximumFramesPerSecond));
    objc::register_method(g_cls_nsscreen, "maximumExtendedDynamicRangeColorComponentValue",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> double { return 1.0; }));
    objc::register_method(g_cls_nsscreen, "maximumPotentialExtendedDynamicRangeColorComponentValue",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> double { return 1.0; }));
    objc::register_method(g_cls_nsscreen, "minimumRefreshInterval",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> double { return 1.0 / g_display.refresh_hz; }));
    objc::register_method(g_cls_nsscreen, "maximumRefreshInterval",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> double { return 1.0 / g_display.refresh_hz; }));
    objc::register_method(g_cls_nsscreen, "deviceDescription",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
            static void* const s_desc = [] {
                auto* d = static_cast<CFDictObj*>(nsdict_cls_dict(g_cls_nsdict, nullptr));
                auto* num = static_cast<CFNumberObj*>(objc::alloc_object(g_cls_nsnumber, sizeof(CFNumberObj)));
                num->i64 = 1;
                num->f64 = 1.0;
                d->kv["NSScreenNumber"] = num;
                return d;
            }();
            return s_desc;
        }));

    struct AppKitState {
        struct WindowState {
            void* content_view = nullptr;
            void* delegate = nullptr;
            void* first_responder = nullptr;
            uint64_t style_mask = 0;
            bool visible = true;
        };
        struct ViewState {
            void* layer = nullptr;
            void* window = nullptr;
            bool wants_layer = true;
            NSRect frame_rect{0.0, 0.0, static_cast<double>(g_display.width), static_cast<double>(g_display.height)};
        };
        static std::mutex& mtx() { static std::mutex m; return m; }
        static std::unordered_map<void*, WindowState>& windows() { static std::unordered_map<void*, WindowState> w; return w; }
        static std::unordered_map<void*, ViewState>& views() { static std::unordered_map<void*, ViewState> v; return v; }
        static std::unordered_map<void*, void*>& controllers() { static std::unordered_map<void*, void*> c; return c; }
        static void*& main_window() { static void* mw = nullptr; return mw; }
    };

    // Keep NSWindow & NSView instance_size == sizeof(ObjcObject) so guest subclasses
    // (GameWindow / GameView) never collide with host fields at +8/+16/+24.
    g_cls_nswindow = objc::register_class("NSWindow", nsobj, sizeof(objc::ObjcObject));
    objc::register_method(g_cls_nswindow, "initWithContentRect:styleMask:backing:defer:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, NSRect, uint64_t style, uint64_t, bool) -> void* {
            if (w) {
                std::lock_guard lock(AppKitState::mtx());
                AppKitState::windows()[w].style_mask = style;
                AppKitState::main_window() = w;
            }
            return w;
        }));
    objc::register_method(g_cls_nswindow, "initWithContentRect:styleMask:backing:defer:screen:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, NSRect, uint64_t style, uint64_t, bool, void*) -> void* {
            if (w) {
                std::lock_guard lock(AppKitState::mtx());
                AppKitState::windows()[w].style_mask = style;
                AppKitState::main_window() = w;
            }
            return w;
        }));
    objc::register_method(g_cls_nswindow, "setTitle:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
    objc::register_method(g_cls_nswindow, "setDelegate:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, void* d) {
        if (!w) return;
        std::lock_guard lock(AppKitState::mtx());
        AppKitState::windows()[w].delegate = d;
    }));
    objc::register_method(g_cls_nswindow, "delegate", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> void* {
        if (!w) return nullptr;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::windows()[w].delegate;
    }));
    objc::register_method(g_cls_nswindow, "setContentView:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, void* v) {
        if (!w) return;
        std::lock_guard lock(AppKitState::mtx());
        AppKitState::windows()[w].content_view = v;
        if (v) AppKitState::views()[v].window = w;
        if (v) g_event_view.store(v, std::memory_order_release);
    }));
    objc::register_method(g_cls_nswindow, "contentView", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> void* {
        if (!w) return nullptr;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::windows()[w].content_view;
    }));
    objc::register_method(g_cls_nswindow, "frame", reinterpret_cast<objc::IMP>(&nsscreen_frame));
    objc::register_method(g_cls_nswindow, "contentLayoutRect", reinterpret_cast<objc::IMP>(&nsscreen_frame));
    objc::register_method(g_cls_nswindow, "convertRectToBacking:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSRect r) -> NSRect { return r; }));
    objc::register_method(g_cls_nswindow, "convertPointFromScreen:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint pt) -> NSPoint { return pt; }));
    objc::register_method(g_cls_nswindow, "convertPointToScreen:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint pt) -> NSPoint { return pt; }));
    objc::register_method(g_cls_nswindow, "backingScaleFactor", reinterpret_cast<objc::IMP>(&nsscreen_backingScaleFactor));
    objc::register_method(g_cls_nswindow, "screen", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* { return nsscreen_mainScreen(nullptr, nullptr); }));
    objc::register_method(g_cls_nswindow, "styleMask", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> uint64_t {
        if (!w) return 0;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::windows()[w].style_mask;
    }));
    objc::register_method(g_cls_nswindow, "setStyleMask:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, uint64_t s) {
        if (!w) return;
        std::lock_guard lock(AppKitState::mtx());
        AppKitState::windows()[w].style_mask = s;
    }));
    objc::register_method(g_cls_nswindow, "isKeyWindow", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> bool {
        return w && (w == g_key_window.load(std::memory_order_acquire) || w == g_key_window_pending.load(std::memory_order_acquire)) &&
               !g_window_occluded.load(std::memory_order_relaxed);
    }));
    objc::register_method(g_cls_nswindow, "isMainWindow", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> bool { return true; }));
    objc::register_method(g_cls_nswindow, "windowNumber", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> int64_t { return 1; }));
    // makeKeyAndOrderFront: makes the window key; the didBecomeKey/occlusion callbacks follow from the run loop.
    objc::register_method(g_cls_nswindow, "makeKeyAndOrderFront:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, void*) {
        if (!w) return;
        AppKitState::main_window() = w;
        g_key_window_pending.store(w, std::memory_order_release);
        wake_main_run_loop();
        CYP_LOGI(kTag, "NSWindow makeKeyAndOrderFront: window=%p (becomes key on next run loop tick)", w);
    }));
    // NSWindowOcclusionStateVisible = 1 << 1.
    objc::register_method(g_cls_nswindow, "occlusionState", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> uint64_t {
        return g_window_occluded.load(std::memory_order_relaxed) ? 0 : 2;
    }));
    objc::register_method(g_cls_nswindow, "makeMainWindow", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) { if (w) AppKitState::main_window() = w; }));
    objc::register_method(g_cls_nswindow, "orderFront:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
    objc::register_method(g_cls_nswindow, "close", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
    objc::register_method(g_cls_nswindow, "setIsVisible:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, bool v) {
        if (!w) return;
        std::lock_guard lock(AppKitState::mtx());
        AppKitState::windows()[w].visible = v;
    }));
    objc::register_method(g_cls_nswindow, "isVisible", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> bool {
        if (!w) return true;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::windows()[w].visible;
    }));
    objc::register_method(g_cls_nswindow, "makeFirstResponder:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, void* r) -> bool {
        if (w) { std::lock_guard lock(AppKitState::mtx()); AppKitState::windows()[w].first_responder = r; }
        g_first_responder.store(r, std::memory_order_release);
        return true;
    }));
    objc::register_method(g_cls_nswindow, "firstResponder", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL) -> void* {
        if (!w) return nullptr;
        std::lock_guard lock(AppKitState::mtx());
        auto& ws = AppKitState::windows()[w];
        return ws.first_responder ? ws.first_responder : ws.content_view;
    }));
    objc::register_method(g_cls_nswindow, "setAcceptsMouseMovedEvents:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, bool) {}));
    objc::register_method(g_cls_nswindow, "setCollectionBehavior:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t) {}));
    // NSNotification (delegate callbacks receive one; -object is the window).
    g_cls_notification = objc::register_class("NSNotification", nsobj, sizeof(NSNotificationObj));
    objc::register_method(g_cls_notification, "name", reinterpret_cast<objc::IMP>(+[](NSNotificationObj* n, objc::SEL) -> void* { return n ? n->name : nullptr; }));
    objc::register_method(g_cls_notification, "object", reinterpret_cast<objc::IMP>(+[](NSNotificationObj* n, objc::SEL) -> void* { return n ? n->object : nullptr; }));
    objc::register_method(g_cls_notification, "userInfo", reinterpret_cast<objc::IMP>(+[](NSNotificationObj* n, objc::SEL) -> void* { return n ? n->user_info : nullptr; }));
    objc::register_method(g_cls_nsnotification_center, "postNotification:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSNotificationObj* n) {
        post_notification(n);
    }));
    objc::register_method(g_cls_nsnotification_center, "postNotificationName:object:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void* name, void* obj) {
        post_notification(make_notification(name, obj, nullptr));
    }));
    objc::register_method(g_cls_nsnotification_center, "postNotificationName:object:userInfo:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void* name, void* obj, void* info) {
        post_notification(make_notification(name, obj, info));
    }));

    // -[NSWindow toggleFullScreen:]. CP2077's -[GameWindow toggleWindowFullscreen:] (0x10458dc50) calls it
    // when m_isFullscreenMode differs from the wanted state, then pumps the run loop for up to 5 s until
    // its delegate's windowDidEnter/ExitFullScreen: handler updates m_isFullscreenMode. A no-op here cost a
    // 5 s stall per switch (the intro ran at 0.2 fps). The Android surface is always fullscreen, so the
    // transition completes at once: flip NSWindowStyleMaskFullScreen and send will/did to the delegate.
    objc::register_method(g_cls_nswindow, "toggleFullScreen:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* w, objc::SEL, void*) {
        if (!w) return;
        constexpr uint64_t kStyleFullScreen = 1ULL << 14;
        void* delegate = nullptr;
        bool entering = false;
        {
            std::lock_guard lock(AppKitState::mtx());
            auto& ws = AppKitState::windows()[w];
            delegate = ws.delegate;
            entering = (ws.style_mask & kStyleFullScreen) == 0;
        }
        auto notify = [&](const char* sel, const char* note_name) {
            if (!object_responds(delegate, sel)) return false;
            auto* n = make_notification(make_nsstring(note_name), w, nullptr);
            objc::cyp_objc_msgSend(delegate, objc::register_selector(sel), n);
            return true;
        };
        const bool will = notify(entering ? "windowWillEnterFullScreen:" : "windowWillExitFullScreen:",
                                 entering ? "NSWindowWillEnterFullScreenNotification" : "NSWindowWillExitFullScreenNotification");
        {
            std::lock_guard lock(AppKitState::mtx());
            auto& ws = AppKitState::windows()[w];
            ws.style_mask = entering ? (ws.style_mask | kStyleFullScreen) : (ws.style_mask & ~kStyleFullScreen);
        }
        const bool did = notify(entering ? "windowDidEnterFullScreen:" : "windowDidExitFullScreen:",
                                entering ? "NSWindowDidEnterFullScreenNotification" : "NSWindowDidExitFullScreenNotification");
        static std::atomic<uint32_t> s_logs{0};
        if (s_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            CYP_LOGI(kTag, "NSWindow toggleFullScreen: %s fullscreen (delegate=%p will=%d did=%d)",
                     entering ? "entering" : "leaving", delegate, will ? 1 : 0, did ? 1 : 0);
        }
    }));
    objc::register_method(g_cls_nswindow, "setContentAspectRatio:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint) {}));
    objc::register_method(g_cls_nswindow, "setMinSize:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint) {}));
    objc::register_method(g_cls_nswindow, "setContentSize:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint) {}));
    objc::register_method(g_cls_nswindow, "setFrameOrigin:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSPoint) {}));
    objc::register_method(g_cls_nswindow, "invalidateCursorRectsForView:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));

    g_cls_nsview = objc::register_class("NSView", nsobj, sizeof(objc::ObjcObject));
    objc::register_method(g_cls_nsview, "initWithFrame:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL, NSRect r) -> void* {
        if (v) { std::lock_guard lock(AppKitState::mtx()); AppKitState::views()[v].frame_rect = r; }
        return v;
    }));
    objc::register_method(g_cls_nsview, "frame", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> NSRect { return nsscreen_frame(nullptr, nullptr); }));
    objc::register_method(g_cls_nsview, "bounds", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> NSRect { return nsscreen_frame(nullptr, nullptr); }));
    objc::register_method(g_cls_nsview, "setFrame:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL, NSRect r) {
        if (v) { std::lock_guard lock(AppKitState::mtx()); AppKitState::views()[v].frame_rect = r; }
    }));
    objc::register_method(g_cls_nsview, "convertRectToBacking:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSRect r) -> NSRect { return r; }));
    objc::register_method(g_cls_nsview, "setWantsLayer:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL, bool b) {
        if (v) { std::lock_guard lock(AppKitState::mtx()); AppKitState::views()[v].wants_layer = b; }
    }));
    objc::register_method(g_cls_nsview, "wantsLayer", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL) -> bool {
        if (!v) return true;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::views()[v].wants_layer;
    }));
    objc::register_method(g_cls_nsview, "setLayer:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL, void* l) {
        if (v) { std::lock_guard lock(AppKitState::mtx()); AppKitState::views()[v].layer = l; }
    }));
    objc::register_method(g_cls_nsview, "layer", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL) -> void* {
        if (!v) return nullptr;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::views()[v].layer;
    }));
    objc::register_method(g_cls_nsview, "makeBackingLayer", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL) -> void* {
        if (!v) return nullptr;
        std::lock_guard lock(AppKitState::mtx());
        return AppKitState::views()[v].layer;
    }));
    objc::register_method(g_cls_nsview, "window", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* v, objc::SEL) -> void* {
        if (!v) return AppKitState::main_window();
        std::lock_guard lock(AppKitState::mtx());
        void* w = AppKitState::views()[v].window;
        return w ? w : AppKitState::main_window();
    }));
    objc::register_method(g_cls_nsview, "addTrackingArea:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
    objc::register_method(g_cls_nsview, "removeTrackingArea:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
    objc::register_method(g_cls_nsview, "setAutoresizingMask:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_nsview, "setWantsBestResolutionOpenGLSurface:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, bool) {}));
    // -[NSView resetCursorRects]: AppKit's base implementation does nothing (subclasses add cursor rects).
    objc::register_method(g_cls_nsview, "resetCursorRects", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
    objc::register_method(g_cls_nsview, "addCursorRect:cursor:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSRect, void*) {}));
    g_cls_nscursor = objc::register_class("NSCursor", nsobj);
    g_cls_nsworkspace = objc::register_class("NSWorkspace", nsobj);
    g_cls_cametallayer = objc::register_class("CAMetalLayer", nsobj);

    // Additional ObjC classes from cyberpunk's 62 imports
    const char* extra_classes[] = {
        "NSAttributedString", "NSCharacterSet", "NSConstantIntegerNumber", "NSDate",
        "NSHTTPURLResponse", "NSMutableURLRequest", "NSOperationQueue", "NSRunLoop",
        "NSThread", "NSTimer", "NSURLSession", "NSURLSessionConfiguration",
        "NSUUID", "NSValue", "NSBezierPath", "NSButton", "NSColor", "NSEvent",
        "NSFont", "NSImage", "NSMenu", "NSScrollView", "NSScroller", "NSTextView",
        "NSTrackingArea", "NSWindowController", "CAMetalDisplayLink",
        "GCController", "GCDualSenseGamepad", "GCDualShockGamepad",
        "CHHapticDynamicParameter", "CHHapticEngine", "CHHapticEvent",
        "CHHapticEventParameter", "CHHapticPattern",
        "AVAudioChannelLayout", "AVAudioEngine", "AVAudioEnvironmentNode",
        "AVAudioFormat", "AVAudioSourceNode", "MXMetricManager",
    };
    for (const char* cname : extra_classes) {
        objc::register_class(cname, nsobj);
    }
    g_cls_const_integer_number = objc::lookup_class("NSConstantIntegerNumber");
    // +[NSMenu setMenuBarVisible:] (fullscreen setup): there is no menu bar on Android.
    objc::register_class_method(objc::lookup_class("NSMenu"), "setMenuBarVisible:",
                                reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, bool) {}));

    // AVFAudio objects. Channel counts come from the AudioChannelLayout the caller supplies: Wwise's
    // AkAVAudioEngineSink builds its main-mix bed format with
    // -initWithCommonFormat:sampleRate:interleaved:channelLayout: (e.g. kAudioChannelLayoutTag_Atmos_7_1_4, 12 ch)
    // and sizes the bed ring by -[AVAudioFormat channelCount].
    struct CoreAudioASBD {
        double mSampleRate;
        uint32_t mFormatID;
        uint32_t mFormatFlags;
        uint32_t mBytesPerPacket;
        uint32_t mFramesPerPacket;
        uint32_t mBytesPerFrame;
        uint32_t mChannelsPerFrame;
        uint32_t mBitsPerChannel;
        uint32_t mReserved;
    };
    struct AVLayoutParams {
        audio::ChannelLayoutDesc desc;
        std::vector<uint8_t> raw;  // AudioChannelLayout returned by -layout
    };
    struct AVFmtParams {
        double sample_rate = 48000.0;
        uint64_t common_format = 1;  // AVAudioPCMFormatFloat32
        bool interleaved = false;
        audio::ChannelLayoutDesc layout;
        void* layout_obj = nullptr;  // retained AVAudioChannelLayout (given at init or created by -channelLayout)
        CoreAudioASBD asbd{};
    };
    static std::mutex s_av_mtx;
    static std::unordered_map<void*, AVFmtParams> s_av_fmts;
    static std::unordered_map<void*, AVLayoutParams> s_av_layouts;

    struct AVHelpers {
        static AVLayoutParams make_layout(const audio::ChannelLayoutDesc& desc, const void* acl) {
            AVLayoutParams lp;
            lp.desc = desc;
            size_t size = 32;  // header + one AudioChannelDescription, like AVAudioChannelLayout's own storage
            if (acl && desc.tag == 0) size = 12 + 20 * std::max<size_t>(1, desc.labels.size());
            lp.raw.assign(size, 0);
            if (acl) {
                std::memcpy(lp.raw.data(), acl, desc.tag == 0 ? size : 12);
            } else {
                std::memcpy(lp.raw.data(), &desc.tag, 4);
            }
            return lp;
        }
        static void* register_layout(objc::ObjcObject* self, AVLayoutParams lp) {
            if (!self) return nullptr;
            {
                std::lock_guard lock(s_av_mtx);
                s_av_layouts[self] = std::move(lp);
            }
            objc::set_object_dtor(self, +[](objc::ObjcObject* o) {
                std::lock_guard lock(s_av_mtx);
                s_av_layouts.erase(o);
            });
            return self;
        }
        // Caller holds s_av_mtx.
        static AVLayoutParams* layout_of(void* obj) {
            auto it = s_av_layouts.find(obj);
            return it != s_av_layouts.end() ? &it->second : nullptr;
        }
        static void* init_format(objc::ObjcObject* self, uint64_t common, double sr, bool inter,
                                 const audio::ChannelLayoutDesc& layout, void* layout_obj) {
            if (!self) return nullptr;
            AVFmtParams p;
            p.sample_rate = sr;
            p.common_format = common;
            p.interleaved = inter;
            p.layout = layout;
            p.layout_obj = layout_obj;
            if (layout_obj) objc::retain_object(static_cast<objc::ObjcObject*>(layout_obj));
            const uint32_t ch = layout.channels;
            const bool is_float = common == 1 || common == 2;
            const uint32_t bytes = common == 2 ? 8 : common == 3 ? 2 : 4;
            const uint32_t flags = (is_float ? 0x1u : 0x4u) | 0x8u /* packed */ | (inter ? 0u : 0x20u);
            const uint32_t bpf = inter ? bytes * ch : bytes;
            p.asbd = {sr, 0x6C70636DU /* 'lpcm' */, flags, bpf, 1, bpf, ch, bytes * 8, 0};
            void* old_layout = nullptr;
            {
                std::lock_guard lock(s_av_mtx);
                auto it = s_av_fmts.find(self);
                if (it != s_av_fmts.end()) old_layout = it->second.layout_obj;
                s_av_fmts[self] = std::move(p);
            }
            if (old_layout) objc::release_object(static_cast<objc::ObjcObject*>(old_layout));
            objc::set_object_dtor(self, +[](objc::ObjcObject* o) {
                void* lo = nullptr;
                {
                    std::lock_guard lock(s_av_mtx);
                    auto it = s_av_fmts.find(o);
                    if (it == s_av_fmts.end()) return;
                    lo = it->second.layout_obj;
                    s_av_fmts.erase(it);
                }
                if (lo) objc::release_object(static_cast<objc::ObjcObject*>(lo));
            });
            return self;
        }
        static void* init_format_with_layout(objc::ObjcObject* self, uint64_t common, double sr, bool inter,
                                             void* layout_obj) {
            audio::ChannelLayoutDesc desc;
            bool found = false;
            {
                std::lock_guard lock(s_av_mtx);
                if (AVLayoutParams* lp = layout_of(layout_obj)) {
                    desc = lp->desc;
                    found = true;
                }
            }
            if (!found || desc.channels == 0) {
                CYP_LOGW(kTag, "AVAudioFormat %p: channel layout %p unknown or empty; using stereo", self, layout_obj);
                desc = audio::default_channel_layout(2);
                layout_obj = nullptr;
            }
            return init_format(self, common, sr, inter, desc, layout_obj);
        }
    };
    static const audio::ChannelLayoutDesc s_stereo_desc = audio::default_channel_layout(2);

    if (auto* cls_av_eng = objc::lookup_class("AVAudioEngine")) {
        static auto engine_dtor = +[](objc::ObjcObject* o) { audio::av_engine_forget(o); };
        // The output node reports the stereo AAudio device (outputFormatForBus: below). Whether the game's Wwise sink
        // then renders stereo or its 36-channel spatial mix does not depend on this node or its class (the sink never
        // checks either); audio::apply_output_mode decides that (runtime audit O2, audio_shim.hpp).
        objc::register_method(cls_av_eng, "outputNode", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
            static objc::ObjcObject* out_node = objc::alloc_object(objc::lookup_class("AVAudioEnvironmentNode"), sizeof(objc::ObjcObject));
            return out_node;
        }));
        objc::register_method(cls_av_eng, "mainMixerNode", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
            static objc::ObjcObject* mixer_node = objc::alloc_object(objc::lookup_class("AVAudioEnvironmentNode"), sizeof(objc::ObjcObject));
            return mixer_node;
        }));
        objc::register_method(cls_av_eng, "attachNode:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* node) {
            objc::set_object_dtor(self, engine_dtor);
            audio::av_engine_attach(self, node);
        }));
        objc::register_method(cls_av_eng, "detachNode:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* node) {
            audio::av_engine_detach(self, node);
        }));
        objc::register_method(cls_av_eng, "connect:to:format:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* src, void*, void*) {
            audio::av_engine_set_connected(self, src, true);
        }));
        objc::register_method(cls_av_eng, "disconnectNodeOutput:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* node) {
            audio::av_engine_set_connected(self, node, false);
        }));
        objc::register_method(cls_av_eng, "disconnectNodeInput:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
        objc::register_method(cls_av_eng, "startAndReturnError:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void** error) -> bool {
            objc::set_object_dtor(self, engine_dtor);
            if (error) *error = nullptr;
            audio::av_engine_start(self);
            return true;
        }));
        objc::register_method(cls_av_eng, "stop", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) {
            audio::av_engine_stop(self);
        }));
        objc::register_method(cls_av_eng, "isRunning", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> bool {
            return audio::av_engine_is_running(self);
        }));
        objc::register_method(cls_av_eng, "isInManualRenderingMode", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> bool {
            return false;
        }));
        objc::register_method(cls_av_eng, "prepare", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
        objc::register_method(cls_av_eng, "reset", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
    }
    if (auto* cls_av_env = objc::lookup_class("AVAudioEnvironmentNode")) {
        auto* cls_dist = objc::register_class("AVAudioEnvironmentDistanceAttenuationParameters", nsobj, sizeof(objc::ObjcObject));
        objc::register_method(cls_dist, "setDistanceAttenuationModel:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, int64_t) {}));
        objc::register_method(cls_dist, "setRolloffFactor:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, float) {}));
        objc::register_method(cls_dist, "setMaximumDistance:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, float) {}));
        objc::register_method(cls_dist, "setReferenceDistance:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, float) {}));

        auto* cls_reverb = objc::register_class("AVAudioEnvironmentReverbParameters", nsobj, sizeof(objc::ObjcObject));
        objc::register_method(cls_reverb, "setEnable:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, bool) {}));
        objc::register_method(cls_reverb, "setLevel:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, float) {}));
        objc::register_method(cls_reverb, "loadFactoryReverbPreset:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, int64_t) {}));

        // The output device is the stereo AAudio stream.
        auto stereo_format = +[](objc::ObjcObject*, objc::SEL, uint64_t) -> void* {
            static objc::ObjcObject* fmt = nullptr;
            static std::once_flag once;
            std::call_once(once, [] {
                fmt = objc::alloc_object(objc::lookup_class("AVAudioFormat"), sizeof(objc::ObjcObject));
                AVHelpers::init_format(fmt, 1, 48000.0, false, s_stereo_desc, nullptr);
            });
            return fmt;
        };
        objc::register_method(cls_av_env, "outputFormatForBus:", reinterpret_cast<objc::IMP>(stereo_format));
        objc::register_method(cls_av_env, "inputFormatForBus:", reinterpret_cast<objc::IMP>(stereo_format));
        objc::register_method(cls_av_env, "setOutputVolume:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, float) {}));
        objc::register_method(cls_av_env, "outputVolume", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> float { return 1.0f; }));
        objc::register_method(cls_av_env, "setOutputType:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t) {}));
        objc::register_method(cls_av_env, "setListenerHeadTrackingEnabled:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, bool) {}));
        objc::register_method(cls_av_env, "distanceAttenuationParameters", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
            static objc::ObjcObject* p = objc::alloc_object(objc::lookup_class("AVAudioEnvironmentDistanceAttenuationParameters"), sizeof(objc::ObjcObject));
            return p;
        }));
        objc::register_method(cls_av_env, "reverbParameters", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
            static objc::ObjcObject* p = objc::alloc_object(objc::lookup_class("AVAudioEnvironmentReverbParameters"), sizeof(objc::ObjcObject));
            return p;
        }));
    }
    if (auto* cls_av_src = objc::lookup_class("AVAudioSourceNode")) {
        objc::register_method(cls_av_src, "initWithFormat:renderBlock:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* fmt, void* block) -> void* {
            AVFmtParams fp{};
            bool found = false;
            {
                std::lock_guard lock(s_av_mtx);
                if (auto it = s_av_fmts.find(fmt); it != s_av_fmts.end()) {
                    fp = it->second;
                    found = true;
                }
            }
            if (!found) {
                CYP_LOGW(kTag, "AVAudioSourceNode %p: format %p unknown; assuming 48 kHz stereo planar float", self, fmt);
                fp.layout = s_stereo_desc;
            }
            if (self && block) {
                audio::av_source_register(self, block, fp.sample_rate, fp.layout, fp.interleaved);
                objc::set_object_dtor(self, +[](objc::ObjcObject* o) { audio::av_source_forget(o); });
            }
            return self;
        }));
        struct AVAudio3DPoint { float x, y, z; };
        objc::register_method(cls_av_src, "setSourceMode:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t) {}));
        objc::register_method(cls_av_src, "setRenderingAlgorithm:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, uint64_t) {}));
        objc::register_method(cls_av_src, "setPosition:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, AVAudio3DPoint p) {
            audio::av_source_set_position(self, p.x, p.y, p.z);
        }));
        objc::register_method(cls_av_src, "position", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> AVAudio3DPoint {
            AVAudio3DPoint p{};
            audio::av_source_get_position(self, &p.x, &p.y, &p.z);
            return p;
        }));
        objc::register_method(cls_av_src, "setVolume:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, float v) {
            audio::av_source_set_volume(self, v);
        }));
        objc::register_method(cls_av_src, "volume", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> float {
            return audio::av_source_volume(self);
        }));
    }
    if (auto* cls_av_ch = objc::lookup_class("AVAudioChannelLayout")) {
        objc::register_method(cls_av_ch, "initWithLayoutTag:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, uint32_t tag) -> void* {
            return AVHelpers::register_layout(self, AVHelpers::make_layout(audio::describe_channel_layout_tag(tag), nullptr));
        }));
        objc::register_method(cls_av_ch, "initWithLayout:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, const void* acl) -> void* {
            if (!acl) return self;
            return AVHelpers::register_layout(self, AVHelpers::make_layout(audio::describe_channel_layout(acl), acl));
        }));
        objc::register_class_method(cls_av_ch, "layoutWithLayoutTag:", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL, uint32_t tag) -> void* {
            return AVHelpers::register_layout(objc::alloc_object(c, sizeof(objc::ObjcObject)),
                                              AVHelpers::make_layout(audio::describe_channel_layout_tag(tag), nullptr));
        }));
        objc::register_method(cls_av_ch, "layoutTag", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> uint32_t {
            std::lock_guard lock(s_av_mtx);
            const AVLayoutParams* lp = AVHelpers::layout_of(self);
            return lp ? lp->desc.tag : s_stereo_desc.tag;
        }));
        objc::register_method(cls_av_ch, "layout", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> const void* {
            static const AVLayoutParams s_stereo = AVHelpers::make_layout(s_stereo_desc, nullptr);
            std::lock_guard lock(s_av_mtx);
            const AVLayoutParams* lp = AVHelpers::layout_of(self);
            return lp ? lp->raw.data() : s_stereo.raw.data();
        }));
        objc::register_method(cls_av_ch, "channelCount", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> uint32_t {
            std::lock_guard lock(s_av_mtx);
            const AVLayoutParams* lp = AVHelpers::layout_of(self);
            return lp ? lp->desc.channels : 2;
        }));
        objc::register_method(cls_av_ch, "isEqual:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* other) -> bool {
            if (self == other) return true;
            std::lock_guard lock(s_av_mtx);
            const AVLayoutParams* a = AVHelpers::layout_of(self);
            const AVLayoutParams* b = AVHelpers::layout_of(other);
            const audio::ChannelLayoutDesc& da = a ? a->desc : s_stereo_desc;
            const audio::ChannelLayoutDesc& db = b ? b->desc : s_stereo_desc;
            return da.channels == db.channels && da.labels == db.labels;
        }));
    }
    if (auto* cls_av_fmt = objc::lookup_class("AVAudioFormat")) {
        objc::register_method(cls_av_fmt, "initWithCommonFormat:sampleRate:channels:interleaved:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, uint64_t common, double sr, uint32_t ch, bool inter) -> void* {
                return AVHelpers::init_format(self, common, sr, inter, audio::default_channel_layout(ch), nullptr);
            }));
        objc::register_method(cls_av_fmt, "initWithCommonFormat:sampleRate:interleaved:channelLayout:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, uint64_t common, double sr, bool inter, void* layout) -> void* {
                return AVHelpers::init_format_with_layout(self, common, sr, inter, layout);
            }));
        objc::register_method(cls_av_fmt, "initStandardFormatWithSampleRate:channels:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, double sr, uint32_t ch) -> void* {
                return AVHelpers::init_format(self, 1, sr, false, audio::default_channel_layout(ch), nullptr);
            }));
        objc::register_method(cls_av_fmt, "initStandardFormatWithSampleRate:channelLayout:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, double sr, void* layout) -> void* {
                return AVHelpers::init_format_with_layout(self, 1, sr, false, layout);
            }));
        objc::register_method(cls_av_fmt, "sampleRate", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> double {
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            return it != s_av_fmts.end() ? it->second.sample_rate : 48000.0;
        }));
        objc::register_method(cls_av_fmt, "channelCount", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> uint32_t {
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            return it != s_av_fmts.end() ? it->second.layout.channels : 2;
        }));
        objc::register_method(cls_av_fmt, "commonFormat", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> uint64_t {
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            return it != s_av_fmts.end() ? it->second.common_format : 1ULL;
        }));
        objc::register_method(cls_av_fmt, "isInterleaved", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> bool {
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            return it != s_av_fmts.end() ? it->second.interleaved : false;
        }));
        objc::register_method(cls_av_fmt, "streamDescription", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> const void* {
            static const CoreAudioASBD s_default{48000.0, 0x6C70636DU, 0x29U /* float|packed|non-interleaved */, 4, 1, 4, 2, 32, 0};
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            return it != s_av_fmts.end() ? static_cast<const void*>(&it->second.asbd) : &s_default;
        }));
        objc::register_method(cls_av_fmt, "channelLayout", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> void* {
            audio::ChannelLayoutDesc desc = s_stereo_desc;
            {
                std::lock_guard lock(s_av_mtx);
                auto it = s_av_fmts.find(self);
                if (it == s_av_fmts.end()) {
                    static objc::ObjcObject* s_stereo_obj = nullptr;
                    if (!s_stereo_obj) {
                        s_stereo_obj = objc::alloc_object(objc::lookup_class("AVAudioChannelLayout"), sizeof(objc::ObjcObject));
                        s_av_layouts[s_stereo_obj] = AVHelpers::make_layout(s_stereo_desc, nullptr);
                    }
                    return s_stereo_obj;
                }
                if (it->second.layout_obj) return it->second.layout_obj;
                desc = it->second.layout;
            }
            // Formats made from a channel count get a layout object of their own on first request.
            auto* obj = objc::alloc_object(objc::lookup_class("AVAudioChannelLayout"), sizeof(objc::ObjcObject));
            AVHelpers::register_layout(obj, AVHelpers::make_layout(desc, nullptr));
            std::lock_guard lock(s_av_mtx);
            auto it = s_av_fmts.find(self);
            if (it == s_av_fmts.end() || it->second.layout_obj) {
                void* existing = it != s_av_fmts.end() ? it->second.layout_obj : nullptr;
                s_av_layouts.erase(obj);
                objc::set_object_dtor(obj, nullptr);
                objc::release_object(obj);
                return existing;
            }
            it->second.layout_obj = obj;  // owned by the format, released by its dtor
            return obj;
        }));
    }
    if (auto* cls_wc = objc::lookup_class("NSWindowController")) {
        static std::unordered_map<void*, void*> wc_wins;
        objc::register_method(cls_wc, "initWithWindow:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* win) -> void* {
            if (self) wc_wins[self] = win;
            return self;
        }));
        objc::register_method(cls_wc, "setWindow:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void* win) {
            if (self) wc_wins[self] = win;
        }));
        objc::register_method(cls_wc, "window", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL) -> void* {
            return (self && wc_wins.count(self)) ? wc_wins[self] : AppKitState::main_window();
        }));
    }
    if (auto* cls_cs = objc::lookup_class("NSCharacterSet")) {
        objc::register_class_method(cls_cs, "whitespaceAndNewlineCharacterSet", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
            static objc::ObjcObject* ws = objc::alloc_object(c, sizeof(objc::ObjcObject));
            return ws;
        }));
    }
    if (auto* cls_img = objc::lookup_class("NSImage")) {
        objc::register_method(cls_img, "initWithSize:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, NSPoint) -> void* { return self; }));
        objc::register_method(cls_img, "lockFocus", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
        objc::register_method(cls_img, "unlockFocus", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
        objc::register_method(cls_img, "drawInRect:fromRect:operation:fraction:respectFlipped:hints:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, NSRect, NSRect, uint64_t, double, bool, void*) {}));
    }
    objc::register_method(g_cls_nscursor, "initWithImage:hotSpot:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject* self, objc::SEL, void*, NSPoint) -> void* { return self; }));
    if (auto* cls_ev = objc::lookup_class("NSEvent")) {
        // Screen coordinates = window coordinates here (the window covers the screen); centre until a touch moves it.
        objc::register_class_method(cls_ev, "mouseLocation", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL) -> NSPoint {
            return current_mouse_location();
        }));
        objc::register_class_method(cls_ev, "setMouseCoalescingEnabled:", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, bool) {}));
        // Events made by input_next_event (touch scheme). The game's handlers read type, locationInWindow, deltaX / Y,
        // scrollingDeltaX / Y, modifierFlags and keyCode; the rest is what AppKit reports for a plain mouse / key.
        g_cls_nsevent = cls_ev;
        objc::register_method(cls_ev, "type", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> uint64_t { return e ? e->type : 0; }));
        objc::register_method(cls_ev, "locationInWindow", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> NSPoint {
            return e ? NSPoint{e->x, e->y} : NSPoint{0.0, 0.0};
        }));
        objc::register_method(cls_ev, "deltaX", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> double { return e ? e->dx : 0.0; }));
        objc::register_method(cls_ev, "deltaY", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> double { return e ? e->dy : 0.0; }));
        objc::register_method(cls_ev, "deltaZ", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> double { return 0.0; }));
        objc::register_method(cls_ev, "scrollingDeltaX", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> double { return e ? e->sdx : 0.0; }));
        objc::register_method(cls_ev, "scrollingDeltaY", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> double { return e ? e->sdy : 0.0; }));
        // A wheel mouse (line steps), not a trackpad.
        objc::register_method(cls_ev, "hasPreciseScrollingDeltas", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> bool { return false; }));
        objc::register_method(cls_ev, "isDirectionInvertedFromDevice", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> bool { return false; }));
        objc::register_method(cls_ev, "phase", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> uint64_t { return 0; }));
        objc::register_method(cls_ev, "momentumPhase", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> uint64_t { return 0; }));
        objc::register_method(cls_ev, "modifierFlags", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> uint64_t { return e ? e->flags : 0; }));
        objc::register_method(cls_ev, "keyCode", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> uint16_t { return e ? e->key_code : 0; }));
        objc::register_method(cls_ev, "isARepeat", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> bool { return false; }));
        objc::register_method(cls_ev, "buttonNumber", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> int64_t { return e ? e->button : 0; }));
        objc::register_method(cls_ev, "clickCount", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> int64_t { return 1; }));
        objc::register_method(cls_ev, "pressure", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> float { return 1.0f; }));
        objc::register_method(cls_ev, "subtype", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> int16_t { return 0; }));
        objc::register_method(cls_ev, "timestamp", reinterpret_cast<objc::IMP>(+[](NSEventObj* e, objc::SEL) -> double { return e ? e->timestamp : 0.0; }));
        objc::register_method(cls_ev, "windowNumber", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> int64_t { return 1; }));
        objc::register_method(cls_ev, "window", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> void* {
            return g_key_window.load(std::memory_order_acquire);
        }));
        // Text is not typed through these events (no IME): -characters is an empty string.
        objc::register_method(cls_ev, "characters", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> void* {
            static void* const s_empty = make_nsstring("");
            return s_empty;
        }));
        objc::register_method(cls_ev, "charactersIgnoringModifiers", reinterpret_cast<objc::IMP>(+[](NSEventObj*, objc::SEL) -> void* {
            static void* const s_empty = make_nsstring("");
            return s_empty;
        }));
    }
    // NSCursor: the game sets its own cursor images (initWithImage:hotSpot: + -set); there is no system cursor on
    // Android, so they are accepted and not drawn. +currentCursor is one constant object.
    objc::register_class_method(g_cls_nscursor, "currentCursor", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
        static objc::ObjcObject* const s_cursor = objc::alloc_object(c, sizeof(objc::ObjcObject));
        return s_cursor;
    }));
    objc::register_class_method(g_cls_nscursor, "arrowCursor", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
        static objc::ObjcObject* const s_cursor = objc::alloc_object(c, sizeof(objc::ObjcObject));
        return s_cursor;
    }));
    objc::register_method(g_cls_nscursor, "set", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) {}));
    objc::register_class_method(g_cls_nscursor, "hide", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL) {}));
    objc::register_class_method(g_cls_nscursor, "unhide", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL) {}));
    // -[GameView keyDown:] hands text-input keys to [self inputContext] handleEvent:. No IME here: nil (the
    // message to nil does nothing), keys still reach the engine through keyDown: itself.
    objc::register_method(g_cls_nsview, "inputContext", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* { return nullptr; }));
    if (auto* cls_mx = objc::lookup_class("MXMetricManager")) {
        objc::register_class_method(cls_mx, "sharedManager", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
            static objc::ObjcObject* mgr = objc::alloc_object(c, sizeof(objc::ObjcObject));
            return mgr;
        }));
        objc::register_method(cls_mx, "addSubscriber:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
        objc::register_method(cls_mx, "removeSubscriber:", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*) {}));
    }

    if (auto* cls_nsdate = objc::lookup_class("NSDate")) {
        objc::register_class_method(cls_nsdate, "date",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) {
                struct NSDateObj : objc::ObjcObject { double abs_time; };
                auto* d = static_cast<NSDateObj*>(objc::alloc_object(c, sizeof(NSDateObj)));
                d->abs_time = 0.0;
                return static_cast<objc::ObjcObject*>(d);
            }));
        // +distantPast / +distantFuture are constants: one object each for the whole run, holding the creation
        // reference so a balanced retain / release by the caller never frees it. They used to allocate a new object
        // per call that nothing released ("ObjC objects" in log 225127: NSDate +1.0 per frame, 12 319 live after 8
        // minutes; an event-loop poll passes distantPast every frame).
        objc::register_class_method(cls_nsdate, "distantPast",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) {
                struct NSDateObj : objc::ObjcObject { double abs_time; };
                static objc::ObjcObject* const past = [c] {
                    auto* d = static_cast<NSDateObj*>(objc::alloc_object(c, sizeof(NSDateObj)));
                    d->abs_time = -63114076800.0;
                    return static_cast<objc::ObjcObject*>(d);
                }();
                return past;
            }));
        objc::register_class_method(cls_nsdate, "distantFuture",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) {
                struct NSDateObj : objc::ObjcObject { double abs_time; };
                static objc::ObjcObject* const future = [c] {
                    auto* d = static_cast<NSDateObj*>(objc::alloc_object(c, sizeof(NSDateObj)));
                    d->abs_time = 63114076800.0;
                    return static_cast<objc::ObjcObject*>(d);
                }();
                return future;
            }));
        objc::register_class_method(cls_nsdate, "dateWithTimeIntervalSinceNow:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL, double sec) {
                struct NSDateObj : objc::ObjcObject { double abs_time; };
                auto* d = static_cast<NSDateObj*>(objc::alloc_object(c, sizeof(NSDateObj)));
                d->abs_time = sec;
                return static_cast<objc::ObjcObject*>(d);
            }));
    }

    if (auto* cls_gc = objc::lookup_class("GCController")) {
        register_virtual_game_controller();
        objc::register_class_method(cls_gc, "startWirelessControllerDiscoveryWithCompletionHandler:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) {}));
        objc::register_class_method(cls_gc, "stopWirelessControllerDiscovery",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL) {}));
    }

    if (auto* cls_ev = objc::lookup_class("NSEvent")) {
        objc::register_class_method(cls_ev, "addLocalMonitorForEventsMatchingMask:handler:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, uint64_t, void*) -> void* {
                return reinterpret_cast<void*>(1);
            }));
        objc::register_class_method(cls_ev, "removeMonitor:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) {}));
    }

    if (auto* cls_timer = objc::lookup_class("NSTimer")) {
        objc::register_class_method(cls_timer, "scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:",
            reinterpret_cast<objc::IMP>(&nstimer_scheduled));
        objc::register_class_method(cls_timer, "timerWithTimeInterval:target:selector:userInfo:repeats:",
            reinterpret_cast<objc::IMP>(&nstimer_scheduled));
        objc::register_method(cls_timer, "invalidate",
            reinterpret_cast<objc::IMP>(+[](NSTimerObj* t, objc::SEL) { if (t) t->valid = false; }));
        objc::register_method(cls_timer, "isValid",
            reinterpret_cast<objc::IMP>(+[](NSTimerObj* t, objc::SEL) -> bool { return t && t->valid; }));
        objc::register_method(cls_timer, "userInfo",
            reinterpret_cast<objc::IMP>(+[](NSTimerObj* t, objc::SEL) -> void* { return t ? t->user_info : nullptr; }));
        objc::register_method(cls_timer, "fire",
            reinterpret_cast<objc::IMP>(+[](NSTimerObj* t, objc::SEL) {
                if (t && t->valid && t->target && t->selector) {
                    objc::cyp_objc_msgSend(t->target, t->selector, t);
                    if (!t->repeats) t->valid = false;
                }
            }));
    }

    if (auto* cls_rl = objc::lookup_class("NSRunLoop")) {
        auto get_rl = +[](objc::ObjcClass* c, objc::SEL) -> void* {
            if (!g_main_run_loop) g_main_run_loop = objc::alloc_object(c, sizeof(objc::ObjcObject));
            return g_main_run_loop;
        };
        objc::register_class_method(cls_rl, "mainRunLoop", reinterpret_cast<objc::IMP>(get_rl));
        objc::register_class_method(cls_rl, "currentRunLoop", reinterpret_cast<objc::IMP>(get_rl));
        objc::register_method(cls_rl, "addTimer:forMode:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*, void*) {}));
        objc::register_method(cls_rl, "runMode:beforeDate:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL, void*, void*) -> bool {
                tick_run_loop_timers();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return true;
            }));
    }

    g_ns_default_runloop_mode.isa = g_cls_nsstring;
    g_ns_common_modes.isa = g_cls_nsstring;
    g_ns_event_tracking_mode.isa = g_cls_nsstring;
    g_cocoa_err.isa = g_cls_nsstring;
    g_posix_err.isa = g_cls_nsstring;
    g_osstatus_err.isa = g_cls_nsstring;
    g_mach_err.isa = g_cls_nsstring;
    g_gc_ctrl_conn.isa = g_cls_nsstring;
    g_gc_ctrl_disc.isa = g_cls_nsstring;

    // Bind _OBJC_CLASS_$_* and _OBJC_METACLASS_$_* for all registered classes
    auto reg_cls = [&](const char* name) {
        if (auto* c = objc::lookup_class(name)) {
            resolver.register_host_symbol(std::string("_OBJC_CLASS_$_") + name, c);
            resolver.register_host_symbol(std::string("_OBJC_METACLASS_$_") + name, c->isa);
        }
    };
    for (const char* cname : {
             "NSString", "NSData", "NSMutableData", "NSArray", "NSMutableArray",
             "NSDictionary", "NSMutableDictionary", "NSNumber", "NSURL", "NSError",
             "NSProcessInfo", "NSFileManager", "NSNotificationCenter", "NSApplication",
             "NSScreen", "NSWindow", "NSView", "NSCursor", "NSWorkspace", "CAMetalLayer"}) {
        reg_cls(cname);
    }
    for (const char* cname : extra_classes) {
        reg_cls(cname);
    }

    auto reg_cf_str_ptr = [&](const char* lib, const char* sym, AppleCFConstantString* val) {
        auto** slot = new void*(val);
        resolver.register_host_library_symbol(lib, sym, slot);
    };
    auto reg_cf_new_str = [&](const char* lib, const char* sym, const char* text) {
        auto** slot = new void*(make_nsstring(text));
        resolver.register_host_library_symbol(lib, sym, slot);
    };
    auto reg_cf = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("CoreFoundation", name, reinterpret_cast<void*>(ptr));
    };
    reg_cf("___CFConstantStringClassReference", g_cls_nsstring);
    reg_cf("_kCFAllocatorDefault", &g_cf_allocator_default);
    reg_cf("_kCFBooleanTrue", &g_cf_boolean_true_ptr);
    reg_cf("_kCFBooleanFalse", &g_cf_boolean_false_ptr);
    reg_cf("_CFAllocatorGetDefault", +[]() -> void* { return &g_cf_allocator_default; });
    reg_cf("_CFStringCreateWithCString", &cf_string_create_cstr);
    reg_cf("_CFStringCreateWithBytes", &cf_string_create_bytes);
    reg_cf("_CFStringGetCStringPtr", &cf_string_get_cstr_ptr);
    reg_cf("_CFStringGetLength", &cf_string_get_length);
    reg_cf("_CFStringGetCString", &cf_string_get_cstr);
    reg_cf("_CFArrayCreate", &cf_array_create);
    reg_cf("_CFArrayGetCount", &cf_array_get_count);
    reg_cf("_CFArrayGetValueAtIndex", &cf_array_get_value);
    reg_cf("_CFDictionaryCreate", &cf_dict_create);
    reg_cf("_CFDictionaryGetValueIfPresent", &cf_dict_get_value_if_present);
    reg_cf("_CFRelease", &cf_release);
    reg_cf_str_ptr("CoreFoundation", "_NSDefaultRunLoopMode", &g_ns_default_runloop_mode);
    reg_cf_str_ptr("CoreFoundation", "_NSRunLoopCommonModes", &g_ns_common_modes);
    static_assert(sizeof(CFArrayObj) <= sizeof(g_empty_nsarray_storage), "CFArrayObj fits in g_empty_nsarray_storage");
    auto* empty_arr = new (g_empty_nsarray_storage) CFArrayObj{};
    empty_arr->isa = g_cls_nsarray;
    g_empty_nsarray_ptr = g_empty_nsarray_storage;
    reg_cf("___NSArray0__", &g_empty_nsarray_ptr);
    reg_cf("___NSArray0__struct", g_empty_nsarray_storage);

    auto reg_fd = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("Foundation", name, reinterpret_cast<void*>(ptr));
    };
    reg_fd("_NSLog", &darwin_nslog);
    reg_fd("_NSTemporaryDirectory", &foundation_temp_dir);
    reg_cf_str_ptr("Foundation", "_NSCocoaErrorDomain", &g_cocoa_err);
    reg_cf_str_ptr("Foundation", "_NSPOSIXErrorDomain", &g_posix_err);
    reg_cf_str_ptr("Foundation", "_NSOSStatusErrorDomain", &g_osstatus_err);
    reg_cf_str_ptr("Foundation", "_NSMachErrorDomain", &g_mach_err);
    reg_cf_new_str("Foundation", "_NSProcessInfoPerformanceProfileDidChangeNotification", "NSProcessInfoPerformanceProfileDidChangeNotification");

    auto reg_ak = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("AppKit", name, reinterpret_cast<void*>(ptr));
    };
    reg_ak("_NSApp", &g_shared_app);
    reg_cf_str_ptr("AppKit", "_NSEventTrackingRunLoopMode", &g_ns_event_tracking_mode);

    auto reg_cg = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("CoreGraphics", name, reinterpret_cast<void*>(ptr));
    };
    reg_cg("_CGMainDisplayID", &cg_main_display_id);
    reg_cg("_CGGetActiveDisplayList", &cg_get_active_display_list);
    reg_cg("_CGDisplayBounds", &cg_display_bounds);
    reg_cg("_CGDisplayPixelsWide", &cg_display_pixels_wide);
    reg_cg("_CGDisplayPixelsHigh", &cg_display_pixels_high);
    reg_cg("_CGDisplayIsBuiltin", &cg_display_is_builtin);
    reg_cg("_CGDisplayIsInMirrorSet", &cg_display_is_in_mirror_set);
    reg_cg("_CGDisplayVendorNumber", &cg_display_vendor);
    reg_cg("_CGDisplayModelNumber", &cg_display_model);
    reg_cg("_CGDisplaySerialNumber", &cg_display_serial);
    reg_cg("_CGDisplayCopyDisplayMode", &cg_display_copy_mode);
    reg_cg("_CGDisplayCopyAllDisplayModes", &cg_display_copy_all_modes);
    reg_cg("_CGDisplayModeGetWidth", &cg_mode_get_width);
    reg_cg("_CGDisplayModeGetPixelWidth", &cg_mode_get_width);
    reg_cg("_CGDisplayModeGetHeight", &cg_mode_get_height);
    reg_cg("_CGDisplayModeGetPixelHeight", &cg_mode_get_height);
    reg_cg("_CGDisplayModeGetRefreshRate", &cg_mode_get_refresh);
    reg_cg("_CGDisplayModeRelease", &cg_mode_release);
    reg_cg("_CGAssociateMouseAndMouseCursorPosition", &cg_associate_mouse);
    reg_cg("_CGWarpMouseCursorPosition", &cg_warp_mouse);

    auto reg_io = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("IOKit", name, reinterpret_cast<void*>(ptr));
    };
    reg_io("_kIOMainPortDefault", &g_io_main_port);
    reg_io("_IOServiceMatching", +[](const char*) -> void* { return nullptr; });
    reg_io("_IOServiceGetMatchingServices", +[](uint32_t, void*, uint32_t* it) -> int { if (it) *it = 0; return 0; });
    reg_io("_IOIteratorNext", +[](uint32_t) -> uint32_t { return 0; });
    reg_io("_IOObjectRelease", +[](uint32_t) -> int { return 0; });

    reg_cf_str_ptr("GameController", "_GCControllerDidConnectNotification", &g_gc_ctrl_conn);
    reg_cf_str_ptr("GameController", "_GCControllerDidDisconnectNotification", &g_gc_ctrl_disc);
    // Compared with -[GCController productCategory] in -[GameApplicationDelegate assignControllerToPlayers]
    // (0x100031b84..): glyph set selection. Were unresolved (nil) before the virtual controller existed.
    reg_cf_new_str("GameController", "_GCProductCategoryDualSense", "DualSense");
    reg_cf_new_str("GameController", "_GCProductCategoryDualShock4", "DualShock 4");
    reg_cf_new_str("GameController", "_GCProductCategoryXboxOne", "Xbox One");
    reg_cf_new_str("GameController", "_GCMouseDidConnectNotification", "GCMouseDidConnectNotification");
    reg_cf_new_str("GameController", "_GCMouseDidDisconnectNotification", "GCMouseDidDisconnectNotification");
    reg_cf_new_str("AVFAudio", "_AVAudioEngineConfigurationChangeNotification", "AVAudioEngineConfigurationChangeNotification");
    reg_cf_new_str("Metal", "_MTLCommandBufferEncoderInfoErrorKey", "MTLCommandBufferEncoderInfoErrorKey");
    reg_cf_new_str("Metal", "_MTLCounterErrorDomain", "MTLCounterErrorDomain");
    reg_cf_new_str("Metal", "_MTLIOErrorDomain", "MTLIOErrorDomain");
    reg_cf_new_str("Metal", "_MTLLogStateErrorDomain", "MTLLogStateErrorDomain");
    reg_cf_new_str("Metal", "_MTLDeviceWasAddedNotification", "MTLDeviceWasAddedNotification");
    reg_cf_new_str("Metal", "_MTLDeviceRemovalRequestedNotification", "MTLDeviceRemovalRequestedNotification");
    reg_cf_new_str("Metal", "_MTLDeviceWasRemovedNotification", "MTLDeviceWasRemovedNotification");

    // Also expose NSBundle mainBundle path helper if needed
    objc::ObjcClass* cls_bundle = objc::register_class("NSBundle", nsobj);
    objc::register_class_method(cls_bundle, "mainBundle", reinterpret_cast<objc::IMP>(+[]() -> void* {
        static objc::ObjcObject* b = objc::alloc_object(objc::lookup_class("NSBundle"), sizeof(objc::ObjcObject));
        return b;
    }));
    objc::register_method(cls_bundle, "bundlePath", reinterpret_cast<objc::IMP>(&nsbundle_bundlePath));
    objc::register_method(cls_bundle, "resourcePath", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
        return make_nsstring(g_bundle_dir + "/Contents/Resources");
    }));
    objc::register_method(cls_bundle, "executablePath", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
        return make_nsstring(g_bundle_dir + "/Contents/MacOS/Cyberpunk2077");
    }));
    objc::register_method(cls_bundle, "bundleIdentifier", reinterpret_cast<objc::IMP>(+[](objc::ObjcObject*, objc::SEL) -> void* {
        return make_nsstring("com.cdprojektred.Cyberpunk2077");
    }));
    reg_cls("NSBundle");
}

}  // namespace cyport::frameworks
