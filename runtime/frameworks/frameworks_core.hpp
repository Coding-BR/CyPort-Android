#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "../loader/symbol_resolver.hpp"

namespace cyport::frameworks {

struct DisplayConfig {
    uint32_t width = 1920;
    uint32_t height = 1080;
    float refresh_hz = 60.0f;
    float scale_factor = 1.0f;
};

void set_display_config(const DisplayConfig& cfg);
// The screen the game sees (NSScreen / NSWindow / CGDisplay); CAMetalLayer drawables default to this size.
DisplayConfig get_display_config();
void set_app_paths(const std::string& bundle_dir, const std::string& docs_dir);
void set_run_loop_max_ms(uint64_t max_ms);
void request_app_quit();
// Android activity resumed (true) / paused (false) -> the game window becomes / resigns key
// (windowDidBecomeKey: / windowDidResignKey: + occlusion), delivered on the main run loop thread.
void set_app_focused(bool focused);
// The screen the game sees changes its size while the game runs (in-game "widescreen" switch; any thread). Applied
// on the main run loop, followed by NSApplicationDidChangeScreenParametersNotification and windowDidResize: /
// windowDidChangeScreen: on the key window. Whether the game then resizes its drawable is up to the game.
void request_display_resize(uint32_t width, uint32_t height);

// Virtual gamepad (Android on-screen controller -> GameController.framework emulation).
// The game sees one connected GCController with an extendedGamepad profile.
enum VirtualGamepadButton : uint32_t {
    kVgpA = 0, kVgpB, kVgpX, kVgpY,
    kVgpLeftShoulder, kVgpRightShoulder,
    kVgpLeftThumbstickButton, kVgpRightThumbstickButton,
    kVgpDpadUp, kVgpDpadDown, kVgpDpadLeft, kVgpDpadRight,
    kVgpMenu, kVgpOptions, kVgpHome,
    kVgpButtonCount
};
struct VirtualGamepadState {
    uint32_t buttons = 0;         // bit (1u << VirtualGamepadButton)
    float lx = 0.0f, ly = 0.0f;   // left stick, -1..1, +y = up (GameController convention)
    float rx = 0.0f, ry = 0.0f;   // right stick
    float lt = 0.0f, rt = 0.0f;   // triggers, 0..1
};
// Thread-safe; value-changed handlers fire later on the game's main run loop thread.
void set_virtual_gamepad_state(const VirtualGamepadState& st);
// The state last set (any thread): what the player holds now, whether or not the game has read it yet. Used by the
// game frame generation (metal_runtime_mtlfx.inl), which must not continue a camera turn the player has let go of.
VirtualGamepadState current_virtual_gamepad_state();

// Mouse and keyboard (the Android touch scheme, docs/touch_controls.md) -> AppKit events. The game pumps them itself
// (-nextEventMatchingMask: then -sendEvent:, 0x104eb974c) and its GameView reads deltaX / deltaY (camera),
// locationInWindow (menu cursor), scrollingDeltaX / Y, keyCode and modifierFlags. All calls are thread-safe; the
// events reach the game on its main thread.
enum MouseButton : int { kMouseLeft = 0, kMouseRight = 1, kMouseOther = 2 };
// Relative motion in view points, +dy = down (NSEvent deltaY). Moves the cursor too while the game has not locked it.
void push_mouse_move_relative(float dx, float dy);
// Cursor to a point of the game view: 0..1, origin top-left (Android); sent as a mouse move with that delta.
void push_mouse_move_absolute(float nx, float ny);
void push_mouse_button(int button, bool down);
// Wheel: +dy = scroll up (NSEvent scrollingDeltaY).
void push_mouse_scroll(float dx, float dy);
// macOS virtual key code (kVK_*). Shift / Control / Option / Command / Caps Lock become flagsChanged: events.
void push_key(uint16_t mac_key_code, bool down);
// What the game did with the cursor last: kCursorUnknown (no CGAssociateMouseAndMouseCursorPosition call yet),
// kCursorFree (menus: the cursor follows the mouse) or kCursorLocked (gameplay: the mouse turns the camera).
enum CursorMode : int { kCursorUnknown = 0, kCursorFree = 1, kCursorLocked = 2 };
int cursor_mode();

// --- CoreFoundation object helpers (also used by frameworks_ext.cpp) ---------------------------------------------
// String objects are host NSStrings (UTF-8 inside) and constant CFStrings in Apple's layout (8-bit or UTF-16, the
// game's __cfstring literals and the runtime's own constants). CFString counts lengths and ranges in UTF-16 units.
std::u16string utf8_to_utf16(std::string_view utf8);       // invalid bytes become U+FFFD
std::string utf16_to_utf8(const char16_t* units, size_t n);  // unpaired surrogates become U+FFFD
bool cf_is_string(const void* obj);
// Contents of a string object; "" for nil and for any other object (logged once per class).
std::string cf_string_utf8(const void* s);
std::u16string cf_string_utf16(const void* s);
void* cf_make_string(const std::string& utf8);  // new host NSString, +1
// What the NSDictionary / CFDictionary shims store `key` under: a string's contents, any other object by identity
// (Foundation would use -isEqual: / -hash; the game's keys are strings, others are logged once per class).
std::string cf_dictionary_key(const void* key);  // numbers by value
// Kind of a host Foundation / CF object (CFGetTypeID).
enum class CfKind { kNull, kString, kData, kArray, kDictionary, kNumber, kBoolean, kOther };
CfKind cf_kind_of(const void* obj);
// Value of a number object: NSNumber, kCFBooleanTrue / False, the game's NSConstantIntegerNumber literals.
struct CfNumberValue {
    int64_t i = 0;
    double f = 0.0;
    bool is_float = false;
    bool is_unsigned = false;  // `i` holds a uint64_t
};
bool cf_number_value(const void* obj, CfNumberValue* out);  // false: not a number object
// "<what>: object %p of class X, called from game vm 0x..., thread ..." once per (what, class): for a CF / Foundation
// shim handed an object it does not handle. `what` must be a string literal (it is part of the key).
void cf_log_once_per_class(const char* what, const void* obj, const void* caller);

// Registers CoreFoundation, Foundation, AppKit, CoreGraphics, IOKit,
// QuartzCore, GameController, CoreHaptics, Audio stubs/shims strictly
// covering symbols imported by Cyberpunk 2077.
void register_framework_shims(loader::SymbolResolver& resolver);

}  // namespace cyport::frameworks
