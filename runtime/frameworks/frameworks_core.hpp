#pragma once

#include <cstdint>
#include <string>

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

// Registers CoreFoundation, Foundation, AppKit, CoreGraphics, IOKit,
// QuartzCore, GameController, CoreHaptics, Audio stubs/shims strictly
// covering symbols imported by Cyberpunk 2077.
void register_framework_shims(loader::SymbolResolver& resolver);

}  // namespace cyport::frameworks
