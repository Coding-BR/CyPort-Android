package com.cyport.android

import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/**
 * A real controller (USB / Bluetooth) as the game's GCController. Android delivers it as key events (buttons, some
 * d-pads) and joystick motion events (sticks, analog triggers, hat d-pad); both end up in the same virtual
 * extendedGamepad the on-screen controller feeds (CyPortJni.nativeSetGamepadState, Xbox layout), so the runtime
 * needs nothing new. Bit numbers match VirtualGamepadButton in runtime/frameworks/frameworks_core.hpp.
 *
 * While a real controller is connected GameActivity hides the on-screen one, so the two never write at once.
 */
class PhysicalGamepad(
    /** The guide / home button of the controller (KEYCODE_BUTTON_MODE) was pressed. */
    private val onModeButton: () -> Unit,
) {
    companion object {
        private const val BTN_A = 0
        private const val BTN_B = 1
        private const val BTN_X = 2
        private const val BTN_Y = 3
        private const val BTN_LB = 4
        private const val BTN_RB = 5
        private const val BTN_L3 = 6
        private const val BTN_R3 = 7
        private const val BTN_UP = 8
        private const val BTN_DOWN = 9
        private const val BTN_LEFT = 10
        private const val BTN_RIGHT = 11
        private const val BTN_MENU = 12
        private const val BTN_OPTIONS = 13
        private const val HAT_MASK = (1 shl BTN_UP) or (1 shl BTN_DOWN) or (1 shl BTN_LEFT) or (1 shl BTN_RIGHT)
        private const val DEAD_ZONE = 0.12f

        /** A device with a gamepad's buttons or a joystick's axes that is real hardware (not an on-screen source). */
        fun isController(d: InputDevice?): Boolean {
            if (d == null || d.isVirtual) return false
            val s = d.sources
            return (s and InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD ||
                (s and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
        }

        /** Names of the controllers connected right now. */
        fun connected(): List<String> =
            InputDevice.getDeviceIds().toList().mapNotNull { InputDevice.getDevice(it) }.filter { isController(it) }
                .map { it.name ?: "controller" }

        private fun buttonBit(keyCode: Int): Int = when (keyCode) {
            KeyEvent.KEYCODE_BUTTON_A -> BTN_A
            KeyEvent.KEYCODE_BUTTON_B -> BTN_B
            KeyEvent.KEYCODE_BUTTON_X -> BTN_X
            KeyEvent.KEYCODE_BUTTON_Y -> BTN_Y
            KeyEvent.KEYCODE_BUTTON_L1 -> BTN_LB
            KeyEvent.KEYCODE_BUTTON_R1 -> BTN_RB
            KeyEvent.KEYCODE_BUTTON_THUMBL -> BTN_L3
            KeyEvent.KEYCODE_BUTTON_THUMBR -> BTN_R3
            KeyEvent.KEYCODE_DPAD_UP -> BTN_UP
            KeyEvent.KEYCODE_DPAD_DOWN -> BTN_DOWN
            KeyEvent.KEYCODE_DPAD_LEFT -> BTN_LEFT
            KeyEvent.KEYCODE_DPAD_RIGHT -> BTN_RIGHT
            KeyEvent.KEYCODE_BUTTON_START -> BTN_MENU
            // Some controllers report their "back / view" button as BACK: it is the game's options button, not exit.
            KeyEvent.KEYCODE_BUTTON_SELECT, KeyEvent.KEYCODE_BACK -> BTN_OPTIONS
            else -> -1
        }
    }

    private var keyMask = 0       // buttons held (key events)
    private var hatMask = 0       // d-pad from the hat axes
    private var keyLt = false     // digital triggers (controllers without analog ones)
    private var keyRt = false
    private var lx = 0f
    private var ly = 0f
    private var rx = 0f
    private var ry = 0f
    private var lt = 0f
    private var rt = 0f

    private var sentMask = -1
    private var sentAxes = FloatArray(6)

    /** True when the event came from a controller and was consumed. */
    fun onKey(event: KeyEvent): Boolean {
        if (!isController(event.device)) return false
        val down = when (event.action) {
            KeyEvent.ACTION_DOWN -> true
            KeyEvent.ACTION_UP -> false
            else -> return false
        }
        when (event.keyCode) {
            KeyEvent.KEYCODE_BUTTON_L2 -> keyLt = down
            KeyEvent.KEYCODE_BUTTON_R2 -> keyRt = down
            KeyEvent.KEYCODE_BUTTON_MODE -> {
                if (down && event.repeatCount == 0) onModeButton()
                return true
            }
            else -> {
                val bit = buttonBit(event.keyCode)
                // Volume, media and other keys of a controller keep their system meaning.
                if (bit < 0) return false
                keyMask = if (down) keyMask or (1 shl bit) else keyMask and (1 shl bit).inv()
            }
        }
        send()
        return true
    }

    private fun axis(ev: MotionEvent, axis: Int): Float {
        val range = ev.device?.getMotionRange(axis, ev.source) ?: return 0f
        val v = ev.getAxisValue(axis)
        return if (abs(v) <= range.flat) 0f else v
    }

    private fun hasAxis(ev: MotionEvent, axis: Int): Boolean = ev.device?.getMotionRange(axis, ev.source) != null

    /** Radial dead zone, rescaled so the stick still reaches 1.0 at its edge. */
    private fun stick(x: Float, y: Float): Pair<Float, Float> {
        val len = hypot(x, y)
        if (len < DEAD_ZONE) return 0f to 0f
        val k = ((len - DEAD_ZONE) / (1f - DEAD_ZONE)).coerceAtMost(1f) / len
        return (x * k).coerceIn(-1f, 1f) to (y * k).coerceIn(-1f, 1f)
    }

    /** True when the event came from a controller's sticks / triggers / hat and was consumed. */
    fun onMotion(ev: MotionEvent): Boolean {
        if ((ev.source and InputDevice.SOURCE_JOYSTICK) != InputDevice.SOURCE_JOYSTICK ||
            ev.actionMasked != MotionEvent.ACTION_MOVE || !isController(ev.device)
        ) return false
        // Android: +y is down; the runtime's sticks are +y up.
        stick(axis(ev, MotionEvent.AXIS_X), axis(ev, MotionEvent.AXIS_Y)).let { (x, y) -> lx = x; ly = -y }
        // Right stick: Z / RZ on Xbox, DualShock / DualSense and most HID pads; RX / RY on the rest.
        val zr = hasAxis(ev, MotionEvent.AXIS_Z) && hasAxis(ev, MotionEvent.AXIS_RZ)
        val rawRx = if (zr) axis(ev, MotionEvent.AXIS_Z) else axis(ev, MotionEvent.AXIS_RX)
        val rawRy = if (zr) axis(ev, MotionEvent.AXIS_RZ) else axis(ev, MotionEvent.AXIS_RY)
        stick(rawRx, rawRy).let { (x, y) -> rx = x; ry = -y }
        lt = max(axis(ev, MotionEvent.AXIS_LTRIGGER), axis(ev, MotionEvent.AXIS_BRAKE)).coerceIn(0f, 1f)
        rt = max(axis(ev, MotionEvent.AXIS_RTRIGGER), axis(ev, MotionEvent.AXIS_GAS)).coerceIn(0f, 1f)
        val hx = ev.getAxisValue(MotionEvent.AXIS_HAT_X)
        val hy = ev.getAxisValue(MotionEvent.AXIS_HAT_Y)
        var hat = 0
        if (hx < -0.5f) hat = hat or (1 shl BTN_LEFT)
        if (hx > 0.5f) hat = hat or (1 shl BTN_RIGHT)
        if (hy < -0.5f) hat = hat or (1 shl BTN_UP)
        if (hy > 0.5f) hat = hat or (1 shl BTN_DOWN)
        hatMask = hat and HAT_MASK
        send()
        return true
    }

    /** Neutral state to the game (controller disconnected, activity paused). */
    fun reset() {
        keyMask = 0
        hatMask = 0
        keyLt = false
        keyRt = false
        lx = 0f; ly = 0f; rx = 0f; ry = 0f; lt = 0f; rt = 0f
        send()
    }

    private fun send() {
        val mask = keyMask or hatMask
        val l = if (keyLt) 1f else lt
        val r = if (keyRt) 1f else rt
        val a = sentAxes
        if (mask == sentMask && a[0] == lx && a[1] == ly && a[2] == rx && a[3] == ry && a[4] == l && a[5] == r) return
        sentMask = mask
        a[0] = lx; a[1] = ly; a[2] = rx; a[3] = ry; a[4] = l; a[5] = r
        CyPortJni.nativeSetGamepadState(mask, lx, ly, rx, ry, l, r)
    }
}
