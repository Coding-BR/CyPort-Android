package com.cyport.android

import android.content.Context
import android.graphics.Canvas
import android.graphics.Rect
import android.view.MotionEvent
import kotlin.math.hypot

/**
 * Cyberpunk-styled multi-touch on-screen controller. Its state goes to the runtime's virtual
 * GCController (CyPortJni.nativeSetGamepadState), which the game sees as an Xbox-layout
 * extendedGamepad. Bit numbers must match VirtualGamepadButton in runtime/frameworks/frameworks_core.hpp.
 * Every control can be moved and resized in the layout editor (EditableControlsView, scheme "pad").
 */
class VirtualGamepadView(ctx: Context, layout: ControlLayout) : EditableControlsView(ctx, ControlLayout.SCHEME_PAD, layout) {
    private companion object {
        const val BTN_A = 0
        const val BTN_B = 1
        const val BTN_X = 2
        const val BTN_Y = 3
        const val BTN_LB = 4
        const val BTN_RB = 5
        const val BTN_L3 = 6
        const val BTN_R3 = 7
        const val BTN_UP = 8
        const val BTN_DOWN = 9
        const val BTN_LEFT = 10
        const val BTN_RIGHT = 11
        const val BTN_MENU = 12
        const val BTN_OPTIONS = 13
        // Not GameController buttons: triggers are analog axes.
        const val CTL_LT = 100
        const val CTL_RT = 101
    }

    private class PadButton(id: String, label: String, color: Int, shape: Shape, val code: Int) :
        Item(id, label, color, shape)

    private val buttons = listOf(
        PadButton("a", "A", NEON_CYAN, Shape.CHAMFER_CIRCLE, BTN_A),
        PadButton("b", "B", NEON_RED, Shape.CHAMFER_CIRCLE, BTN_B),
        PadButton("x", "X", NEON_CYAN, Shape.CHAMFER_CIRCLE, BTN_X),
        PadButton("y", "Y", NEON_YELLOW, Shape.CHAMFER_CIRCLE, BTN_Y),
        PadButton("lb", "LB", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_LB),
        PadButton("rb", "RB", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_RB),
        PadButton("lt", "LT", NEON_RED, Shape.CHAMFER_RECT, CTL_LT),
        PadButton("rt", "RT", NEON_RED, Shape.CHAMFER_RECT, CTL_RT),
        PadButton("l3", "L3", NEON_CYAN, Shape.CHAMFER_CIRCLE, BTN_L3),
        PadButton("r3", "R3", NEON_CYAN, Shape.CHAMFER_CIRCLE, BTN_R3),
        PadButton("up", "▲", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_UP),
        PadButton("down", "▼", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_DOWN),
        PadButton("left", "◀", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_LEFT),
        PadButton("right", "▶", NEON_YELLOW, Shape.CHAMFER_RECT, BTN_RIGHT),
        PadButton("options", "⧉", NEON_CYAN, Shape.CHAMFER_RECT, BTN_OPTIONS),
        PadButton("menu", "≡", NEON_CYAN, Shape.CHAMFER_RECT, BTN_MENU),
    )
    private val gear = Item("gear", tr("Settings", "Настройки"), NEON_YELLOW, Shape.GEAR)
    private val leftStick = StickItem("lstick", tr("Left stick", "Левый стик"), NEON_CYAN)
    private val rightStick = StickItem("rstick", tr("Right stick", "Правый стик"), NEON_YELLOW)
    private val sticks = arrayOf(leftStick, rightStick)
    private val pointerControl = HashMap<Int, PadButton>()
    private var gearPointer = -1

    init {
        items.add(leftStick)
        items.add(rightStick)
        items.addAll(buttons)
        items.add(gear)
    }

    /** The gear was tapped (finger down and up on it): GameActivity opens the settings panel. */
    var onGearTap: (() -> Unit)? = null

    private var lastMask = -1
    private var lastLx = 0f
    private var lastLy = 0f
    private var lastRx = 0f
    private var lastRy = 0f
    private var lastLt = 0f
    private var lastRt = 0f

    private fun button(code: Int) = buttons.first { it.code == code }

    override fun defaultLayout(w: Float, h: Float, u: Float) {
        // Left: stick + d-pad; right: ABXY (Xbox layout) + stick; shoulders below the HUD rows.
        place(leftStick, 24 * u, h - 34 * u, 15 * u)
        place(rightStick, w - 62 * u, h - 18 * u, 13 * u)
        val dx = 56 * u
        val dy = h - 15 * u
        val ds = 7.5f * u
        place(button(BTN_UP), dx, dy - ds, 3.6f * u)
        place(button(BTN_DOWN), dx, dy + ds, 3.6f * u)
        place(button(BTN_LEFT), dx - ds, dy, 3.6f * u)
        place(button(BTN_RIGHT), dx + ds, dy, 3.6f * u)
        val ax = w - 24 * u
        val ay = h - 36 * u
        val aS = 10.5f * u
        place(button(BTN_Y), ax, ay - aS, 5.8f * u)
        place(button(BTN_A), ax, ay + aS, 5.8f * u)
        place(button(BTN_X), ax - aS, ay, 5.8f * u)
        place(button(BTN_B), ax + aS, ay, 5.8f * u)
        place(button(BTN_L3), 45 * u, h - 52 * u, 4.2f * u)
        place(button(BTN_R3), w - 62 * u, h - 40 * u, 4.2f * u)
        val sy = 38 * u
        place(button(CTL_LT), 11 * u, sy, 7 * u, 4.2f * u)
        place(button(BTN_LB), 28 * u, sy, 7 * u, 4.2f * u)
        place(button(BTN_RB), w - 28 * u, sy, 7 * u, 4.2f * u)
        place(button(CTL_RT), w - 11 * u, sy, 7 * u, 4.2f * u)
        val my = h - 6 * u
        place(button(BTN_OPTIONS), w / 2 - 15 * u, my, 5 * u, 3.6f * u)
        place(gear, w / 2, my, 5 * u, 3.6f * u)
        place(button(BTN_MENU), w / 2 + 15 * u, my, 5 * u, 3.6f * u)
    }

    override fun onLayoutApplied() {
        // Edge swipes over the sticks / face buttons must reach the pad, not Android's back gesture.
        val m = 4 * unit
        val rects = ArrayList<Rect>()
        for (it in items) {
            if (it === gear) continue
            rects.add(Rect((it.cx - it.hw - m).toInt(), (it.cy - it.hh - m).toInt(), (it.cx + it.hw + m).toInt(), (it.cy + it.hh + m).toInt()))
        }
        systemGestureExclusionRects = rects
    }

    override fun editableItems(): List<Item> = items

    override fun drawControls(canvas: Canvas) {
        if (controlsEnabled || editing) {
            for (s in sticks) drawStick(canvas, s)
            for (c in buttons) drawButton(canvas, c)
        }
        drawButton(canvas, gear)
    }

    // ---- input ----

    private fun stickAt(x: Float, y: Float): StickItem? =
        sticks.firstOrNull { it.pointer < 0 && hypot(x - it.cx, y - it.cy) <= it.hw * 1.35f }

    private fun buttonAt(x: Float, y: Float): PadButton? {
        if (!controlsEnabled) return null
        return buttons.firstOrNull { it.hit(x, y, unit * 1.2f) }
    }

    private fun releaseAll() {
        pointerControl.clear()
        for (c in buttons) c.pressed = false
        gear.pressed = false
        gearPointer = -1
        for (s in sticks) s.release()
    }

    private fun pointerDown(id: Int, x: Float, y: Float) {
        // The gear first: it is the only control left when the sticks and buttons are switched off.
        if (gearPointer < 0 && gear.hit(x, y, unit)) {
            gearPointer = id
            gear.pressed = true
            return
        }
        if (controlsEnabled) {
            stickAt(x, y)?.let { s ->
                s.pointer = id
                s.update(x, y)
                return
            }
        }
        val c = buttonAt(x, y) ?: return
        c.pressed = true
        pointerControl[id] = c
    }

    private fun pointerMove(id: Int, x: Float, y: Float) {
        if (id == gearPointer) {
            // Sliding off the gear cancels the tap.
            gear.pressed = gear.hit(x, y, unit * 2f)
            return
        }
        for (s in sticks) {
            if (s.pointer == id) {
                s.update(x, y)
                return
            }
        }
        val cur = pointerControl[id] ?: return
        // Sliding a finger between face / d-pad buttons moves the press (like a real thumb roll).
        val over = buttons.firstOrNull { it.hit(x, y, unit * 0.5f) }
        if (over != null && over !== cur && pointerControl.values.none { it === over }) {
            cur.pressed = pointerControl.entries.any { it.key != id && it.value === cur }
            over.pressed = true
            pointerControl[id] = over
        }
    }

    private fun pointerUp(id: Int) {
        if (id == gearPointer) {
            val tapped = gear.pressed
            gearPointer = -1
            gear.pressed = false
            if (tapped) onGearTap?.invoke()
            return
        }
        for (s in sticks) {
            if (s.pointer == id) {
                s.release()
                return
            }
        }
        val c = pointerControl.remove(id) ?: return
        c.pressed = pointerControl.values.any { it === c }
    }

    override fun controlTouch(ev: MotionEvent) {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                val i = ev.actionIndex
                pointerDown(ev.getPointerId(i), ev.getX(i), ev.getY(i))
            }
            MotionEvent.ACTION_MOVE -> {
                for (i in 0 until ev.pointerCount) pointerMove(ev.getPointerId(i), ev.getX(i), ev.getY(i))
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> pointerUp(ev.getPointerId(ev.actionIndex))
            MotionEvent.ACTION_CANCEL -> releaseAll()
        }
        sendState()
    }

    /** Neutral state to the game (activity paused / focus lost / the settings panel or the editor opened). */
    override fun reset() {
        releaseAll()
        activePointers = 0
        sendState()
        invalidate()
    }

    private fun sendState() {
        var mask = 0
        var lt = 0f
        var rt = 0f
        for (c in buttons) {
            if (!c.pressed) continue
            when (c.code) {
                CTL_LT -> lt = 1f
                CTL_RT -> rt = 1f
                else -> mask = mask or (1 shl c.code)
            }
        }
        val lx = leftStick.nx
        val ly = leftStick.ny
        val rx = rightStick.nx
        val ry = rightStick.ny
        if (mask == lastMask && lx == lastLx && ly == lastLy && rx == lastRx && ry == lastRy &&
            lt == lastLt && rt == lastRt
        ) return
        lastMask = mask
        lastLx = lx
        lastLy = ly
        lastRx = rx
        lastRy = ry
        lastLt = lt
        lastRt = rt
        CyPortJni.nativeSetGamepadState(mask, lx, ly, rx, ry, lt, rt)
    }
}
