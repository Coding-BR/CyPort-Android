package com.cyport.android

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.Typeface
import android.view.MotionEvent
import android.view.View
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

/**
 * Cyberpunk-styled multi-touch on-screen controller. Its state goes to the runtime's virtual
 * GCController (CyPortJni.nativeSetGamepadState), which the game sees as an Xbox-layout
 * extendedGamepad. Bit numbers must match VirtualGamepadButton in runtime/frameworks/frameworks_core.hpp.
 */
class VirtualGamepadView(ctx: Context) : View(ctx) {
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
        // Not GameController buttons: triggers are analog axes, the gear opens the in-game settings panel.
        const val CTL_LT = 100
        const val CTL_RT = 101
        const val CTL_GEAR = 102
        const val FADE_MS = 350L

        const val NEON_YELLOW = 0xFFFCEE0A.toInt()
        const val NEON_CYAN = 0xFF00F0FF.toInt()
        const val NEON_RED = 0xFFFF003C.toInt()
        const val PANEL = 0x800B0E14.toInt()
    }

    private enum class Shape { CHAMFER_CIRCLE, CHAMFER_RECT }

    private class Control(
        val id: Int,
        val label: String,
        val color: Int,
        val shape: Shape,
    ) {
        var cx = 0f
        var cy = 0f
        var hw = 0f  // half width (radius for circles)
        var hh = 0f
        var pressed = false

        fun hit(x: Float, y: Float, slack: Float): Boolean =
            x >= cx - hw - slack && x <= cx + hw + slack && y >= cy - hh - slack && y <= cy + hh + slack
    }

    private class Stick(val isLeft: Boolean) {
        var cx = 0f
        var cy = 0f
        var r = 0f
        var knobR = 0f
        var nx = 0f  // -1..1, +x right
        var ny = 0f  // -1..1, +y up
        var pointer = -1
    }

    private val buttons = listOf(
        Control(BTN_A, "A", NEON_CYAN, Shape.CHAMFER_CIRCLE),
        Control(BTN_B, "B", NEON_RED, Shape.CHAMFER_CIRCLE),
        Control(BTN_X, "X", NEON_CYAN, Shape.CHAMFER_CIRCLE),
        Control(BTN_Y, "Y", NEON_YELLOW, Shape.CHAMFER_CIRCLE),
        Control(BTN_LB, "LB", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(BTN_RB, "RB", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(CTL_LT, "LT", NEON_RED, Shape.CHAMFER_RECT),
        Control(CTL_RT, "RT", NEON_RED, Shape.CHAMFER_RECT),
        Control(BTN_L3, "L3", NEON_CYAN, Shape.CHAMFER_CIRCLE),
        Control(BTN_R3, "R3", NEON_CYAN, Shape.CHAMFER_CIRCLE),
        Control(BTN_UP, "▲", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(BTN_DOWN, "▼", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(BTN_LEFT, "◀", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(BTN_RIGHT, "▶", NEON_YELLOW, Shape.CHAMFER_RECT),
        Control(BTN_OPTIONS, "⧉", NEON_CYAN, Shape.CHAMFER_RECT),
        Control(BTN_MENU, "≡", NEON_CYAN, Shape.CHAMFER_RECT),
    )
    private val gear = Control(CTL_GEAR, "", NEON_YELLOW, Shape.CHAMFER_RECT)
    private val leftStick = Stick(true)
    private val rightStick = Stick(false)
    private val pointerControl = HashMap<Int, Control>()
    private var unit = 1f

    /** The gear was tapped (finger down and up on it): GameActivity opens the settings panel. */
    var onGearTap: (() -> Unit)? = null

    /** Sticks and buttons drawn and active. Off: only the gear is left (a physical controller is in use). */
    var controlsEnabled = true
        set(v) {
            if (field == v) return
            field = v
            reset()
            wake()
        }

    /** Milliseconds without a touch before the controls fade out (0 = always visible). */
    var autoHideMs = 5000L
        set(v) {
            field = v
            wake()
        }

    /** Opacity of the visible controls, 0.2..1. */
    var baseAlpha = 0.8f
        set(v) {
            field = v.coerceIn(0.2f, 1f)
            if (!faded) alpha = field
        }

    // Auto-hide: the view fades to alpha 0 after autoHideMs without a touch. A hidden controller still works (the
    // buttons stay where they were, the first touch acts and brings the picture back), it only stops covering the game.
    private var faded = false
    private var activePointers = 0
    private var gearPointer = -1
    private val fadeOut = Runnable {
        faded = true
        animate().alpha(0f).setDuration(FADE_MS).start()
    }

    private var lastMask = -1
    private var lastLx = 0f
    private var lastLy = 0f
    private var lastRx = 0f
    private var lastRy = 0f
    private var lastLt = 0f
    private var lastRt = 0f

    private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }
    private val path = Path()

    init {
        isClickable = true
        alpha = baseAlpha
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        wake()
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(fadeOut)
        super.onDetachedFromWindow()
    }

    /** Shows the controls now and restarts the auto-hide countdown (it only runs while no finger is down). */
    fun wake() {
        removeCallbacks(fadeOut)
        if (faded) {
            faded = false
            animate().cancel()
        }
        alpha = baseAlpha
        if (autoHideMs > 0 && activePointers == 0) postDelayed(fadeOut, autoHideMs)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        layoutControls(w.toFloat(), h.toFloat())
    }

    private fun place(id: Int, x: Float, y: Float, halfW: Float, halfH: Float = halfW) {
        val c = if (id == CTL_GEAR) gear else buttons.first { it.id == id }
        c.cx = x
        c.cy = y
        c.hw = halfW
        c.hh = halfH
    }

    private fun layoutControls(w: Float, h: Float) {
        val u = min(w, h) / 100f
        unit = u
        // Left: stick + d-pad; right: ABXY (Xbox layout) + stick; shoulders below the HUD rows.
        leftStick.apply { cx = 24 * u; cy = h - 34 * u; r = 15 * u; knobR = 6.5f * u }
        rightStick.apply { cx = w - 62 * u; cy = h - 18 * u; r = 13 * u; knobR = 6f * u }
        val dx = 56 * u
        val dy = h - 15 * u
        val ds = 7.5f * u
        place(BTN_UP, dx, dy - ds, 3.6f * u)
        place(BTN_DOWN, dx, dy + ds, 3.6f * u)
        place(BTN_LEFT, dx - ds, dy, 3.6f * u)
        place(BTN_RIGHT, dx + ds, dy, 3.6f * u)
        val ax = w - 24 * u
        val ay = h - 36 * u
        val aS = 10.5f * u
        place(BTN_Y, ax, ay - aS, 5.8f * u)
        place(BTN_A, ax, ay + aS, 5.8f * u)
        place(BTN_X, ax - aS, ay, 5.8f * u)
        place(BTN_B, ax + aS, ay, 5.8f * u)
        place(BTN_L3, 45 * u, h - 52 * u, 4.2f * u)
        place(BTN_R3, w - 62 * u, h - 40 * u, 4.2f * u)
        val sy = 38 * u
        place(CTL_LT, 11 * u, sy, 7 * u, 4.2f * u)
        place(BTN_LB, 28 * u, sy, 7 * u, 4.2f * u)
        place(BTN_RB, w - 28 * u, sy, 7 * u, 4.2f * u)
        place(CTL_RT, w - 11 * u, sy, 7 * u, 4.2f * u)
        val my = h - 6 * u
        place(BTN_OPTIONS, w / 2 - 15 * u, my, 5 * u, 3.6f * u)
        place(CTL_GEAR, w / 2, my, 5 * u, 3.6f * u)
        place(BTN_MENU, w / 2 + 15 * u, my, 5 * u, 3.6f * u)
        text.textSize = 4.2f * u
        stroke.strokeWidth = 0.45f * u
        // Edge swipes over the sticks / face buttons must reach the pad, not Android's back gesture.
        val m = 4 * u
        systemGestureExclusionRects = listOf(
            Rect(0, (leftStick.cy - leftStick.r - m).toInt(), (dx + ds + 4 * u).toInt(), h.toInt()),
            Rect((rightStick.cx - rightStick.r - m).toInt(), (ay - aS - 6 * u).toInt(), w.toInt(), h.toInt()),
        )
    }

    // ---- drawing ----

    private fun chamferRect(cx: Float, cy: Float, hw: Float, hh: Float, cut: Float) {
        path.reset()
        path.moveTo(cx - hw + cut, cy - hh)
        path.lineTo(cx + hw, cy - hh)
        path.lineTo(cx + hw, cy + hh - cut)
        path.lineTo(cx + hw - cut, cy + hh)
        path.lineTo(cx - hw, cy + hh)
        path.lineTo(cx - hw, cy - hh + cut)
        path.close()
    }

    private fun octagon(cx: Float, cy: Float, r: Float) {
        path.reset()
        val k = r * 0.4142f  // tan(22.5°): regular octagon
        path.moveTo(cx - k, cy - r)
        path.lineTo(cx + k, cy - r)
        path.lineTo(cx + r, cy - k)
        path.lineTo(cx + r, cy + k)
        path.lineTo(cx + k, cy + r)
        path.lineTo(cx - k, cy + r)
        path.lineTo(cx - r, cy + k)
        path.lineTo(cx - r, cy - k)
        path.close()
    }

    private fun drawControl(canvas: Canvas, c: Control) {
        when (c.shape) {
            Shape.CHAMFER_CIRCLE -> octagon(c.cx, c.cy, c.hw)
            Shape.CHAMFER_RECT -> chamferRect(c.cx, c.cy, c.hw, c.hh, min(c.hw, c.hh) * 0.45f)
        }
        fill.color = if (c.pressed) (c.color and 0x00FFFFFF) or 0xB0000000.toInt() else PANEL
        fill.setShadowLayer(if (c.pressed) 2.5f * unit else 0f, 0f, 0f, c.color)
        canvas.drawPath(path, fill)
        stroke.color = c.color
        stroke.setShadowLayer(1.2f * unit, 0f, 0f, c.color)
        canvas.drawPath(path, stroke)
        text.color = if (c.pressed) 0xFF0B0E14.toInt() else c.color
        canvas.drawText(c.label, c.cx, c.cy - (text.ascent() + text.descent()) / 2f, text)
    }

    private fun drawStick(canvas: Canvas, s: Stick, color: Int) {
        octagon(s.cx, s.cy, s.r)
        fill.color = PANEL
        fill.setShadowLayer(0f, 0f, 0f, 0)
        canvas.drawPath(path, fill)
        stroke.color = color
        stroke.setShadowLayer(1.2f * unit, 0f, 0f, color)
        canvas.drawPath(path, stroke)
        // Crosshair ticks
        val t = s.r * 0.18f
        canvas.drawLine(s.cx - s.r, s.cy, s.cx - s.r + t, s.cy, stroke)
        canvas.drawLine(s.cx + s.r, s.cy, s.cx + s.r - t, s.cy, stroke)
        canvas.drawLine(s.cx, s.cy - s.r, s.cx, s.cy - s.r + t, stroke)
        canvas.drawLine(s.cx, s.cy + s.r, s.cx, s.cy + s.r - t, stroke)
        val kx = s.cx + s.nx * (s.r - s.knobR * 0.5f)
        val ky = s.cy - s.ny * (s.r - s.knobR * 0.5f)
        octagon(kx, ky, s.knobR)
        val active = s.pointer >= 0
        fill.color = if (active) (color and 0x00FFFFFF) or 0xC0000000.toInt() else (color and 0x00FFFFFF) or 0x50000000
        fill.setShadowLayer(if (active) 3f * unit else 1f * unit, 0f, 0f, color)
        canvas.drawPath(path, fill)
        canvas.drawPath(path, stroke)
    }

    /** Settings gear in its button: an eight-tooth outline with a hub, drawn (no glyph: fonts differ per device). */
    private fun drawGear(canvas: Canvas, c: Control) {
        drawControl(canvas, c)
        val color = if (c.pressed) 0xFF0B0E14.toInt() else c.color
        val ro = min(c.hw, c.hh) * 0.74f
        val ri = ro * 0.72f
        val teeth = 8
        val step = (2.0 * PI / teeth).toFloat()
        path.reset()
        for (i in 0 until teeth) {
            val a = i * step
            // Tooth: narrow at the tip, wide at the root.
            val pts = arrayOf(a - step * 0.30f to ri, a - step * 0.17f to ro, a + step * 0.17f to ro, a + step * 0.30f to ri)
            for ((j, p) in pts.withIndex()) {
                val x = c.cx + cos(p.first) * p.second
                val y = c.cy + sin(p.first) * p.second
                if (i == 0 && j == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
        }
        path.close()
        stroke.color = color
        stroke.setShadowLayer(0f, 0f, 0f, 0)
        canvas.drawPath(path, stroke)
        canvas.drawCircle(c.cx, c.cy, ro * 0.30f, stroke)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (controlsEnabled) {
            drawStick(canvas, leftStick, NEON_CYAN)
            drawStick(canvas, rightStick, NEON_YELLOW)
            for (c in buttons) drawControl(canvas, c)
        }
        drawGear(canvas, gear)
    }

    // ---- input ----

    private fun stickAt(x: Float, y: Float): Stick? {
        for (s in arrayOf(leftStick, rightStick)) {
            if (s.pointer < 0 && hypot(x - s.cx, y - s.cy) <= s.r * 1.35f) return s
        }
        return null
    }

    private fun buttonAt(x: Float, y: Float): Control? {
        if (!controlsEnabled) return null
        return buttons.firstOrNull { it.hit(x, y, unit * 1.2f) }
    }

    private fun updateStick(s: Stick, x: Float, y: Float) {
        var nx = (x - s.cx) / s.r
        var ny = -(y - s.cy) / s.r
        val len = hypot(nx, ny)
        if (len > 1f) {
            nx /= len
            ny /= len
        }
        s.nx = nx
        s.ny = ny
    }

    private fun releaseAll() {
        pointerControl.clear()
        for (c in buttons) c.pressed = false
        gear.pressed = false
        gearPointer = -1
        for (s in arrayOf(leftStick, rightStick)) {
            s.pointer = -1
            s.nx = 0f
            s.ny = 0f
        }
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
                updateStick(s, x, y)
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
        for (s in arrayOf(leftStick, rightStick)) {
            if (s.pointer == id) {
                updateStick(s, x, y)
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
        for (s in arrayOf(leftStick, rightStick)) {
            if (s.pointer == id) {
                s.pointer = -1
                s.nx = 0f
                s.ny = 0f
                return
            }
        }
        val c = pointerControl.remove(id) ?: return
        c.pressed = pointerControl.values.any { it === c }
    }

    override fun onTouchEvent(ev: MotionEvent): Boolean {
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
        // Fingers still on the glass after this event: the countdown to the fade starts when the last one leaves.
        activePointers = when (ev.actionMasked) {
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> 0
            MotionEvent.ACTION_POINTER_UP -> ev.pointerCount - 1
            else -> ev.pointerCount
        }
        wake()
        sendState()
        invalidate()
        return true
    }

    /** Neutral state to the game (activity paused / focus lost / the settings panel opened). */
    fun reset() {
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
            when (c.id) {
                CTL_LT -> lt = 1f
                CTL_RT -> rt = 1f
                else -> mask = mask or (1 shl c.id)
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
