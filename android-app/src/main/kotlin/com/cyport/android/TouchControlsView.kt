package com.cyport.android

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PointF
import android.graphics.Rect
import android.os.SystemClock
import android.view.MotionEvent
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.min

/** macOS virtual key codes (Carbon kVK_*): what the game's GameView -keyDown: reads as -keyCode. */
object MacKeys {
    const val A = 0
    const val S = 1
    const val D = 2
    const val F = 3
    const val X = 7
    const val C = 8
    const val V = 9
    const val Q = 12
    const val W = 13
    const val R = 15
    const val T = 17
    const val I = 34
    const val M = 46
    const val TAB = 48
    const val SPACE = 49
    const val ESCAPE = 53
    const val SHIFT = 56
}

/**
 * Touch controls as mouse and keyboard (docs/touch_controls.md): the game's own Mac mouse / keyboard input, fed with
 * AppKit events through CyPortJni.nativeMouse* / nativeKey. Two layouts, picked by what the game does with its cursor
 * (CyPortJni.nativeGetCursorMode):
 *  - gameplay (cursor locked): a free swipe turns the camera (mouse deltas), the stick is WASD, buttons are keys and
 *    mouse buttons (fire = left button, aim = right button);
 *  - menus (cursor free): a finger is the cursor: tap = click, drag = drag with the left button (map), two fingers =
 *    wheel; the RMB button makes the next tap a right click.
 * Every control can be moved and resized in the layout editor (scheme "touch").
 */
class TouchControlsView(ctx: Context, layout: ControlLayout) : EditableControlsView(ctx, ControlLayout.SCHEME_TOUCH, layout) {
    private companion object {
        const val MODE_GAME = 1
        const val MODE_MENU = 2
        const val MODE_BOTH = 3
        const val POLL_MS = 150L
        const val NUDGE_MS = 500L
        const val CLICK_DELAY_MS = 80L
        // Stick deflection that presses a WASD key.
        const val KEY_THRESHOLD = 0.38f
        // Look: a swipe across the screen's short side is this many mouse points at 100 % sensitivity.
        const val LOOK_POINTS_PER_SHORT_SIDE = 600f
    }

    private enum class Act { KEY_HOLD, KEY_LATCH, MOUSE_HOLD, MOUSE_LATCH, WHEEL_STEP, RMB_ARM, GEAR }

    private class TButton(
        id: String, label: String, sub: String, color: Int, shape: Shape,
        val modes: Int, val act: Act, val code: Int = 0,
    ) : Item(id, label, color, shape, sub) {
        var latched = false
        var pointer = -1
    }

    private val move = StickItem("move", tr("Move (WASD)", "Движение (WASD)"), NEON_CYAN)
    private val buttons = listOf(
        TButton("fire", tr("FIRE", "ОГОНЬ"), tr("LMB", "ЛКМ"), NEON_RED, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.MOUSE_HOLD, 0),
        TButton("aim", tr("AIM", "ПРИЦЕЛ"), tr("RMB", "ПКМ"), NEON_CYAN, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.MOUSE_LATCH, 1),
        TButton("jump", tr("JUMP", "ПРЫЖОК"), "SPACE", NEON_YELLOW, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.KEY_HOLD, MacKeys.SPACE),
        TButton("crouch", tr("CROUCH", "ПРИСЕД"), "C", NEON_YELLOW, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.KEY_HOLD, MacKeys.C),
        TButton("sprint", tr("SPRINT", "БЕГ"), "SHIFT", NEON_YELLOW, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.KEY_LATCH, MacKeys.SHIFT),
        TButton("reload", tr("RELOAD", "ПЕРЕЗАР."), "R", NEON_CYAN, Shape.CHAMFER_CIRCLE, MODE_GAME, Act.KEY_HOLD, MacKeys.R),
        TButton("use", tr("ACTION", "ДЕЙСТВИЕ"), "F", NEON_YELLOW, Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.F),
        TButton("scan", tr("SCANNER", "СКАНЕР"), "TAB", NEON_CYAN, Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.TAB),
        TButton("weapon", tr("WEAPON", "ОРУЖИЕ"), tr("WHEEL", "КОЛЕСО"), NEON_CYAN, Shape.CHAMFER_RECT, MODE_GAME, Act.WHEEL_STEP),
        TButton("heal", tr("HEAL", "ЛЕЧЕНИЕ"), "X", NEON_CYAN, Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.X),
        TButton("gadget", tr("GRENADE", "ГРАНАТА"), "Q", NEON_CYAN, Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.Q),
        TButton("car", tr("CAR", "МАШИНА"), "V", NEON_CYAN, Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.V),
        TButton("map", tr("MAP", "КАРТА"), "M", 0xFFD3D1C7.toInt(), Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.M),
        TButton("inv", tr("ITEMS", "ВЕЩИ"), "I", 0xFFD3D1C7.toInt(), Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.I),
        TButton("phone", tr("PHONE", "ТЕЛЕФОН"), "T", 0xFFD3D1C7.toInt(), Shape.CHAMFER_RECT, MODE_GAME, Act.KEY_HOLD, MacKeys.T),
        TButton("esc", tr("MENU", "МЕНЮ"), "ESC", 0xFFD3D1C7.toInt(), Shape.CHAMFER_RECT, MODE_BOTH, Act.KEY_HOLD, MacKeys.ESCAPE),
        TButton("rmb", tr("RIGHT", "ПРАВЫЙ"), tr("CLICK", "КЛИК"), NEON_CYAN, Shape.CHAMFER_RECT, MODE_MENU, Act.RMB_ARM),
        TButton("gear", tr("Settings", "Настройки"), "", NEON_YELLOW, Shape.GEAR, MODE_BOTH, Act.GEAR),
    )
    private fun btn(id: String) = buttons.first { it.id == id }
    private val sprint by lazy { btn("sprint") }

    init {
        items.add(move)
        items.addAll(buttons)
    }

    /** The gear was tapped: GameActivity opens the settings panel. */
    var onGearTap: (() -> Unit)? = null

    /** Look sensitivity, percent (LiveSettings.lookSens). */
    var lookSens = 100

    /** This scheme is the one on screen: polls the game's cursor mode and sends the keep-alive moves. */
    var active = false
        set(v) {
            if (field == v) return
            field = v
            reset()
            removeCallbacks(poller)
            if (v && isAttachedToWindow) post(poller)
        }

    /**
     * Maps a point of this view to the game picture (0..1, origin top-left). GameActivity sets it from the surface's
     * place on screen (the picture can have bars); without it the whole view is the picture.
     */
    var toGame: ((Float, Float) -> PointF)? = null

    private fun gamePoint(x: Float, y: Float): PointF =
        toGame?.invoke(x, y) ?: PointF(x / width.coerceAtLeast(1), y / height.coerceAtLeast(1))

    // ---- mode (gameplay / menu) from the game's cursor lock ----

    private var mode = MODE_MENU
    private var lastNudgeMs = 0L
    private val poller = object : Runnable {
        override fun run() {
            if (!active) return
            val m = if (CyPortJni.nativeGetCursorMode() == 2) MODE_GAME else MODE_MENU
            if (m != mode) {
                reset()
                mode = m
                invalidate()
            }
            // The game re-checks its cursor lock when the mouse moves (GameView ClipCursor). While nothing touches the
            // screen, a zero move now and then lets it say when a menu opened or closed by itself (cut-scene, load).
            val now = SystemClock.uptimeMillis()
            if (controlsEnabled && !editing && activePointers == 0 && now - lastNudgeMs >= NUDGE_MS) {
                lastNudgeMs = now
                CyPortJni.nativeMouseMove(0f, 0f)
            }
            postDelayed(this, POLL_MS)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        if (active) {
            removeCallbacks(poller)
            post(poller)
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(poller)
        super.onDetachedFromWindow()
    }

    private fun shown(b: TButton): Boolean =
        b.act == Act.GEAR || (controlsEnabled && (b.modes and mode) != 0)

    // ---- layout ----

    override fun defaultLayout(w: Float, h: Float, u: Float) {
        place(move, 22 * u, h - 30 * u, 15 * u)
        place(btn("sprint"), 44 * u, h - 52 * u, 5.5f * u)
        // Right thumb cluster.
        place(btn("fire"), w - 20 * u, h - 24 * u, 10 * u)
        place(btn("aim"), w - 42 * u, h - 14 * u, 7 * u)
        place(btn("jump"), w - 10 * u, h - 46 * u, 6 * u)
        place(btn("crouch"), w - 30 * u, h - 44 * u, 6 * u)
        place(btn("reload"), w - 50 * u, h - 32 * u, 5.5f * u)
        place(btn("use"), w - 66 * u, h - 12 * u, 7.5f * u, 4.5f * u)
        // Second row of actions, left of the thumb cluster.
        val ry = h - 12 * u
        place(btn("scan"), w / 2 - 9 * u, ry, 6.5f * u, 4f * u)
        place(btn("weapon"), w / 2 + 6 * u, ry, 6.5f * u, 4f * u)
        place(btn("heal"), w / 2 - 9 * u, ry - 10 * u, 6.5f * u, 4f * u)
        place(btn("gadget"), w / 2 + 6 * u, ry - 10 * u, 6.5f * u, 4f * u)
        // Top row.
        val ty = 7 * u
        place(btn("map"), w / 2 - 33 * u, ty, 6.5f * u, 4f * u)
        place(btn("inv"), w / 2 - 18 * u, ty, 6.5f * u, 4f * u)
        place(btn("phone"), w / 2 - 3 * u, ty, 6.5f * u, 4f * u)
        place(btn("car"), w / 2 + 12 * u, ty, 6.5f * u, 4f * u)
        place(btn("gear"), w / 2 + 27 * u, ty, 5 * u, 4f * u)
        place(btn("esc"), w - 10 * u, ty, 6.5f * u, 4f * u)
        place(btn("rmb"), w - 10 * u, ty + 11 * u, 6.5f * u, 4f * u)
    }

    override fun onLayoutApplied() {
        val m = 4 * unit
        systemGestureExclusionRects = listOf(move, btn("fire"), btn("aim"), btn("jump")).map {
            Rect((it.cx - it.hw - m).toInt(), (it.cy - it.hh - m).toInt(), (it.cx + it.hw + m).toInt(), (it.cy + it.hh + m).toInt())
        }
    }

    // ---- drawing ----

    private val cursorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private var cursorX = -1f
    private var cursorY = -1f
    private var cursorShownUntil = 0L

    override fun drawControls(canvas: Canvas) {
        if (editing) {
            drawStick(canvas, move)
            for (b in buttons) drawButton(canvas, b)
            return
        }
        if (controlsEnabled && mode == MODE_GAME) drawStick(canvas, move)
        for (b in buttons) if (shown(b)) drawButton(canvas, b, b.pressed || b.latched || (b.act == Act.RMB_ARM && rmbArmed))
        // Menus: where the cursor is (the game's own cursor image is not drawn on Android).
        if (mode == MODE_MENU && cursorX >= 0f && SystemClock.uptimeMillis() < cursorShownUntil) {
            cursorPaint.strokeWidth = 0.5f * unit
            cursorPaint.color = NEON_CYAN
            canvas.drawCircle(cursorX, cursorY, 3.2f * unit, cursorPaint)
            canvas.drawCircle(cursorX, cursorY, 0.8f * unit, cursorPaint)
            postInvalidateDelayed(200L)
        }
    }

    override fun editableItems(): List<Item> = items

    // ---- input state ----

    private var gearPointer = -1
    private var lookPointer = -1
    private var lookX = 0f
    private var lookY = 0f
    private val keysDown = HashSet<Int>()

    // Menu cursor.
    private var cursorPointer = -1
    private var cursorDownX = 0f
    private var cursorDownY = 0f
    private var cursorButton = -1        // mouse button held by the cursor finger, -1 = none yet
    private var cursorPending = false     // waiting CLICK_DELAY_MS before pressing (a second finger means scroll)
    private var rmbArmed = false
    private var scrollPointer = -1
    private var scrollLastY = 0f
    private var scrollAccum = 0f

    private val pressCursor = Runnable { if (cursorPending) pressCursorButton() }

    private fun key(code: Int, down: Boolean) {
        if (down) {
            if (keysDown.add(code)) CyPortJni.nativeKey(code, true)
        } else if (keysDown.remove(code)) {
            CyPortJni.nativeKey(code, false)
        }
    }

    private fun lookScale(): Float = LOOK_POINTS_PER_SHORT_SIDE / min(width, height).coerceAtLeast(1) * lookSens / 100f

    private fun updateMoveKeys() {
        val held = move.pointer >= 0
        key(MacKeys.W, held && move.ny > KEY_THRESHOLD)
        key(MacKeys.S, held && move.ny < -KEY_THRESHOLD)
        key(MacKeys.D, held && move.nx > KEY_THRESHOLD)
        key(MacKeys.A, held && move.nx < -KEY_THRESHOLD)
    }

    private fun buttonAt(x: Float, y: Float): TButton? =
        buttons.lastOrNull { shown(it) && it.pointer < 0 && it.hit(x, y, unit * 1.2f) }

    private fun press(b: TButton, pointer: Int) {
        b.pointer = pointer
        b.pressed = true
        when (b.act) {
            Act.KEY_HOLD -> key(b.code, true)
            Act.MOUSE_HOLD -> CyPortJni.nativeMouseButton(b.code, true)
            Act.KEY_LATCH -> {
                b.latched = !b.latched
                key(b.code, b.latched)
            }
            Act.MOUSE_LATCH -> {
                b.latched = !b.latched
                CyPortJni.nativeMouseButton(b.code, b.latched)
            }
            Act.WHEEL_STEP -> CyPortJni.nativeMouseScroll(0f, -1f)  // one notch down: next weapon
            Act.RMB_ARM -> rmbArmed = !rmbArmed
            Act.GEAR -> {}
        }
    }

    private fun release(b: TButton, tapped: Boolean) {
        b.pointer = -1
        b.pressed = false
        when (b.act) {
            Act.KEY_HOLD -> key(b.code, false)
            Act.MOUSE_HOLD -> CyPortJni.nativeMouseButton(b.code, false)
            Act.GEAR -> if (tapped) onGearTap?.invoke()
            else -> {}
        }
    }

    private fun pressCursorButton() {
        cursorPending = false
        removeCallbacks(pressCursor)
        val b = if (rmbArmed) 1 else 0
        cursorButton = b
        CyPortJni.nativeMouseButton(b, true)
    }

    private fun releaseCursorButton() {
        if (cursorButton >= 0) {
            CyPortJni.nativeMouseButton(cursorButton, false)
            if (cursorButton == 1) rmbArmed = false
        }
        cursorButton = -1
    }

    private fun moveCursorTo(x: Float, y: Float) {
        val p = gamePoint(x, y)
        CyPortJni.nativeMouseMoveTo(p.x, p.y)
        cursorX = x
        cursorY = y
        cursorShownUntil = SystemClock.uptimeMillis() + 1500L
    }

    private fun pointerDown(id: Int, x: Float, y: Float) {
        val gear = btn("gear")
        if (gearPointer < 0 && gear.hit(x, y, unit)) {
            gearPointer = id
            gear.pressed = true
            return
        }
        if (!controlsEnabled) return
        if (mode == MODE_GAME && move.pointer < 0 && hypot(x - move.cx, y - move.cy) <= move.hw * 1.5f) {
            move.pointer = id
            move.update(x, y)
            updateMoveKeys()
            return
        }
        buttonAt(x, y)?.let {
            press(it, id)
            return
        }
        if (mode == MODE_GAME) {
            if (lookPointer < 0) {
                lookPointer = id
                lookX = x
                lookY = y
            }
            return
        }
        // Menus.
        if (cursorPointer == -1 && scrollPointer < 0) {
            cursorPointer = id
            cursorDownX = x
            cursorDownY = y
            moveCursorTo(x, y)
            cursorPending = true
            postDelayed(pressCursor, CLICK_DELAY_MS)
        } else if (cursorPointer >= 0 && cursorPending && scrollPointer < 0) {
            // A second finger before the click: two-finger scroll, no click.
            cursorPending = false
            removeCallbacks(pressCursor)
            scrollPointer = id
            scrollLastY = y
            scrollAccum = 0f
        }
    }

    private fun pointerMove(ev: MotionEvent, i: Int) {
        val id = ev.getPointerId(i)
        val x = ev.getX(i)
        val y = ev.getY(i)
        if (id == gearPointer) {
            btn("gear").pressed = btn("gear").hit(x, y, unit * 2f)
            return
        }
        if (id == move.pointer) {
            move.update(x, y)
            updateMoveKeys()
            return
        }
        if (id == lookPointer) {
            val s = lookScale()
            val dx = (x - lookX) * s
            val dy = (y - lookY) * s
            lookX = x
            lookY = y
            if (dx != 0f || dy != 0f) CyPortJni.nativeMouseMove(dx, dy)
            return
        }
        if (id == scrollPointer) {
            // Fingers down = content down = wheel up; one notch per 4 % of the short side.
            scrollAccum += y - scrollLastY
            scrollLastY = y
            val step = 4f * unit
            while (abs(scrollAccum) >= step) {
                val dir = if (scrollAccum > 0f) 1f else -1f
                CyPortJni.nativeMouseScroll(0f, dir)
                scrollAccum -= dir * step
            }
            return
        }
        if (id == cursorPointer && scrollPointer < 0) {
            if (cursorPending && hypot(x - cursorDownX, y - cursorDownY) > 2f * unit) pressCursorButton()
            moveCursorTo(x, y)
        }
    }

    private fun pointerUp(id: Int, x: Float, y: Float) {
        if (id == gearPointer) {
            val g = btn("gear")
            val tapped = g.pressed
            gearPointer = -1
            release(g, tapped)
            return
        }
        if (id == move.pointer) {
            move.release()
            updateMoveKeys()
            // Sprint lasts while moving: letting go of the stick stops it.
            if (sprint.latched) {
                sprint.latched = false
                key(sprint.code, false)
            }
            return
        }
        buttons.firstOrNull { it.pointer == id }?.let {
            release(it, it.hit(x, y, unit * 2f))
            return
        }
        if (id == lookPointer) {
            lookPointer = -1
            return
        }
        if (id == scrollPointer || (id == cursorPointer && scrollPointer >= 0)) {
            // Scroll ends when either finger leaves; the other one does nothing until all are up.
            scrollPointer = -1
            cursorPointer = -2
            return
        }
        if (id == cursorPointer) {
            if (cursorPending) pressCursorButton()  // a quick tap: press now, release right after
            releaseCursorButton()
            cursorPointer = -1
        }
    }

    override fun controlTouch(ev: MotionEvent) {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> {
                val i = ev.actionIndex
                pointerDown(ev.getPointerId(i), ev.getX(i), ev.getY(i))
            }
            MotionEvent.ACTION_MOVE -> for (i in 0 until ev.pointerCount) pointerMove(ev, i)
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> {
                val i = ev.actionIndex
                pointerUp(ev.getPointerId(i), ev.getX(i), ev.getY(i))
                if (ev.actionMasked == MotionEvent.ACTION_UP && cursorPointer == -2) cursorPointer = -1
            }
            MotionEvent.ACTION_CANCEL -> reset()
        }
    }

    /** Neutral state to the game: keys, buttons, latches released. */
    override fun reset() {
        removeCallbacks(pressCursor)
        for (b in buttons) {
            if (b.pressed || b.latched) {
                when (b.act) {
                    Act.KEY_HOLD, Act.KEY_LATCH -> key(b.code, false)
                    Act.MOUSE_HOLD, Act.MOUSE_LATCH -> CyPortJni.nativeMouseButton(b.code, false)
                    else -> {}
                }
            }
            b.pressed = false
            b.latched = false
            b.pointer = -1
        }
        for (k in keysDown.toList()) key(k, false)
        move.release()
        releaseCursorButton()
        cursorPending = false
        cursorPointer = -1
        scrollPointer = -1
        lookPointer = -1
        gearPointer = -1
        rmbArmed = false
        activePointers = 0
        invalidate()
    }
}
