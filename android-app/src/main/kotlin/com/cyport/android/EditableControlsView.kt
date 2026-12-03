package com.cyport.android

import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.view.MotionEvent
import android.view.View
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Base of the two on-screen control schemes (VirtualGamepadView, TouchControlsView): the controls as a list of items
 * with a built-in layout that follows the screen size, the player's own placement and size from ControlLayout on top
 * of it, auto-hide / opacity, the Cyberpunk-style drawing, and the layout editor.
 *
 * Editor ([editing] = true): touches no longer reach the game. One finger drags the control under it, two fingers
 * pinch its size; GameActivity's editor bar resizes / resets the selected one and saves.
 */
abstract class EditableControlsView(
    ctx: Context,
    val scheme: String,
    var layoutStore: ControlLayout,
) : View(ctx) {
    companion object {
        const val FADE_MS = 350L
        const val NEON_YELLOW = 0xFFFCEE0A.toInt()
        const val NEON_CYAN = 0xFF00F0FF.toInt()
        const val NEON_RED = 0xFFFF003C.toInt()
        const val PANEL = 0x800B0E14.toInt()
    }

    enum class Shape { CHAMFER_CIRCLE, CHAMFER_RECT, STICK, GEAR }

    /** One on-screen control. hw / hh: half width / height (radius for circles and sticks). */
    open class Item(val id: String, val label: String, val color: Int, val shape: Shape, val sub: String = "") {
        var dcx = 0f
        var dcy = 0f
        var dhw = 0f
        var dhh = 0f
        var cx = 0f
        var cy = 0f
        var hw = 0f
        var hh = 0f
        var scale = 1f
        var pressed = false

        fun hit(x: Float, y: Float, slack: Float): Boolean =
            x >= cx - hw - slack && x <= cx + hw + slack && y >= cy - hh - slack && y <= cy + hh + slack
    }

    /** A stick: position -1..1 (+y up) and the finger that holds it. */
    class StickItem(id: String, label: String, color: Int) : Item(id, label, color, Shape.STICK) {
        var nx = 0f
        var ny = 0f
        var pointer = -1
        val knobR get() = hw * 0.44f

        fun update(x: Float, y: Float) {
            var vx = (x - cx) / hw
            var vy = -(y - cy) / hw
            val len = hypot(vx, vy)
            if (len > 1f) {
                vx /= len
                vy /= len
            }
            nx = vx
            ny = vy
        }

        fun release() {
            pointer = -1
            nx = 0f
            ny = 0f
        }
    }

    protected val items = ArrayList<Item>()
    protected var unit = 1f

    /** Controls drawn and active. Off: only the gear is left (a physical controller is in use). */
    var controlsEnabled = true
        set(v) {
            if (field == v) return
            field = v
            reset()
            wake()
        }

    /** Built-in positions for a view of w x h px; u = 1 % of the shorter side. Call [place] for every item. */
    protected abstract fun defaultLayout(w: Float, h: Float, u: Float)

    /** Draws the controls (not the editor marks). */
    protected abstract fun drawControls(canvas: Canvas)

    /** A touch event while not editing (the view's own wake / fade bookkeeping is done by the caller). */
    protected abstract fun controlTouch(ev: MotionEvent)

    /** Neutral state to the game: everything released. */
    abstract fun reset()

    /** Items the editor shows and moves (all by default). */
    protected open fun editableItems(): List<Item> = items

    /** After positions changed (layout, editor). */
    protected open fun onLayoutApplied() {}

    protected fun place(item: Item, x: Float, y: Float, halfW: Float, halfH: Float = halfW) {
        item.dcx = x
        item.dcy = y
        item.dhw = halfW
        item.dhh = halfH
    }

    /** Built-in layout, then the player's placement of each item on top. */
    fun applyLayout() {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        for (it in items) {
            val p = layoutStore.get(scheme, it.id)
            if (p != null) {
                it.cx = p.x * w
                it.cy = p.y * h
                it.scale = p.scale
            } else {
                it.cx = it.dcx
                it.cy = it.dcy
                it.scale = 1f
            }
            it.hw = it.dhw * it.scale
            it.hh = it.dhh * it.scale
        }
        onLayoutApplied()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        unit = min(w, h) / 100f
        text.textSize = 4.2f * unit
        subText.textSize = 2.6f * unit
        stroke.strokeWidth = 0.45f * unit
        defaultLayout(w.toFloat(), h.toFloat(), unit)
        applyLayout()
    }

    // ---------------------------------------------------------------- auto-hide / opacity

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

    // A faded view still works: the first touch acts and brings the picture back.
    private var faded = false
    protected var activePointers = 0
    private val fadeOut = Runnable {
        if (editing) return@Runnable
        faded = true
        animate().alpha(0f).setDuration(FADE_MS).start()
    }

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
        alpha = if (editing) 1f else baseAlpha
        if (!editing && autoHideMs > 0 && activePointers == 0) postDelayed(fadeOut, autoHideMs)
    }

    // ---------------------------------------------------------------- editor

    /** The selected item changed (null = none): label and size for the editor bar. */
    var onSelectionChanged: ((Item?) -> Unit)? = null
    var selected: Item? = null
        private set
    private var dragPointer = -1
    private var dragDx = 0f
    private var dragDy = 0f
    private var pinchStartDist = 0f
    private var pinchStartScale = 1f
    private var pinching = false

    var editing = false
        set(v) {
            if (field == v) return
            reset()
            field = v
            activePointers = 0
            dragPointer = -1
            pinching = false
            select(null)
            wake()
            invalidate()
        }

    private fun select(item: Item?) {
        selected = item
        onSelectionChanged?.invoke(item)
        invalidate()
    }

    private fun commit(item: Item) {
        if (width <= 0 || height <= 0) return
        layoutStore.set(scheme, item.id, ControlLayout.Placement(item.cx / width, item.cy / height, item.scale))
    }

    private fun setScale(item: Item, s: Float) {
        item.scale = s.coerceIn(ControlLayout.MIN_SCALE, ControlLayout.MAX_SCALE)
        item.hw = item.dhw * item.scale
        item.hh = item.dhh * item.scale
        clampInside(item)
        commit(item)
        onLayoutApplied()
        onSelectionChanged?.invoke(item)
        invalidate()
    }

    private fun clampInside(item: Item) {
        val w = width.toFloat()
        val h = height.toFloat()
        item.cx = item.cx.coerceIn(min(item.hw, w / 2), w - min(item.hw, w / 2))
        item.cy = item.cy.coerceIn(min(item.hh, h / 2), h - min(item.hh, h / 2))
    }

    /** Editor bar: size of the selected control times [factor]. */
    fun scaleSelected(factor: Float) {
        selected?.let { setScale(it, it.scale * factor) }
    }

    /** Editor bar: the selected control goes back to its built-in place and size. */
    fun resetSelected() {
        val s = selected ?: return
        layoutStore.remove(scheme, s.id)
        applyLayout()
        onSelectionChanged?.invoke(s)
    }

    /** Editor bar: the whole scheme goes back to the built-in layout. */
    fun resetAll() {
        layoutStore.resetScheme(scheme)
        applyLayout()
        select(null)
    }

    private fun editableAt(x: Float, y: Float): Item? =
        editableItems().lastOrNull { it.hit(x, y, unit * 1.5f) }

    private fun editTouch(ev: MotionEvent) {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val x = ev.x
                val y = ev.y
                val item = editableAt(x, y)
                select(item)
                pinching = false
                if (item != null) {
                    dragPointer = ev.getPointerId(0)
                    dragDx = item.cx - x
                    dragDy = item.cy - y
                } else {
                    dragPointer = -1
                }
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                val s = selected
                if (s != null && ev.pointerCount == 2) {
                    pinchStartDist = hypot(ev.getX(0) - ev.getX(1), ev.getY(0) - ev.getY(1)).coerceAtLeast(1f)
                    pinchStartScale = s.scale
                    pinching = true
                    dragPointer = -1
                }
            }
            MotionEvent.ACTION_MOVE -> {
                val s = selected ?: return
                if (pinching && ev.pointerCount >= 2) {
                    val d = hypot(ev.getX(0) - ev.getX(1), ev.getY(0) - ev.getY(1))
                    setScale(s, pinchStartScale * d / pinchStartDist)
                } else if (dragPointer >= 0) {
                    val i = ev.findPointerIndex(dragPointer)
                    if (i < 0) return
                    s.cx = ev.getX(i) + dragDx
                    s.cy = ev.getY(i) + dragDy
                    clampInside(s)
                    commit(s)
                    onLayoutApplied()
                    invalidate()
                }
            }
            MotionEvent.ACTION_POINTER_UP -> {
                // After a pinch the remaining finger does not drag: lift and touch again to move.
                pinching = false
                if (ev.getPointerId(ev.actionIndex) == dragPointer) dragPointer = -1
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                pinching = false
                dragPointer = -1
            }
        }
    }

    override fun onTouchEvent(ev: MotionEvent): Boolean {
        if (editing) {
            editTouch(ev)
            return true
        }
        controlTouch(ev)
        // Fingers still on the glass after this event: the countdown to the fade starts when the last one leaves.
        activePointers = when (ev.actionMasked) {
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> 0
            MotionEvent.ACTION_POINTER_UP -> ev.pointerCount - 1
            else -> ev.pointerCount
        }
        wake()
        invalidate()
        return true
    }

    // ---------------------------------------------------------------- drawing

    protected val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    protected val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    protected val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }
    private val subText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
        textAlign = Paint.Align.CENTER
    }
    private val editPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val editText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }
    protected val path = Path()

    protected fun chamferRect(cx: Float, cy: Float, hw: Float, hh: Float, cut: Float) {
        path.reset()
        path.moveTo(cx - hw + cut, cy - hh)
        path.lineTo(cx + hw, cy - hh)
        path.lineTo(cx + hw, cy + hh - cut)
        path.lineTo(cx + hw - cut, cy + hh)
        path.lineTo(cx - hw, cy + hh)
        path.lineTo(cx - hw, cy - hh + cut)
        path.close()
    }

    protected fun octagon(cx: Float, cy: Float, r: Float) {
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

    /** A button: chamfered shape, its label scaled with it, and an optional second line (the key). */
    protected fun drawButton(canvas: Canvas, c: Item, active: Boolean = c.pressed) {
        when (c.shape) {
            Shape.CHAMFER_CIRCLE -> octagon(c.cx, c.cy, c.hw)
            else -> chamferRect(c.cx, c.cy, c.hw, c.hh, min(c.hw, c.hh) * 0.45f)
        }
        fill.color = if (active) (c.color and 0x00FFFFFF) or 0xB0000000.toInt() else PANEL
        fill.setShadowLayer(if (active) 2.5f * unit else 0f, 0f, 0f, c.color)
        canvas.drawPath(path, fill)
        stroke.color = c.color
        stroke.setShadowLayer(1.2f * unit, 0f, 0f, c.color)
        canvas.drawPath(path, stroke)
        if (c.shape == Shape.GEAR) {
            drawGearIcon(canvas, c, active)
            return
        }
        val fg = if (active) 0xFF0B0E14.toInt() else c.color
        val base = text.textSize
        // Long labels shrink to fit the control's width.
        val maxW = c.hw * 1.8f
        text.textSize = base * c.scale
        val tw = text.measureText(c.label)
        if (tw > maxW) text.textSize *= maxW / tw
        text.color = fg
        if (c.sub.isEmpty()) {
            canvas.drawText(c.label, c.cx, c.cy - (text.ascent() + text.descent()) / 2f, text)
        } else {
            val sb = subText.textSize
            subText.textSize = sb * c.scale
            subText.color = fg
            val gap = 0.3f * unit * c.scale
            val th = text.descent() - text.ascent()
            val sh = subText.descent() - subText.ascent()
            val top = c.cy - (th + gap + sh) / 2f
            canvas.drawText(c.label, c.cx, top - text.ascent(), text)
            canvas.drawText(c.sub, c.cx, top + th + gap - subText.ascent(), subText)
            subText.textSize = sb
        }
        text.textSize = base
    }

    protected fun drawStick(canvas: Canvas, s: StickItem) {
        octagon(s.cx, s.cy, s.hw)
        fill.color = PANEL
        fill.setShadowLayer(0f, 0f, 0f, 0)
        canvas.drawPath(path, fill)
        stroke.color = s.color
        stroke.setShadowLayer(1.2f * unit, 0f, 0f, s.color)
        canvas.drawPath(path, stroke)
        val t = s.hw * 0.18f
        canvas.drawLine(s.cx - s.hw, s.cy, s.cx - s.hw + t, s.cy, stroke)
        canvas.drawLine(s.cx + s.hw, s.cy, s.cx + s.hw - t, s.cy, stroke)
        canvas.drawLine(s.cx, s.cy - s.hw, s.cx, s.cy - s.hw + t, stroke)
        canvas.drawLine(s.cx, s.cy + s.hw, s.cx, s.cy + s.hw - t, stroke)
        val kx = s.cx + s.nx * (s.hw - s.knobR * 0.5f)
        val ky = s.cy - s.ny * (s.hw - s.knobR * 0.5f)
        octagon(kx, ky, s.knobR)
        val active = s.pointer >= 0
        fill.color = if (active) (s.color and 0x00FFFFFF) or 0xC0000000.toInt() else (s.color and 0x00FFFFFF) or 0x50000000
        fill.setShadowLayer(if (active) 3f * unit else 1f * unit, 0f, 0f, s.color)
        canvas.drawPath(path, fill)
        canvas.drawPath(path, stroke)
    }

    /** Settings gear: an eight-tooth outline with a hub, drawn (no glyph: fonts differ per device). */
    private fun drawGearIcon(canvas: Canvas, c: Item, active: Boolean) {
        val color = if (active) 0xFF0B0E14.toInt() else c.color
        val ro = min(c.hw, c.hh) * 0.74f
        val ri = ro * 0.72f
        val teeth = 8
        val step = (2.0 * PI / teeth).toFloat()
        path.reset()
        for (i in 0 until teeth) {
            val a = i * step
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
        if (editing) canvas.drawColor(0x66000000)
        drawControls(canvas)
        if (!editing) return
        editPaint.strokeWidth = 0.35f * unit
        editText.textSize = 2.4f * unit
        val dash = DashPathEffect(floatArrayOf(1.2f * unit, 0.8f * unit), 0f)
        for (it in editableItems()) {
            val sel = it === selected
            editPaint.color = if (sel) NEON_YELLOW else 0xB0FFFFFF.toInt()
            editPaint.pathEffect = if (sel) null else dash
            editPaint.strokeWidth = (if (sel) 0.6f else 0.35f) * unit
            val m = 0.8f * unit
            canvas.drawRect(it.cx - it.hw - m, it.cy - it.hh - m, it.cx + it.hw + m, it.cy + it.hh + m, editPaint)
            if (sel) {
                editText.color = NEON_YELLOW
                canvas.drawText("${(it.scale * 100).roundToInt()} %", it.cx, it.cy - it.hh - 2f * unit, editText)
            }
        }
    }
}
