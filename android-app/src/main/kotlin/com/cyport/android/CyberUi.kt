package com.cyport.android

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.StateListDrawable
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView

/** Cyberpunk-styled widgets built in code (the APK has no compiled resources besides the manifest). */
object Cyber {
    const val BG = 0xFF07080C.toInt()
    const val PANEL = 0xFF10121A.toInt()
    const val PANEL_HI = 0xFF171A25.toInt()
    const val LINE = 0xFF262B38.toInt()
    const val YELLOW = 0xFFFCEE0A.toInt()
    const val CYAN = 0xFF02D7F2.toInt()
    const val RED = 0xFFFF003C.toInt()
    const val GREEN = 0xFF3DFFA2.toInt()
    const val TEXT = 0xFFE8E8EC.toInt()
    const val MUTED = 0xFF7C8495.toInt()
    const val DIM = 0xFF4A5060.toInt()
    const val BLACK = 0xFF000000.toInt()

    val MONO: Typeface = Typeface.create("monospace", Typeface.NORMAL)
    val MONO_BOLD: Typeface = Typeface.create("monospace", Typeface.BOLD)
    val SANS_MED: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    val SANS_COND: Typeface = Typeface.create("sans-serif-condensed", Typeface.BOLD)

    fun Context.dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
    fun Context.dpf(v: Float): Float = v * resources.displayMetrics.density
}

/** Panel with cut top-left and bottom-right corners (the cyberpunk HUD silhouette). */
class CutCornerDrawable(
    private val fill: Int,
    private val stroke: Int,
    private val strokeWidth: Float,
    private val cut: Float,
    private val accentBar: Int = 0,
    private val accentWidth: Float = 0f,
) : Drawable() {
    private val path = Path()
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL; color = fill }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; color = stroke; this.strokeWidth = this@CutCornerDrawable.strokeWidth
    }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL; color = accentBar }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val h = strokeWidth / 2f
        val l = b.left + h
        val t = b.top + h
        val r = b.right - h
        val bt = b.bottom - h
        val c = cut.coerceAtMost(minOf(r - l, bt - t) / 2f)
        path.reset()
        path.moveTo(l + c, t)
        path.lineTo(r, t)
        path.lineTo(r, bt - c)
        path.lineTo(r - c, bt)
        path.lineTo(l, bt)
        path.lineTo(l, t + c)
        path.close()
        if ((fill ushr 24) != 0) canvas.drawPath(path, fillPaint)
        if (accentWidth > 0f && (accentBar ushr 24) != 0) {
            // Short neon tick on the left edge, below the cut.
            canvas.drawRect(l, t + c + c / 2f, l + accentWidth, t + c + c / 2f + c * 2.2f, accentPaint)
        }
        if (strokeWidth > 0f && (stroke ushr 24) != 0) canvas.drawPath(path, strokePaint)
    }

    override fun setAlpha(alpha: Int) {
        fillPaint.alpha = alpha; strokePaint.alpha = alpha
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        fillPaint.colorFilter = colorFilter; strokePaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

class CyberFactory(private val ctx: Context) {
    private fun dp(v: Int) = (v * ctx.resources.displayMetrics.density).toInt()
    private fun dpf(v: Float) = v * ctx.resources.displayMetrics.density

    fun panel(accent: Int = Cyber.YELLOW): LinearLayout = LinearLayout(ctx).apply {
        orientation = LinearLayout.VERTICAL
        background = CutCornerDrawable(Cyber.PANEL, Cyber.LINE, dpf(1f), dpf(14f), accent, dpf(3f))
        setPadding(dp(16), dp(14), dp(16), dp(16))
    }

    fun panelLp(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            .apply { bottomMargin = dp(14) }

    /** "01 // TITLE" header with a tag on the right. */
    fun header(index: String, title: String, tag: String = ""): LinearLayout = LinearLayout(ctx).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(0, 0, 0, dp(10))
        addView(TextView(ctx).apply {
            text = index
            setTextColor(Cyber.BLACK)
            textSize = 11f
            typeface = Cyber.MONO_BOLD
            background = CutCornerDrawable(Cyber.YELLOW, 0, 0f, dpf(5f))
            setPadding(dp(7), dp(2), dp(7), dp(2))
        })
        addView(TextView(ctx).apply {
            text = title.uppercase()
            setTextColor(Cyber.YELLOW)
            textSize = 15f
            typeface = Cyber.SANS_COND
            letterSpacing = 0.08f
            setPadding(dp(10), 0, 0, 0)
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        if (tag.isNotEmpty()) addView(TextView(ctx).apply {
            text = tag
            setTextColor(Cyber.DIM)
            textSize = 9f
            typeface = Cyber.MONO
        })
    }

    fun label(text: String, color: Int = Cyber.MUTED, size: Float = 11f, top: Int = 10): TextView =
        TextView(ctx).apply {
            this.text = text.uppercase()
            setTextColor(color)
            textSize = size
            typeface = Cyber.MONO
            letterSpacing = 0.06f
            setPadding(0, dp(top), 0, dp(4))
        }

    fun body(text: String, color: Int = Cyber.MUTED, size: Float = 12f): TextView = TextView(ctx).apply {
        this.text = text
        setTextColor(color)
        textSize = size
        setLineSpacing(0f, 1.1f)
        setPadding(0, dp(4), 0, 0)
    }

    private fun states(normal: Drawable, pressed: Drawable): StateListDrawable = StateListDrawable().apply {
        addState(intArrayOf(android.R.attr.state_pressed), pressed)
        addState(intArrayOf(-android.R.attr.state_enabled), CutCornerDrawable(Cyber.PANEL_HI, Cyber.LINE, dpf(1f), dpf(9f)))
        addState(intArrayOf(), normal)
    }

    /** Filled neon button (primary action). */
    fun primary(text: String, color: Int = Cyber.YELLOW, onClick: () -> Unit): Button = Button(ctx).apply {
        this.text = text.uppercase()
        setTextColor(Cyber.BLACK)
        textSize = 15f
        typeface = Cyber.SANS_COND
        letterSpacing = 0.1f
        isAllCaps = false
        stateListAnimator = null
        background = states(
            CutCornerDrawable(color, 0, 0f, dpf(12f)),
            CutCornerDrawable(Cyber.CYAN, 0, 0f, dpf(12f)),
        )
        setPadding(dp(16), dp(16), dp(16), dp(16))
        setOnClickListener { onClick() }
    }

    /** Outlined button (secondary action). */
    fun ghost(text: String, color: Int = Cyber.CYAN, onClick: () -> Unit): Button = Button(ctx).apply {
        this.text = text.uppercase()
        setTextColor(color)
        textSize = 11.5f
        typeface = Cyber.MONO_BOLD
        letterSpacing = 0.04f
        isAllCaps = false
        stateListAnimator = null
        minHeight = 0
        minimumHeight = 0
        background = states(
            CutCornerDrawable(0x00000000, color, dpf(1.2f), dpf(9f)),
            CutCornerDrawable((color and 0x00FFFFFF) or 0x33000000, color, dpf(1.2f), dpf(9f)),
        )
        setPadding(dp(10), dp(11), dp(10), dp(11))
        setOnClickListener { onClick() }
    }

    fun row(vararg views: View, gap: Int = 8): LinearLayout = LinearLayout(ctx).apply {
        orientation = LinearLayout.HORIZONTAL
        setPadding(0, dp(8), 0, 0)
        views.forEachIndexed { i, v ->
            addView(v, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i > 0) leftMargin = dp(gap)
            })
        }
    }

    fun full(v: View, top: Int = 8): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = dp(top) }

    fun input(value: String, mono: Boolean = true): EditText = EditText(ctx).apply {
        setText(value)
        setTextColor(Cyber.TEXT)
        setHintTextColor(Cyber.DIM)
        textSize = 12.5f
        if (mono) typeface = Cyber.MONO
        inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        background = CutCornerDrawable(0xFF0A0B10.toInt(), Cyber.LINE, dpf(1f), dpf(8f))
        setPadding(dp(12), dp(11), dp(12), dp(11))
    }

    private val accentTint = ColorStateList(
        arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
        intArrayOf(Cyber.YELLOW, Cyber.DIM),
    )
    private val trackTint = ColorStateList(
        arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
        intArrayOf(0x88FCEE0A.toInt(), 0xFF2A2F3C.toInt()),
    )

    /** Title + description + switch on the right. */
    fun toggle(title: String, desc: String, checked: Boolean, onChange: (Boolean) -> Unit): Pair<LinearLayout, Switch> {
        val sw = Switch(ctx).apply {
            isChecked = checked
            thumbTintList = accentTint
            trackTintList = trackTint
            setOnCheckedChangeListener { _, v -> onChange(v) }
        }
        val texts = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            addView(TextView(ctx).apply {
                text = title
                setTextColor(Cyber.TEXT)
                textSize = 14f
                typeface = Cyber.SANS_MED
            })
            if (desc.isNotEmpty()) addView(TextView(ctx).apply {
                text = desc
                setTextColor(Cyber.MUTED)
                textSize = 11.5f
                setPadding(0, dp(2), dp(8), 0)
            })
        }
        val row = LinearLayout(ctx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(8), 0, dp(8))
            addView(texts, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(sw)
            setOnClickListener { sw.toggle() }
        }
        return row to sw
    }

    fun check(title: String, desc: String, checked: Boolean, onChange: (Boolean) -> Unit): CheckBox =
        CheckBox(ctx).apply {
            text = if (desc.isEmpty()) title else "$title\n$desc"
            setTextColor(Cyber.TEXT)
            textSize = 12.5f
            buttonTintList = accentTint
            isChecked = checked
            setPadding(dp(6), dp(4), 0, dp(4))
            setOnCheckedChangeListener { _, v -> onChange(v) }
        }

    /** Key/value line ("BINARY ........ OK"). */
    fun stat(key: String, value: String, valueColor: Int): LinearLayout = LinearLayout(ctx).apply {
        orientation = LinearLayout.HORIZONTAL
        setPadding(0, dp(3), 0, dp(3))
        addView(TextView(ctx).apply {
            text = key.uppercase()
            setTextColor(Cyber.MUTED)
            textSize = 11f
            typeface = Cyber.MONO
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        addView(TextView(ctx).apply {
            text = value
            setTextColor(valueColor)
            textSize = 11f
            typeface = Cyber.MONO_BOLD
            gravity = Gravity.END
        })
    }

    /**
     * One-of-N choice as a row of equal cells; the selected one is filled. Returns the row and a function that
     * moves the selection without calling [onSelect] (for values changed elsewhere).
     */
    fun segmented(
        options: List<String>,
        selected: Int,
        accent: Int = Cyber.YELLOW,
        onSelect: (Int) -> Unit,
    ): Pair<LinearLayout, (Int) -> Unit> {
        val cells = ArrayList<TextView>()
        fun paint(sel: Int) {
            cells.forEachIndexed { i, c ->
                val on = i == sel
                c.setTextColor(if (on) Cyber.BLACK else Cyber.MUTED)
                c.background = CutCornerDrawable(if (on) accent else 0, if (on) 0 else Cyber.LINE,
                    if (on) 0f else dpf(1f), dpf(8f))
            }
        }
        val row = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
        options.forEachIndexed { i, label ->
            val cell = TextView(ctx).apply {
                text = label
                textSize = 11f
                typeface = Cyber.MONO_BOLD
                gravity = Gravity.CENTER
                maxLines = 1
                setPadding(dp(4), dp(10), dp(4), dp(10))
                setOnClickListener { paint(i); onSelect(i) }
            }
            cells += cell
            row.addView(cell, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i > 0) leftMargin = dp(6)
            })
        }
        paint(selected)
        return row to { sel: Int -> paint(sel) }
    }

    /**
     * Grid of independent on/off cells (several may be on). [isOn] reads the state, [onToggle] is called for a tapped
     * cell (it may refuse the change); the grid repaints from [isOn] afterwards. Returns the grid and a repaint
     * function for state changed elsewhere.
     */
    fun chips(
        labels: List<String>,
        columns: Int,
        accent: Int = Cyber.CYAN,
        isOn: (Int) -> Boolean,
        onToggle: (Int) -> Unit,
    ): Pair<LinearLayout, () -> Unit> {
        val cells = ArrayList<TextView>()
        fun paint() {
            cells.forEachIndexed { i, c ->
                val on = isOn(i)
                c.setTextColor(if (on) Cyber.BLACK else Cyber.MUTED)
                c.background = CutCornerDrawable(if (on) accent else 0, if (on) 0 else Cyber.LINE,
                    if (on) 0f else dpf(1f), dpf(8f))
            }
        }
        val grid = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
        var row: LinearLayout? = null
        labels.forEachIndexed { i, label ->
            if (i % columns == 0) {
                row = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL }
                grid.addView(row, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT).apply { if (i > 0) topMargin = dp(6) })
            }
            val cell = TextView(ctx).apply {
                text = label
                textSize = 10.5f
                typeface = Cyber.MONO_BOLD
                gravity = Gravity.CENTER
                setPadding(dp(2), dp(7), dp(2), dp(7))
                setOnClickListener { onToggle(i); paint() }
            }
            cells += cell
            row?.addView(cell, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i % columns > 0) leftMargin = dp(6)
            })
        }
        // Keep the last row's cells as wide as the others.
        val rest = labels.size % columns
        if (rest != 0) {
            repeat(columns - rest) {
                row?.addView(View(ctx), LinearLayout.LayoutParams(0, 1, 1f).apply { leftMargin = dp(6) })
            }
        }
        paint()
        return grid to { paint() }
    }

    /**
     * "TITLE ........ value" over a seek bar. [format] turns the value into its text; [onChange] gets every value
     * while the thumb moves (fromUser only), [onDone] the final one when it is released. The thumb moves in [step]s:
     * values are min, min + step, ... (a stored value in between shows as the step below it). The bar's own
     * progress is the step index: use [sliderProgress] to set it from a value.
     */
    fun slider(
        title: String,
        min: Int,
        max: Int,
        value: Int,
        format: (Int) -> String,
        onChange: (Int) -> Unit,
        onDone: (Int) -> Unit = {},
        step: Int = 1,
    ): Pair<LinearLayout, SeekBar> {
        val st = step.coerceAtLeast(1)
        val steps = (max - min) / st
        val shown = min + sliderProgress(value, min, max, st) * st
        val valueText = TextView(ctx).apply {
            text = format(shown)
            setTextColor(Cyber.YELLOW)
            textSize = 11f
            typeface = Cyber.MONO_BOLD
        }
        val bar = SeekBar(ctx).apply {
            this.max = steps
            progress = sliderProgress(value, min, max, st)
            progressTintList = ColorStateList.valueOf(Cyber.YELLOW)
            thumbTintList = ColorStateList.valueOf(Cyber.YELLOW)
            progressBackgroundTintList = ColorStateList.valueOf(Cyber.DIM)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar, progress: Int, fromUser: Boolean) {
                    valueText.text = format(min + progress * st)
                    if (fromUser) onChange(min + progress * st)
                }
                override fun onStartTrackingTouch(sb: SeekBar) {}
                override fun onStopTrackingTouch(sb: SeekBar) { onDone(min + sb.progress * st) }
            })
        }
        val box = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            addView(LinearLayout(ctx).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, dp(10), 0, dp(2))
                addView(TextView(ctx).apply {
                    text = title.uppercase()
                    setTextColor(Cyber.MUTED)
                    textSize = 11f
                    typeface = Cyber.MONO
                    letterSpacing = 0.06f
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
                addView(valueText)
            })
            addView(bar, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT))
        }
        return box to bar
    }

    /** SeekBar position of [value] for a [slider] of the same min / max / step. */
    fun sliderProgress(value: Int, min: Int, max: Int, step: Int = 1): Int {
        val st = step.coerceAtLeast(1)
        return ((value - min) / st).coerceIn(0, (max - min) / st)
    }

    fun divider(): View = View(ctx).apply {
        setBackgroundColor(Cyber.LINE)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(1)).apply {
            topMargin = dp(10); bottomMargin = dp(6)
        }
    }
}
