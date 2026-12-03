package com.cyport.android

import android.app.Activity
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * The bar of the on-screen layout editor (GameActivity.startLayoutEditor): what is selected and how large, smaller /
 * larger, reset one / all, move the bar to the other edge, done. The dragging and pinching happen on the controls
 * view itself (EditableControlsView).
 */
class ControlsEditorBar(private val activity: Activity, private val onDone: () -> Unit) {
    private val ui = CyberFactory(activity)
    private var target: EditableControlsView? = null
    private var atTop = true

    private fun dp(v: Int): Int = (v * activity.resources.displayMetrics.density).toInt()

    private val title = TextView(activity).apply {
        setTextColor(Cyber.YELLOW)
        textSize = 13f
        typeface = Cyber.SANS_COND
        letterSpacing = 0.06f
    }
    private val info = TextView(activity).apply {
        setTextColor(Cyber.TEXT)
        textSize = 11.5f
        typeface = Cyber.MONO
    }

    val root: LinearLayout = LinearLayout(activity).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(0xE60B0E14.toInt())
        setPadding(dp(12), dp(8), dp(12), dp(8))
        visibility = View.GONE
        isClickable = true  // touches on the bar never reach the controls underneath
        addView(title)
        addView(info)
        addView(ui.row(
            ui.ghost("−", Cyber.CYAN) { target?.scaleSelected(1f / 1.1f) },
            ui.ghost("+", Cyber.CYAN) { target?.scaleSelected(1.1f) },
            ui.ghost(tr("Reset button", "Сброс кнопки"), Cyber.CYAN) { target?.resetSelected() },
            ui.ghost(tr("Reset all", "Сбросить всё"), Cyber.RED) { target?.resetAll() },
            ui.ghost("⇅", Cyber.MUTED) { flip() },
            ui.ghost(tr("Done", "Готово"), Cyber.YELLOW) { onDone() },
            gap = 6,
        ))
    }

    fun layoutParams(): FrameLayout.LayoutParams {
        val screenW = activity.resources.displayMetrics.widthPixels
        return FrameLayout.LayoutParams(minOf(dp(720), (screenW * 0.9f).toInt()), FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.CENTER_HORIZONTAL or if (atTop) Gravity.TOP else Gravity.BOTTOM)
    }

    private fun flip() {
        atTop = !atTop
        root.layoutParams = layoutParams()
    }

    private fun showSelection(item: EditableControlsView.Item?) {
        info.text = if (item == null) {
            tr("Drag a control with one finger; pinch with two fingers to resize it. Tap a control to select it.",
                "Перетащите кнопку одним пальцем, двумя пальцами — размер. Коснитесь кнопки, чтобы выбрать её.")
        } else {
            tr("Selected: ${item.label} — ${(item.scale * 100).roundToInt()} %",
                "Выбрано: ${item.label} — ${(item.scale * 100).roundToInt()} %")
        }
    }

    fun show(view: EditableControlsView, schemeName: String) {
        target = view
        title.text = tr("LAYOUT EDITOR // $schemeName", "РЕДАКТОР РАСКЛАДКИ // $schemeName")
        view.onSelectionChanged = { showSelection(it) }
        showSelection(null)
        root.visibility = View.VISIBLE
        root.bringToFront()
    }

    fun hide() {
        target?.onSelectionChanged = null
        target = null
        root.visibility = View.GONE
    }

    val isShown: Boolean get() = root.visibility == View.VISIBLE
}
