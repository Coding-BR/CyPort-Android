package com.cyport.android

import android.content.Context
import java.io.File
import java.util.Locale
import java.util.Properties

/**
 * Where the player put the on-screen controls and how large they are, for both schemes (on-screen gamepad and touch
 * controls). Only what the player moved or resized is stored: "<scheme>.<control id>" -> "x,y,scale", where x / y is
 * the control's centre as a fraction of the view's width / height and scale multiplies its built-in size. Everything
 * else stays at the built-in layout, which follows the screen size.
 *
 * Written by the game process (the layout editor) and by the launcher (reset); each side reads the file when it
 * needs it, the same way as LiveSettings.
 */
class ControlLayout private constructor(private val entries: HashMap<String, Placement>) {
    data class Placement(val x: Float, val y: Float, val scale: Float)

    fun get(scheme: String, id: String): Placement? = entries["$scheme.$id"]

    fun set(scheme: String, id: String, p: Placement) {
        entries["$scheme.$id"] = Placement(p.x.coerceIn(0f, 1f), p.y.coerceIn(0f, 1f), p.scale.coerceIn(MIN_SCALE, MAX_SCALE))
    }

    fun remove(scheme: String, id: String) {
        entries.remove("$scheme.$id")
    }

    fun resetScheme(scheme: String) {
        entries.keys.removeAll { it.startsWith("$scheme.") }
    }

    fun hasChanges(scheme: String): Boolean = entries.keys.any { it.startsWith("$scheme.") }

    fun save(ctx: Context) {
        val p = Properties()
        for ((k, v) in entries) p.setProperty(k, String.format(Locale.US, "%.4f,%.4f,%.3f", v.x, v.y, v.scale))
        val target = file(ctx)
        val tmp = File(target.parentFile, target.name + ".tmp")
        try {
            tmp.outputStream().use { p.store(it, "CyPort-Android on-screen control layout") }
            if (!tmp.renameTo(target)) {
                target.delete()
                tmp.renameTo(target)
            }
        } catch (_: Exception) {
            tmp.delete()
        }
    }

    companion object {
        const val SCHEME_PAD = "pad"
        const val SCHEME_TOUCH = "touch"
        const val MIN_SCALE = 0.4f
        const val MAX_SCALE = 2.5f

        private fun file(ctx: Context): File = File(ctx.filesDir, "controls_layout.properties")

        fun load(ctx: Context): ControlLayout {
            val map = HashMap<String, Placement>()
            val f = file(ctx)
            if (f.exists()) {
                val p = Properties()
                try {
                    f.inputStream().use { p.load(it) }
                } catch (_: Exception) {
                }
                for (k in p.stringPropertyNames()) {
                    val parts = p.getProperty(k).split(',').mapNotNull { it.trim().toFloatOrNull() }
                    if (parts.size == 3 && parts.all { it.isFinite() }) {
                        map[k] = Placement(parts[0].coerceIn(0f, 1f), parts[1].coerceIn(0f, 1f), parts[2].coerceIn(MIN_SCALE, MAX_SCALE))
                    }
                }
            }
            return ControlLayout(map)
        }
    }
}
