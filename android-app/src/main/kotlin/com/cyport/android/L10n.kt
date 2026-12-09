package com.cyport.android

import android.content.Context

/**
 * Interface language of the launcher and in-game CyPort panel: English unless the player picked Russian in the
 * launcher. This does not select Cyberpunk's own language; that is GameLanguage and is passed to the runtime.
 * Texts are written where they are used, as tr("English", "Русский"): one place to read both, no resource ids to keep in step.
 *
 * Each process (launcher, ":game") calls [load] when it starts; the in-game CyPort panel is built after that, so it
 * shows the interface language the launcher had when the game was started.
 */
object L10n {
    private const val KEY_LANGUAGE = "ui_language"  // "en" (default) or "ru"

    @Volatile
    var russian: Boolean = false
        private set

    fun load(ctx: Context) {
        russian = ctx.getSharedPreferences(LogStorage.PREFS_NAME, Context.MODE_PRIVATE)
            .getString(KEY_LANGUAGE, "en") == "ru"
    }

    fun setRussian(ctx: Context, ru: Boolean) {
        russian = ru
        ctx.getSharedPreferences(LogStorage.PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putString(KEY_LANGUAGE, if (ru) "ru" else "en").apply()
    }
}

/** The text in the interface language: [en] by default, [ru] when the player chose Russian. */
fun tr(en: String, ru: String): String = if (L10n.russian) ru else en
