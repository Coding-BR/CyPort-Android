package com.cyport.android

import android.util.AtomicFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Language sent to the macOS game runtime; independent from the CyPort interface language. */
object GameLanguage {
    const val PREF_KEY = "game_language"
    const val EN_US = "en-US"
    const val PT_BR = "pt-BR"

    val locales = listOf(EN_US, PT_BR)
    val labels: List<String>
        get() = listOf("English (US)", "Português (Brasil)")

    fun index(locale: String): Int = locales.indexOf(locale).coerceAtLeast(0)

    fun sanitize(locale: String?): String = if (locale == PT_BR) PT_BR else EN_US

    /**
     * Cyberpunk reads its actual interface and subtitle locale from UserSettings.json. The CoreFoundation locale
     * passed to the runtime is only a fallback for first run and APIs that ask the host for a preferred locale.
     * Preserve every other setting and the game's dynamic-list indices; do not guess an index from archive order.
     */
    fun prepareUserSettings(dataDir: File, gameRoot: File, locale: String): PrepareResult {
        val requested = sanitize(locale)
        val textPack = findTextPack(gameRoot)
        if (requested == PT_BR && !textPack) return PrepareResult.MissingPortugueseText

        val settings = File(
            dataDir,
            "home/Library/Application Support/CD Projekt Red/Cyberpunk 2077/UserSettings.json",
        )
        if (!settings.isFile) return PrepareResult.NoSavedSettings

        return try {
            val root = JSONObject(settings.readText(Charsets.UTF_8))
            val groups = root.optJSONArray("data") ?: return PrepareResult.InvalidSettings
            var languageGroup: JSONObject? = null
            for (i in 0 until groups.length()) {
                val group = groups.optJSONObject(i) ?: continue
                if (group.optString("group_name") == "/language") {
                    languageGroup = group
                    break
                }
            }
            val options: JSONArray = languageGroup?.optJSONArray("options") ?: return PrepareResult.InvalidSettings
            val rawLocale = if (requested == PT_BR) "pt-br" else "en-us"
            var updated = 0
            val found = mutableSetOf<String>()
            for (i in 0 until options.length()) {
                val option = options.optJSONObject(i) ?: continue
                val name = option.optString("name")
                if (name == "OnScreen" || name == "Subtitles") {
                    found += name
                    if (option.optString("value") != rawLocale) {
                        option.put("value", rawLocale)
                        updated++
                    }
                }
            }
            if (found.size != 2) return PrepareResult.InvalidSettings
            if (updated == 0) return PrepareResult.AlreadySelected
            val atomic = AtomicFile(settings)
            val stream = atomic.startWrite()
            try {
                stream.write(root.toString(2).toByteArray(Charsets.UTF_8))
                atomic.finishWrite(stream)
            } catch (t: Throwable) {
                atomic.failWrite(stream)
                throw t
            }
            PrepareResult.Updated
        } catch (_: Exception) {
            PrepareResult.InvalidSettings
        }
    }

    private fun findTextPack(gameRoot: File): Boolean {
        val archive = childIgnoreCase(gameRoot, "archive") ?: return false
        val mac = childIgnoreCase(archive, "Mac") ?: return false
        val content = childIgnoreCase(mac, "content") ?: return false
        return childIgnoreCase(content, "lang_pt_text.archive")?.isFile == true
    }

    private fun childIgnoreCase(parent: File, name: String): File? =
        parent.listFiles()?.firstOrNull { it.name.equals(name, ignoreCase = true) }

    sealed interface PrepareResult {
        data object Updated : PrepareResult
        data object AlreadySelected : PrepareResult
        data object NoSavedSettings : PrepareResult
        data object MissingPortugueseText : PrepareResult
        data object InvalidSettings : PrepareResult
    }
}
