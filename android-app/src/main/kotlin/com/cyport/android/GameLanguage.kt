package com.cyport.android

import android.os.LocaleList
import android.util.AtomicFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

/** Cyberpunk text/subtitle locales, keyed by the archive names shipped with the game. */
object GameLanguage {
    const val PREF_KEY = "game_language"
    const val PREF_MIGRATION_KEY = "game_language_auto_default_migrated"
    const val AUTO = "auto"
    const val EN_US = "en-US"

    data class Entry(
        val tag: String,
        val gameValue: String,
        val archiveCode: String,
        val nativeName: String,
    )

    // `gameValue` is Cyberpunk's raw CName, which is not always the same as its archive or BCP-47 code.
    val supported = listOf(
        Entry("ar-SA", "ar-ar", "ar", "العربية"),
        Entry("cs-CZ", "cz-cz", "cs", "Čeština"),
        Entry("de-DE", "de-de", "de", "Deutsch"),
        Entry("en-US", "en-us", "en", "English"),
        Entry("es-ES", "es-es", "es-es", "Español (España)"),
        Entry("es-MX", "es-mx", "es-mx", "Español (Latinoamérica)"),
        Entry("fr-FR", "fr-fr", "fr", "Français"),
        Entry("hu-HU", "hu-hu", "hu", "Magyar"),
        Entry("it-IT", "it-it", "it", "Italiano"),
        Entry("ja-JP", "jp-jp", "ja", "日本語"),
        Entry("ko-KR", "kr-kr", "ko", "한국어"),
        Entry("pl-PL", "pl-pl", "pl", "Polski"),
        Entry("pt-BR", "pt-br", "pt", "Português (Brasil)"),
        Entry("ru-RU", "ru-ru", "ru", "Русский"),
        Entry("th-TH", "th-th", "th", "ไทย"),
        Entry("tr-TR", "tr-tr", "tr", "Türkçe"),
        Entry("uk-UA", "ua-ua", "ua", "Українська"),
        Entry("zh-CN", "zh-cn", "zh-cn", "简体中文"),
        Entry("zh-TW", "zh-tw", "zh-tw", "繁體中文"),
    )

    val locales: List<String> get() = supported.map { it.tag }
    val labels: List<String> get() = supported.map { it.nativeName }

    fun sanitize(locale: String?): String {
        if (locale.equals(AUTO, ignoreCase = true)) return AUTO
        val legacy = when (locale?.lowercase(Locale.ROOT)) {
            "en" -> EN_US
            "ru" -> "ru-RU"
            else -> locale
        }
        return supported.firstOrNull { it.tag.equals(legacy, ignoreCase = true) }?.tag ?: EN_US
    }

    fun entry(locale: String?): Entry =
        supported.firstOrNull { it.tag == sanitize(locale) } ?: supported.first()

    fun index(locale: String): Int = supported.indexOfFirst { it.tag == sanitize(locale) }.coerceAtLeast(0)

    /** Resolve `auto` from the Android locale list, falling back to English when no game locale matches. */
    fun resolve(selection: String?, gameRoot: File? = null): String {
        val selected = sanitize(selection)
        if (selected != AUTO) return selected
        val locales = LocaleList.getDefault()
        for (i in 0 until locales.size()) {
            systemMatch(locales[i])?.let { matched ->
                if (gameRoot == null || hasTextPack(gameRoot, entry(matched))) return matched
            }
        }
        val fallback = systemMatch(Locale.getDefault())
        if (fallback != null && (gameRoot == null || hasTextPack(gameRoot, entry(fallback)))) return fallback
        return EN_US
    }

    fun detectedSystemLocale(): String = resolve(AUTO)

    private fun systemMatch(locale: Locale): String? {
        val language = locale.language.lowercase(Locale.ROOT)
        val region = locale.country.uppercase(Locale.ROOT)
        val script = locale.script.lowercase(Locale.ROOT)
        return when (language) {
            "en" -> "en-US"
            "ar" -> "ar-SA"
            "cs", "cz" -> "cs-CZ"
            "de" -> "de-DE"
            "es" -> if (region == "ES") "es-ES" else "es-MX"
            "fr" -> "fr-FR"
            "hu" -> "hu-HU"
            "it" -> "it-IT"
            "ja", "jp" -> "ja-JP"
            "ko", "kr" -> "ko-KR"
            "pl" -> "pl-PL"
            "pt" -> "pt-BR"
            "ru" -> "ru-RU"
            "th" -> "th-TH"
            "tr" -> "tr-TR"
            "uk", "ua" -> "uk-UA"
            "zh" -> if (script == "hant" || region in setOf("TW", "HK", "MO")) "zh-TW" else "zh-CN"
            else -> null
        }
    }

    /** Languages with a base-game text archive in the selected game folder. */
    fun availableTextLocales(gameRoot: File): Set<String> = supported
        .filter { hasTextPack(gameRoot, it) }
        .mapTo(mutableSetOf()) { it.tag }

    /**
     * Cyberpunk reads the interface and subtitle locale from UserSettings.json. Preserve every other setting,
     * leave the voice-over value alone, and change only the two user-selected text fields.
     */
    fun prepareUserSettings(dataDir: File, gameRoot: File, locale: String): PrepareResult {
        val selected = entry(resolve(locale))
        if (!hasTextPack(gameRoot, selected)) return PrepareResult.MissingTextPack(selected.tag)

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
            var updated = 0
            val found = mutableSetOf<String>()
            for (i in 0 until options.length()) {
                val option = options.optJSONObject(i) ?: continue
                val name = option.optString("name")
                if (name == "OnScreen" || name == "Subtitles") {
                    found += name
                    if (option.optString("value") != selected.gameValue) {
                        option.put("value", selected.gameValue)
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

    private fun hasTextPack(gameRoot: File, entry: Entry): Boolean {
        val archive = childIgnoreCase(gameRoot, "archive") ?: return false
        val mac = childIgnoreCase(archive, "Mac") ?: return false
        val content = childIgnoreCase(mac, "content") ?: return false
        return childIgnoreCase(content, "lang_${entry.archiveCode}_text.archive")?.isFile == true
    }

    private fun childIgnoreCase(parent: File, name: String): File? =
        parent.listFiles()?.firstOrNull { it.name.equals(name, ignoreCase = true) }

    sealed interface PrepareResult {
        data object Updated : PrepareResult
        data object AlreadySelected : PrepareResult
        data object NoSavedSettings : PrepareResult
        data class MissingTextPack(val locale: String) : PrepareResult
        data object InvalidSettings : PrepareResult
    }
}
