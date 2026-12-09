package com.cyport.android

import android.content.Context
import android.view.View
import org.json.JSONObject
import java.util.Locale
import java.util.regex.Pattern

/** Launcher and overlay language, independent from Cyberpunk's text/subtitle selection. */
object L10n {
    private const val KEY_LANGUAGE = "ui_language"
    private const val TRANSLATIONS_ASSET = "ui_translations.json"

    @Volatile
    var selectedLanguage: String = GameLanguage.AUTO
        private set

    @Volatile
    var activeLocale: String = GameLanguage.EN_US
        private set

    @Volatile
    private var translations: Map<String, String> = emptyMap()

    @Volatile
    private var dynamicTranslations: List<DynamicTranslation> = emptyList()

    private data class DynamicTranslation(
        val matcher: Pattern,
        val markers: List<String>,
        val translated: String,
    )

    private data class LocaleCatalog(
        val strings: Map<String, String>,
        val patterns: List<DynamicTranslation>,
    )

    private val variableMarker = Regex("ZXCYPORTVAR\\d{3}ZX")

    val russian: Boolean get() = activeLocale == "ru-RU"

    fun load(ctx: Context) {
        val stored = ctx.getSharedPreferences(LogStorage.PREFS_NAME, Context.MODE_PRIVATE)
            .getString(KEY_LANGUAGE, GameLanguage.AUTO)
        selectedLanguage = sanitizeSelection(stored)
        activeLocale = GameLanguage.resolve(selectedLanguage)
        val catalog = loadLocaleCatalog(ctx, activeLocale)
        translations = catalog.strings
        dynamicTranslations = catalog.patterns
    }

    fun setLanguage(ctx: Context, language: String) {
        val selected = sanitizeSelection(language)
        ctx.getSharedPreferences(LogStorage.PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putString(KEY_LANGUAGE, selected)
            .apply()
        selectedLanguage = selected
        activeLocale = GameLanguage.resolve(selected)
        val catalog = loadLocaleCatalog(ctx, activeLocale)
        translations = catalog.strings
        dynamicTranslations = catalog.patterns
    }

    fun nativeLabel(locale: String = activeLocale): String =
        GameLanguage.supported.firstOrNull { it.tag == locale }?.nativeName ?: "English"

    fun shortCode(locale: String = activeLocale): String =
        GameLanguage.supported.firstOrNull { it.tag == locale }?.tag?.substringBefore('-')
            ?.uppercase(Locale.ROOT) ?: "EN"

    fun applyLayoutDirection(view: View) {
        view.layoutDirection = if (activeLocale == "ar-SA") View.LAYOUT_DIRECTION_RTL else View.LAYOUT_DIRECTION_LTR
    }

    private fun sanitizeSelection(value: String?): String {
        if (value.equals(GameLanguage.AUTO, ignoreCase = true)) return GameLanguage.AUTO
        return when (value?.lowercase(Locale.ROOT)) {
            "en" -> "en-US" // Keep older saved choices readable.
            "ru" -> "ru-RU"
            else -> GameLanguage.sanitize(value)
        }
    }

    private fun loadLocaleCatalog(ctx: Context, locale: String): LocaleCatalog {
        if (locale == GameLanguage.EN_US || locale == "ru-RU") return LocaleCatalog(emptyMap(), emptyList())
        return try {
            val root = JSONObject(ctx.assets.open(TRANSLATIONS_ASSET).bufferedReader(Charsets.UTF_8).use { it.readText() })
            val values = root.optJSONObject("translations")?.optJSONObject(locale)
            val strings = mutableMapOf<String, String>()
            if (values != null) for (key in values.keys()) {
                strings[key] = values.optString(key, key)
            }
            val patternArray = root.optJSONObject("patterns")?.optJSONArray(locale)
            val patterns = buildList {
                if (patternArray != null) for (i in 0 until patternArray.length()) {
                    val item = patternArray.optJSONObject(i) ?: continue
                    val source = item.optString("source")
                    val translated = item.optString("translated")
                    val markers = variableMarker.findAll(source).map { it.value }.toList()
                    if (markers.isEmpty() || markers.any { marker -> translated.split(marker).size - 1 != 1 }) continue

                    val regex = buildString {
                        append("\\A")
                        var offset = 0
                        for (match in variableMarker.findAll(source)) {
                            append(Pattern.quote(source.substring(offset, match.range.first)))
                            append("([\\s\\S]*?)")
                            offset = match.range.last + 1
                        }
                        append(Pattern.quote(source.substring(offset)))
                        append("\\z")
                    }
                    add(DynamicTranslation(Pattern.compile(regex), markers, translated))
                }
            }.sortedByDescending { it.matcher.pattern().length }
            LocaleCatalog(strings, patterns)
        } catch (_: Exception) {
            LocaleCatalog(emptyMap(), emptyList())
        }
    }

    fun translate(en: String, ru: String): String = when (activeLocale) {
        "ru-RU" -> ru
        "en-US" -> en
        else -> translations[en] ?: translateDynamic(en) ?: en
    }

    private fun translateDynamic(source: String): String? {
        for (entry in dynamicTranslations) {
            val match = entry.matcher.matcher(source)
            if (!match.matches()) continue
            var translated = entry.translated
            for ((index, marker) in entry.markers.withIndex()) {
                translated = translated.replace(marker, match.group(index + 1) ?: "")
            }
            return translated
        }
        return null
    }
}

/** The source text stays next to its existing Russian translation; other locales come from the bundled catalog. */
fun tr(en: String, ru: String): String = L10n.translate(en, ru)
