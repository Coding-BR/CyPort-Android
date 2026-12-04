package com.cyport.android

import android.content.Context
import java.io.File

/**
 * Checks the game folder against the list of files a working install has (assets/game_files.tsv, written by
 * tools/game_manifest.py from a complete copy of Cyberpunk 2077 2.5.0 for Mac). The launcher runs it before a start:
 * without the game's archives the game stops itself within a second (friend's log 2026-12-02, cyport_20261202_213057:
 * no archive/mac at all -> the game's own breakpoint, SIGTRAP, 0.8 s after start), which a player cannot read.
 *
 * Only names and sizes are compared (stat of ~90 files, milliseconds), never contents.
 */
object GameFiles {
    private class Entry(val group: String, val sizeCheck: Boolean, val size: Long, val path: String)

    /** A file that blocks the start: missing, or with another size than in a working install. */
    class Problem(val path: String, val expected: Long, val actual: Long) {
        val missing: Boolean get() = actual < 0
    }

    class Result(
        val root: String,
        val problems: List<Problem>,
        /** Voice-over packs not installed while another language is (the player's choice; the start is allowed). */
        val voicesAbsent: List<String>,
        /** archive/mac/ep1 exists: Phantom Liberty is checked too. */
        val ep1Installed: Boolean,
        val checkedFiles: Int,
        val checkedBytes: Long,
        /** The list could not be read from the APK (nothing was checked). */
        val noList: Boolean = false,
    ) {
        val ok: Boolean get() = problems.isEmpty()
        val missingCount: Int get() = problems.count { it.missing }
        val wrongSizeCount: Int get() = problems.count { !it.missing }
    }

    const val EXE = "Cyberpunk2077.app/Contents/MacOS/Cyberpunk2077"
    private var entries: List<Entry>? = null

    private fun load(ctx: Context): List<Entry> {
        entries?.let { return it }
        val list = ctx.assets.open("game_files.tsv").bufferedReader().useLines { lines ->
            lines.filter { it.isNotBlank() && !it.startsWith("#") }.mapNotNull { line ->
                val c = line.split('\t')
                if (c.size < 4) null else Entry(c[0], c[1] == "size", c[2].toLongOrNull() ?: -1L, c[3])
            }.toList()
        }
        entries = list
        return list
    }

    /**
     * [rel] under [root] the way the runtime opens game files (darwin_errno_fs.cpp, resolve_ci_path): macOS ignores
     * letter case and the game relies on it (it asks for archive/mac, installs have archive/Mac), while the shared
     * storage of some phones tells case apart. A component that exists as written is kept; a missing one is looked up
     * case-insensitively in its folder. The app bundle is opened by the loader as written, so it is not resolved.
     */
    private class CaseResolver(private val root: File) {
        private val listings = HashMap<String, Array<String>>()

        fun resolve(rel: String): File {
            if (rel.startsWith("Cyberpunk2077.app/")) return File(root, rel)
            var cur = root
            for (part in rel.split('/')) {
                val exact = File(cur, part)
                if (exact.exists()) { cur = exact; continue }
                val names = listings.getOrPut(cur.path) { cur.list() ?: emptyArray() }
                val other = names.firstOrNull { it.equals(part, ignoreCase = true) } ?: return File(root, rel)
                cur = File(cur, other)
            }
            return cur
        }
    }

    /** Checks [root] (the folder with Cyberpunk2077.app). Off the UI thread: it stats every listed file. */
    fun check(ctx: Context, root: File): Result {
        val list = try { load(ctx) } catch (_: Exception) {
            return Result(root.absolutePath, emptyList(), emptyList(), false, 0, 0, noList = true)
        }
        val resolver = CaseResolver(root)
        val ep1 = resolver.resolve("archive/mac/ep1").isDirectory
        val problems = ArrayList<Problem>()
        val voicesAbsent = ArrayList<String>()
        // Voice packs per archive folder: listed, present.
        val voiceListed = HashMap<String, Int>()
        val voicePresent = HashMap<String, Int>()
        var files = 0
        var bytes = 0L
        for (e in list) {
            if (e.group == "ep1" && !ep1) continue
            val folder = e.path.substringBeforeLast('/')
            if (e.group == "voice" && folder.endsWith("/ep1") && !ep1) continue
            val f = resolver.resolve(e.path)
            val actual = if (f.isFile) f.length() else -1L
            files++
            bytes += if (e.size > 0) e.size else 0
            if (e.group == "voice") {
                voiceListed[folder] = (voiceListed[folder] ?: 0) + 1
                if (actual < 0) {
                    voicesAbsent.add(e.path)
                    continue
                }
                voicePresent[folder] = (voicePresent[folder] ?: 0) + 1
            }
            if (actual < 0 || (e.sizeCheck && actual != e.size)) problems.add(Problem(e.path, e.size, actual))
        }
        // No voice-over at all in a folder: the game has no speech for it; that blocks like a missing archive.
        for ((folder, n) in voiceListed) {
            if ((voicePresent[folder] ?: 0) == 0 && n > 0) {
                problems.add(Problem("$folder/lang_*_voice.archive", 0, -1))
                voicesAbsent.removeAll { it.startsWith("$folder/") }
            }
        }
        return Result(root.absolutePath, problems, voicesAbsent, ep1, files, bytes)
    }

    /** The executable has another size than the supported build: a different game version (or a damaged copy). */
    fun wrongExecutable(r: Result): Boolean = r.problems.any { it.path == EXE && !it.missing }

    /** Only the executable differs, everything else is there: another version of the game rather than a cut copy. */
    fun anotherVersion(r: Result): Boolean = wrongExecutable(r) && r.missingCount == 0

    /** One line for the game's log: what the check that let this start through found. */
    fun logLine(r: Result): String = when {
        r.noList -> "no file list in the APK, nothing checked"
        else -> "${r.checkedFiles} files (${gib(r.checkedBytes)}) in ${r.root}: " +
            (if (r.ok) "all present with the expected sizes" else "${r.missingCount} missing, ${r.wrongSizeCount} wrong size") +
            ", Phantom Liberty ${if (r.ep1Installed) "checked" else "not installed (archive/mac/ep1 missing)"}" +
            (if (r.voicesAbsent.isNotEmpty()) ", ${r.voicesAbsent.size} voice packs not installed" else "")
    }

    private fun gib(b: Long): String = String.format(java.util.Locale.US, "%.2f GB", b / 1e9)

    private fun size(b: Long): String = when {
        b >= 1_000_000_000L -> gib(b)
        b >= 1_000_000L -> String.format(java.util.Locale.US, "%.1f MB", b / 1e6)
        b >= 1_000L -> String.format(java.util.Locale.US, "%.0f KB", b / 1e3)
        else -> "$b B"
    }

    /** The details for the dialog: what is missing or damaged, and what to do. */
    fun report(r: Result): String {
        val sb = StringBuilder()
        sb.append(tr("Game folder: ${r.root}\n", "Папка игры: ${r.root}\n"))
        if (r.noList) {
            sb.append(tr("The list of game files is missing from the app: nothing was checked.",
                "Списка файлов игры нет в приложении — ничего не проверено."))
            return sb.toString()
        }
        sb.append(tr("Checked ${r.checkedFiles} files (${gib(r.checkedBytes)}).\n",
            "Проверено файлов: ${r.checkedFiles} (${gib(r.checkedBytes)}).\n"))
        if (wrongExecutable(r)) {
            sb.append(tr("\nThe game's executable has another size than the supported build. CyPort runs Cyberpunk 2077 " +
                "2.5.0 for Mac (GOG); another version or a damaged copy does not start.\n",
                "\nИсполняемый файл игры другого размера, чем у поддерживаемой сборки. CyPort запускает Cyberpunk 2077 " +
                    "2.5.0 для Mac (GOG); другая версия или повреждённая копия не запустится.\n"))
        }
        val missing = r.problems.filter { it.missing }
        if (missing.isNotEmpty()) {
            sb.append(tr("\nMISSING (${missing.size}):\n", "\nНЕ ХВАТАЕТ (${missing.size}):\n"))
            missing.groupBy { it.path.substringBeforeLast('/', "") }.forEach { (dir, items) ->
                sb.append("  ${if (dir.isEmpty()) "." else dir}/\n")
                items.forEach { p ->
                    val name = p.path.substringAfterLast('/')
                    val note = when {
                        name == "lang_*_voice.archive" -> tr("  (no voice-over language at all)", "  (нет ни одного языка озвучки)")
                        p.expected > 0 -> "  (${size(p.expected)})"
                        else -> ""
                    }
                    sb.append("    $name$note\n")
                }
            }
        }
        val damaged = r.problems.filter { !it.missing }
        if (damaged.isNotEmpty()) {
            sb.append(tr("\nWRONG SIZE - copied incompletely or another version (${damaged.size}):\n",
                "\nНЕВЕРНЫЙ РАЗМЕР — скопирован не до конца или другая версия (${damaged.size}):\n"))
            damaged.forEach { p ->
                // Rounded sizes, or the exact bytes when rounding hides the difference.
                val (a, e) = size(p.actual).let { a -> val e = size(p.expected)
                    if (a != e) a to e else tr("${p.actual} B", "${p.actual} Б") to tr("${p.expected} B", "${p.expected} Б") }
                sb.append(tr("  ${p.path}\n    is $a, must be $e\n", "  ${p.path}\n    сейчас $a, должно быть $e\n"))
            }
        }
        if (!r.ok) {
            sb.append(tr("\nCopy the game folder again, completely: the paths above are inside the game folder " +
                "(the one with Cyberpunk2077.app), e.g. ${r.root}/archive/mac/content/*.archive.\n",
                "\nСкопируйте папку игры заново и целиком: пути выше — внутри папки игры (той, где " +
                    "Cyberpunk2077.app), например ${r.root}/archive/mac/content/*.archive.\n"))
        }
        if (!r.ep1Installed) {
            sb.append(tr("\nPhantom Liberty (archive/mac/ep1) is not installed: the base game starts without it.\n",
                "\nPhantom Liberty (archive/mac/ep1) не установлен — базовая игра запустится без него.\n"))
        }
        if (r.voicesAbsent.isNotEmpty()) {
            sb.append(tr("\nVoice-over packs not installed (not needed unless that language is chosen):\n",
                "\nНе установлены пакеты озвучки (не нужны, если этот язык не выбран):\n"))
            r.voicesAbsent.forEach { sb.append("  $it\n") }
        }
        return sb.toString()
    }
}
