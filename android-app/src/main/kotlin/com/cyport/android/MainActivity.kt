package com.cyport.android

import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Launcher. Five tabs:
 *   GAME     — start, picture (render size, widescreen, FPS limit), shader cache;
 *   GRAPHICS — Vulkan driver, GPU Turbo, frame generation (LSFG), a note on the in-game graphics presets;
 *   SYSTEM   — file access, game folder (its logs/ subfolder holds the logs) and the game file check, in-game HUD /
 *              on-screen controller, about;
 *   DEBUG    — everything that exists for diagnosing a run (time-limited run, debug logs, Turnip / ir3 flags), behind
 *              one switch: off = the game starts as if none of it was set;
 *   LOGS     — the last log.
 * The interface follows the Android language by default and can be changed from the top bar.
 */
class MainActivity : Activity() {
    companion object {
        private const val REQ_MANAGE_STORAGE = 1001
        private const val REQ_PICK_TREE = 1002
        private const val REQ_EXPORT_LOG = 1003
        private const val REQ_PICK_DRIVER = 1004
        private const val REQ_PICK_LSFG = 1005
        // "_v2": the tab order changed in 0.1.98 (an old index would open another page).
        private const val KEY_UI_TAB = "ui_tab_v2"

        private val TABS: List<Pair<String, String>>
            get() = listOf("▶" to tr("GAME", "ИГРА"), "◈" to tr("GRAPHICS", "ГРАФИКА"), "⚙" to tr("SYSTEM", "СИСТЕМА"),
                "⚒" to tr("DEBUG", "ОТЛАДКА"), "≡" to tr("LOGS", "ЛОГИ"))
        private const val TAB_PLAY = 0
        private const val TAB_GFX = 1
        private const val TAB_SYSTEM = 2
        private const val TAB_DEBUG = 3
        private const val TAB_LOGS = 4

        /** RAM the kernel manages, MiB (/proc/meminfo MemTotal: a little under the advertised size), 0 = unreadable. */
        private val DEVICE_RAM_MB: Int by lazy {
            try {
                File("/proc/meminfo").useLines { lines ->
                    lines.first { it.startsWith("MemTotal:") }.split(Regex("\\s+"))[1].toLong() / 1024
                }.toInt()
            } catch (_: Exception) {
                0
            }
        }

        /**
         * "Memory the game sees" choices, MiB (0 = the device's real RAM). Only sizes below the phone's own RAM: an
         * 8 GB phone (~7.4 GiB managed) is not offered "8 GB", which would be more than it has.
         */
        private val GAME_RAM_OPTIONS_MB: List<Int>
            get() = listOf(0) + listOf(8192, 6144, 4096).filter { DEVICE_RAM_MB == 0 || it < DEVICE_RAM_MB }
        private val GAME_RAM_LABELS: List<String>
            get() = GAME_RAM_OPTIONS_MB.map { if (it == 0) tr("AUTO", "АВТО") else tr("${it / 1024} GB", "${it / 1024} ГБ") }
    }

    private lateinit var ui: CyberFactory

    // Persistent state (SharedPreferences: only the launcher writes these)
    private var renderHeight = GameActivity.DEFAULT_RENDER_HEIGHT
    private var alarmSec = 0
    private var driverId = DriverStore.SYSTEM_ID
    private var gameLanguage = GameLanguage.AUTO
    private val tuFlags = mutableSetOf<String>()
    private var tuAutotune = ""
    private var ir3Debug = ""
    private var debugMode = false
    private var debugLog = false
    private var shaderDebug = false
    private var gpuBreadcrumbs = false
    private var perfDiag = true
    private var psoWarmup = true
    private var abFlags = 0  // CyPortJni.AB_*: old code paths for A/B runs (debug mode only)
    /** Memory the game is told the machine has, MiB; 0 = the device's real RAM. */
    private var gameRamMb = 0

    // Values the in-game panel changes too (a file both processes read; reloaded on every resume).
    private var live = LiveSettings()
    private var widescreen: Boolean
        get() = live.widescreen
        set(v) { live.widescreen = v }

    // Views
    private val pages = mutableListOf<View>()
    private val navItems = mutableListOf<LinearLayout>()
    private lateinit var playStatusBox: LinearLayout
    private lateinit var resolutionBtn: Button
    private lateinit var tuAutotuneBtn: Button
    private lateinit var ir3DebugBtn: Button
    private lateinit var driversBox: LinearLayout
    private lateinit var tuDebugValue: TextView
    private lateinit var tuDebugExtra: EditText
    private val tuChecks = mutableMapOf<String, android.widget.CheckBox>()
    private lateinit var turboSelect: (Int) -> Unit
    private lateinit var lsfgStatusText: TextView
    private lateinit var debugBody: LinearLayout
    private lateinit var permStatusText: TextView
    private lateinit var permButton: Button
    private lateinit var pathEdit: EditText
    private lateinit var gameStatusText: TextView
    private lateinit var startButton: Button
    // Above the start button: why the game cannot start (red), tap = details.
    private lateinit var startBlockBox: LinearLayout
    // The game file check (GameFiles): the last result, the folder it was for, a counter that drops stale results.
    private var filesCheck: GameFiles.Result? = null
    private var filesCheckRoot: String? = null
    private var filesCheckGen = 0
    private var filesCheckRunning = false
    private lateinit var logMetaText: TextView
    private lateinit var logPreviewText: TextView
    // Setters of the controls that mirror LiveSettings (the game may have changed the values meanwhile).
    private val liveSync = ArrayList<() -> Unit>()

    private var selectedLogFile: File? = null

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
    private fun prefs() = getSharedPreferences(LogStorage.PREFS_NAME, MODE_PRIVATE)
    private fun dataDir(): File = File(filesDir, "cp2077_data")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        L10n.load(this)
        L10n.applyLayoutDirection(window.decorView)
        ui = CyberFactory(this)
        window.statusBarColor = Cyber.BG
        window.navigationBarColor = Cyber.BLACK
        loadPrefs()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Cyber.BG)
        }
        root.addView(buildTopBar())

        val pageHost = FrameLayout(this)
        listOf(buildPlayPage(), buildGraphicsPage(), buildSystemPage(), buildDebugPage(), buildLogsPage()).forEach { content ->
            val scroll = ScrollView(this).apply {
                isFillViewport = true
                isVerticalScrollBarEnabled = false
                addView(content)
            }
            pages += scroll
            pageHost.addView(scroll, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        }
        root.addView(pageHost, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        val nav = buildNavBar()
        root.addView(nav)
        // targetSdk 35 draws edge-to-edge: keep the header below the status bar and the tabs above the
        // gesture bar (the nav background still extends under it).
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            v.setPadding(bars.left, bars.top, bars.right, 0)
            nav.setPadding(dp(6), 0, dp(6), dp(6) + bars.bottom)
            insets
        }
        setContentView(root)
        selectTab(prefs().getInt(KEY_UI_TAB, TAB_PLAY).coerceIn(0, TABS.size - 1))
    }

    override fun onResume() {
        super.onResume()
        // The in-game panel may have changed these while the launcher was in the background.
        live = LiveSettings.load(this)
        liveSync.forEach { it() }
        // Files may have been copied or removed meanwhile: check the game folder again (the old result shows until then).
        checkGameFiles(force = true)
        refreshStatus()
        refreshDrivers()
        refreshLsfg()
        loadLatestOrSelectedLog(forceLatest = true)
    }

    override fun onPause() {
        super.onPause()
        savePrefs()
    }

    // ---------------------------------------------------------------- prefs

    private fun loadPrefs() {
        val p = prefs()
        live = LiveSettings.load(this)
        renderHeight = GameActivity.resolutionForHeight(
            p.getInt(LogStorage.KEY_RENDER_HEIGHT, GameActivity.DEFAULT_RENDER_HEIGHT),
        ).third
        alarmSec = when (p.getInt(LogStorage.KEY_ALARM_SEC, 0)) { 30 -> 30; 15 -> 15; else -> 0 }
        driverId = p.getString(LogStorage.KEY_VK_DRIVER, DriverStore.SYSTEM_ID) ?: DriverStore.SYSTEM_ID
        val savedGameLanguage = p.getString(GameLanguage.PREF_KEY, null)
        val languageMigrationDone = p.getBoolean(GameLanguage.PREF_MIGRATION_KEY, false)
        gameLanguage = if (!languageMigrationDone && savedGameLanguage == GameLanguage.EN_US) {
            GameLanguage.AUTO
        } else {
            GameLanguage.sanitize(savedGameLanguage ?: GameLanguage.AUTO)
        }
        if (!languageMigrationDone) {
            p.edit()
                .putBoolean(GameLanguage.PREF_MIGRATION_KEY, true)
                .putString(GameLanguage.PREF_KEY, gameLanguage)
                .apply()
        }
        tuFlags.clear()
        tuFlags += TuDebugFlags.parse(p.getString(LogStorage.KEY_TU_DEBUG, "") ?: "")
        tuAutotune = (p.getString(LogStorage.KEY_TU_AUTOTUNE, "") ?: "")
            .let { v -> if (TuDebugFlags.AUTOTUNE_ALGOS.any { it.name == v }) v else "" }
        ir3Debug = (p.getString(LogStorage.KEY_IR3_DEBUG, "") ?: "")
            .let { v -> if (TuDebugFlags.IR3_DEBUG_OPTIONS.any { it.name == v }) v else "" }
        debugLog = p.getBoolean(LogStorage.KEY_DEBUG_LOG, false)
        shaderDebug = p.getBoolean(LogStorage.KEY_SHADER_DEBUG, false)
        perfDiag = p.getBoolean(LogStorage.KEY_PERF_DIAG, true)
        gpuBreadcrumbs = p.getBoolean(LogStorage.KEY_GPU_BREADCRUMBS, false)
        psoWarmup = p.getBoolean(LogStorage.KEY_PSO_WARMUP, true)
        abFlags = p.getInt(LogStorage.KEY_AB_FLAGS, 0).let { f ->
            // A CPU count above this phone's cores (settings carried over from another phone) falls back to "System".
            val count = (f and CyPortJni.EXP_CPU_COUNT_MASK) ushr CyPortJni.EXP_CPU_COUNT_SHIFT
            if (count > LiveSettings.CPU_COUNT) f and CyPortJni.EXP_CPU_COUNT_MASK.inv() else f
        }
        gameRamMb = p.getInt(LogStorage.KEY_GAME_RAM_MB, 0).let { if (it in GAME_RAM_OPTIONS_MB) it else 0 }
        // First start of a build with the debug switch: an installation that already has saved settings keeps
        // behaving exactly as before (its diagnostics, flags and run limit stay applied); a fresh one starts clean.
        debugMode = if (p.contains(LogStorage.KEY_DEBUG_MODE)) p.getBoolean(LogStorage.KEY_DEBUG_MODE, false)
        else p.contains(LogStorage.KEY_PERF_DIAG) || p.contains(LogStorage.KEY_TU_DEBUG)
    }

    /** Back to the built-in layout for one scheme of on-screen controls (the editor itself lives in the game). */
    private fun resetControlLayout(scheme: String) {
        val layout = ControlLayout.load(this)
        if (!layout.hasChanges(scheme)) {
            Toast.makeText(this, tr("This layout is already the built-in one", "Эта раскладка и так стандартная"), Toast.LENGTH_SHORT).show()
            return
        }
        layout.resetScheme(scheme)
        layout.save(this)
        Toast.makeText(this, tr("Layout reset", "Раскладка сброшена"), Toast.LENGTH_SHORT).show()
    }

    private fun savePrefs() {
        if (!::pathEdit.isInitialized || !::tuDebugExtra.isInitialized) return
        prefs().edit()
            .putString(LogStorage.KEY_GAME_ROOT, pathEdit.text.toString().trim())
            .remove(LogStorage.KEY_LOG_DIR)
            .putInt(LogStorage.KEY_ALARM_SEC, alarmSec)
            .putBoolean(LogStorage.KEY_DEBUG_MODE, debugMode)
            .putBoolean(LogStorage.KEY_DEBUG_LOG, debugLog)
            .putBoolean(LogStorage.KEY_SHADER_DEBUG, shaderDebug)
            .putInt(LogStorage.KEY_RENDER_HEIGHT, renderHeight)
            .putString(LogStorage.KEY_VK_DRIVER, driverId)
            .putString(GameLanguage.PREF_KEY, gameLanguage)
            .putBoolean(LogStorage.KEY_PERF_DIAG, perfDiag)
            .putBoolean(LogStorage.KEY_GPU_BREADCRUMBS, gpuBreadcrumbs)
            .putBoolean(LogStorage.KEY_PSO_WARMUP, psoWarmup)
            .putInt(LogStorage.KEY_AB_FLAGS, abFlags)
            .putInt(LogStorage.KEY_GAME_RAM_MB, gameRamMb)
            .putString(LogStorage.KEY_TU_DEBUG, TuDebugFlags.ALL.map { it.name }.filter { it in tuFlags }.joinToString(","))
            .putString(LogStorage.KEY_TU_DEBUG_EXTRA, tuDebugExtra.text.toString().trim())
            .putString(LogStorage.KEY_TU_AUTOTUNE, tuAutotune)
            .putString(LogStorage.KEY_IR3_DEBUG, ir3Debug)
            .apply()
        live.save(this)
    }

    private fun tuDebugString(): String = TuDebugFlags.join(tuFlags, tuDebugExtra.text.toString())

    private fun autotuneButtonLabel(): String = "TU_AUTOTUNE_ALGO: ${TuDebugFlags.autotuneLabel(tuAutotune)}"

    private fun chooseAutotuneDialog() {
        val algos = TuDebugFlags.AUTOTUNE_ALGOS
        val items = algos.map { (if (it.name.isEmpty()) "default" else it.name) + " — " + it.hint }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("TU_AUTOTUNE_ALGO")
            .setSingleChoiceItems(items, algos.indexOfFirst { it.name == tuAutotune }) { dlg, which ->
                tuAutotune = algos[which].name
                tuAutotuneBtn.text = autotuneButtonLabel()
                savePrefs()
                refreshStatus()
                dlg.dismiss()
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    private fun ir3DebugButtonLabel(): String = "IR3_SHADER_DEBUG: ${TuDebugFlags.ir3DebugLabel(ir3Debug)}"

    private fun chooseIr3DebugDialog() {
        val opts = TuDebugFlags.IR3_DEBUG_OPTIONS
        val items = opts.map { (if (it.name.isEmpty()) tr("not set", "не задано") else it.name) + " — " + it.hint }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("IR3_SHADER_DEBUG")
            .setSingleChoiceItems(items, opts.indexOfFirst { it.name == ir3Debug }) { dlg, which ->
                ir3Debug = opts[which].name
                ir3DebugBtn.text = ir3DebugButtonLabel()
                savePrefs()
                refreshStatus()
                dlg.dismiss()
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    // ---------------------------------------------------------------- chrome

    private fun buildTopBar(): View = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(18), dp(18), dp(18), dp(10))
        val brand = LinearLayout(this@MainActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.BOTTOM
            addView(TextView(this@MainActivity).apply {
                text = "CYPORT"
                setTextColor(Cyber.YELLOW)
                textSize = 26f
                typeface = Cyber.SANS_COND
                letterSpacing = 0.06f
                // Chromatic offset: a cyan ghost of the logo slightly to the left.
                setShadowLayer(0.01f, -dp(2).toFloat(), 0f, Cyber.CYAN)
            })
            addView(TextView(this@MainActivity).apply {
                text = "  // CP2077"
                setTextColor(Cyber.RED)
                textSize = 14f
                typeface = Cyber.MONO_BOLD
                setPadding(0, 0, 0, dp(4))
            })
            // The interface follows Android by default; the game subtitle locale is selected separately on SYSTEM.
            addView(View(this@MainActivity), LinearLayout.LayoutParams(0, 1, 1f))
            addView(TextView(this@MainActivity).apply {
                text = "${L10n.shortCode()} ▾"
                textSize = 12f
                typeface = Cyber.MONO_BOLD
                letterSpacing = 0.06f
                setTextColor(Cyber.YELLOW)
                setPadding(dp(8), dp(6), dp(8), dp(6))
                contentDescription = tr("Interface language", "Язык интерфейса")
                setOnClickListener { chooseInterfaceLanguage() }
            })
        }
        addView(brand)
        addView(TextView(this@MainActivity).apply {
            text = "${Build.MANUFACTURER} ${Build.MODEL} · ${SocNames.brand()} · ANDROID ${Build.VERSION.RELEASE} · v${appVersion()}".uppercase()
            setTextColor(Cyber.MUTED)
            textSize = 10f
            typeface = Cyber.MONO
            letterSpacing = 0.05f
            setPadding(0, dp(2), 0, dp(10))
        })
        // Neon rule with a "glitch" segment.
        addView(LinearLayout(this@MainActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(View(this@MainActivity).apply { setBackgroundColor(Cyber.YELLOW) },
                LinearLayout.LayoutParams(dp(56), dp(3)))
            addView(View(this@MainActivity).apply { setBackgroundColor(Cyber.CYAN) },
                LinearLayout.LayoutParams(dp(14), dp(3)).apply { leftMargin = dp(4) })
            addView(View(this@MainActivity).apply { setBackgroundColor(Cyber.LINE) },
                LinearLayout.LayoutParams(0, dp(1), 1f).apply { leftMargin = dp(4); topMargin = dp(1) })
        })
    }

    private fun chooseInterfaceLanguage() {
        val languages = GameLanguage.supported
        val autoLabel = "${tr("Automatic", "Автоматически")} · ${GameLanguage.entry(L10n.activeLocale).nativeName}"
        val labels = listOf(autoLabel) + languages.map { it.nativeName }
        val selected = if (L10n.selectedLanguage == GameLanguage.AUTO) 0
        else languages.indexOfFirst { it.tag == L10n.selectedLanguage }.let { if (it < 0) 0 else it + 1 }
        AlertDialog.Builder(this)
            .setTitle(tr("Interface language", "Язык интерфейса"))
            .setSingleChoiceItems(labels.toTypedArray(), selected) { dialog, which ->
                val choice = if (which == 0) GameLanguage.AUTO else languages[which - 1].tag
                L10n.setLanguage(this, choice)
                dialog.dismiss()
                recreate()
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    private fun buildNavBar(): View = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        setBackgroundColor(Cyber.BLACK)
        setPadding(dp(6), 0, dp(6), dp(6))
        TABS.forEachIndexed { i, (glyph, label) ->
            val item = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(0, 0, 0, dp(6))
                addView(View(this@MainActivity), LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(2)))
                addView(TextView(this@MainActivity).apply {
                    text = glyph
                    textSize = 17f
                    gravity = Gravity.CENTER
                    setPadding(0, dp(7), 0, 0)
                })
                addView(TextView(this@MainActivity).apply {
                    text = label
                    textSize = 9f
                    typeface = Cyber.MONO_BOLD
                    letterSpacing = 0.06f
                    gravity = Gravity.CENTER
                    maxLines = 1
                })
                setOnClickListener { selectTab(i) }
            }
            navItems += item
            addView(item, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
    }

    private fun selectTab(index: Int) {
        pages.forEachIndexed { i, v -> v.visibility = if (i == index) View.VISIBLE else View.GONE }
        navItems.forEachIndexed { i, item ->
            val on = i == index
            item.getChildAt(0).setBackgroundColor(if (on) Cyber.YELLOW else 0)
            (item.getChildAt(1) as TextView).setTextColor(if (on) Cyber.YELLOW else Cyber.DIM)
            (item.getChildAt(2) as TextView).setTextColor(if (on) Cyber.YELLOW else Cyber.MUTED)
        }
        prefs().edit().putInt(KEY_UI_TAB, index).apply()
        if (index == TAB_LOGS) loadLatestOrSelectedLog(forceLatest = false)
    }

    private fun pageColumn(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(14), dp(12), dp(14), dp(20))
    }

    // ---------------------------------------------------------------- page: play

    private fun buildPlayPage(): View {
        val col = pageColumn()

        val hero = ui.panel(Cyber.YELLOW)
        hero.addView(ui.header("01", tr("Launch", "Запуск"), "NC-2077 // MACOS ARM64"))
        hero.addView(TextView(this).apply {
            text = "CYBERPUNK 2077"
            setTextColor(Cyber.TEXT)
            textSize = 28f
            typeface = Cyber.SANS_COND
            letterSpacing = 0.04f
            setShadowLayer(0.01f, dp(2).toFloat(), 0f, 0x88FF003C.toInt())
        })
        playStatusBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, dp(4))
        }
        hero.addView(playStatusBox)
        startBlockBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = CutCornerDrawable(0x33FF003C, Cyber.RED, dp(1).toFloat(), dp(10).toFloat())
            setPadding(dp(12), dp(10), dp(12), dp(10))
            visibility = View.GONE
        }
        hero.addView(startBlockBox, ui.full(View(this), 10))
        startButton = ui.primary(tr("Start", "Запустить")) { launchGame() }
        hero.addView(startButton, ui.full(View(this), 12))
        col.addView(hero, ui.panelLp())

        val pic = ui.panel(Cyber.CYAN)
        pic.addView(ui.header("02", tr("Picture", "Картинка"), "RENDER"))
        pic.addView(ui.label(tr("Render resolution", "Разрешение рендера"), top = 0))
        resolutionBtn = ui.ghost(resolutionLabel(), Cyber.YELLOW) { chooseResolutionDialog() }
        pic.addView(resolutionBtn, ui.full(View(this), 0))
        val (wideRow, wideSw) = ui.toggle(
            tr("Widescreen", "Широкий экран"),
            tr("The game renders in the phone screen's proportions instead of 16:9: the picture fills the whole " +
                "width with no black bars (a really wider view, not a stretch). More pixels: at the same height " +
                "the GPU load is higher. Also switchable in the game.",
                "Игра рендерит в пропорциях экрана телефона, а не 16:9: картинка на всю ширину, без чёрных полос " +
                "(настоящий более широкий обзор, не растяжение). Пикселей больше — при той же высоте нагрузка на GPU " +
                "выше. Переключается и в игре."),
            widescreen,
        ) {
            widescreen = it
            resolutionBtn.text = resolutionLabel()
            savePrefs()
            refreshStatus()
        }
        pic.addView(wideRow)
        liveSync += {
            if (wideSw.isChecked != live.widescreen) wideSw.isChecked = live.widescreen
            resolutionBtn.text = resolutionLabel()
        }
        if ("SM8850".equals(Build.SOC_MODEL, ignoreCase = true)) {
            pic.addView(ui.body(
                tr("GPU-bound profile for Snapdragon 8 Elite Gen 5: uses 720p at the phone's full aspect ratio and turns " +
                    "Low latency off. Compared with 1080p wide, this draws about 56% fewer output pixels; " +
                    "image detail is softer, and the FPS gain depends on the scene and temperature. You can change " +
                    "resolution and latency again at any time.",
                    "Профиль для Snapdragon 8 Elite Gen 5 при упоре в GPU: 720p в пропорциях экрана телефона и " +
                    "выключенная низкая задержка. При текущих 1080p на широком экране это примерно на 56% меньше " +
                    "пикселей; детализация будет ниже, а прирост FPS зависит от сцены и температуры. Разрешение и " +
                    "задержку можно изменить в любой момент."),
                Cyber.DIM, 11f,
            ))
            pic.addView(ui.primary(tr("Try SM8850 performance profile · 720p", "Профиль SM8850 · 720p"), Cyber.YELLOW) {
                renderHeight = 720
                live.widescreen = true
                live.lowLatency = false
                savePrefs()
                resolutionBtn.text = resolutionLabel()
                liveSync.forEach { it() }
                refreshStatus()
                Toast.makeText(this, tr("720p performance profile applied", "Профиль 720p применён"), Toast.LENGTH_SHORT).show()
            }, ui.full(View(this), 8))
        }
        val (fpsBox, fpsBar) = ui.slider(tr("FPS limit", "Лимит FPS"), LiveSettings.FPS_SLIDER_OFF, LiveSettings.FPS_LIMIT_MAX,
            LiveSettings.fpsToSlider(live.fpsLimit), { LiveSettings.fpsSliderText(it) },
            onChange = { live.fpsLimit = LiveSettings.fpsFromSlider(it) },
            onDone = { live.save(this); refreshStatus() },
            step = LiveSettings.FPS_STEP,
        )
        pic.addView(fpsBox)
        pic.addView(ui.body(tr("An even game frame pace. With frame generation (GRAPHICS tab), set the limit slightly below what " +
            "the game holds steadily.",
            "Ровный темп кадров игры. С генерацией кадров (вкладка «Графика») ставьте лимит чуть ниже " +
            "того, что игра держит стабильно."), Cyber.DIM, 11f))
        liveSync += {
            syncBar(fpsBar, ui.sliderProgress(LiveSettings.fpsToSlider(live.fpsLimit), LiveSettings.FPS_SLIDER_OFF,
                LiveSettings.FPS_LIMIT_MAX, LiveSettings.FPS_STEP))
        }
        col.addView(pic, ui.panelLp())

        val pso = ui.panel(Cyber.YELLOW)
        pso.addView(ui.header("03", tr("Shaders", "Шейдеры"), "PSO"))
        pso.addView(ui.toggle(
            tr("PSO warm-up at start", "Прогрев PSO при запуске"),
            tr("Recorded PSOs that are still missing are compiled first: fewer hitches in the game.",
                "Сначала докомпилируются недостающие записанные PSO — меньше фризов в игре."),
            psoWarmup,
        ) { psoWarmup = it; savePrefs() }.first)
        pso.addView(ui.row(
            ui.ghost(tr("Compile now", "Скомпилировать сейчас")) { launchGame(psoWarmupOnly = true) },
            ui.ghost(tr("Clear cache", "Очистить кэш"), Cyber.RED) { clearCacheDialog() },
        ))
        col.addView(pso, ui.panelLp())
        return col
    }

    /** Long side / short side of this phone's screen. */
    private fun screenAspect(): Double {
        val b = windowManager.currentWindowMetrics.bounds
        return maxOf(b.width(), b.height()).toDouble() / minOf(b.width(), b.height()).coerceAtLeast(1)
    }

    private fun resolutionLabel(): String {
        val (name, w, h) = GameActivity.resolutionForHeight(renderHeight)
        val aspect = screenAspect()
        return if (widescreen && aspect > 16.0 / 9.0 + 0.01) tr("$name · ${GameActivity.wideWidth(h, aspect)}×$h (wide)", "$name · ${GameActivity.wideWidth(h, aspect)}×$h (широкий)")
        else "$name · $w×$h"
    }

    private fun chooseResolutionDialog() {
        val items = GameActivity.RESOLUTIONS.map { (name, w, h) -> "$name — $w×$h" }.toTypedArray()
        val current = GameActivity.RESOLUTIONS.indexOfFirst { it.third == renderHeight }
        AlertDialog.Builder(this)
            .setTitle(tr("Render resolution", "Разрешение рендера"))
            .setSingleChoiceItems(items, current) { dlg, which ->
                renderHeight = GameActivity.RESOLUTIONS[which].third
                resolutionBtn.text = resolutionLabel()
                savePrefs()
                refreshStatus()
                dlg.dismiss()
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    // ---------------------------------------------------------------- page: graphics

    private fun buildGraphicsPage(): View {
        val col = pageColumn()

        val drv = ui.panel(Cyber.CYAN)
        drv.addView(ui.header("01", tr("Vulkan driver", "Драйвер Vulkan"), "ADRENOTOOLS"))
        driversBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        drv.addView(driversBox)
        drv.addView(ui.primary(tr("+ Install from .zip", "+ Установить из .zip"), Cyber.CYAN) { pickDriverZip() }, ui.full(View(this), 12))
        drv.addView(ui.body(
            tr("adrenotools packages (.zip with meta.json): Mesa Turnip, Qualcomm. If the driver fails to load, " +
                "the game starts on the system driver and the log says why.",
                "Пакеты adrenotools (.zip с meta.json): Mesa Turnip, Qualcomm. Если драйвер не загрузится, игра " +
                "запустится на системном — причина будет в логе."),
            Cyber.DIM, 11f,
        ))
        col.addView(drv, ui.panelLp())

        val turbo = ui.panel(Cyber.RED)
        turbo.addView(ui.header("02", "GPU Turbo", "KGSL"))
        val adreno = File("/dev/kgsl-3d0").exists()
        val (turboSeg, sel) = ui.segmented(LiveSettings.TURBO_LABELS, live.gpuTurbo, Cyber.RED) { i ->
            // Not an Adreno phone: there is no KGSL device to ask (the runtime's request would only log a failure).
            live.gpuTurbo = if (adreno) i else LiveSettings.TURBO_OFF
            if (!adreno) turboSelect(LiveSettings.TURBO_OFF)
            savePrefs()
            refreshStatus()
        }
        turboSelect = sel
        liveSync += { turboSelect(live.gpuTurbo) }
        turbo.addView(turboSeg, ui.full(turboSeg, 8))
        turbo.addView(ui.body(
            tr("Adreno only (KGSL). MAX CLOCK: while the game shows frames the GPU is held at the highest clock that " +
                "heat and the battery still allow; the memory clock keeps adapting and the request ends by itself " +
                "when the game stops. AWAKE: the GPU never powers down and its frequency control is switched off (the " +
                "GPU Turbo of earlier versions). Both add heat, so a hot phone throttles sooner; compare with OFF. " +
                "Also switchable in the game.",
                "Только Adreno (KGSL). МАКС. ЧАСТОТА: пока игра показывает кадры, GPU держит самую высокую частоту, " +
                "какую ещё позволяют нагрев и батарея; частота памяти подстраивается как обычно, запрос снимается " +
                "сам, когда игра останавливается. НЕ СПАТЬ: GPU не выключается, управление его частотой отключено " +
                "(GPU Turbo прежних версий). Оба режима греют сильнее, и горячий телефон раньше сбросит частоты; " +
                "сравнивайте с ВЫКЛ. Переключается и в игре."),
            Cyber.DIM, 11f,
        ))
        if (!adreno) {
            turbo.addView(ui.body(tr("Not available: this phone's GPU is not an Adreno.",
                "Недоступно: GPU этого телефона — не Adreno."), Cyber.DIM, 11f))
        }
        col.addView(turbo, ui.panelLp())

        col.addView(buildFrameGenPanel(), ui.panelLp())

        // The engine's graphics switches moved into the game itself (gear -> "ГРАФИКА ИГРЫ": presets per group,
        // applied while the game runs). The user.ini editor and the Potato preset of earlier builds are gone; a
        // user.ini they left behind is still applied at every start, so it is shown here until it is removed.
        val gfx = ui.panel(Cyber.CYAN)
        gfx.addView(ui.header("04", tr("Game graphics", "Графика игры"), tr("IN GAME", "В ИГРЕ")))
        gfx.addView(ui.body(
            tr("Shadows, fog, reflections, lighting, anti-aliasing and effects are switched right in the game: " +
                "gear → GRAPHICS. Each group has presets from OFF to ULTRA; they change on the fly and the choice " +
                "is remembered.",
                "Тени, туман, отражения, освещение, сглаживание и эффекты переключаются прямо в игре: шестерёнка → " +
                "«ГРАФИКА ИГРЫ». У каждой группы пресеты от ВЫКЛ до УЛЬТРА, меняются на лету, выбор запоминается."),
            Cyber.MUTED, 11.5f,
        ))
        // The game's MetalFX upscaler: which implementation runs it (0.1.237); also in the in-game panel.
        gfx.addView(ui.label(tr("MetalFX upscaler (game)", "Апскейлер MetalFX (игры)"), top = 8))
        val (mfxSeg, setMfx) = ui.segmented(LiveSettings.MTLFX_LABELS, live.mtlfxUpscaler, Cyber.CYAN) { i ->
            live.mtlfxUpscaler = i
            live.save(this)
        }
        liveSync += { setMfx(live.mtlfxUpscaler) }
        gfx.addView(mfxSeg, ui.full(mfxSeg, 8))
        gfx.addView(ui.body(
            tr("When MetalFX is the upscaler chosen in the game's graphics menu. OURS: the port's temporal upscaler " +
                "with sharpening. SGSR 2: Snapdragon Game Super Resolution 2 (Qualcomm), built for phone GPUs, no " +
                "sharpening. Also switchable in the game.",
                "Когда в графическом меню игры выбран апскейлер MetalFX. НАШ — временной апскейлер порта с резкостью. " +
                "SGSR 2 — Snapdragon Game Super Resolution 2 (Qualcomm), сделан для GPU телефонов, без резкости. " +
                "Переключается и в игре."),
            Cyber.DIM, 11f,
        ))
        val oldIni = File(dataDir(), "config_overrides/user.ini")
        if (oldIni.exists()) {
            val note = ui.body(tr("A user.ini from an old version was found: it is applied at every start and may conflict with the " +
                "presets.",
                "Найден user.ini от старой версии: он применяется при каждом запуске и может " +
                "спорить с пресетами."), Cyber.RED, 11.5f)
            gfx.addView(note)
            var del: View? = null
            del = ui.ghost(tr("Delete the old user.ini", "Удалить старый user.ini"), Cyber.RED) {
                oldIni.delete()
                note.text = tr("The old user.ini was deleted.", "Старый user.ini удалён.")
                note.setTextColor(Cyber.MUTED)
                del?.visibility = View.GONE
            }
            gfx.addView(del, ui.full(View(this), 8))
        }
        addGpuFaultNote(gfx)
        col.addView(gfx, ui.panelLp())

        // Low latency and ADPF: launcher settings since 0.1.198 (the markers cyport_no_low_latency / cyport_adpf
        // are gone), also in the in-game panel, applied while the game runs.
        val pace = ui.panel(Cyber.YELLOW)
        pace.addView(ui.header("05", tr("Latency and power", "Задержка и энергия"), "LATENCY / ADPF"))
        val (latRow, latSw) = ui.toggle(
            tr("Low latency", "Низкая задержка (Low latency)"),
            tr("Without frame generation, the next frame starts only when the GPU is ready to take it: faster " +
                "response, but ~6 fps less when GPU-bound. Also switchable in the game.",
                "Без генерации кадров следующий кадр начинается, только когда GPU готов его взять: отклик быстрее, но " +
                "при упоре в GPU ~6 fps меньше. Переключается и в игре."),
            live.lowLatency,
        ) { live.lowLatency = it; live.save(this) }
        liveSync += { if (latSw.isChecked != live.lowLatency) latSw.isChecked = live.lowLatency }
        pace.addView(latRow)
        pace.addView(ui.label(tr("ADPF (Android performance hints)", "ADPF (подсказки нагрузки Android)"), top = 6))
        val (adpfSeg, setAdpf) = ui.segmented(LiveSettings.ADPF_LABELS, live.adpf, Cyber.CYAN) { i ->
            live.adpf = i
            live.save(this)
        }
        liveSync += { setAdpf(live.adpf) }
        pace.addView(adpfSeg, ui.full(adpfSeg, 8))
        pace.addView(ui.body(
            tr("Android learns how much of the frame time the CPU needs and can lower core clocks while the CPU " +
                "keeps up with the GPU: less heat. ECO also asks Android to save power (Android 15+). On by " +
                "default. Also switchable in the game.",
                "Android узнаёт, сколько времени кадра нужно CPU, и может снижать частоты ядер, пока CPU успевает за " +
                "GPU: меньше нагрев. «Эконом» — ещё и просьба беречь энергию (Android 15+). По умолчанию включено. " +
                "Переключается и в игре."),
            Cyber.DIM, 11f,
        ))
        col.addView(pace, ui.panelLp())
        return col
    }

    /**
     * shader_cache/v<N>/gpu_faults.txt: one "<tag> e<epoch> d=<driver> <context>" line per GPU fault the runtime blamed
     * on a shader. With two lines for one driver (runtime kGpuFaultStrikes) the shader runs there as an empty stub
     * and the picture is incomplete: in 0.1.176-0.1.189 the volumetric fog (cs:9e8b) was such a stub on Turnip for
     * hours unnoticed. The list is shown here with a reset. Lines of an older retry epoch still show until the next
     * game start drops them.
     */
    private fun addGpuFaultNote(panel: LinearLayout) {
        val files = shaderCacheDir().listFiles { f -> f.isDirectory && f.name.matches(Regex("v\\d+")) }
            ?.map { File(it, "gpu_faults.txt") }?.filter { it.isFile } ?: emptyList()
        val counts = LinkedHashMap<String, Int>()
        for (f in files) {
            val lines = try { f.readLines() } catch (_: Exception) { emptyList() }
            for (line in lines) {
                val parts = line.trim().split(' ')
                val tag = parts.firstOrNull() ?: continue
                if (tag.length != 15 || tag[2] != ':') continue
                val drv = parts.firstOrNull { it.startsWith("d=") }?.substring(2) ?: tr("driver not recorded", "драйвер не записан")
                val key = "$tag ($drv)"
                counts[key] = (counts[key] ?: 0) + 1
            }
        }
        if (counts.isEmpty()) return
        val stubs = counts.count { it.value >= 2 }
        val list = counts.entries.joinToString("\n") { (k, n) ->
            tr("  $k: $n faults — ", "  $k: сбоев $n — ") +
                if (n >= 2) tr("DISABLED (stub)", "ОТКЛЮЧЁН (заглушка)") else tr("works, under suspicion", "работает, под подозрением")
        }
        val note = ui.body(
            (if (stubs > 0) tr("Shaders disabled after GPU faults: the in-game picture is incomplete (for example, cs:9e8b is " +
                "the volumetric fog). ",
                "Шейдеры, отключённые после сбоев GPU: картинка в игре неполная (например, cs:9e8b — " +
                "объёмный туман). ") else tr("Shaders suspected in GPU faults. ", "Шейдеры, на которые падало подозрение при сбоях GPU. ")) +
                tr("A reset brings them back; if a shader really crashes the GPU, it is disabled again after two " +
                    "faults.\n$list",
                    "Сброс вернёт их; если шейдер действительно роняет GPU, после двух сбоев он отключится снова.\n$list"),
            if (stubs > 0) Cyber.RED else Cyber.MUTED, 11.5f,
        )
        panel.addView(note)
        var del: View? = null
        del = ui.ghost(tr("Reset the GPU fault list", "Сбросить список сбоев GPU"), Cyber.RED) {
            val ok = files.all { !it.exists() || it.delete() }
            note.text = if (ok) tr("GPU fault list reset: all shaders run for real from the next start.",
                "Список сбоев GPU сброшен: все шейдеры работают по-настоящему со следующего запуска.")
            else tr("Could not delete the GPU fault list (is the game running?).",
                "Не удалось удалить список сбоев GPU (игра запущена?).")
            note.setTextColor(Cyber.MUTED)
            if (ok) del?.visibility = View.GONE
        }
        panel.addView(del, ui.full(View(this), 8))
    }

    // ---- frame generation (LSFG) ----

    /** The player's own Lossless.dll, copied into the app's data (never part of the APK). */
    private fun lsfgDll(): File = File(dataDir(), "lsfg/Lossless.dll")

    private fun buildFrameGenPanel(): View {
        val fg = ui.panel(Cyber.YELLOW)
        fg.addView(ui.header("03", tr("Frame generation", "Генерация кадров"), "LSFG"))
        fg.addView(ui.body(
            tr("Frames inserted between the game's frames by LSFG (Lossless Scaling 3.1). Its shaders come from your " +
                "own Lossless.dll (in the folder of the Lossless Scaling program installed through Steam), which is " +
                "not part of the app: without it there is no frame generation.",
                "Вставные кадры между кадрами игры — LSFG (Lossless Scaling 3.1). Шейдеры берутся из вашего файла " +
                "Lossless.dll (папка установленной в Steam программы Lossless Scaling), в приложение он не входит: " +
                "без него генерации кадров нет."),
            Cyber.MUTED, 11.5f,
        ))
        lsfgStatusText = TextView(this).apply {
            textSize = 11f
            typeface = Cyber.MONO
            setPadding(0, dp(8), 0, 0)
        }
        fg.addView(lsfgStatusText)
        fg.addView(ui.row(
            ui.ghost(tr("Choose Lossless.dll", "Выбрать Lossless.dll"), Cyber.CYAN) {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }, REQ_PICK_LSFG)
            },
            ui.ghost(tr("Delete", "Удалить"), Cyber.RED) {
                File(dataDir(), "lsfg").deleteRecursively()
                refreshLsfg()
                refreshStatus()
            },
        ))
        fg.addView(ui.label(tr("Frame multiplier", "Множитель кадров")))
        val (mult, setMult) = ui.segmented(LiveSettings.FRAME_GEN_LABELS,
            LiveSettings.FRAME_GEN_VALUES.indexOf(live.frameGen).coerceAtLeast(0)) { i ->
            live.frameGen = LiveSettings.FRAME_GEN_VALUES[i]
            savePrefs()
            refreshStatus()
        }
        fg.addView(mult)
        fg.addView(ui.label(tr("Motion field resolution (Flow Scale, LSFG only)", "Разрешение поля движения (Flow Scale, только LSFG)")))
        val (flow, setFlow) = ui.segmented(LiveSettings.FG_FLOW_VALUES.map { "$it %" },
            LiveSettings.FG_FLOW_VALUES.indexOf(live.fgFlow).coerceAtLeast(0)) { i ->
            live.fgFlow = LiveSettings.FG_FLOW_VALUES[i]
            savePrefs()
        }
        fg.addView(flow)
        fg.addView(ui.label(tr("Mode", "Режим")))
        val (perf, setPerf) = ui.segmented(listOf("PERFORMANCE", "QUALITY"), if (live.fgPerformance) 0 else 1) { i ->
            live.fgPerformance = i == 0
            savePrefs()
        }
        fg.addView(perf)
        liveSync += {
            setMult(LiveSettings.FRAME_GEN_VALUES.indexOf(live.frameGen).coerceAtLeast(0))
            setFlow(LiveSettings.FG_FLOW_VALUES.indexOf(live.fgFlow).coerceAtLeast(0))
            setPerf(if (live.fgPerformance) 0 else 1)
        }
        fg.addView(ui.body(tr("Smoother picture, but the response comes one game frame later, and generation takes GPU time. " +
            "The first LSFG start with a new DLL translates the shaders (a few seconds, in the background). Mode: " +
            "LSFG's performance / quality network. All of this can also be switched in the game.",
            "Плавнее картинка, но отклик позже на кадр игры и генерация занимает время GPU. Первый запуск " +
            "LSFG с новым DLL транслирует шейдеры (несколько секунд, в фоне). Режим: сеть LSFG производительность / " +
            "качество. Всё это переключается и в игре."),
            Cyber.DIM, 11f))

        // The game's own frame generation (its "MetalFX" setting): which generator makes the frame (0.1.201).
        fg.addView(ui.label(tr("Game frame generation (MetalFX): generator", "Генерация кадров игры (MetalFX): генератор"), top = 10))
        val (gfgSeg, setGfg) = ui.segmented(LiveSettings.GAME_FG_LABELS, LiveSettings.gameFgIndex(live.gameFgEngine),
            Cyber.CYAN) { i ->
            live.gameFgEngine = LiveSettings.GAME_FG_CHOICES[i]
            live.save(this)
        }
        fg.addView(gfgSeg, ui.full(gfgSeg, 8))
        liveSync += { setGfg(LiveSettings.gameFgIndex(live.gameFgEngine)) }
        fg.addView(ui.body(tr("Works when Graphics → Frame Generation → MetalFX is chosen in the game. The frame is built " +
            "without the interface, between two real ones, and shown before the new one (as MetalFX does); the " +
            "game draws the interface over it itself. METALFX: as the game intends, from the game's motion " +
            "vectors (with the MetalFX upscaler) and depth, from the camera without them. CAMERA: from camera " +
            "motion only (moving objects stand still). LSFG: on the frame without the interface (needs " +
            "Lossless.dll); the multiplier above can stay off. Also switchable in the game.",
            "Работает, когда в игре выбрано Графика → Генерация кадров → MetalFX. Кадр строится без " +
            "интерфейса — между двумя настоящими, показывается перед новым (как в MetalFX); интерфейс игра рисует " +
            "поверх сама. METALFX: как задумано в игре — по векторам движения игры (при апскейлере MetalFX) и " +
            "глубине, без них по камере. КАМЕРА: только по движению камеры (движущиеся объекты стоят). LSFG: на " +
            "кадре без интерфейса (нужен Lossless.dll); множитель выше можно оставить выключенным. Переключается и в " +
            "игре."), Cyber.DIM, 11f))

        // The game's FSR 3 frame generation: always in the game's Frame Generation menu since 0.1.243 (0.1.238-0.1.242
        // behind a launcher test switch). It needs AMD FSR 3 in Resolution Scaling (the game's own upscaler, which
        // gives the generator its sizes; always listed and the first-run default since 0.1.241).
        fg.addView(ui.label(tr("Game frame generation (FSR 3)", "Генерация кадров игры (FSR 3)"), top = 10))
        fg.addView(ui.body(tr("In the game: Graphics → Resolution Scaling = AMD FSR 3, then Frame Generation = FSR 3. " +
            "With MetalFX or FSR 2 scaling the generator has no frame size and its extra frames are copies. The game " +
            "paces the two frames itself. While any frame generation runs, the screen is asked for its fastest " +
            "refresh rate if the system allows it.",
            "В игре: Графика → Масштабирование = AMD FSR 3, затем Генерация кадров = FSR 3. С MetalFX или FSR 2 " +
            "у генератора нет размера кадра, и добавленные кадры будут копиями. Кадры по времени расставляет сама " +
            "игра. Пока работает любая генерация кадров, у экрана запрашивается максимальная частота, если система " +
            "её разрешает."), Cyber.DIM, 11f))
        return fg
    }

    private fun refreshLsfg() {
        if (!::lsfgStatusText.isInitialized) return
        val f = lsfgDll()
        if (f.exists()) {
            lsfgStatusText.text = tr("Lossless.dll: ${f.length() / 1024} KiB, installed", "Lossless.dll: ${f.length() / 1024} KiB, установлен")
            lsfgStatusText.setTextColor(Cyber.GREEN)
        } else {
            lsfgStatusText.text = tr("Lossless.dll not chosen: frame generation (LSFG) is unavailable",
                "Lossless.dll не выбран — генерация кадров (LSFG) недоступна")
            lsfgStatusText.setTextColor(Cyber.YELLOW)
        }
    }

    /** Copies the picked file into the app's data after checking that it is a Windows DLL. */
    private fun installLsfgDll(uri: Uri) {
        val name = displayName(uri)
        Thread {
            val result = runCatching {
                val dir = File(dataDir(), "lsfg").apply { mkdirs() }
                val tmp = File(dir, "Lossless.dll.tmp")
                contentResolver.openInputStream(uri)?.use { input -> tmp.outputStream().use { input.copyTo(it) } }
                    ?: error(tr("the file cannot be opened", "файл не открывается"))
                val head = ByteArray(2)
                tmp.inputStream().use { it.read(head) }
                if (tmp.length() < 64 * 1024 || head[0] != 'M'.code.toByte() || head[1] != 'Z'.code.toByte()) {
                    tmp.delete()
                    error(tr("this is not Lossless.dll (no MZ header, or the file is too small)",
                        "это не Lossless.dll (нет заголовка MZ или файл слишком мал)"))
                }
                val target = lsfgDll()
                target.delete()
                // The translated shaders belong to the previous file.
                File(dir, "shaders.cache").delete()
                if (!tmp.renameTo(target)) error(tr("could not save the file", "не удалось сохранить файл"))
                target.length()
            }
            runOnUiThread {
                result.onSuccess { size ->
                    Toast.makeText(this, tr("$name installed (${size / 1024} KiB)", "$name установлен (${size / 1024} KiB)"), Toast.LENGTH_LONG).show()
                }.onFailure { e ->
                    AlertDialog.Builder(this).setTitle("Lossless.dll").setMessage("$name: ${e.message}")
                        .setPositiveButton("OK", null).show()
                }
                refreshLsfg()
                refreshStatus()
            }
        }.start()
    }

    // ---- drivers ----

    private fun refreshDrivers() {
        val drivers = DriverStore.list(this)
        if (driverId.isNotEmpty() && drivers.none { it.id == driverId }) {
            driverId = DriverStore.SYSTEM_ID
            savePrefs()
        }
        driversBox.removeAllViews()
        driversBox.addView(driverRow(null))
        drivers.forEach { driversBox.addView(driverRow(it)) }
        refreshStatus()
    }

    private fun driverRow(d: DriverStore.Driver?): View {
        val id = d?.id ?: DriverStore.SYSTEM_ID
        val on = id == driverId
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = CutCornerDrawable(
                if (on) 0x1AFCEE0A else 0x00000000,
                if (on) Cyber.YELLOW else Cyber.LINE,
                dp(1).toFloat(), dp(10).toFloat(),
            )
            setPadding(dp(12), dp(10), dp(8), dp(10))
            setOnClickListener { chooseDriver(d) }
        }
        row.addView(TextView(this).apply {
            text = if (on) "◉" else "○"
            setTextColor(if (on) Cyber.YELLOW else Cyber.DIM)
            textSize = 18f
            setPadding(0, 0, dp(10), 0)
        })
        val texts = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        texts.addView(TextView(this).apply {
            text = d?.name ?: tr("System driver", "Системный драйвер")
            setTextColor(if (on) Cyber.YELLOW else Cyber.TEXT)
            textSize = 14f
            typeface = Cyber.SANS_MED
        })
        val meta = if (d == null) {
            "VENDOR HAL · /vendor/lib64/hw"
        } else {
            listOf(d.vendor, d.driverVersion, "${d.sizeBytes / (1024 * 1024)} MiB", d.libraryName)
                .filter { it.isNotBlank() }.joinToString(" · ")
        }
        texts.addView(TextView(this).apply {
            text = meta.uppercase()
            setTextColor(Cyber.MUTED)
            textSize = 9.5f
            typeface = Cyber.MONO
            setPadding(0, dp(2), 0, 0)
        })
        if (d != null && d.description.isNotBlank() && d.description != d.name) {
            texts.addView(TextView(this).apply {
                text = d.description
                setTextColor(Cyber.DIM)
                textSize = 11f
                maxLines = 2
                setPadding(0, dp(3), 0, 0)
            })
        }
        if (d != null && d.minApi > Build.VERSION.SDK_INT) {
            texts.addView(TextView(this).apply {
                text = tr("NEEDS ANDROID API ${d.minApi}+", "ТРЕБУЕТ ANDROID API ${d.minApi}+")
                setTextColor(Cyber.RED)
                textSize = 9.5f
                typeface = Cyber.MONO_BOLD
            })
        }
        row.addView(texts, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        if (d != null) {
            row.addView(TextView(this).apply {
                text = "✕"
                setTextColor(Cyber.RED)
                textSize = 16f
                gravity = Gravity.CENTER
                setPadding(dp(12), dp(6), dp(6), dp(6))
                setOnClickListener { confirmDeleteDriver(d) }
            })
        }
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(4), 0, dp(4))
            addView(row)
        }
    }

    private fun chooseDriver(d: DriverStore.Driver?) {
        driverId = d?.id ?: DriverStore.SYSTEM_ID
        savePrefs()
        refreshDrivers()
        if (d != null && d.minApi > Build.VERSION.SDK_INT) {
            Toast.makeText(this, tr("The driver needs API ${d.minApi}+, this device has ${Build.VERSION.SDK_INT}",
                "Драйвер рассчитан на API ${d.minApi}+, у вас ${Build.VERSION.SDK_INT}"), Toast.LENGTH_LONG).show()
        }
    }

    private fun confirmDeleteDriver(d: DriverStore.Driver) {
        AlertDialog.Builder(this)
            .setTitle(tr("Delete the driver?", "Удалить драйвер?"))
            .setMessage(tr("${d.name}\n${d.dir.absolutePath}\n\nThe driver's files will be deleted from the app's storage.",
                "${d.name}\n${d.dir.absolutePath}\n\nФайлы драйвера будут удалены из памяти приложения."))
            .setPositiveButton(tr("Delete", "Удалить")) { _, _ ->
                if (!DriverStore.delete(this, d.id)) Toast.makeText(this, tr("Could not delete", "Не удалось удалить"), Toast.LENGTH_SHORT).show()
                if (driverId == d.id) driverId = DriverStore.SYSTEM_ID
                savePrefs()
                refreshDrivers()
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    private fun pickDriverZip() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream"))
        }
        startActivityForResult(intent, REQ_PICK_DRIVER)
    }

    private fun displayName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0)?.let { return it }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "file"
    }

    private fun installDriver(uri: Uri) {
        val name = displayName(uri)
        val progress = AlertDialog.Builder(this)
            .setTitle(tr("Installing the driver", "Установка драйвера"))
            .setMessage(tr("Unpacking $name…", "Распаковка $name…"))
            .setCancelable(false)
            .show()
        Thread {
            val result = runCatching { DriverStore.install(this, uri, name) }
            runOnUiThread {
                progress.dismiss()
                result.onSuccess { d ->
                    driverId = d.id
                    savePrefs()
                    refreshDrivers()
                    Toast.makeText(this, tr("Installed and selected: ${d.name}", "Установлен и выбран: ${d.name}"), Toast.LENGTH_LONG).show()
                }.onFailure { e ->
                    AlertDialog.Builder(this)
                        .setTitle(tr("Could not install", "Не удалось установить"))
                        .setMessage("$name\n\n${e.message ?: e.javaClass.simpleName}")
                        .setPositiveButton("OK", null)
                        .show()
                }
            }
        }.start()
    }

    // ---------------------------------------------------------------- page: system

    private fun buildSystemPage(): View {
        val col = pageColumn()
        val p = prefs()

        val access = ui.panel(Cyber.RED)
        access.addView(ui.header("01", tr("File access", "Доступ к файлам"), "STORAGE"))
        permStatusText = ui.body("", Cyber.TEXT, 12.5f)
        access.addView(permStatusText)
        permButton = ui.ghost(tr("Grant all-files access", "Выдать доступ ко всем файлам"), Cyber.YELLOW) {
            startActivityForResult(
                Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")),
                REQ_MANAGE_STORAGE,
            )
        }
        access.addView(permButton, ui.full(View(this), 10))
        col.addView(access, ui.panelLp())

        val game = ui.panel(Cyber.YELLOW)
        game.addView(ui.header("02", tr("Files", "Файлы"), "PATHS"))
        game.addView(ui.label(tr("Game folder (contains Cyberpunk2077.app)", "Папка игры (содержит Cyberpunk2077.app)"), top = 0))
        pathEdit = ui.input(p.getString(LogStorage.KEY_GAME_ROOT, LogStorage.DEFAULT_GAME_ROOT) ?: "")
        game.addView(pathEdit)
        game.addView(ui.row(
            ui.ghost(tr("Choose folder", "Выбрать папку")) { startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), REQ_PICK_TREE) },
            ui.ghost(tr("Check", "Проверить"), Cyber.YELLOW) {
                // Every game file, with the list of what is missing.
                savePrefs()
                refreshStatus()
                checkGameFiles(force = true) { showFilesReport(it) }
            },
        ))
        gameStatusText = TextView(this).apply {
            textSize = 11f
            typeface = Cyber.MONO
            setPadding(0, dp(10), 0, 0)
        }
        game.addView(gameStatusText)
        game.addView(ui.body(tr("Logs are written to the game folder, subfolder logs.",
            "Логи пишутся в папку игры, подпапка logs."), Cyber.MUTED, 11f))
        col.addView(game, ui.panelLp())

        val language = ui.panel(Cyber.CYAN)
        language.addView(ui.header("03", tr("Game language", "Язык игры"), "LOCALIZATION"))
        language.addView(ui.label(tr("Game text and subtitles; applies on next launch", "Текст и субтитры игры; применится при следующем запуске"), top = 0))
        lateinit var gameLanguageButton: Button
        gameLanguageButton = ui.ghost(gameLanguageLabel(), Cyber.CYAN) {
            chooseGameLanguage(gameLanguageButton)
        }
        language.addView(gameLanguageButton, ui.full(View(this), 0))
        language.addView(ui.body(
            tr("Automatic follows the phone language when the game has that text pack; otherwise it uses English. " +
                "Choosing a language changes OnScreen and Subtitles at launch and keeps the current voice-over.",
                "Автоматический режим следует языку телефона, если в игре есть текстовый пакет; иначе используется английский. " +
                "Выбор меняет OnScreen и Subtitles при запуске, текущая озвучка сохраняется."),
            Cyber.DIM, 11f,
        ))
        col.addView(language, ui.panelLp())

        val ingame = ui.panel(Cyber.CYAN)
        ingame.addView(ui.header("04", tr("In game", "В игре"), "HUD / PAD"))
        ingame.addView(ui.label(tr("HUD over the game", "HUD поверх игры"), top = 0))
        val (hud, setHud) = ui.segmented(LiveSettings.HUD_LABELS, live.hudMode) { i ->
            live.hudMode = i
            live.save(this)
        }
        ingame.addView(hud)
        ingame.addView(ui.body(tr("FPS (default): one line; FULL: also temperatures (coloured by heat) and CPU / GPU / RAM load; " +
                "+ LOG: the last lines of the log.",
                "FPS (по умолчанию) — одна строка; Полный — ещё температуры (цвет по нагреву) и нагрузка CPU / GPU / " +
                "ОЗУ; + Лог — последние строки лога."),
            Cyber.DIM, 11f))
        ingame.addView(ui.divider())
        val (padRow, padSw) = ui.toggle(tr("Touch controls", "Сенсорное управление"),
            tr("On-screen gamepad. A USB / Bluetooth controller is picked up automatically and hides the " +
                "on-screen one.",
                "Экранный геймпад. Контроллер по USB / Bluetooth подхватывается сам и скрывает экранный."),
            live.padEnabled) { live.padEnabled = it; live.save(this) }
        ingame.addView(padRow)
        ingame.addView(ui.label(tr("Control scheme", "Схема управления"), top = 4))
        val (schemeSeg, setScheme) = ui.segmented(LiveSettings.SCHEME_LABELS, live.controlScheme) { i ->
            live.controlScheme = i
            live.save(this)
        }
        ingame.addView(schemeSeg)
        ingame.addView(ui.body(tr("GAMEPAD: a virtual Xbox controller. TOUCH: touches act as the game's mouse and keyboard " +
            "(stick = WASD, a free swipe = look, buttons = keys; in menus a tap clicks, two fingers scroll). The buttons " +
            "follow the game's default PC key bindings. Move and resize the buttons of either scheme in the game: gear → " +
            "Edit layout.",
            "ГЕЙМПАД — виртуальный контроллер Xbox. КАСАНИЯ — касания работают как мышь и клавиатура игры (стик = WASD, " +
            "свободный свайп = обзор, кнопки = клавиши; в меню касание = щелчок, два пальца = прокрутка). Кнопки " +
            "соответствуют стандартным клавишам ПК-версии. Положение и размер кнопок обеих схем меняются в игре: " +
            "шестерёнка → «Изменить раскладку»."), Cyber.DIM, 11f))
        val (sens, sensBar) = ui.slider(tr("Look sensitivity (touch)", "Чувствительность обзора (касания)"),
            LiveSettings.LOOK_SENS_MIN, LiveSettings.LOOK_SENS_MAX, live.lookSens, { "$it %" },
            onChange = { live.lookSens = it },
            onDone = { live.save(this) },
            step = 10,
        )
        ingame.addView(sens)
        ingame.addView(ui.row(
            ui.ghost(tr("Reset gamepad layout", "Сбросить раскладку геймпада"), Cyber.RED) {
                resetControlLayout(ControlLayout.SCHEME_PAD)
            },
            ui.ghost(tr("Reset touch layout", "Сбросить раскладку касаний"), Cyber.RED) {
                resetControlLayout(ControlLayout.SCHEME_TOUCH)
            },
        ))
        ingame.addView(ui.label(tr("Auto-hide when not touched", "Автоскрытие без касаний"), top = 4))
        val (hide, setHide) = ui.segmented(LiveSettings.AUTO_HIDE_LABELS,
            LiveSettings.AUTO_HIDE_SECONDS.indexOf(live.padAutoHideSec).coerceAtLeast(0)) { i ->
            live.padAutoHideSec = LiveSettings.AUTO_HIDE_SECONDS[i]
            live.save(this)
        }
        ingame.addView(hide)
        val (opacity, opacityBar) = ui.slider(tr("Opacity", "Непрозрачность"), 20, 100, live.padOpacity, { "$it %" },
            onChange = { live.padOpacity = it },
            onDone = { live.save(this) },
            step = 5,
        )
        ingame.addView(opacity)
        ingame.addView(ui.body(tr("Hidden buttons keep working: the first touch both presses them and brings them back. The gear at " +
            "the bottom centre opens the settings right in the game.",
            "Скрытые кнопки продолжают работать: первое касание и нажимает, и возвращает их на экран. " +
            "Шестерёнка внизу по центру открывает настройки прямо в игре."), Cyber.DIM, 11f))
        liveSync += {
            setHud(live.hudMode)
            if (padSw.isChecked != live.padEnabled) padSw.isChecked = live.padEnabled
            setScheme(live.controlScheme)
            syncBar(sensBar, ui.sliderProgress(live.lookSens, LiveSettings.LOOK_SENS_MIN, LiveSettings.LOOK_SENS_MAX, 10))
            setHide(LiveSettings.AUTO_HIDE_SECONDS.indexOf(live.padAutoHideSec).coerceAtLeast(0))
            syncBar(opacityBar, ui.sliderProgress(live.padOpacity, 20, 100, 5))
        }
        col.addView(ingame, ui.panelLp())

        val ram = ui.panel(Cyber.RED)
        ram.addView(ui.header("05", tr("Memory for the game", "Память для игры"), "RAM"))
        val (ramSeg, _) = ui.segmented(GAME_RAM_LABELS, GAME_RAM_OPTIONS_MB.indexOf(gameRamMb).coerceAtLeast(0)) { i ->
            gameRamMb = GAME_RAM_OPTIONS_MB[i]
            savePrefs()
            refreshStatus()
        }
        ram.addView(ramSeg)
        ram.addView(ui.body(
            tr("How much memory the game may use. Below 10 GB the game turns on its low-memory mode (shorter " +
                "resource cache, less vegetation, fewer people and cars). On top of that the texture detail is " +
                "capped: 8 GB at most Medium, 6 GB at most Low, 4 GB one step below Low (each step needs about 4 " +
                "times less memory for large textures; the in-game menu keeps showing your choice), and the ray " +
                "tracing BLAS cache gets 700 / 525 / 350 MiB. Render targets, geometry and the game's CPU memory " +
                "do not depend on it. AUTO: the phone's own RAM (below 10 GB the limits of the nearest value " +
                "apply). Applies when the game starts.",
                "Сколько памяти может занимать игра. Меньше 10 ГБ — игра включает свой режим нехватки памяти " +
                "(короче кэш ресурсов, реже растительность, толпа и машины). Сверх этого ограничивается " +
                "детализация текстур: 8 ГБ — не выше «Среднего», 6 ГБ — не выше «Низкого», 4 ГБ — ещё на ступень " +
                "ниже «Низкого» (каждая ступень — примерно в 4 раза меньше памяти на крупные текстуры; меню игры " +
                "по-прежнему показывает ваш выбор), а кэш BLAS трассировки лучей получает 700 / 525 / 350 МиБ. " +
                "Рендер-таргеты, геометрия и память игры на CPU от настройки не зависят. АВТО — память телефона " +
                "(меньше 10 ГБ — ограничения ближайшего значения). Применяется при запуске игры."),
            Cyber.DIM, 11f,
        ))
        col.addView(ram, ui.panelLp())

        val cpu = ui.panel(Cyber.YELLOW)
        cpu.addView(ui.header("06", tr("CPU cores", "Ядра CPU"), "AFFINITY"))
        val cpuStatus = ui.body("", Cyber.TEXT, 12f)
        fun cpuText() { cpuStatus.text = tr("Cores available to the game: ${live.cpuSummary()}", "Игре доступны ядра: ${live.cpuSummary()}") }
        cpuText()
        cpu.addView(cpuStatus)
        val (grid, repaintCores) = ui.chips(LiveSettings.coreLabels(), 4, isOn = { live.coreEnabled(it) }) { i ->
            if (live.toggleCore(i)) { live.save(this); cpuText() }
            else Toast.makeText(this, tr("At least one core must stay on", "Должно остаться хотя бы одно ядро"), Toast.LENGTH_SHORT).show()
        }
        cpu.addView(grid, ui.full(View(this), 8))
        cpu.addView(ui.ghost(tr("All cores", "Все ядра"), Cyber.CYAN) {
            live.cpuMask = 0L
            live.save(this)
            cpuText()
            repaintCores()
        }, ui.full(View(this), 8))
        cpu.addView(ui.body(tr("All by default. The game does not use disabled cores (none of its threads). The clock shown is " +
            "the core's maximum. Also changeable in the game.",
            "По умолчанию — все. Отключённые ядра игра не использует (все её потоки). Частота — " +
            "максимум ядра. Меняется и в игре."), Cyber.DIM, 11f))
        liveSync += { cpuText(); repaintCores() }
        col.addView(cpu, ui.panelLp())

        val about = ui.panel(Cyber.DIM)
        about.addView(ui.header("07", tr("About", "О программе"), "BUILD"))
        about.addView(ui.stat(tr("Version", "Версия"), appVersion(), Cyber.TEXT))
        about.addView(ui.stat(tr("Package", "Пакет"), packageName, Cyber.TEXT))
        about.addView(ui.stat(tr("Device", "Устройство"), "${Build.MANUFACTURER} ${Build.MODEL}", Cyber.TEXT))
        about.addView(ui.stat("Android", "${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})", Cyber.TEXT))
        about.addView(ui.stat("SoC", SocNames.display(), Cyber.TEXT))
        about.addView(ui.stat("CPU", LiveSettings.coreClassesText(), Cyber.TEXT))
        if (DEVICE_RAM_MB > 0) {
            about.addView(ui.stat("RAM", String.format(Locale.US, tr("%.1f GB", "%.1f ГБ"), DEVICE_RAM_MB / 1024.0), Cyber.TEXT))
        }
        col.addView(about, ui.panelLp())
        return col
    }

    private fun gameLanguageLabel(): String {
        val effective = GameLanguage.resolve(gameLanguage, File(pathEdit.text.toString().trim()))
        val native = GameLanguage.entry(effective).nativeName
        return if (gameLanguage == GameLanguage.AUTO) "${tr("Automatic", "Автоматически")} · $native"
        else native
    }

    private fun chooseGameLanguage(button: Button) {
        val languages = GameLanguage.supported
        val gameRoot = File(pathEdit.text.toString().trim())
        val available = GameLanguage.availableTextLocales(gameRoot)
        val automatic = "${tr("Automatic", "Автоматически")} · ${GameLanguage.entry(GameLanguage.resolve(GameLanguage.AUTO, gameRoot)).nativeName}"
        val missing = tr("text pack missing", "нет текстового пакета")
        val labels = listOf(automatic) + languages.map { language ->
            if (language.tag in available) language.nativeName
            else "${language.nativeName} · $missing"
        }
        val selected = if (gameLanguage == GameLanguage.AUTO) 0
        else languages.indexOfFirst { it.tag == gameLanguage }.let { if (it < 0) 0 else it + 1 }
        AlertDialog.Builder(this)
            .setTitle(tr("Game language", "Язык игры"))
            .setSingleChoiceItems(labels.toTypedArray(), selected) { dialog, which ->
                gameLanguage = if (which == 0) GameLanguage.AUTO else languages[which - 1].tag
                savePrefs()
                button.text = gameLanguageLabel()
                dialog.dismiss()
                if (gameLanguage != GameLanguage.AUTO && gameLanguage !in available) {
                    Toast.makeText(
                        this,
                        "${GameLanguage.entry(gameLanguage).nativeName}: " +
                            tr("text pack missing from the selected game folder", "в выбранной папке игры нет текстового пакета"),
                        Toast.LENGTH_LONG,
                    ).show()
                }
            }
            .setNegativeButton(tr("Cancel", "Отмена"), null)
            .show()
    }

    private fun syncBar(bar: SeekBar, progress: Int) {
        if (bar.progress != progress) bar.progress = progress
    }

    // ---------------------------------------------------------------- page: debug

    private fun buildDebugPage(): View {
        val col = pageColumn()

        val master = ui.panel(Cyber.RED)
        master.addView(ui.header("01", tr("Debug mode", "Режим отладки"), "DEBUG"))
        master.addView(ui.toggle(
            tr("Apply debug settings", "Применять отладочные параметры"),
            tr("Off: the game starts clean, with no time limit, no TU_DEBUG / TU_AUTOTUNE / IR3 flags, no debug " +
                "logs, shader debugging or performance diagnostics. The values below stay saved.",
                "Выкл — игра запускается чисто: без лимита времени, без флагов TU_DEBUG / TU_AUTOTUNE / IR3, без " +
                "debug-логов, отладки шейдеров и диагностики производительности. Сами значения ниже сохраняются."),
            debugMode,
        ) { on ->
            debugMode = on
            debugBody.visibility = if (on) View.VISIBLE else View.GONE
            savePrefs()
            refreshStatus()
        }.first)
        col.addView(master, ui.panelLp())

        debugBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = if (debugMode) View.VISIBLE else View.GONE
        }
        col.addView(debugBody)

        val run = ui.panel(Cyber.YELLOW)
        run.addView(ui.header("02", tr("Diagnostic run", "Диагностический прогон"), "SIGALRM"))
        val limits = listOf(0, 15, 30)
        val (seg, _) = ui.segmented(listOf(tr("NO LIMIT", "БЕЗ ЛИМИТА"), tr("15 SEC", "15 СЕК"), tr("30 SEC", "30 СЕК")), limits.indexOf(alarmSec).coerceAtLeast(0)) { i ->
            alarmSec = limits[i]
            savePrefs()
            refreshStatus()
        }
        run.addView(seg)
        run.addView(ui.body(tr("15 / 30 sec: the game quits by itself on the timer and writes a report to the log.",
            "15 / 30 сек — игра сама завершается по таймеру и пишет отчёт в лог."), Cyber.DIM, 11f))
        debugBody.addView(run, ui.panelLp())

        val diag = ui.panel(Cyber.CYAN)
        diag.addView(ui.header("03", tr("Logs and diagnostics", "Логи и диагностика"), "DIAG"))
        diag.addView(ui.toggle(tr("Performance diagnostics", "Диагностика производительности"),
            tr("Frame GPU profile (GPU top), driver shader statistics and ir3 dumps in the log. Needed to " +
                "analyse logs; it has some overhead.",
                "GPU-профиль кадра (GPU top), статистика шейдеров драйвера и дампы ir3 в логе. Нужна для анализа " +
                "логов; у неё есть накладные расходы."), perfDiag) {
            perfDiag = it; savePrefs(); refreshStatus()
        }.first)
        diag.addView(ui.toggle(tr("Verbose debug logs", "Подробные Debug-логи"), tr("CYP_LOGD: many more lines in the log", "CYP_LOGD: заметно больше строк в логе"), debugLog) {
            debugLog = it; savePrefs(); refreshStatus()
        }.first)
        diag.addView(ui.toggle(tr("Shader debugging", "Отладка шейдеров"),
            tr("AIR dump of all stubs and a purple screen-output test", "Дамп AIR всех заглушек и фиолетовый тест вывода на экран"), shaderDebug) {
            shaderDebug = it; savePrefs(); refreshStatus()
        }.first)
        diag.addView(ui.toggle(tr("GPU breadcrumbs", "GPU breadcrumbs"),
            tr("For GPU crashes (DEVICE_LOST): marks every pass, dispatch and draw on the GPU, so the log names the one " +
                "that crashed and its buffers. Slower. Without it, only the run right after a crash records them.",
                "Для падений GPU (DEVICE_LOST): метка после каждого прохода, dispatch и draw, и лог называет тот, на " +
                "котором GPU упал, и его буферы. Медленнее. Без неё метки пишет только запуск сразу после падения."),
            gpuBreadcrumbs) {
            gpuBreadcrumbs = it; savePrefs(); refreshStatus()
        }.first)
        debugBody.addView(diag, ui.panelLp())

        val tu = ui.panel(Cyber.YELLOW)
        tu.addView(ui.header("04", "Turnip / ir3", "MESA"))
        tu.addView(ui.body(tr("Environment variables of the Mesa Turnip driver. Proprietary Qualcomm drivers ignore them; old " +
            "Turnip builds skip flags they do not know.",
            "Переменные окружения драйвера Mesa Turnip. Проприетарные драйверы Qualcomm их игнорируют; " +
            "старые сборки Turnip незнакомые флаги пропускают."), Cyber.MUTED, 11.5f))
        tuDebugValue = TextView(this).apply {
            setTextColor(Cyber.CYAN)
            textSize = 11.5f
            typeface = Cyber.MONO_BOLD
            background = CutCornerDrawable(0xFF0A0B10.toInt(), Cyber.LINE, dp(1).toFloat(), dp(8).toFloat())
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        tu.addView(tuDebugValue, ui.full(View(this), 10))
        tu.addView(ui.row(
            ui.ghost(tr("Bannerlator preset", "Пресет Bannerlator"), Cyber.YELLOW) {
                tuFlags.clear()
                tuFlags += TuDebugFlags.BANNERLATOR_PRESET
                tuChecks.forEach { (name, cb) -> cb.isChecked = name in tuFlags }
                refreshTuDebug()
                savePrefs()
            },
            ui.ghost(tr("Reset", "Сбросить"), Cyber.RED) {
                tuFlags.clear()
                tuChecks.values.forEach { it.isChecked = false }
                tuDebugExtra.setText("")
                refreshTuDebug()
                savePrefs()
            },
        ))
        tu.addView(ui.body(tr("Bannerlator preset = noconform,sysmem.", "Пресет Bannerlator = noconform,sysmem."), Cyber.DIM, 11f))
        tu.addView(ui.label(tr("TU_AUTOTUNE_ALGO: sysmem / GMEM per render pass", "TU_AUTOTUNE_ALGO — sysmem / GMEM по рендер-пассам"), Cyber.YELLOW, 11f, top = 14))
        tuAutotuneBtn = ui.ghost(autotuneButtonLabel(), Cyber.YELLOW) { chooseAutotuneDialog() }
        tu.addView(tuAutotuneBtn, ui.full(View(this), 0))
        tu.addView(ui.body(tr("profiled times every pass on the GPU in both modes and keeps the faster one. The sysmem / gmem " +
            "flags below override this choice.",
            "profiled меряет время GPU каждого пасса в обоих режимах и оставляет быстрый. Флаги " +
            "sysmem / gmem ниже перекрывают этот выбор."), Cyber.DIM, 11f))
        tu.addView(ui.label(tr("IR3_SHADER_DEBUG: the ir3 shader compiler", "IR3_SHADER_DEBUG — компилятор шейдеров ir3"), Cyber.YELLOW, 11f, top = 14))
        ir3DebugBtn = ui.ghost(ir3DebugButtonLabel(), Cyber.YELLOW) { chooseIr3DebugDialog() }
        tu.addView(ir3DebugBtn, ui.full(View(this), 0))
        tu.addView(ui.body(tr("With a value set, a separate pipeline cache file is used: the first start compiles the shaders " +
            "again.",
            "Со значением используется свой файл кэша пайплайнов: первый запуск компилирует шейдеры " +
            "заново."), Cyber.DIM, 11f))
        for (group in TuDebugFlags.GROUPS) {
            tu.addView(ui.label(group.title, Cyber.YELLOW, 11f, top = 14))
            for (flag in group.flags) {
                val cb = ui.check(flag.name, flag.hint, flag.name in tuFlags) { on ->
                    if (on) tuFlags += flag.name else tuFlags -= flag.name
                    refreshTuDebug()
                    savePrefs()
                }
                tuChecks[flag.name] = cb
                tu.addView(cb)
            }
        }
        tu.addView(ui.label(tr("Extra TU_DEBUG flags (comma-separated)", "Дополнительные флаги TU_DEBUG (через запятую)"), top = 14))
        tuDebugExtra = ui.input(prefs().getString(LogStorage.KEY_TU_DEBUG_EXTRA, "") ?: "")
        tuDebugExtra.hint = tr("e.g. flag1,flag2", "напр. flag1,flag2")
        tuDebugExtra.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
            override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
            override fun afterTextChanged(s: Editable?) { refreshTuDebug() }
        })
        tu.addView(tuDebugExtra)
        refreshTuDebug()
        debugBody.addView(tu, ui.panelLp())

        // A/B of the runtime audit (docs/runtime-audit.md, phase 2): each switch brings back the old code path of
        // one change, to compare two runs of the same scene. Read when the game starts.
        val ab = ui.panel(Cyber.CYAN)
        ab.addView(ui.header("05", tr("Runtime A/B", "A/B рантайма"), "AUDIT"))
        ab.addView(ui.body(tr("Old code paths, to compare a run with and without a runtime change on the same scene. " +
            "Leave them off for normal play. Applied at the next game start.",
            "Старые пути кода, чтобы сравнить прогон с изменением рантайма и без него на одной сцене. Для обычной " +
            "игры оставьте выключенными. Применяются при следующем запуске игры."), Cyber.MUTED, 11.5f))
        fun abToggle(bit: Int, title: String, text: String) {
            ab.addView(ui.toggle(title, text, abFlags and bit != 0) { on ->
                abFlags = if (on) abFlags or bit else abFlags and bit.inv()
                savePrefs(); refreshStatus()
            }.first)
        }
        abToggle(CyPortJni.AB_LEGACY_RECORDING_LOCK, tr("Old recording lock", "Старая блокировка записи"),
            tr("Command buffers, commits, texture creation, blits, uploads and mipmaps take the global lock " +
                "exclusively again, as up to 0.1.222.",
                "Командные буферы, коммиты, создание текстур, блиты, загрузки и мипмапы снова берут глобальную " +
                "блокировку эксклюзивно, как до 0.1.222."))
        abToggle(CyPortJni.AB_LEGACY_RWLOCK, tr("Old shared lock", "Старый общий режим"),
            tr("The recording lock's shared mode is a pthread rwlock again (one cache line for all recording " +
                "threads), as up to 0.1.225.",
                "Общий режим блокировки записи снова на pthread rwlock (одна кэш-линия на все потоки записи), " +
                "как до 0.1.225."))
        abToggle(CyPortJni.AB_LEGACY_RECORD_PATHS, tr("Old recording paths", "Старые пути записи"),
            tr("Arguments ring under one mutex, all raster states re-sent, separate locks for PSO / viewport / " +
                "dispatch, command pools re-created, as up to 0.1.224.",
                "Кольцо аргументов под одним мьютексом, все состояния растеризации заново, отдельные захваты на " +
                "PSO / viewport / dispatch, пулы команд создаются заново, как до 0.1.224."))
        abToggle(CyPortJni.AB_LEGACY_DARWIN_SYNC, tr("Old Darwin semaphores", "Старые семафоры Darwin"),
            tr("dispatch and Mach semaphores and os_unfair_lock without the futex fast path, as up to 0.1.222.",
                "Семафоры dispatch и Mach и os_unfair_lock без быстрого пути на futex, как до 0.1.222."))
        abToggle(CyPortJni.AB_LEGACY_OBJC, tr("Old ObjC paths", "Старые пути ObjC"),
            tr("Autorelease pools allocated every time, class lookups and isKindOfClass under the global mutex, " +
                "no super-send cache, as up to 0.1.225.",
                "Пулы autorelease выделяются каждый раз, поиск классов и isKindOfClass под общим мьютексом, без " +
                "кэша super-вызовов, как до 0.1.225."))
        abToggle(CyPortJni.AB_LEGACY_VK_DISPATCH, tr("Old Vulkan dispatch", "Старые вызовы Vulkan"),
            tr("Vulkan device calls go through the loader's trampolines again instead of straight into the " +
                "driver, as up to 0.1.225.",
                "Вызовы Vulkan снова идут через переходники загрузчика, а не прямо в драйвер, как до 0.1.225."))
        abToggle(CyPortJni.AB_LEGACY_ADPF_MEASURE, tr("Old ADPF measure", "Старый замер ADPF"),
            tr("ADPF is told frame period minus waits against 0.9 x GPU time (always \"late\" when the GPU limits), " +
                "as up to 0.1.225. Only matters with ADPF on.",
                "ADPF получает период кадра минус ожидания против 0,9 × времени GPU (всегда «опаздываем», когда " +
                "упор в GPU), как до 0.1.225. Важно только при включённом ADPF."))
        abToggle(CyPortJni.AB_LEGACY_RUNTIME_THREADS, tr("Old runtime thread priority", "Старый приоритет потоков рантайма"),
            tr("Completion, pacer and audio threads keep the priority and timer slack they inherit, as up to 0.1.225.",
                "Потоки завершения, темпа и звука сохраняют унаследованные приоритет и timer slack, как до 0.1.225."))
        abToggle(CyPortJni.AB_LEGACY_SPATIAL_AUDIO, tr("Old spatial audio", "Старый пространственный звук"),
            tr("The game renders 36-channel ambisonics and the runtime plays two of the channels, as up to 0.1.225.",
                "Игра рендерит 36-канальную амбисонику, а рантайм играет два канала из неё, как до 0.1.225."))
        abToggle(CyPortJni.AB_LEGACY_PRIVATE_MAPPED, tr("Old Private buffers (mapped)", "Старые Private-буферы (отображённые)"),
            tr("Private Metal buffers get host-visible mapped memory, zeroed by the CPU, and -contents returns the " +
                "mapping, as up to 0.1.226.",
                "Private-буферы Metal снова получают отображённую в CPU память, обнуляются процессором, а -contents " +
                "возвращает отображение, как до 0.1.226."))
        abToggle(CyPortJni.AB_LEGACY_ALLOCATION, tr("Old memory allocation", "Старое выделение памяти"),
            tr("Every buffer and texture gets its own vkAllocateMemory on the game's thread (plus the small " +
                "texture pool), as up to 0.1.226, instead of ranges of shared blocks made in the background.",
                "Каждый буфер и текстура снова получают свой vkAllocateMemory в потоке игры (плюс малый пул " +
                "текстур), как до 0.1.226, вместо участков общих блоков, которые готовятся в фоне."))
        abToggle(CyPortJni.AB_LEGACY_MODULE_IDS, tr("No shader module identifiers", "Без идентификаторов шейдеров"),
            tr("Every pipeline build reads its shaders' SPIR-V from disk again, as up to 0.1.270, instead of first " +
                "asking the pipeline cache by module identifier (VK_EXT_shader_module_identifier).",
                "Каждая сборка pipeline снова читает SPIR-V шейдеров с диска, как до 0.1.270, а не сначала спрашивает " +
                "кэш pipeline'ов по идентификатору модуля (VK_EXT_shader_module_identifier)."))

        // Thread policy matrix (docs/runtime-audit.md D4, D2): experiments, off by default.
        ab.addView(ui.label(tr("Experiments: thread policy", "Опыты: политика потоков"), top = 14))
        abToggle(CyPortJni.EXP_BIG_CORE_AFFINITY, tr("Big cores for game threads", "Большие ядра для потоков игры"),
            tr("GameThread, the render workers and the runtime's frame threads are bound to every core but the " +
                "slowest class.",
                "GameThread, рабочие потоки рендера и потоки кадра рантайма привязаны ко всем ядрам, кроме самых " +
                "медленных."))
        abToggle(CyPortJni.EXP_STAGED_YIELD, tr("Staged sched_yield", "Ступенчатый sched_yield"),
            tr("The game's sched_yield pauses without a system call first, then yields, then sleeps 50 us in long " +
                "waits.",
                "sched_yield игры сначала ждёт без системного вызова, потом уступает ядро, а в долгих ожиданиях " +
                "спит 50 мкс."))
        abToggle(CyPortJni.EXP_NO_ROBUST_IMAGE, tr("robustImageAccess off", "robustImageAccess выключен"),
            tr("The driver no longer bounds-checks image reads and writes. May be faster on the Qualcomm driver; " +
                "if the GPU device is lost, turn it back on.",
                "Драйвер перестаёт проверять границы при чтении и записи текстур. Может быть быстрее на драйвере " +
                "Qualcomm; если устройство GPU теряется, включите обратно."))
        abToggle(CyPortJni.EXP_RAM_8GB, tr("Simulate an 8 GB phone", "Эмуляция телефона 8 ГБ"),
            tr("At start the game process takes the RAM above an 8 GB phone's as GPU memory (it cannot be swapped) " +
                "and keeps it; the game gets the 8 GB budgets. For memory tests on a phone with more RAM.",
                "При запуске процесс игры занимает ОЗУ сверх телефона на 8 ГБ памятью GPU (она не уходит в swap) и " +
                "держит её; игра получает бюджеты 8 ГБ. Для проверки памяти на телефоне, где ОЗУ больше."))
        abToggle(CyPortJni.EXP_ARGS_RING_DELAY, tr("Args ring delay (Adreno 830 test)", "Задержка кольца аргументов (тест Adreno 830)"),
            tr("A used block of the argument ring waits 16 more frames before it is reused. For the second test run " +
                "on Adreno 830 phones that lose the GPU device; slightly more memory.",
                "Использованный блок кольца аргументов ждёт ещё 16 кадров, прежде чем снова пойти в дело. Для " +
                "второго тестового запуска на телефонах с Adreno 830, где теряется устройство GPU; чуть больше памяти."))
        abToggle(CyPortJni.EXP_TURNIP_AUTO, tr("Turnip: GMEM allowed", "Turnip: разрешить GMEM"),
            tr("Turnip drivers only. Turnip picks GMEM or sysmem for each render pass itself instead of always sysmem. " +
                "May show single dark objects for a frame on some drivers. For the Adreno 830 crash test.",
                "Только для драйверов Turnip. Turnip сам выбирает GMEM или sysmem для каждого прохода вместо " +
                "постоянного sysmem. На некоторых драйверах возможны тёмные объекты на один кадр. Для теста " +
                "вылетов на Adreno 830."))
        ab.addView(ui.label(tr("CPU count told to the game", "Число ядер для игры"), top = 10))
        // "System" = the cores the game may use (all, or the "CPU cores" choice); then this phone's own count and the
        // two below it (the field holds up to 15).
        val cpuTop = LiveSettings.CPU_COUNT.coerceAtMost(15)
        val cpuValues = listOf(0) + (0..2).map { cpuTop - it }.filter { it >= 1 }
        val cpuNow = (abFlags and CyPortJni.EXP_CPU_COUNT_MASK) ushr CyPortJni.EXP_CPU_COUNT_SHIFT
        val (cpuSeg, _) = ui.segmented(listOf(tr("System", "Система")) + cpuValues.drop(1).map { it.toString() },
            cpuValues.indexOf(cpuNow).coerceAtLeast(0), Cyber.CYAN) { i ->
            abFlags = (abFlags and CyPortJni.EXP_CPU_COUNT_MASK.inv()) or
                (cpuValues[i] shl CyPortJni.EXP_CPU_COUNT_SHIFT)
            savePrefs(); refreshStatus()
        }
        ab.addView(cpuSeg, ui.full(cpuSeg, 6))
        debugBody.addView(ab, ui.panelLp())
        return col
    }

    private fun refreshTuDebug() {
        if (!::tuDebugExtra.isInitialized) return
        val v = tuDebugString()
        tuDebugValue.text = if (v.isEmpty()) tr("TU_DEBUG not set", "TU_DEBUG не задан") else "TU_DEBUG=$v"
    }

    /** What the debug tab adds to the next launch ("" = nothing: the switch is off or nothing is set). */
    private fun debugSummary(driver: DriverStore.Driver?): String {
        if (!debugMode) return ""
        val parts = ArrayList<String>()
        if (alarmSec != 0) parts += tr("limit $alarmSec s", "лимит $alarmSec с")
        val tu = tuDebugString()
        if (tu.isNotEmpty()) parts += "TU_DEBUG=$tu"
        if (driver != null && driver.isMesa && tuAutotune.isNotEmpty()) parts += "autotune=$tuAutotune"
        if (driver != null && driver.isMesa && ir3Debug.isNotEmpty()) parts += "ir3=$ir3Debug"
        if (perfDiag) parts += tr("diagnostics", "диагностика")
        if (debugLog) parts += tr("debug log", "debug-лог")
        if (shaderDebug) parts += tr("shader debugging", "отладка шейдеров")
        if (gpuBreadcrumbs) parts += "GPU breadcrumbs"
        if (abFlags != 0) parts += "A/B 0x" + Integer.toHexString(abFlags)
        return parts.joinToString(" · ")
    }

    // ---------------------------------------------------------------- page: logs

    private fun buildLogsPage(): View {
        val col = pageColumn()
        val panel = ui.panel(Cyber.CYAN)
        panel.addView(ui.header("01", tr("Run log", "Журнал запуска"), "LOG"))
        logMetaText = TextView(this).apply {
            setTextColor(Cyber.MUTED)
            textSize = 10.5f
            typeface = Cyber.MONO
            setPadding(0, 0, 0, dp(6))
        }
        panel.addView(logMetaText)
        panel.addView(ui.row(
            ui.ghost(tr("Share", "Поделиться"), Cyber.YELLOW) { shareCurrentLog() },
            ui.ghost(tr("To Downloads", "В Загрузки")) { exportCurrentLog() },
        ))
        panel.addView(ui.row(
            ui.ghost(tr("All logs", "Все логи")) { chooseLogDialog() },
            ui.ghost(tr("Copy", "Копировать")) { copyTailToClipboard() },
            ui.ghost(tr("Refresh", "Обновить")) { loadLatestOrSelectedLog(forceLatest = true) },
            gap = 6,
        ))
        logPreviewText = TextView(this).apply {
            setTextColor(0xFFC9F7FF.toInt())
            textSize = 10f
            typeface = Cyber.MONO
            background = CutCornerDrawable(0xFF050608.toInt(), Cyber.LINE, dp(1).toFloat(), dp(10).toFloat())
            setPadding(dp(10), dp(10), dp(10), dp(10))
            setTextIsSelectable(true)
        }
        panel.addView(logPreviewText, ui.full(View(this), 10))
        col.addView(panel, ui.panelLp())
        return col
    }

    // ---------------------------------------------------------------- status

    private fun refreshStatus() {
        if (!::pathEdit.isInitialized || !::playStatusBox.isInitialized || !::tuDebugExtra.isInitialized) return
        val hasAllFiles = Environment.isExternalStorageManager()
        permStatusText.text = if (hasAllFiles) tr("All-files access: granted", "Доступ ко всем файлам: выдан") else
            tr("All-files access is not granted: it is needed to read the game and write logs.",
                "Доступ ко всем файлам не выдан — он нужен для чтения игры и записи логов.")
        permStatusText.setTextColor(if (hasAllFiles) Cyber.GREEN else Cyber.RED)
        permButton.visibility = if (hasAllFiles) View.GONE else View.VISIBLE

        val rootPath = pathEdit.text.toString().trim()
        val root = File(rootPath)
        val exe = File(root, GameFiles.EXE)
        val exeOk = exe.isFile && exe.canRead()
        // The file check of this folder: started here when there is none yet (onResume and Check redo it).
        val files = filesCheck?.takeIf { filesCheckRoot == rootPath }
        if (hasAllFiles && exeOk && files == null && !filesCheckRunning) checkGameFiles()
        val exeStatus = when {
            !root.exists() -> tr("Folder not found: ${root.absolutePath}", "Папка не найдена: ${root.absolutePath}")
            !exe.exists() -> tr("Binary not found: ${exe.absolutePath}", "Бинарник не найден: ${exe.absolutePath}")
            !exe.canRead() -> tr("No read permission: ${exe.absolutePath}", "Нет прав чтения: ${exe.absolutePath}")
            else -> tr("Binary OK: ${exe.length() / (1024 * 1024)} MiB", "Бинарник OK: ${exe.length() / (1024 * 1024)} MiB")
        }
        val filesStatus = when {
            !exeOk -> null
            files == null -> tr("Game files: checking…", "Файлы игры: проверка…")
            files.ok -> tr("Game files: OK (${files.checkedFiles})", "Файлы игры: OK (${files.checkedFiles})")
            else -> tr("Game files: ${filesSummary(files)} — CHECK shows the list",
                "Файлы игры: ${filesSummary(files)} — «Проверить» покажет список")
        }
        gameStatusText.text = listOfNotNull(exeStatus, filesStatus,
            tr("Log folder: ${logsDir().absolutePath}", "Папка логов: ${logsDir().absolutePath}")).joinToString("\n")
        gameStatusText.setTextColor(if (!exeOk || (files != null && !files.ok)) Cyber.YELLOW else Cyber.GREEN)

        // Above the start button: why the game cannot start; the button stays tappable and says the same.
        val blocker = startBlocker(rootPath, files)
        startBlockBox.removeAllViews()
        startBlockBox.visibility = if (blocker != null) View.VISIBLE else View.GONE
        startButton.alpha = if (blocker != null) 0.4f else 1f
        if (blocker != null) {
            startBlockBox.addView(ui.body(tr("CANNOT START: ", "ЗАПУСК НЕВОЗМОЖЕН: ") + blocker.title, Cyber.RED, 12.5f).apply {
                typeface = Cyber.MONO_BOLD
                setPadding(0, 0, 0, 0)
            })
            startBlockBox.addView(ui.body(blocker.detail, Cyber.TEXT, 11.5f))
            startBlockBox.addView(ui.body(blocker.hint, Cyber.YELLOW, 11f).apply { typeface = Cyber.MONO })
            startBlockBox.setOnClickListener { blocker.action() }
        }

        // The start panel: what the next launch will use.
        val driver = DriverStore.find(this, driverId)
        playStatusBox.removeAllViews()
        if (blocker == null && exeOk) {
            val filesStat = when {
                files == null -> ui.stat(tr("Game files", "Файлы игры"), tr("checking…", "проверка…"), Cyber.MUTED)
                !files.ep1Installed -> ui.stat(tr("Game files", "Файлы игры"), tr("OK · no Phantom Liberty", "OK · без Phantom Liberty"), Cyber.YELLOW)
                else -> ui.stat(tr("Game files", "Файлы игры"), "OK", Cyber.GREEN)
            }
            if (files != null) filesStat.setOnClickListener { showFilesReport(files) }
            playStatusBox.addView(filesStat)
        }
        playStatusBox.addView(ui.stat(tr("Render", "Рендер"), resolutionLabel(), Cyber.TEXT))
        playStatusBox.addView(ui.stat(tr("Driver", "Драйвер"), driver?.name ?: tr("System", "Системный"), if (driver != null) Cyber.CYAN else Cyber.TEXT))
        if (live.frameGen != 0) {
            // LSFG needs the player's Lossless.dll.
            val ok = lsfgDll().exists()
            playStatusBox.addView(ui.stat(tr("Frame generation", "Генерация кадров"),
                if (ok) "LSFG x${live.frameGen}" else tr("no Lossless.dll", "нет Lossless.dll"),
                if (ok) Cyber.CYAN else Cyber.YELLOW))
        }
        if (live.fpsLimit != 0) playStatusBox.addView(ui.stat(tr("FPS limit", "Лимит FPS"), "${live.fpsLimit}", Cyber.CYAN))
        if (gameRamMb != 0) playStatusBox.addView(ui.stat(tr("Memory for the game", "Память для игры"), tr("${gameRamMb / 1024} GB", "${gameRamMb / 1024} ГБ"), Cyber.YELLOW))
        if (live.cpuMask != 0L) playStatusBox.addView(ui.stat(tr("CPU cores", "Ядра CPU"), live.cpuSummary(), Cyber.YELLOW))
        if (live.gpuTurbo != LiveSettings.TURBO_OFF) {
            playStatusBox.addView(ui.stat("GPU Turbo", LiveSettings.turboLabel(live.gpuTurbo), Cyber.YELLOW))
        }
        val dbg = debugSummary(driver)
        if (dbg.isNotEmpty()) {
            playStatusBox.addView(ui.body(tr("DEBUG: $dbg", "ОТЛАДКА: $dbg"), Cyber.YELLOW, 10.5f).apply { typeface = Cyber.MONO })
        }
    }

    // ---------------------------------------------------------------- game file check

    /** Why a start is impossible: [title] after "CANNOT START:", [detail], [hint] = what a tap does. */
    private class Blocker(val title: String, val detail: String, val hint: String, val action: () -> Unit)

    /** The first reason a normal start cannot work, or null. [files] = the file check of [rootPath], if done. */
    private fun startBlocker(rootPath: String, files: GameFiles.Result?): Blocker? {
        val root = File(rootPath)
        val exe = File(root, GameFiles.EXE)
        val toSystem = tr("Tap: SYSTEM tab", "Нажмите — вкладка «Система»")
        return when {
            !Environment.isExternalStorageManager() -> Blocker(tr("no file access", "нет доступа к файлам"),
                tr("All-files access is needed to read the game and write logs.",
                    "Доступ ко всем файлам нужен, чтобы читать игру и писать логи."),
                toSystem) { selectTab(TAB_SYSTEM) }
            !root.isDirectory -> Blocker(tr("game folder not found", "папка игры не найдена"),
                tr("$rootPath does not exist. Choose the folder that holds Cyberpunk2077.app.",
                    "$rootPath не существует. Выберите папку, в которой лежит Cyberpunk2077.app."),
                toSystem) { selectTab(TAB_SYSTEM) }
            !exe.isFile -> Blocker(tr("no game in this folder", "в этой папке нет игры"),
                tr("$rootPath has no ${GameFiles.EXE}. Choose the folder that holds Cyberpunk2077.app.",
                    "В $rootPath нет ${GameFiles.EXE}. Выберите папку, в которой лежит Cyberpunk2077.app."),
                toSystem) { selectTab(TAB_SYSTEM) }
            !exe.canRead() -> Blocker(tr("the game cannot be read", "игру нельзя прочитать"),
                tr("No read permission: ${exe.absolutePath}", "Нет прав чтения: ${exe.absolutePath}"),
                toSystem) { selectTab(TAB_SYSTEM) }
            files != null && !files.ok -> Blocker(
                if (GameFiles.anotherVersion(files)) tr("another game version", "другая версия игры")
                else tr("game files missing or damaged", "не хватает файлов игры или они повреждены"),
                filesSummary(files) + tr(". The game would stop right after the start.",
                    ". Игра остановится сразу после запуска."),
                tr("Tap: the list of files", "Нажмите — список файлов")) { showFilesReport(files) }
            else -> null
        }
    }

    private fun filesSummary(r: GameFiles.Result): String = listOfNotNull(
        r.missingCount.takeIf { it > 0 }?.let { tr("$it missing", "не хватает: $it") },
        r.wrongSizeCount.takeIf { it > 0 }?.let { tr("$it with a wrong size", "неверный размер: $it") },
    ).joinToString(", ")

    /**
     * Checks the game folder off the UI thread (about 90 stat calls) and refreshes the status; [then] gets the result
     * on the UI thread. Without [force], a result for the same folder is reused. A newer check drops an older one.
     */
    private fun checkGameFiles(force: Boolean = false, then: ((GameFiles.Result) -> Unit)? = null) {
        if (!::pathEdit.isInitialized) return
        val rootPath = pathEdit.text.toString().trim()
        val cached = filesCheck
        if (!force && cached != null && filesCheckRoot == rootPath) { then?.invoke(cached); return }
        val gen = ++filesCheckGen
        filesCheckRunning = true
        Thread {
            val r = GameFiles.check(applicationContext, File(rootPath))
            runOnUiThread {
                if (isFinishing || isDestroyed || gen != filesCheckGen) return@runOnUiThread
                filesCheckRunning = false
                filesCheck = r
                filesCheckRoot = rootPath
                refreshStatus()
                then?.invoke(r)
            }
        }.start()
    }

    /** The check's details: what is missing, what has a wrong size, what to do; the list can be copied. */
    private fun showFilesReport(r: GameFiles.Result) {
        if (isFinishing) return
        val text = GameFiles.report(r)
        val body = TextView(this).apply {
            this.text = text
            textSize = 11.5f  // the dialog theme's text colour (the other launcher dialogs use it too)
            typeface = Cyber.MONO
            setTextIsSelectable(true)
            setPadding(dp(20), dp(10), dp(20), dp(10))
        }
        val title = when {
            r.ok -> tr("Game files: OK", "Файлы игры: OK")
            else -> tr("The game cannot start: ${filesSummary(r)}", "Игра не запустится: ${filesSummary(r)}")
        }
        AlertDialog.Builder(this)
            .setTitle(title)
            .setView(ScrollView(this).apply { addView(body) })
            .setPositiveButton("OK", null)
            .setNeutralButton(tr("Copy", "Скопировать")) { _, _ ->
                val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("CyPort-Android game files", text))
                Toast.makeText(this, tr("Copied", "Скопировано"), Toast.LENGTH_SHORT).show()
            }
            .show()
    }

    // ---------------------------------------------------------------- launch

    private fun launchGame(psoWarmupOnly: Boolean = false, freshCheck: Boolean = false) {
        savePrefs()
        val gameRoot = pathEdit.text.toString().trim()
        val exe = File(gameRoot, GameFiles.EXE)
        if (!psoWarmupOnly) {
            // A game with missing or cut-short files stops itself within a second; say what is wrong instead. The
            // files are checked again right before every start (about 90 stat calls): a result from before files were
            // moved in a file manager must not let a start through (the re-check on return runs in the background
            // and the old result stood until it ended).
            val files = if (freshCheck) filesCheck?.takeIf { filesCheckRoot == gameRoot } else null
            if (freshCheck && files == null) return  // the folder field changed meanwhile: the user starts again
            val blocker = startBlocker(gameRoot, files)
            if (blocker != null) {
                if (files == null || files.ok) {
                    Toast.makeText(this, tr("Cannot start: ", "Запуск невозможен: ") + blocker.title, Toast.LENGTH_LONG).show()
                }
                blocker.action()
                return
            }
            if (files == null) {
                // Check now (a fraction of a second), then start or show the list.
                checkGameFiles(force = true) { launchGame(freshCheck = true) }
                return
            }
        }
        if (!Environment.isExternalStorageManager()) {
            Toast.makeText(this, tr("Grant all-files access first (SYSTEM tab)", "Сначала выдайте доступ ко всем файлам (вкладка «Система»)"), Toast.LENGTH_LONG).show()
            selectTab(TAB_SYSTEM)
            return
        }
        if (!exe.exists() || !exe.canRead()) {
            Toast.makeText(this, tr("Game file unavailable: ${exe.absolutePath}", "Файл игры недоступен: ${exe.absolutePath}"), Toast.LENGTH_LONG).show()
            selectTab(TAB_SYSTEM)
            return
        }
        val driver = DriverStore.find(this, driverId)
        val mesa = driver != null && driver.isMesa
        // The debug tab's switch: off = none of its values reach the game.
        val dbg = debugMode

        val dir = logsDir().apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val logFile = File(dir, "cyport_${stamp}.log")
        val dataDir = dataDir().apply { mkdirs() }
        val effectiveGameLanguage = GameLanguage.resolve(gameLanguage, File(gameRoot))
        if (!psoWarmupOnly) {
            when (val languageResult = GameLanguage.prepareUserSettings(dataDir, File(gameRoot), effectiveGameLanguage)) {
                is GameLanguage.PrepareResult.MissingTextPack -> {
                    Toast.makeText(
                        this,
                        "${GameLanguage.entry(languageResult.locale).nativeName}: " +
                            tr("the selected text pack is missing from the game folder", "в папке игры отсутствует выбранный текстовый пакет"),
                        Toast.LENGTH_LONG,
                    ).show()
                    return
                }
                GameLanguage.PrepareResult.InvalidSettings -> Toast.makeText(
                    this,
                    tr("Could not update the game's saved language settings; starting with the runtime locale only.",
                        "Не удалось обновить сохранённые языковые настройки игры; запускаю только с языком среды."),
                    Toast.LENGTH_LONG,
                ).show()
                else -> Unit
            }
        }

        prefs().edit().putString(LogStorage.KEY_LAST_LOG, logFile.absolutePath).apply()
        selectedLogFile = logFile

        val intent = Intent(this, GameActivity::class.java).apply {
            putExtra(GameActivity.EXTRA_GAME_ROOT, gameRoot)
            putExtra(GameActivity.EXTRA_DATA_DIR, dataDir.absolutePath)
            putExtra(GameActivity.EXTRA_LOG_PATH, logFile.absolutePath)
            putExtra(GameActivity.EXTRA_ALARM_SEC, if (dbg) alarmSec else 0)
            putExtra(GameActivity.EXTRA_DEBUG_LOG, dbg && debugLog)
            putExtra(GameActivity.EXTRA_SHADER_DEBUG, dbg && shaderDebug)
            putExtra(GameActivity.EXTRA_PSO_WARMUP_ONLY, psoWarmupOnly)
            val (_, w, h) = GameActivity.resolutionForHeight(renderHeight)
            putExtra(GameActivity.EXTRA_RENDER_WIDTH, w)
            putExtra(GameActivity.EXTRA_RENDER_HEIGHT, h)
            putExtra(GameActivity.EXTRA_VK_DRIVER_DIR, driver?.dir?.absolutePath ?: "")
            putExtra(GameActivity.EXTRA_VK_DRIVER_LIB, driver?.libraryName ?: "")
            putExtra(GameActivity.EXTRA_TU_DEBUG, if (dbg) tuDebugString() else "")
            putExtra(GameActivity.EXTRA_TU_AUTOTUNE, if (dbg && mesa) tuAutotune else "")
            putExtra(GameActivity.EXTRA_IR3_DEBUG, if (dbg && mesa) ir3Debug else "")
            putExtra(GameActivity.EXTRA_GPU_TURBO, live.gpuTurbo)
            putExtra(GameActivity.EXTRA_PSO_WARMUP, psoWarmup)
            putExtra(GameActivity.EXTRA_PERF_DIAG, dbg && perfDiag)
            putExtra(GameActivity.EXTRA_GPU_BREADCRUMBS, dbg && gpuBreadcrumbs)
            putExtra(GameActivity.EXTRA_AB_FLAGS, if (dbg) abFlags else 0)
            putExtra(GameActivity.EXTRA_LSFG_DLL, lsfgDll().takeIf { it.exists() }?.absolutePath ?: "")
            putExtra(GameActivity.EXTRA_GAME_RAM_MB, gameRamMb)
            putExtra(GameActivity.EXTRA_GAME_LANGUAGE, effectiveGameLanguage)
            putExtra(GameActivity.EXTRA_FILES_CHECK,
                filesCheck?.takeIf { filesCheckRoot == gameRoot }?.let { GameFiles.logLine(it) } ?: "")
        }
        startActivity(intent)
    }

    // ---------------------------------------------------------------- shader cache

    /** Runtime shader cache: v<N>/ (SPIR-V + VkPipelineCache), pso_library/, hot_pipelines.txt. */
    private fun shaderCacheDir(): File = File(dataDir(), "shader_cache")

    private fun dirSize(f: File): Long = f.walkTopDown().filter { it.isFile }.sumOf { it.length() }

    private fun clearCacheDialog() {
        val root = shaderCacheDir()
        Thread {
            // Thousands of SPIR-V files: sizes are summed off the UI thread.
            val pso = File(root, "pso_library")
            val total = if (root.exists()) dirSize(root) else 0L
            val psoSize = if (pso.exists()) dirSize(pso) else 0L
            val mib = { b: Long -> "${b / (1024 * 1024)} MiB" }
            val items = arrayOf(
                tr("Compiled cache (${mib(total - psoSize)}): the PSO library stays, the warm-up rebuilds it",
                    "Скомпилированный кэш (${mib(total - psoSize)}) — библиотека PSO остаётся, прогрев пересоберёт его"),
                tr("Everything, including the PSO library (${mib(total)}): shaders are recorded again in the game",
                    "Всё, включая библиотеку PSO (${mib(total)}) — шейдеры заново записываются в игре"),
            )
            runOnUiThread {
                if (isFinishing) return@runOnUiThread
                AlertDialog.Builder(this)
                    .setTitle(tr("Clear the shader cache? (the game must be closed)", "Очистить кэш шейдеров? (игра должна быть закрыта)"))
                    .setItems(items) { _, which -> clearShaderCache(keepPsoLibrary = which == 0) }
                    .setNegativeButton(tr("Cancel", "Отмена"), null)
                    .show()
            }
        }.start()
    }

    private fun clearShaderCache(keepPsoLibrary: Boolean) {
        val root = shaderCacheDir()
        Thread {
            // The light option keeps the PSO library (recorded states) and hot_pipelines.txt (the next run's
            // ir3 dump list): both are inputs, not compiled output.
            val ok = if (!root.exists()) true
            else if (keepPsoLibrary) {
                root.listFiles()?.filter { it.name != "pso_library" && it.name != "hot_pipelines.txt" }
                    ?.all { it.deleteRecursively() } ?: true
            } else root.deleteRecursively()
            runOnUiThread {
                Toast.makeText(this, if (ok) tr("Shader cache cleared", "Кэш шейдеров очищен") else tr("Some cache files could not be deleted", "Часть файлов кэша не удалось удалить"),
                    Toast.LENGTH_SHORT).show()
                refreshStatus()
            }
        }.start()
    }

    // ---------------------------------------------------------------- activity results

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data
        if (resultCode != RESULT_OK || uri == null) return
        when (requestCode) {
            REQ_PICK_TREE -> {
                val resolved = treeUriToFilesystemPath(uri)
                if (resolved != null) {
                    pathEdit.setText(resolved)
                    savePrefs()
                    refreshStatus()
                } else {
                    Toast.makeText(this, tr("Could not convert the URI; enter the path by hand", "Не удалось преобразовать URI, введите путь вручную"), Toast.LENGTH_LONG).show()
                }
            }
            REQ_EXPORT_LOG -> {
                val src = selectedLogFile
                if (src != null && src.exists()) {
                    contentResolver.openOutputStream(uri)?.use { out -> src.inputStream().use { it.copyTo(out) } }
                    Toast.makeText(this, tr("Log saved: ${src.name}", "Лог сохранён: ${src.name}"), Toast.LENGTH_SHORT).show()
                }
            }
            REQ_PICK_DRIVER -> installDriver(uri)
            REQ_PICK_LSFG -> installLsfgDll(uri)
        }
    }

    // ---------------------------------------------------------------- logs

    private fun logsDir(): File = LogStorage.getLogsDir(this)

    private fun allLogFiles(): List<File> =
        logsDir().listFiles { f -> f.isFile && f.name.endsWith(".log") }?.toList().orEmpty()
            .sortedByDescending { it.lastModified() }

    private fun loadLatestOrSelectedLog(forceLatest: Boolean) {
        if (!::logMetaText.isInitialized) return
        val logs = allLogFiles()
        if (forceLatest || selectedLogFile == null || !selectedLogFile!!.exists()) {
            val saved = prefs().getString(LogStorage.KEY_LAST_LOG, null)?.let { File(it) }?.takeIf { it.exists() }
            selectedLogFile = logs.firstOrNull() ?: saved
        }
        val f = selectedLogFile
        if (f == null || !f.exists()) {
            logMetaText.text = tr("NO LOGS YET\n${logsDir().absolutePath}", "ЛОГОВ ПОКА НЕТ\n${logsDir().absolutePath}")
            logPreviewText.text = tr("> the tail of the log appears here after a run or a crash_", "> после запуска или краша здесь появится хвост лога_")
            return
        }
        val lines = runCatching { f.readLines() }.getOrElse { listOf(tr("Read error: ${it.message}", "Ошибка чтения: ${it.message}")) }
        val tailCount = 150
        val tail = if (lines.size > tailCount) lines.takeLast(tailCount) else lines
        logMetaText.text = tr("${f.name} · ${f.length() / 1024} KB · ${lines.size} lines\n${f.parent}",
            "${f.name} · ${f.length() / 1024} KB · ${lines.size} строк\n${f.parent}")
        logPreviewText.text = if (lines.size > tailCount) {
            tr("… last $tailCount of ${lines.size} lines …\n\n", "… последние $tailCount из ${lines.size} строк …\n\n") + tail.joinToString("\n")
        } else {
            tail.joinToString("\n")
        }
    }

    private fun shareCurrentLog() {
        val f = selectedLogFile
        if (f == null || !f.exists()) {
            Toast.makeText(this, tr("No active log", "Нет активного лога"), Toast.LENGTH_SHORT).show()
            return
        }
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_STREAM, LogFileProvider.uriForLogFile(this@MainActivity, f))
            putExtra(Intent.EXTRA_SUBJECT, "CyPort-Android log ${f.name}")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(Intent.createChooser(send, tr("Send log ${f.name}", "Отправить лог ${f.name}")))
    }

    private fun exportCurrentLog() {
        val f = selectedLogFile
        if (f == null || !f.exists()) {
            Toast.makeText(this, tr("No active log", "Нет активного лога"), Toast.LENGTH_SHORT).show()
            return
        }
        startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "text/plain"
            putExtra(Intent.EXTRA_TITLE, f.name)
        }, REQ_EXPORT_LOG)
    }

    private fun chooseLogDialog() {
        val logs = allLogFiles()
        if (logs.isEmpty()) {
            Toast.makeText(this, tr("No logs", "Логи отсутствуют"), Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle(tr("Choose a log file", "Выберите лог-файл"))
            .setItems(logs.map { "${it.name} (${it.length() / 1024} KB)" }.toTypedArray()) { _, which ->
                selectedLogFile = logs[which]
                loadLatestOrSelectedLog(forceLatest = false)
            }
            .show()
    }

    private fun copyTailToClipboard() {
        val cm = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("CyPort-Android Log", logPreviewText.text))
        Toast.makeText(this, tr("Log tail copied", "Хвост лога скопирован"), Toast.LENGTH_SHORT).show()
    }

    private fun treeUriToFilesystemPath(uri: Uri): String? {
        val docId = DocumentsContract.getTreeDocumentId(uri) ?: return null
        return when {
            docId.startsWith("primary:") -> "/storage/emulated/0/" + docId.removePrefix("primary:")
            docId.startsWith("raw:") -> docId.removePrefix("raw:")
            else -> null
        }
    }

    private fun appVersion(): String =
        runCatching { packageManager.getPackageInfo(packageName, 0).versionName }.getOrNull() ?: "?"
}
