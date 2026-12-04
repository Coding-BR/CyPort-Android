package com.cyport.android

import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.BatteryManager
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.system.Os
import android.system.OsConstants
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextUtils
import android.text.style.ForegroundColorSpan
import android.graphics.Typeface
import android.hardware.input.InputManager
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.Locale

class GameActivity : Activity(), SurfaceHolder.Callback {
    companion object {
        // Process-wide (the game runs in the ":game" process): Android may destroy and recreate this
        // activity while it is in the background; the new instance must reattach to the running game
        // instead of starting a second nativeRunGame in the same process.
        @Volatile
        private var gameRunning = false

        const val EXTRA_GAME_ROOT = "game_root"
        const val EXTRA_DATA_DIR = "data_dir"
        const val EXTRA_LOG_PATH = "log_path"
        const val EXTRA_ALARM_SEC = "alarm_sec"
        const val EXTRA_DEBUG_LOG = "debug_log"
        const val EXTRA_SHADER_DEBUG = "shader_debug"
        const val EXTRA_PSO_WARMUP_ONLY = "pso_warmup_only"
        const val EXTRA_RENDER_WIDTH = "render_width"
        const val EXTRA_RENDER_HEIGHT = "render_height"
        const val EXTRA_VK_DRIVER_DIR = "vk_driver_dir"
        const val EXTRA_VK_DRIVER_LIB = "vk_driver_lib"
        const val EXTRA_TU_DEBUG = "tu_debug"
        const val EXTRA_TU_AUTOTUNE = "tu_autotune_algo"
        const val EXTRA_IR3_DEBUG = "ir3_shader_debug"
        const val EXTRA_GPU_TURBO = "gpu_turbo"
        const val EXTRA_PSO_WARMUP = "pso_warmup"
        const val EXTRA_PERF_DIAG = "perf_diagnostics"
        const val EXTRA_GPU_BREADCRUMBS = "gpu_breadcrumbs"
        const val EXTRA_AB_FLAGS = "ab_flags"
        const val EXTRA_LSFG_DLL = "lsfg_dll"                 // path of the player's Lossless.dll, "" = no frame gen
        const val EXTRA_GAME_RAM_MB = "game_ram_mb"           // memory the game is told the machine has; 0 = real
        const val EXTRA_FILES_CHECK = "files_check"           // the launcher's game file check of this start, for the log

        /** Render width for `height` at the screen's aspect ratio (a multiple of 8). */
        fun wideWidth(height: Int, aspect: Double): Int =
            (Math.round(height * aspect / 8.0).toInt() * 8).coerceAtLeast(16)
        const val EXTRA_UPSCALER = "output_upscaler"          // 0 = off (phone scales), 1 = FSR 1, 2 = SGSR 1
        const val EXTRA_OUTPUT_HEIGHT = "output_height"       // upscaler output (16:9 height from RESOLUTIONS, or OUTPUT_NATIVE)
        /** Upscaler output = the size of the game view on the panel (no second scaling by the compositor). */
        const val OUTPUT_NATIVE = 0

        /**
         * The panel's short side in pixels: the tallest picture a landscape game shows without the compositor scaling
         * it down. A fixed output above it is replaced by OUTPUT_NATIVE (log 225127: FSR 1 wrote 3152x1440 = 4.5 Mpx a
         * frame, twice, for a 2362x1080 panel that then showed 2.6 Mpx of it).
         */
        fun panelHeight(wm: WindowManager): Int =
            wm.maximumWindowMetrics.bounds.let { minOf(it.width(), it.height()) }

        /** Present-time upscalers offered by the launcher (index = runtime value). */
        val UPSCALERS: List<String> get() = listOf(tr("Off (the phone stretches it)", "Выкл (растягивает телефон)"), "AMD FSR 1", "Snapdragon GSR 1")
        private const val LOG_ROWS = 3

        /** 16:9 render resolutions offered by the launcher: label, width, height. */
        val RESOLUTIONS: List<Triple<String, Int, Int>> = listOf(
            Triple("240p", 426, 240),
            Triple("360p", 640, 360),
            Triple("480p", 854, 480),
            Triple("540p", 960, 540),
            Triple("720p", 1280, 720),
            Triple("900p", 1600, 900),
            Triple("1080p", 1920, 1080),
            Triple("1440p", 2560, 1440),
            Triple("4K", 3840, 2160),
        )
        const val DEFAULT_RENDER_HEIGHT = 1080

        fun resolutionForHeight(h: Int): Triple<String, Int, Int> =
            RESOLUTIONS.firstOrNull { it.third == h } ?: RESOLUTIONS.first { it.third == DEFAULT_RENDER_HEIGHT }

        /**
         * Parts of thermal zone names that mark a zone which is not a temperature reading: stepped throttling levels,
         * cooling devices, limits-management and hotplug / isolation zones, trip set points, virtual (skin-model)
         * zones. Matched against the lower-case zone type.
         */
        private val NOT_A_SENSOR = listOf("step", "cdev", "cooling", "lmh", "limit", "hotplug", "isolat", "trip", "throttl", "virt")
    }

    // The size the game renders at (runtime DisplayConfig: the NSScreen / CGDisplay size it sees).
    private var gameWidth = 1920
    private var gameHeight = 1080

    /** SurfaceView that keeps the given aspect ratio inside the space its parent offers. */
    private class AspectSurfaceView(ctx: Context, private var aw: Int, private var ah: Int) : SurfaceView(ctx) {
        /** A new aspect ratio (the game's screen changed its size): the view is measured again. */
        fun setAspect(w: Int, h: Int) {
            if (w == aw && h == ah) return
            aw = w
            ah = h
            requestLayout()
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val w = MeasureSpec.getSize(widthMeasureSpec)
            val h = MeasureSpec.getSize(heightMeasureSpec)
            if (w == 0 || h == 0) {
                super.onMeasure(widthMeasureSpec, heightMeasureSpec)
                return
            }
            var vw = w
            var vh = (w.toLong() * ah / aw).toInt()
            if (vh > h) {
                vh = h
                vw = (h.toLong() * aw / ah).toInt()
            }
            setMeasuredDimension(vw, vh)
        }
    }

    private var launched: Boolean
        get() = gameRunning
        set(v) { gameRunning = v }
    private lateinit var overlayText: TextView
    private val logRows = ArrayList<TextView>()
    private val perfHandler = Handler(Looper.getMainLooper())
    // [4]: frames added by frame generation (cumulative), [5]: stub shaders, [6]: GPU busy ns seen from the CPU
    private val perfStats = LongArray(7)
    private lateinit var stubText: TextView  // red row while shaders run as stubs after GPU faults
    private var stubToastShown = false
    private var fgWindowMs = 0L
    private var fgWindowFrames = 0L
    private var fgRate = 0.0
    private lateinit var loadText: TextView
    private var cpuTempZones: List<File>? = null  // thermal_zone*/temp of CPU / GPU sensors, found on first use
    private var gpuTempZones: List<File>? = null
    // CPU / GPU / battery temperatures, coloured by how hot each is; shown after the FPS (full HUD modes).
    private var tempsText: CharSequence = ""
    private var lastThermalStatus = -1  // PowerManager.currentThermalStatus last written to the log
    private var lastBatteryKey = ""     // battery band / charging / power saver last written to the log
    private var lastGpuQueueNs = 0L
    private lateinit var gamepadView: VirtualGamepadView
    // The other control scheme: touches as the game's mouse and keyboard (live.controlScheme picks one).
    private lateinit var touchView: TouchControlsView
    private lateinit var controlLayout: ControlLayout
    private lateinit var editorBar: ControlsEditorBar
    private lateinit var activityManager: ActivityManager
    private val memInfo = ActivityManager.MemoryInfo()
    private val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
    private var lastLoadWallMs = 0L
    private var lastCpuMs = 0L
    private var lastGpuBusyNs = 0L
    private var kgslReadable = true
    private var tick = 0
    // Refresh rate last handed to the runtime. Android switches the display's rate on its own while the game runs
    // (log 204159 started at 120 Hz, SurfaceFlinger showed the game at 60 Hz): the HUD loop re-reads it.
    private var sentDisplayHz = 0f
    // Display mode asked for while the game runs (0 = none asked yet), and the surface whose frame-rate vote was set
    // (updatePreferredDisplayMode).
    private var requestedModeId = 0
    private var votedSurface: Surface? = null
    private var votedSurfaceHz = 0f
    // Runtime GPU timestamps (the HUD GPU-load fallback needs them).
    private var perfDiag = true
    private var abFlags = 0  // CyPortJni.AB_*: A/B switches of the runtime audit (launcher debug mode)
    private var upscaler = 0
    // Values the settings panel changes while the game runs (shared with the launcher through a file).
    private lateinit var live: LiveSettings
    private lateinit var hudBox: LinearLayout
    private lateinit var settingsPanel: GameSettingsPanel
    // The PSO compile screen has no game picture: its progress is the log, so the full HUD always shows there.
    private var psoWarmupOnly = false
    private val hudMode: Int get() = if (psoWarmupOnly) LiveSettings.HUD_FULL_LOG else live.hudMode

    /** Adreno GPU load from kgsl sysfs (system-wide); null when SELinux denies the read on this device. */
    private fun readKgslBusy(): Int? {
        if (!kgslReadable) return null
        for (path in arrayOf(
            "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage",
            "/sys/class/kgsl/kgsl-3d0/devfreq/gpu_load",
        )) {
            try {
                val v = File(path).readText().trim().removeSuffix("%").trim().toIntOrNull()
                if (v != null) return v.coerceIn(0, 100)
            } catch (_: Exception) {
            }
        }
        kgslReadable = false
        return null
    }

    /**
     * Finds the readable CPU / GPU sensors under /sys/class/thermal (empty when SELinux denies the reads) and writes
     * what it found to the log once.
     *
     * Besides the real sensors, vendors expose zones with "cpu" / "gpu" in the name that are not readings: stepped
     * throttling levels, cooling devices, limits and set points (friend's log 2026-12-02, Motorola edge 70 max / SM8845:
     * "CPU 105.0 C" at start with the GPU at 32 C, the battery at 21 C and thermal status none - the hottest "cpu" zone
     * was one of those). They are left out by name, and by value at start: a chip sensor far above the other sensors of
     * its kind, or one that would be throttling hard while the phone is cool, holds something else. A real sensor that
     * heats up later keeps being read; the check only runs once, when the HUD starts.
     */
    private fun findTempZones() {
        class Zone(val type: String, val file: File, val c: Double)
        val cpu = ArrayList<Zone>()
        val gpu = ArrayList<Zone>()
        val left = ArrayList<String>()
        val fmt = { c: Double -> String.format(Locale.US, "%.1f", c) }
        try {
            File("/sys/class/thermal").listFiles()?.sortedBy { it.name.removePrefix("thermal_zone").toIntOrNull() ?: 0 }
                ?.forEach { zone ->
                    if (!zone.name.startsWith("thermal_zone")) return@forEach
                    val type = try { File(zone, "type").readText().trim().lowercase(Locale.US) } catch (_: Exception) { return@forEach }
                    val temp = File(zone, "temp")
                    val c = readTempC(temp) ?: return@forEach
                    // Sensor names differ by SoC vendor: Qualcomm cpu-0-0-0 / cpuss-0 / gpuss-0, MediaTek mtktscpu /
                    // cpu-big-core0 / soc_max / gpu1, Samsung Exynos and Google Tensor BIG / MID / LITTLE / G3D.
                    val list = when {
                        type.contains("cpu") || type == "big" || type == "mid" || type == "little" -> cpu
                        type.contains("gpu") || type == "g3d" -> gpu
                        else -> return@forEach
                    }
                    if (NOT_A_SENSOR.any { type.contains(it) }) {
                        left.add("${type} ${fmt(c)} (name: not a sensor)")
                        return@forEach
                    }
                    list.add(Zone(type, temp, c))
                }
        } catch (_: Exception) {
        }
        val battTenths = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            ?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        val batt = if (battTenths != Int.MIN_VALUE) battTenths / 10.0 else null
        val cool = (getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus <=
            PowerManager.THERMAL_STATUS_LIGHT
        // At start the sensors of one kind sit close together (cores under load differ by ~10-20 C): one far above
        // the middle of the others is not a reading. With too few sensors to compare, a chip sensor at a level where
        // it would be throttling hard while the phone is cool and the battery cold is not one either.
        fun plausible(list: ArrayList<Zone>): List<File> {
            val median = list.map { it.c }.sorted().let { if (it.isEmpty()) 0.0 else it[it.size / 2] }
            return list.filter { z ->
                val why = when {
                    list.size >= 3 && z.c > median + 25.0 -> "far above the other sensors of its kind (middle ${fmt(median)})"
                    cool && z.c >= 95.0 && batt != null && batt < 40.0 && z.c > batt + 55.0 ->
                        "too hot for a cool phone (battery ${fmt(batt)})"
                    else -> null
                }
                if (why != null) left.add("${z.type} ${fmt(z.c)} ($why)")
                why == null
            }.map { it.file }
        }
        val cpuFiles = plausible(cpu)
        val gpuFiles = plausible(gpu).toMutableList()
        val kgsl = File("/sys/class/kgsl/kgsl-3d0/temp")
        val kgslC = if (gpuFiles.isEmpty()) readTempC(kgsl) else null
        if (kgslC != null) gpuFiles.add(kgsl)
        cpuTempZones = cpuFiles
        gpuTempZones = gpuFiles
        fun names(list: ArrayList<Zone>, kept: List<File>) =
            list.filter { kept.contains(it.file) }.joinToString(", ") { "${it.type} ${fmt(it.c)}" }.ifEmpty { "none" }
        CyPortJni.nativeLogLine(
            "Temperature sensors: CPU = max of ${cpuFiles.size} (${names(cpu, cpuFiles)}) | GPU = max of ${gpuFiles.size} (" +
                (if (kgslC != null) "kgsl-3d0 ${fmt(kgslC)}" else names(gpu, gpuFiles)) + ")" +
                (if (left.isNotEmpty()) " | left out: ${left.joinToString(", ")}" else ""),
        )
    }

    /** Sensor value in degrees C (sysfs reports millidegrees on Qualcomm, degrees on some sensors). */
    /**
     * Once per run, into the runtime log: the launcher's game file check that let this start through, and how the
     * previous game process ended. A log that stops without a crash report (friends' logs 2026-11-30 and 2026-12-03:
     * the first intro frames, then back to the launcher) can be an outside kill, the game's own exit or a lost tail;
     * the system keeps the reason (ApplicationExitInfo), so the next run's log says which it was.
     */
    private fun logStartFacts() {
        intent.getStringExtra(EXTRA_FILES_CHECK)?.takeIf { it.isNotEmpty() }?.let {
            CyPortJni.nativeLogLine("Launcher file check before this start: $it")
        }
        try {
            val am = getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val me = android.os.Process.myPid()
            val prev = am.getHistoricalProcessExitReasons(packageName, 0, 16)
                .firstOrNull { it.processName.endsWith(":game") && it.pid != me }
            if (prev == null) {
                CyPortJni.nativeLogLine("Previous game process: no exit record kept by the system")
                return
            }
            val reason = when (prev.reason) {
                android.app.ApplicationExitInfo.REASON_EXIT_SELF -> "EXIT_SELF (the process called exit)"
                android.app.ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED (killed by a signal)"
                android.app.ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY (low memory killer)"
                android.app.ApplicationExitInfo.REASON_CRASH -> "CRASH (Java)"
                android.app.ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH_NATIVE"
                android.app.ApplicationExitInfo.REASON_ANR -> "ANR"
                android.app.ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "INITIALIZATION_FAILURE"
                android.app.ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "PERMISSION_CHANGE"
                android.app.ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE_RESOURCE_USAGE"
                android.app.ApplicationExitInfo.REASON_USER_REQUESTED -> "USER_REQUESTED"
                android.app.ApplicationExitInfo.REASON_USER_STOPPED -> "USER_STOPPED"
                android.app.ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "DEPENDENCY_DIED"
                android.app.ApplicationExitInfo.REASON_OTHER -> "OTHER"
                else -> "reason ${prev.reason}"
            }
            val at = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(java.util.Date(prev.timestamp))
            CyPortJni.nativeLogLine(
                "Previous game process (pid ${prev.pid}) ended at $at: $reason, status ${prev.status}" +
                    " (for SIGNALED / CRASH_NATIVE the signal number), importance ${prev.importance}," +
                    " rss ${prev.rss / 1024} MiB, pss ${prev.pss / 1024} MiB" +
                    (prev.description?.let { " | $it" } ?: ""),
            )
        } catch (e: Exception) {
            CyPortJni.nativeLogLine("Previous game process: exit record not readable ($e)")
        }
    }

    private fun readTempC(f: File): Double? = try {
        val raw = f.readText().trim().toLong()
        val c = if (raw > 1000 || raw < -1000) raw / 1000.0 else raw.toDouble()
        if (c > -40.0 && c < 150.0) c else null
    } catch (_: Exception) {
        null
    }

    private fun maxTempC(zones: List<File>?): Double? = zones?.mapNotNull { readTempC(it) }?.maxOrNull()

    /**
     * Colour of a temperature: green, yellow, orange, red. Chip sensors (CPU / GPU) by where Snapdragon parts start
     * and keep throttling (~85-95 °C); the battery by Android's own limits for charging and warnings (~40-45 °C).
     */
    private fun tempColor(c: Double, battery: Boolean): Int {
        val (warm, hot, crit) = if (battery) Triple(38.0, 42.0, 45.0) else Triple(70.0, 85.0, 95.0)
        return when {
            c >= crit -> 0xFFFF4A5A.toInt()
            c >= hot -> 0xFFFF9F1C.toInt()
            c >= warm -> 0xFFFCEE0A.toInt()
            else -> 0xFF9CFF57.toInt()
        }
    }

    /**
     * CPU / GPU / battery temperatures for the FPS line, each in its own colour. The system thermal status is not
     * shown; it goes to the log when it changes.
     */
    private fun updateTemps() {
        if (cpuTempZones == null) {
            findTempZones()
            logStartFacts()
        }
        val battery = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val battTenths = battery?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
        val cpu = maxTempC(cpuTempZones)
        val gpu = maxTempC(gpuTempZones)
        val batt = if (battTenths != Int.MIN_VALUE) battTenths / 10.0 else null
        val sb = SpannableStringBuilder()
        fun add(label: String, c: Double?, isBattery: Boolean) {
            sb.append(if (sb.isEmpty()) "  " else " ").append(label).append(' ')
            if (c == null) {
                sb.append("—")
                return
            }
            val start = sb.length
            sb.append(String.format(Locale.US, "%.0f°", c))
            sb.setSpan(ForegroundColorSpan(tempColor(c, isBattery)), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        add("CPU", cpu, false)
        add("GPU", gpu, false)
        add(tr("BAT", "АКБ"), batt, true)
        // Battery charge: on a nearly empty battery the phone's battery limiter lowers GPU / CPU clocks with no thermal
        // status at all (log 20261201_160858: 2 %, every shader 20-25 % slower than an hour before on a hotter phone).
        val level = battery?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = battery?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) level * 100 / scale else -1
        val plugged = (battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val saver = pm.isPowerSaveMode
        if (pct in 0..15 && !plugged) {
            val start = sb.length
            sb.append(" $pct%")
            sb.setSpan(ForegroundColorSpan(0xFFFF4A5A.toInt()), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        tempsText = sb
        val batteryKey = "${when { pct < 0 -> -1; pct <= 5 -> 5; pct <= 10 -> 10; pct <= 15 -> 15; pct <= 20 -> 20; else -> 100 }}" +
            "/$plugged/$saver"
        if (batteryKey != lastBatteryKey) {
            CyPortJni.nativeLogLine(
                "Battery: ${if (pct >= 0) "$pct %" else "?"}, ${if (plugged) "charging" else "not charging"}, power " +
                    "saver ${if (saver) "ON" else "off"}" +
                    if (pct in 0..15 && !plugged) " - LOW: the phone may lower GPU / CPU clocks to protect the battery " +
                        "(fps drops with no thermal status)" else "",
            )
            lastBatteryKey = batteryKey
        }
        val status = pm.currentThermalStatus
        if (status != lastThermalStatus) {
            val name = when (status) {
                PowerManager.THERMAL_STATUS_NONE -> "none"
                PowerManager.THERMAL_STATUS_LIGHT -> "light"
                PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                PowerManager.THERMAL_STATUS_SEVERE -> "severe"
                PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
                else -> "shutdown"
            }
            val f = { c: Double? -> if (c != null) String.format(Locale.US, "%.1f", c) else "-" }
            CyPortJni.nativeLogLine(
                "Thermal status ${if (lastThermalStatus < 0) "at start" else "changed"}: $name " +
                    "(CPU ${f(cpu)} C, GPU ${f(gpu)} C, battery ${f(batt)} C)",
            )
            lastThermalStatus = status
        }
    }

    /** Resident memory of this process (the game), bytes. */
    private fun readProcessRss(): Long = try {
        val pages = File("/proc/self/statm").readText().trim().split(' ')[1].toLong()
        pages * Os.sysconf(OsConstants._SC_PAGESIZE)  // 4 KiB or 16 KiB pages
    } catch (_: Exception) {
        0L
    }

    /** CPU / GPU / RAM line, refreshed once a second (rates over that second). */
    private fun updateLoadLine() {
        val now = SystemClock.elapsedRealtime()
        val cpuMs = Process.getElapsedCpuTime()
        val gpuBusyNs = perfStats[3]
        val gpuQueueNs = perfStats[6]
        val dtMs = now - lastLoadWallMs
        if (lastLoadWallMs != 0L && dtMs > 0) {
            // Apps cannot read /proc/stat since Android 8: CPU is this process's load over all cores.
            val cpuPct = ((cpuMs - lastCpuMs) * 100L / (dtMs * cores)).coerceIn(0L, 100L)
            val coresBusy = (cpuMs - lastCpuMs).toDouble() / dtMs
            // GPU load: kgsl sysfs (system-wide) where the device lets apps read it; otherwise how long our own
            // command buffers kept the GPU busy over wall time: GPU timestamps with performance diagnostics on, the
            // submit -> completion spans the runtime always tracks otherwise.
            val kgsl = readKgslBusy()
            val tsNs = gpuBusyNs - lastGpuBusyNs
            val busyNs = if (perfDiag && tsNs > 0L) tsNs else gpuQueueNs - lastGpuQueueNs
            val gpuPct = kgsl?.toLong() ?: (busyNs / 10_000L / dtMs).coerceIn(0L, 100L)
            val gpuStr = "$gpuPct%"
            activityManager.getMemoryInfo(memInfo)
            val usedB = memInfo.totalMem - memInfo.availMem
            val ramPct = if (memInfo.totalMem > 0) usedB * 100L / memInfo.totalMem else 0L
            val gb = 1024.0 * 1024.0 * 1024.0
            loadText.text = String.format(
                Locale.US,
                tr("Game CPU: %d%% (%.1f cores) | GPU: %s | RAM: %d%% (%.1f/%.1f GB, game %.1f GB)", "CPU игры: %d%% (%.1f ядра) | GPU: %s | ОЗУ: %d%% (%.1f/%.1f ГБ, игра %.1f ГБ)"),
                cpuPct, coresBusy, gpuStr, ramPct, usedB / gb, memInfo.totalMem / gb, readProcessRss() / gb,
            )
        }
        lastLoadWallMs = now
        lastCpuMs = cpuMs
        lastGpuBusyNs = gpuBusyNs
        lastGpuQueueNs = gpuQueueNs
    }

    private lateinit var startupText: TextView
    private val startupProgress = IntArray(3)
    private var startupSinceMs = 0L
    private var gfxApplied = false

    /** The centred note of the start-up phase; gone for good once the game has presented a frame. */
    private fun updateStartupNote(frames: Long) {
        if (startupText.visibility != View.VISIBLE) return
        if (frames > 0) {
            startupText.visibility = View.GONE
            return
        }
        if (startupSinceMs == 0L) startupSinceMs = SystemClock.elapsedRealtime()
        val secs = (SystemClock.elapsedRealtime() - startupSinceMs) / 1000
        CyPortJni.nativeGetStartupProgress(startupProgress)
        val (stage, done, total) = startupProgress
        val pct = if (total > 0) " ${done * 100L / total} %" else ""
        startupText.text = when (stage) {
            1 -> tr("Shader warm-up: preparing $done / $total$pct\nnot frozen: the driver is compiling ahead of time", "Прогрев шейдеров: подготовка $done / $total$pct\nэто не зависание — драйвер компилирует заранее")
            2 -> tr("Shader warm-up: compiling $done / $total$pct\nnot frozen: the game will run without stutter afterwards", "Прогрев шейдеров: компиляция $done / $total$pct\nэто не зависание — потом игра пойдёт без рывков")
            3 -> tr("Loading the game into memory…", "Загрузка игры в память…")
            4 -> tr("The game is starting… $secs s", "Игра запускается… $secs с")
            else -> tr("Starting… $secs s", "Запуск… $secs с")
        }
    }

    private val perfUpdater = object : Runnable {
        override fun run() {
            if (!launched) return
            CyPortJni.nativeGetPerfStats(perfStats)
            val fpsX10 = perfStats[0]
            val frames = perfStats[1]
            val fpsStr = "${fpsX10 / 10}.${fpsX10 % 10}"
            // Average frame time over the same window the FPS is measured on.
            val msStr = if (fpsX10 > 0) String.format(Locale.US, tr("%.1f ms", "%.1f мс"), 10_000.0 / fpsX10) else tr("— ms", "— мс")
            // Frames added by frame generation, per second, over a window of at least a second.
            val nowMs = SystemClock.elapsedRealtime()
            if (nowMs - fgWindowMs >= 1000L) {
                fgRate = if (fgWindowMs != 0L) (perfStats[4] - fgWindowFrames) * 1000.0 / (nowMs - fgWindowMs) else 0.0
                fgWindowFrames = perfStats[4]
                fgWindowMs = nowMs
            }
            val fgStr = if (fgRate > 0.5) String.format(Locale.US, tr(" → %.1f with LSFG", " → %.1f с LSFG"), fpsX10 / 10.0 + fgRate) else ""
            val mode = hudMode
            // Temperatures (every 2 s) also when the HUD is off: their thermal-status log line keeps working.
            if (tick % 8 == 0) updateTemps()
            if (mode != LiveSettings.HUD_OFF) {
                // Frame count and draws per second are in the log ("Present frame" lines), not on screen.
                val fps = "FPS: $fpsStr$fgStr ($msStr)"
                overlayText.text = if (mode == LiveSettings.HUD_FPS) fps else SpannableStringBuilder(fps).append(tempsText)
            }
            showShaderStubs(perfStats[5])
            updateStartupNote(frames)
            updatePreferredDisplayMode()
            checkDisplayRate()
            // The saved presets of the game's graphics groups go in once the game can take them (its config system
            // exists and it draws); the runtime keeps them if the game applies its own settings later.
            if (!gfxApplied && frames > 0 && tick % 4 == 0) gfxApplied = GameGraphics.applyAll(live)
            // The load line keeps its counters current even while hidden (its rates are differences).
            if (tick % 4 == 0) updateLoadLine()
            tick++
            if (mode == LiveSettings.HUD_FULL_LOG) showRecentLog()
            perfHandler.postDelayed(this, 250L)
        }
    }

    /**
     * The display's current refresh rate (Display.refreshRate: the rate this app's frames are shown at, frame rate
     * overrides included) to the runtime when it changed. Read every HUD tick (250 ms), so a switch reaches frame
     * pacing within a quarter of a second.
     */
    private fun checkDisplayRate() {
        val hz = display?.refreshRate ?: return
        if (hz < 24f || hz > 480f) return
        if (kotlin.math.abs(hz - sentDisplayHz) < 0.5f) return
        sentDisplayHz = hz
        CyPortJni.nativeSetDisplayRate(hz)
    }

    /**
     * While the game runs, the display stays at its fastest mode at the current resolution (120 / 144 / 165 Hz ...
     * whatever the panel has), asked for twice:
     *  - the window's preferredDisplayModeId (the mode itself), and
     *  - a frame-rate vote on the game's surface (Surface.setFrameRate, FIXED_SOURCE, change always). The vote replaces
     *    the system's guess of the content's frame rate: without it adaptive-refresh panels follow the game's fps down
     *    and up (friend's log 2026-12-02, Motorola edge 70 max: 241 switches between 120 / 60 / 30 / 24 Hz in 17 min,
     *    30 Hz with a 30 fps limit, 24 Hz when the game fell to 24 fps), and every switch is a frame shown late or
     *    twice. A frame that misses a 30 Hz refresh waits 33 ms; at 120 Hz it waits 8 ms.
     * Frame generation needs the fast mode anyway (log 235340: FSR 3 FG at 60 Hz = 30 real frames). Both are
     * requests: the system's own limits win (the player's refresh-rate setting, battery saver, heat), and the rate the
     * display really runs at reaches frame pacing through checkDisplayRate. Not on the PSO compile screen.
     */
    private fun updatePreferredDisplayMode() {
        if (psoWarmupOnly || gameReturned) return
        val d = display ?: return
        val cur = d.mode
        val sameSize = d.supportedModes.filter {
            it.physicalWidth == cur.physicalWidth && it.physicalHeight == cur.physicalHeight
        }
        val fastest = sameSize.maxByOrNull { it.refreshRate } ?: return
        if (fastest.modeId != requestedModeId) {
            requestedModeId = fastest.modeId
            val lp = window.attributes
            lp.preferredDisplayModeId = fastest.modeId
            window.attributes = lp
            val rates = sameSize.map { String.format(Locale.US, "%.0f", it.refreshRate) }.distinct().joinToString(" / ")
            CyPortJni.nativeLogLine(
                String.format(
                    Locale.US,
                    "Display mode: the game runs at the fastest mode %d (%.0f Hz, %dx%d; modes at this size: %s Hz; " +
                        "now %.0f Hz), the game's surface votes for the same rate - the system may keep a lower rate " +
                        "(refresh-rate setting, battery saver, heat)",
                    fastest.modeId, fastest.refreshRate, cur.physicalWidth, cur.physicalHeight, rates, d.refreshRate,
                ),
            )
        }
        voteSurfaceFrameRate(fastest.refreshRate)
    }

    /** Frame-rate vote of the game's surface (see updatePreferredDisplayMode); again for every new surface. */
    private fun voteSurfaceFrameRate(hz: Float) {
        if (!::surfaceView.isInitialized) return
        val surface = surfaceView.holder.surface
        if (!surface.isValid) return
        if (surface === votedSurface && hz == votedSurfaceHz) return
        try {
            surface.setFrameRate(hz, Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE, Surface.CHANGE_FRAME_RATE_ALWAYS)
            votedSurface = surface
            votedSurfaceHz = hz
        } catch (e: Exception) {
            votedSurface = surface  // no retry every tick
            votedSurfaceHz = hz
            CyPortJni.nativeLogLine("Display mode: the surface's frame-rate vote failed: $e")
        }
    }

    /** Last runtime log lines into the HUD rows; the newest line is always in the bottom row. */
    private fun showRecentLog() {
        val lines = CyPortJni.nativeGetRecentLog(LOG_ROWS).split('\n')
        for (i in 0 until LOG_ROWS) {
            val src = i - (LOG_ROWS - lines.size)
            logRows[i].text = if (src >= 0) lines[src] else ""
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        L10n.load(this)  // the ":game" process: the language the launcher had when the game was started
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        perfDiag = intent.getBooleanExtra(EXTRA_PERF_DIAG, true)
        abFlags = intent.getIntExtra(EXTRA_AB_FLAGS, 0)
        psoWarmupOnly = intent.getBooleanExtra(EXTRA_PSO_WARMUP_ONLY, false)
        live = LiveSettings.load(this)
        activityManager = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
        }

        // The game renders at its NSScreen size (runtime DisplayConfig = the launcher's resolution choice). The
        // surface gets exactly that size and the view is fitted (aspect kept) and centered: the system compositor
        // scales it onto the screen with black bars, so the runtime draws straight into the swapchain with no
        // extra copy.
        gameWidth = intent.getIntExtra(EXTRA_RENDER_WIDTH, 1920).coerceIn(160, 7680)
        gameHeight = intent.getIntExtra(EXTRA_RENDER_HEIGHT, 1080).coerceIn(90, 4320)
        // Upscaler: the surface gets the (larger) output size; the runtime composites the game's smaller frame into
        // it with FSR 1 / SGSR 1 instead of leaving the scaling to the compositor.
        upscaler = intent.getIntExtra(EXTRA_UPSCALER, 0).let { if (it in 1..2) it else 0 }
        outputHeight = intent.getIntExtra(EXTRA_OUTPUT_HEIGHT, 1080)
        // Widescreen: the game gets a screen with the phone's own aspect ratio (about 20:9) instead of 16:9, so its
        // picture fills the whole width. It is a real wider view (the game supports ultrawide), not a stretch; the
        // height stays what the launcher chose, the width grows.
        baseGameWidth = gameWidth
        if (!psoWarmupOnly && live.widescreen) setWideSize(true)
        surfaceView = AspectSurfaceView(this, gameWidth, gameHeight)
        // The surface is either the render size (the phone scales it, the game draws straight into it) or the output
        // size (the runtime upscales into it). The settings panel switches between the two while the game runs.
        if (upscaler != 0 && !setUpscaleSurface(true)) upscaler = 0  // the panel is not larger than the render size
        if (upscaler == 0) setUpscaleSurface(false)
        if (!psoWarmupOnly) live.upscaler = upscaler  // what the panel shows as selected
        surfaceView.holder.addCallback(this)
        root.addView(
            surfaceView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
                Gravity.CENTER,
            ),
        )

        // No backdrop: the rows sit straight on the game picture, a dark outline-like shadow keeps them readable.
        val overlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 12, 24, 12)
        }
        fun makeRow(color: Int, size: Float): TextView = TextView(this).apply {
            setTextColor(color)
            textSize = size
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setShadowLayer(4f, 1.5f, 1.5f, 0xF0000000.toInt())
            maxLines = 1
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.END
        }
        overlayText = makeRow(0xFF00F0FF.toInt(), 12f).apply { text = "FPS: 0.0 | CyPort-Android // CP2077" }
        overlay.addView(overlayText)
        stubText = makeRow(0xFFFF4A5A.toInt(), 11f).apply { visibility = android.view.View.GONE }
        overlay.addView(stubText)
        loadText = makeRow(0xFF9CFF57.toInt(), 11f).apply { text = tr("Game CPU: — | GPU: — | RAM: —", "CPU игры: — | GPU: — | ОЗУ: —") }
        overlay.addView(loadText)
        repeat(LOG_ROWS) {
            val row = makeRow(0xFFB8C4D0.toInt(), 10f)
            logRows.add(row)
            overlay.addView(row)
        }
        hudBox = overlay
        val overlayLp = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.TOP or Gravity.START,
        )
        root.addView(overlay, overlayLp)
        applyHudMode()

        // What the runtime is busy with until the first frame: without it a long PSO warm-up or the game's own
        // start-up is a black screen that looks like a hang. Shown whatever the HUD mode is.
        startupText = TextView(this).apply {
            setTextColor(0xFFFCEE0A.toInt())
            textSize = 15f
            typeface = Typeface.MONOSPACE
            gravity = Gravity.CENTER
            setBackgroundColor(0xB00B0E14.toInt())
            setPadding(36, 24, 36, 24)
            text = tr("Starting…", "Запуск…")
        }
        root.addView(
            startupText,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.CENTER,
            ),
        )

        // On-screen controls over the whole window, one of two schemes: the gamepad (the game sees a connected
        // GCController) or touches as mouse and keyboard. Both gears open the settings panel; both layouts can be
        // edited (ControlLayout).
        controlLayout = ControlLayout.load(this)
        gamepadView = VirtualGamepadView(this, controlLayout)
        root.addView(
            gamepadView,
            FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT),
        )
        touchView = TouchControlsView(this, controlLayout)
        touchView.toGame = { x, y ->
            // The picture is the surface view (centred, its aspect kept): the touch as a fraction of it.
            val w = surfaceView.width.coerceAtLeast(1)
            val h = surfaceView.height.coerceAtLeast(1)
            android.graphics.PointF((x - surfaceView.x) / w, (y - surfaceView.y) / h)
        }
        root.addView(
            touchView,
            FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT),
        )
        applyPadSettings()
        gamepadView.onGearTap = { openSettings() }
        touchView.onGearTap = { openSettings() }
        editorBar = ControlsEditorBar(this) { finishLayoutEditor() }
        root.addView(editorBar.root, editorBar.layoutParams())

        settingsPanel = GameSettingsPanel(
            this,
            live,
            onUpscaler = { mode -> applyUpscaler(mode) },
            onWidescreen = { on -> applyWidescreen(on) },
            // Frame generation is LSFG only (0.1.235): it can be switched on in a run that shows the game and got a
            // Lossless.dll from the launcher.
            frameGenLaunched = !psoWarmupOnly && !intent.getStringExtra(EXTRA_LSFG_DLL).isNullOrEmpty(),
            onPadChanged = { applyPadSettings() },
            onEditLayout = { startLayoutEditor() },
            onHudChanged = { applyHudMode() },
            onExit = { quitGame() },
            onClosed = { activeControls().wake() },
        )
        root.addView(
            settingsPanel.root,
            FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT),
        )
        (getSystemService(Context.INPUT_SERVICE) as InputManager).registerInputDeviceListener(inputListener, perfHandler)
        refreshControllers(announce = false)

        setContentView(root)
        window.insetsController?.let { ctrl ->
            ctrl.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
            ctrl.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    private lateinit var surfaceView: AspectSurfaceView
    private var outputHeight = 1080
    /** Widescreen: the screen's aspect ratio the game renders at (0 = off, 16:9 sizes). */
    private var screenAspect = 0.0
    /** The surface has the output size (the runtime upscales into it) rather than the render size. */
    private var upscaleSurface = false
    private var lastSurfaceW = 0
    private var lastSurfaceH = 0

    /**
     * Gives the surface the upscaler's output size, or the render size. Output: the launcher's fixed 16:9 choice when
     * it is larger than the render size and fits the panel, otherwise the view's own pixels on the panel (OUTPUT_NATIVE: no second
     * scaling by the system compositor, which would blur what FSR 1 / SGSR 1 sharpened). Returns false (render size
     * kept) when the panel is not larger than the render size.
     */
    private fun setUpscaleSurface(on: Boolean): Boolean {
        val holder = surfaceView.holder
        if (on) {
            if (outputHeight != OUTPUT_NATIVE) {
                val (_, ow16, oh) = resolutionForHeight(outputHeight)
                val ow = if (screenAspect > 0.0) wideWidth(oh, screenAspect) else ow16
                // Taller than the panel: fall through to the panel's own pixels (see panelHeight).
                if (oh > gameHeight && oh <= panelHeight(windowManager)) {
                    holder.setFixedSize(ow, oh)
                    upscaleSurface = true
                    return true
                }
            }
            val b = windowManager.currentWindowMetrics.bounds
            if (minOf(b.width(), b.height()) > gameHeight) {
                holder.setSizeFromLayout()
                upscaleSurface = true
                return true
            }
        }
        holder.setFixedSize(gameWidth, gameHeight)
        upscaleSurface = false
        return !on
    }

    /** The launcher's 16:9 width for the chosen render height (gameWidth is wider with widescreen on). */
    private var baseGameWidth = 1920

    /** Sets gameWidth / screenAspect for widescreen on or off. False when the screen is not wider than 16:9. */
    private fun setWideSize(on: Boolean): Boolean {
        if (on) {
            val b = windowManager.currentWindowMetrics.bounds
            val aspect = maxOf(b.width(), b.height()).toDouble() / minOf(b.width(), b.height()).coerceAtLeast(1)
            if (aspect <= 16.0 / 9.0 + 0.01) return false
            screenAspect = aspect
            gameWidth = wideWidth(gameHeight, aspect)
        } else {
            screenAspect = 0.0
            gameWidth = baseGameWidth
        }
        return true
    }

    /**
     * The panel's widescreen switch while the game runs: the view and the surface take the new shape and the runtime
     * tells the game that its screen changed size (as macOS does on a window resize). A game that does not follow
     * keeps rendering the old size, fitted into the new surface with bars; the setting then applies at the next start.
     */
    private fun applyWidescreen(on: Boolean): Boolean {
        if (!setWideSize(on)) {
            Toast.makeText(this, tr("The screen is not wider than 16:9: nothing to change", "Экран не шире 16:9: менять нечего"), Toast.LENGTH_SHORT).show()
            return false
        }
        surfaceView.setAspect(gameWidth, gameHeight)
        setUpscaleSurface(upscaleSurface)
        CyPortJni.nativeSetDisplaySize(gameWidth, gameHeight)
        return true
    }

    /** The panel's upscaler choice: resizes the surface when needed and tells the runtime. False = not possible. */
    private fun applyUpscaler(mode: Int): Boolean {
        if (mode != 0 && !upscaleSurface && !setUpscaleSurface(true)) {
            Toast.makeText(this, tr("The render is not smaller than the screen: nothing to upscale", "Рендер не меньше экрана: растягивать нечего"), Toast.LENGTH_SHORT).show()
            return false
        }
        if (mode == 0 && upscaleSurface) setUpscaleSurface(false)
        upscaler = mode
        CyPortJni.nativeSetPresentUpscaler(mode)
        return true
    }

    /**
     * Shaders the runtime runs as empty stubs because GPU faults were blamed on them (shader_cache/v<N>/gpu_faults.txt).
     * The picture is then incomplete -- in 0.1.176-0.1.189 the volumetric fog was such a stub on Turnip for hours
     * without anyone noticing -- so it is shown in every HUD mode, and once as a toast for a hidden HUD.
     */
    private fun showShaderStubs(count: Long) {
        if (count <= 0L) return
        stubText.text = tr("⚠ Shaders stubbed after GPU faults: $count — the picture is incomplete (reset: launcher → Game graphics)", "⚠ Шейдеров-заглушек после сбоев GPU: $count — картинка неполная (сброс: лаунчер → Графика игры)")
        stubText.visibility = android.view.View.VISIBLE
        if (!stubToastShown) {
            stubToastShown = true
            Toast.makeText(this, tr("Shaders disabled after GPU faults: $count — the picture is incomplete. Reset: " +
                "launcher → \"Game graphics\".", "Отключено шейдеров после сбоев GPU: $count — картинка неполная. " +
                "Сброс: лаунчер → «Графика игры»."), Toast.LENGTH_LONG).show()
        }
    }

    /**
     * HUD rows by mode: off / the FPS line / + temperatures and the CPU / GPU / RAM load / + the last log lines. (The
     * per-core load and clock row of FULL was removed in 0.1.246 at the player's request.)
     */
    private fun applyHudMode() {
        val mode = hudMode
        hudBox.visibility = if (mode == LiveSettings.HUD_OFF) android.view.View.GONE else android.view.View.VISIBLE
        val full = if (mode >= LiveSettings.HUD_FULL) android.view.View.VISIBLE else android.view.View.GONE
        loadText.visibility = full
        val log = if (mode == LiveSettings.HUD_FULL_LOG) android.view.View.VISIBLE else android.view.View.GONE
        for (row in logRows) row.visibility = log
    }

    private fun touchSchemeOn(): Boolean = live.controlScheme == LiveSettings.SCHEME_TOUCH

    private fun activeControls(): EditableControlsView = if (touchSchemeOn()) touchView else gamepadView

    private fun applyPadSettings() {
        // One scheme on screen; the other one is released and hidden.
        val touch = touchSchemeOn()
        val shown = activeControls()
        val hidden: EditableControlsView = if (touch) gamepadView else touchView
        if (hidden.visibility == View.VISIBLE) hidden.reset()
        hidden.visibility = View.GONE
        shown.visibility = View.VISIBLE
        touchView.active = touch
        touchView.lookSens = live.lookSens
        // A real controller replaces the on-screen one; only the gear stays, and it always fades out then.
        val enabled = live.padEnabled && !physicalConnected
        gamepadView.controlsEnabled = enabled
        touchView.controlsEnabled = enabled
        val hideMs = live.padAutoHideSec * 1000L
        for (v in arrayOf(gamepadView, touchView)) {
            v.autoHideMs = if (physicalConnected && hideMs == 0L) 3000L else hideMs
            v.baseAlpha = live.padOpacity / 100f
        }
    }

    private fun openSettings() {
        if (::editorBar.isInitialized && editorBar.isShown) finishLayoutEditor()
        // Whatever was held on the controls is released: the panel takes the touches from here on.
        gamepadView.reset()
        touchView.reset()
        settingsPanel.show()
    }

    /** Layout editor for the scheme on screen: the controls stop reaching the game until Done. */
    private fun startLayoutEditor() {
        settingsPanel.hide()
        val v = activeControls()
        // Edit the full set even when a physical controller hid the buttons.
        v.controlsEnabled = true
        v.editing = true
        editorBar.show(v, if (touchSchemeOn()) tr("TOUCH", "КАСАНИЯ") else tr("GAMEPAD", "ГЕЙМПАД"))
    }

    private fun finishLayoutEditor() {
        if (!editorBar.isShown) return
        editorBar.hide()
        gamepadView.editing = false
        touchView.editing = false
        controlLayout.save(this)
        applyPadSettings()
    }

    // ---- real controllers (USB / Bluetooth) ----

    private val physicalPad = PhysicalGamepad(onModeButton = {
        if (settingsPanel.isShown) settingsPanel.hide() else openSettings()
    })
    private var physicalConnected = false
    private var physicalNames: List<String> = emptyList()
    private var lastControllerReport = ""

    private val inputListener = object : InputManager.InputDeviceListener {
        override fun onInputDeviceAdded(deviceId: Int) = refreshControllers(announce = true)
        override fun onInputDeviceRemoved(deviceId: Int) = refreshControllers(announce = true)
        override fun onInputDeviceChanged(deviceId: Int) = refreshControllers(announce = false)
    }

    /** Looks at the connected input devices; hides / restores the on-screen controller when a real one comes or goes. */
    private fun refreshControllers(announce: Boolean) {
        val report = PhysicalGamepad.report()
        if (report != lastControllerReport) {
            lastControllerReport = report
            CyPortJni.nativeLogLine(report)
        }
        val names = PhysicalGamepad.connected()
        val now = names.isNotEmpty()
        val changed = now != physicalConnected || names != physicalNames
        physicalNames = names
        if (now != physicalConnected) {
            physicalConnected = now
            // What the departed source was holding must not stay pressed in the game.
            if (now) {
                gamepadView.reset()
                touchView.reset()
            } else {
                physicalPad.reset()
            }
            applyPadSettings()
        }
        if (announce && changed) {
            Toast.makeText(
                this,
                if (now) tr("Controller: ${names.joinToString()} — touch controls hidden", "Контроллер: ${names.joinToString()} — сенсорное управление скрыто")
                else tr("Controller disconnected — touch controls are back", "Контроллер отключён — сенсорное управление возвращено"),
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        if (physicalPad.onKey(event)) return true
        return super.dispatchKeyEvent(event)
    }

    override fun dispatchGenericMotionEvent(ev: MotionEvent): Boolean {
        if (physicalPad.onMotion(ev)) return true
        return super.dispatchGenericMotionEvent(ev)
    }

    override fun onDestroy() {
        (getSystemService(Context.INPUT_SERVICE) as InputManager).unregisterInputDeviceListener(inputListener)
        super.onDestroy()
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        // A new layer behind the same Surface object: its frame-rate vote is set again on the next HUD tick.
        votedSurface = null
        if (launched) {
            // Back from the background (possibly in a recreated activity): hand the new surface to the running game.
            CyPortJni.nativeSurfaceAvailable(holder.surface)
            perfHandler.removeCallbacks(perfUpdater)
            perfHandler.postDelayed(perfUpdater, 250L)
            return
        }
        launched = true

        // The chosen render size, not the surface frame: the runtime hands it to the game as its screen size.
        val width = gameWidth
        val height = gameHeight

        val gameRoot = intent.getStringExtra(EXTRA_GAME_ROOT) ?: "/sdcard/cyport-android/game"
        val dataDir = intent.getStringExtra(EXTRA_DATA_DIR) ?: File(filesDir, "cp2077_data").absolutePath
        val logPath = intent.getStringExtra(EXTRA_LOG_PATH) ?: ""
        val alarmSec = intent.getIntExtra(EXTRA_ALARM_SEC, 15)
        val debugLog = intent.getBooleanExtra(EXTRA_DEBUG_LOG, false)
        val shaderDebug = intent.getBooleanExtra(EXTRA_SHADER_DEBUG, false)
        val psoWarmupOnly = this.psoWarmupOnly
        val vkDriverDir = intent.getStringExtra(EXTRA_VK_DRIVER_DIR) ?: ""
        val vkDriverLib = intent.getStringExtra(EXTRA_VK_DRIVER_LIB) ?: ""
        val tuDebug = intent.getStringExtra(EXTRA_TU_DEBUG) ?: ""
        val tuAutotune = intent.getStringExtra(EXTRA_TU_AUTOTUNE) ?: ""
        val ir3Debug = intent.getStringExtra(EXTRA_IR3_DEBUG) ?: ""
        val gpuTurbo = intent.getIntExtra(EXTRA_GPU_TURBO, LiveSettings.TURBO_OFF)
        val psoWarmup = intent.getBooleanExtra(EXTRA_PSO_WARMUP, true)
        val gpuBreadcrumbs = !psoWarmupOnly && intent.getBooleanExtra(EXTRA_GPU_BREADCRUMBS, false)
        val lsfgDll = if (psoWarmupOnly) "" else intent.getStringExtra(EXTRA_LSFG_DLL) ?: ""
        val displayHz = (display?.refreshRate ?: 60f).let { if (it >= 24f && it <= 480f) it else 60f }
        sentDisplayHz = displayHz  // the start value goes through nativeRunGame; changes through checkDisplayRate
        // Sharpness of both upscalers before the first frame (the panel changes them later).
        CyPortJni.nativeSetPresentSharpness(1, live.sharpFsr / 100f)
        CyPortJni.nativeSetPresentSharpness(2, live.sharpSgsr / 100f)
        CyPortJni.nativeSetFpsLimit(if (psoWarmupOnly) 0 else live.fpsLimit)
        CyPortJni.nativeSetLowLatency(!psoWarmupOnly && live.lowLatency)
        CyPortJni.nativeSetGameFg(live.gameFgEngine)
        CyPortJni.nativeSetMtlfxUpscaler(live.mtlfxUpscaler)
        CyPortJni.nativeSetAdpf(if (psoWarmupOnly) LiveSettings.ADPF_OFF else live.adpf)
        // Before the game reads hw.memsize: how much memory it is told the machine has (its pools scale with it).
        CyPortJni.nativeSetReportedMemoryMb(intent.getIntExtra(EXTRA_GAME_RAM_MB, 0))
        // Core restriction before the game's threads exist: they inherit it from this thread. The CPU count the game is
        // told is the number of cores left (runtime: device::usable_cpu_count).
        if (live.cpuMask != 0L) CyPortJni.nativeSetCpuAffinity(live.effectiveCpuMask())
        // The phone's SoC by name for the log and for the CPU name the game reads (one table: SocNames.kt).
        CyPortJni.nativeSetSocName(SocNames.brand())
        perfHandler.postDelayed(perfUpdater, 250L)
        // Keeps the game process from being reclaimed first when another app comes to the front.
        if (!psoWarmupOnly) GameKeepAliveService.start(this)

        Thread({
            val code = CyPortJni.nativeRunGame(
                holder.surface,
                width,
                height,
                gameRoot,
                dataDir,
                logPath,
                alarmSec,
                debugLog,
                shaderDebug,
                psoWarmupOnly,
                vkDriverDir,
                vkDriverLib,
                tuDebug,
                gpuTurbo,
                psoWarmup,
                perfDiag,
                upscaler,
                tuAutotune,
                ir3Debug,
                lsfgDll,
                live.frameGen,
                live.fgFlow,
                live.fgPerformance,
                displayHz,
                abFlags,
                gpuBreadcrumbs,
            )
            // The runtime is gone once nativeRunGame returned (it saved the pipeline cache and flushed the log
            // itself): nothing native may be called from here on.
            gameReturned = true
            runOnUiThread {
                if (psoWarmupOnly) {
                    // Leave the summary (last log lines) on screen for a moment.
                    launched = false
                    showRecentLog()
                    overlayText.text = if (code == 0) tr("PSO compilation finished", "Компиляция PSO завершена") else tr("PSO compilation: error ($code)", "Компиляция PSO: ошибка ($code)")
                    perfHandler.postDelayed({
                        finish()
                        Process.killProcess(Process.myPid())
                    }, 4000L)
                } else {
                    overlayText.text = tr("Exited with code $code — the log is saved.", "Завершено с кодом: $code — лог сохранён.")
                    GameKeepAliveService.stop(this)
                    finish()
                    Process.killProcess(Process.myPid())
                }
            }
        }, "CyPortGame").start()
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        // A size change of the surface the game already draws into (the upscaler was switched in the panel): the
        // runtime rebuilds its swapchain at the new size. The first call after a (re)creation only records the size.
        if (launched && lastSurfaceW != 0 && (width != lastSurfaceW || height != lastSurfaceH)) {
            CyPortJni.nativeSurfaceResized(width, height)
        }
        lastSurfaceW = width
        lastSurfaceH = height
    }

    override fun onPause() {
        super.onPause()
        // Fingers lifted while backgrounded never deliver ACTION_UP: release everything in the game.
        if (::gamepadView.isInitialized) gamepadView.reset()
        if (::touchView.isInitialized) touchView.reset()
        // A layout being edited is kept even if the app is closed from the background.
        if (::editorBar.isInitialized && editorBar.isShown) controlLayout.save(this)
        if (launched) physicalPad.reset()
        if (launched) CyPortJni.nativeSetAppFocused(false)
    }

    override fun onResume() {
        super.onResume()
        if (launched) CyPortJni.nativeSetAppFocused(true)
    }

    // Memory pressure (docs/runtime-audit.md V1): the GPU allocator frees its empty blocks. The call only wakes the
    // runtime's allocator thread, so it is safe on the UI thread.
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (launched) CyPortJni.nativeTrimMemory(level)
    }

    // Android lets no thread touch the surface once this returns: the runtime releases its swapchain inside the call
    // (waits for the GPU to go idle, a frame at most; docs/runtime-audit.md V1).
    override fun surfaceDestroyed(holder: SurfaceHolder) {
        if (launched && !gameReturned) CyPortJni.nativeSurfaceLost()
    }

    private var lastBackMs = 0L

    @Volatile
    private var gameReturned = false
    private var quitting = false

    /**
     * Ends the game process. The runtime first writes the pipeline cache (if it gained entries) and the tail of the
     * log; before 0.1.96 the process was killed at once and both were lost. A 6 s timer ends the process anyway if
     * the native side does not come back.
     */
    private fun quitGame() {
        if (quitting) return
        quitting = true
        overlayText.text = tr("Quitting: saving the shader cache and the log…", "Выход: сохраняю кэш шейдеров и лог…")
        perfHandler.postDelayed({ Process.killProcess(Process.myPid()) }, 6000L)
        Thread({
            try {
                if (launched && !gameReturned) CyPortJni.nativeShutdown()
            } catch (_: Throwable) {
            }
            GameKeepAliveService.stop(this)
            runOnUiThread {
                finish()
                Process.killProcess(Process.myPid())
            }
        }, "CyPortQuit").start()
    }

    /**
     * Back closes the settings panel when it is open; otherwise it exits the game, and only when pressed twice within
     * 2 s (a stray edge swipe must not kill it).
     */
    private fun handleBack() {
        if (::editorBar.isInitialized && editorBar.isShown) {
            finishLayoutEditor()
            return
        }
        if (::settingsPanel.isInitialized && settingsPanel.isShown) {
            settingsPanel.hide()
            return
        }
        val now = SystemClock.elapsedRealtime()
        if (now - lastBackMs < 2000L) {
            quitGame()
            return
        }
        lastBackMs = now
        Toast.makeText(this, tr("Press Back again to quit the game", "Нажмите «Назад» ещё раз, чтобы выйти из игры"), Toast.LENGTH_SHORT).show()
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        handleBack()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_BACK) {
            handleBack()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }
}
