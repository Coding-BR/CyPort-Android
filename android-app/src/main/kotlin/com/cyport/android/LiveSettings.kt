package com.cyport.android

import android.content.Context
import java.io.File
import java.util.Properties

/**
 * Settings that the in-game panel (GameSettingsPanel) changes while the game runs and the launcher shows as well.
 *
 * The launcher and the game live in two processes (":game"), and SharedPreferences keeps one in-memory copy per
 * process: a value written by the game would be overwritten by the launcher's stale copy on its next save. These
 * values therefore live in a small file of their own that both sides read from disk every time they need it and
 * replace atomically (write + rename) when they change it.
 */
class LiveSettings {
    /** Present-time upscaler: 0 = off (bilinear), 1 = FSR 1, 2 = SGSR 1. */
    var upscaler = 0
    /** Sharpness in percent, kept per upscaler (their scales differ): FSR 1 default 90 = 0.2 stops, SGSR 1 100 = 2.0. */
    var sharpFsr = 90
    var sharpSgsr = 100
    /**
     * Implementation of the game's own MetalFX upscaler (its "MetalFX" resolution scaling; 0.1.237): MTLFX_OURS (the
     * port's TAAU + RCAS) or MTLFX_SGSR2 (Snapdragon Game Super Resolution 2).
     */
    var mtlfxUpscaler = MTLFX_OURS
    /**
     * Adreno GPU Turbo: TURBO_OFF, TURBO_MAX_CLOCK (KGSL power constraint, 0.1.236), TURBO_KEEP_AWAKE (KGSL PWRCTRL, the
     * on / off switch of 0.1.98-0.1.235). Values = gfx::vk::kGpuTurbo* of runtime/graphics/vulkan/gpu_turbo.hpp.
     */
    var gpuTurbo = TURBO_OFF
    /**
     * ADPF performance hint session: ADPF_OFF, ADPF_ON, ADPF_EFFICIENT (on + prefer power efficiency). On by default
     * since 0.1.246 (the player's wish); a saved value is kept.
     */
    var adpf = ADPF_ON
    /**
     * Low latency without frame generation. Off by default: when the GPU is the limit it costs fps (logs 204159 /
     * 204758: about 6 fps); up to 0.1.197 the runtime had it on unless the marker cyport_no_low_latency existed.
     */
    var lowLatency = false
    /** On-screen controller: shown at all, seconds without a touch before it fades out (0 = never), opacity %. */
    var padEnabled = true
    var padAutoHideSec = 5
    var padOpacity = 80
    /**
     * On-screen control scheme (0.1.257): SCHEME_PAD (the virtual gamepad) or SCHEME_TOUCH (touches as the game's mouse
     * and keyboard, TouchControlsView). The settings above apply to both.
     */
    var controlScheme = SCHEME_PAD
    /** Look sensitivity of the touch scheme's swipe, percent. */
    var lookSens = 100
    /** HUD rows over the game: HUD_OFF .. HUD_FULL_LOG. The FPS line by default since 0.1.246 (was FULL + LOG). */
    var hudMode = HUD_FPS
    /**
     * Frame generation (LSFG, needs the player's Lossless.dll): 0 = off, 2 = x2, 3 = x3; LSFG's flow scale in percent;
     * the mode (true = LSFG's performance chain, false = its quality chain). (0.1.209-0.1.234 an engine choice offered
     * WFG and Win-FG as well; removed in 0.1.235.)
     */
    var frameGen = 0
    var fgFlow = 50
    var fgPerformance = true
    /**
     * The game's own frame generation (its Frame Generation setting, "MetalFX"; 0.1.201): what makes the generated
     * frame (GAME_FG_CHOICES). Every generator interpolates: the frame lies between the previous and the real frame
     * and is shown before it, as MetalFX does (the extrapolation switch, 0.1.201-0.1.234, was removed in 0.1.235).
     */
    var gameFgEngine = GAME_FG_AUTO
    /** CPU cores the game may run on: bit i = core i; 0 = all cores (no restriction). */
    var cpuMask = 0L
    /** Frame rate limit of the game in fps, 0 = off. */
    var fpsLimit = 0
    /** The game renders at the screen's own aspect ratio (full width) instead of 16:9. */
    var widescreen = false
    /**
     * Presets of the game's own graphics groups (GameGraphics): group id -> label of the chosen level. A group that
     * is not here runs at its last level ("ultra": the game decides).
     */
    val gfxLevels = HashMap<String, String>()
    /** Crowd and traffic, percent of what the game spawns (GameGraphics.applyPopulation); 100 = the game decides. */
    var population = 100

    fun gfxLevel(g: GameGraphics.Group): Int {
        val saved = gfxLevels[g.id] ?: return g.ultra
        return g.levels.indexOfFirst { it.matches(saved) }.let { if (it < 0) g.ultra else it }
    }

    fun setGfxLevel(g: GameGraphics.Group, level: Int) {
        if (level >= g.ultra) gfxLevels.remove(g.id) else gfxLevels[g.id] = g.levels[level.coerceAtLeast(0)].key
    }

    /** "off" or "30 fps". */
    fun fpsLimitLabel(): String = if (fpsLimit == 0) tr("off", "выкл") else "$fpsLimit fps"

    /** The mask to hand to the kernel: the chosen cores, or all of them when nothing is restricted. */
    fun effectiveCpuMask(): Long = if (cpuMask == 0L) allCoresMask() else cpuMask

    fun coreEnabled(i: Int): Boolean = (effectiveCpuMask() shr i) and 1L == 1L

    /** Flips core i; false (nothing changed) when it is the last enabled one. */
    fun toggleCore(i: Int): Boolean {
        val mask = effectiveCpuMask() xor (1L shl i)
        if (mask == 0L) return false
        cpuMask = if (mask == allCoresMask()) 0L else mask
        return true
    }

    fun cpuSummary(): String =
        if (cpuMask == 0L) tr("all $CPU_COUNT", "все $CPU_COUNT")
        else tr("${java.lang.Long.bitCount(cpuMask)} of $CPU_COUNT", "${java.lang.Long.bitCount(cpuMask)} из $CPU_COUNT")

    fun sharpness(mode: Int): Int = if (mode == 1) sharpFsr else sharpSgsr

    fun setSharpness(mode: Int, percent: Int) {
        val v = percent.coerceIn(0, 100)
        if (mode == 1) sharpFsr = v else if (mode == 2) sharpSgsr = v
    }

    fun save(ctx: Context) {
        val p = Properties()
        p.setProperty(K_UPSCALER, upscaler.toString())
        p.setProperty(K_SHARP_FSR, sharpFsr.toString())
        p.setProperty(K_SHARP_SGSR, sharpSgsr.toString())
        p.setProperty(K_MTLFX_UPSCALER, mtlfxUpscaler.toString())
        p.setProperty(K_GPU_TURBO, gpuTurbo.toString())
        p.setProperty(K_ADPF, adpf.toString())
        p.setProperty(K_LOW_LATENCY, lowLatency.toString())
        p.setProperty(K_PAD_ENABLED, padEnabled.toString())
        p.setProperty(K_PAD_AUTOHIDE, padAutoHideSec.toString())
        p.setProperty(K_PAD_OPACITY, padOpacity.toString())
        p.setProperty(K_CONTROL_SCHEME, controlScheme.toString())
        p.setProperty(K_LOOK_SENS, lookSens.toString())
        p.setProperty(K_HUD_MODE, hudMode.toString())
        p.setProperty(K_FRAME_GEN, frameGen.toString())
        p.setProperty(K_FG_FLOW, fgFlow.toString())
        p.setProperty(K_FG_PERF, fgPerformance.toString())
        p.setProperty(K_GAME_FG_ENGINE, gameFgEngine.toString())
        p.setProperty(K_CPU_MASK, cpuMask.toString())
        p.setProperty(K_FPS_LIMIT, fpsLimit.toString())
        p.setProperty(K_WIDESCREEN, widescreen.toString())
        for ((id, label) in gfxLevels) p.setProperty(K_GFX_PREFIX + id, label)
        p.setProperty(K_POPULATION, population.toString())
        val target = file(ctx)
        val tmp = File(target.parentFile, target.name + ".tmp")
        try {
            tmp.outputStream().use { p.store(it, "CyPort-Android live settings") }
            if (!tmp.renameTo(target)) {
                target.delete()
                tmp.renameTo(target)
            }
        } catch (_: Exception) {
            tmp.delete()
        }
    }

    companion object {
        const val HUD_OFF = 0
        const val HUD_FPS = 1
        const val HUD_FULL = 2
        const val HUD_FULL_LOG = 3
        // Label lists are getters: they follow the interface language (L10n).
        val HUD_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), "FPS", tr("FULL", "ПОЛНЫЙ"), tr("+ LOG", "+ ЛОГ"))
        const val SCHEME_PAD = 0
        const val SCHEME_TOUCH = 1
        val SCHEME_LABELS get() = listOf(tr("GAMEPAD", "ГЕЙМПАД"), tr("TOUCH", "КАСАНИЯ"))
        const val LOOK_SENS_MIN = 20
        const val LOOK_SENS_MAX = 300
        val AUTO_HIDE_SECONDS = listOf(0, 3, 5, 10)
        val AUTO_HIDE_LABELS get() = listOf(tr("NEVER", "НЕТ"), tr("3 S", "3 С"), tr("5 S", "5 С"), tr("10 S", "10 С"))
        val FRAME_GEN_VALUES = listOf(0, 2, 3)
        val FRAME_GEN_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), "X2", "X3")
        val FG_FLOW_VALUES = listOf(25, 50, 75, 100)
        const val ADPF_OFF = 0
        const val ADPF_ON = 1
        const val ADPF_EFFICIENT = 2
        val ADPF_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), tr("ON", "ВКЛ"), tr("ECO", "ЭКОНОМ"))
        const val MTLFX_OURS = 0
        const val MTLFX_SGSR2 = 1
        val MTLFX_LABELS get() = listOf(tr("OURS", "НАШ"), "SGSR 2")
        const val TURBO_OFF = 0
        const val TURBO_MAX_CLOCK = 1
        const val TURBO_KEEP_AWAKE = 2
        val TURBO_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), tr("MAX CLOCK", "МАКС. ЧАСТОТА"), tr("AWAKE", "НЕ СПАТЬ"))
        /** What the launcher's status box and the HUD say for a GPU Turbo mode ("" = off). */
        fun turboLabel(mode: Int): String = when (mode) {
            TURBO_MAX_CLOCK -> tr("MAX CLOCK", "МАКС. ЧАСТОТА")
            TURBO_KEEP_AWAKE -> tr("AWAKE", "НЕ СПАТЬ")
            else -> ""
        }
        const val GAME_FG_AUTO = 0
        const val GAME_FG_CAMERA = 1
        const val GAME_FG_VECTORS = 2
        const val GAME_FG_LSFG = 3
        /**
         * What the generator segment offers, in order (0.1.202). METALFX = the game's motion vectors when it gives
         * them (MetalFX upscaler on), the camera otherwise - what MetalFX itself does with those inputs. "Vectors
         * only" (GAME_FG_VECTORS) behaved the same and is gone from the choice; a saved one loads as METALFX.
         */
        val GAME_FG_CHOICES = listOf(GAME_FG_AUTO, GAME_FG_CAMERA, GAME_FG_LSFG)
        /** The third generator is LSFG ("FG ENGINE" 0.1.209-0.1.234, while WFG / Win-FG could take its place). */
        val GAME_FG_LABELS get() = listOf("METALFX", tr("CAMERA", "КАМЕРА"), "LSFG")
        fun gameFgIndex(engine: Int): Int = GAME_FG_CHOICES.indexOf(engine).coerceAtLeast(0)

        private const val K_UPSCALER = "upscaler"
        private const val K_SHARP_FSR = "sharp_fsr"
        private const val K_SHARP_SGSR = "sharp_sgsr"
        private const val K_MTLFX_UPSCALER = "mtlfx_upscaler"
        private const val K_GPU_TURBO = "gpu_turbo"
        private const val K_ADPF = "adpf"
        private const val K_LOW_LATENCY = "low_latency"
        private const val K_PAD_ENABLED = "pad_enabled"
        private const val K_PAD_AUTOHIDE = "pad_autohide_sec"
        private const val K_PAD_OPACITY = "pad_opacity"
        private const val K_CONTROL_SCHEME = "control_scheme"
        private const val K_LOOK_SENS = "look_sens"
        private const val K_HUD_MODE = "hud_mode"
        private const val K_FRAME_GEN = "frame_gen"
        private const val K_FG_FLOW = "fg_flow"
        private const val K_FG_PERF = "fg_performance"
        // ("fg_engine" and "game_fg_extrapolate2" of 0.1.202-0.1.234 are no longer read; the next save drops them.)
        private const val K_GAME_FG_ENGINE = "game_fg_engine"
        private const val K_CPU_MASK = "cpu_mask"
        private const val K_FPS_LIMIT = "fps_limit"
        private const val K_WIDESCREEN = "widescreen"
        private const val K_GFX_PREFIX = "gfx."
        private const val K_POPULATION = "gfx_population"

        /**
         * The limit slider moves in steps of [FPS_STEP]: its lowest position means "off", the rest are frames per
         * second (10, 15, ... 120: up to the refresh rate of a 120 Hz panel; before 0.1.182 the top was 60).
         */
        const val FPS_LIMIT_MIN = 10
        const val FPS_LIMIT_MAX = 120
        const val FPS_STEP = 5
        const val FPS_SLIDER_OFF = FPS_LIMIT_MIN - FPS_STEP
        fun fpsFromSlider(pos: Int): Int = if (pos < FPS_LIMIT_MIN) 0 else pos.coerceAtMost(FPS_LIMIT_MAX)
        fun fpsToSlider(fps: Int): Int =
            if (fps == 0) FPS_SLIDER_OFF
            else ((fps + FPS_STEP / 2) / FPS_STEP * FPS_STEP).coerceIn(FPS_LIMIT_MIN, FPS_LIMIT_MAX)
        fun fpsSliderText(pos: Int): String = if (pos < FPS_LIMIT_MIN) tr("off", "выкл") else "$pos fps"

        /** Cores of this device (at most 64 fit the mask). */
        val CPU_COUNT: Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 64)

        /** Mask with every core of this device set. */
        fun allCoresMask(): Long = if (CPU_COUNT >= 64) -1L else (1L shl CPU_COUNT) - 1L

        /** "CPU 7\n3.2 GHz" for every core: the labels of the core picker (launcher and in-game panel). */
        fun coreLabels(): List<String> = (0 until CPU_COUNT).map { i ->
            val mhz = coreMaxMhz(i)
            if (mhz > 0) "CPU $i\n" + String.format(java.util.Locale.US, tr("%.1f GHz", "%.1f ГГц"), mhz / 1000.0)
            else "CPU $i"
        }

        /**
         * This phone's core classes by maximum clock, slowest first: "8 cores: 2×2.0 + 2×2.8 + 3×3.0 + 1×3.2 GHz" on a
         * Snapdragon 8s Gen 4; "8 cores" when sysfs does not tell the clocks.
         */
        fun coreClassesText(): String {
            val n = CPU_COUNT
            val ru = when {
                n % 10 == 1 && n % 100 != 11 -> "ядро"
                n % 10 in 2..4 && n % 100 !in 12..14 -> "ядра"
                else -> "ядер"
            }
            val head = tr("$n cores", "$n $ru")
            val mhz = (0 until CPU_COUNT).map { coreMaxMhz(it) }
            if (mhz.all { it == 0 }) return head
            val classes = mhz.groupBy { it }.toSortedMap().entries.joinToString(" + ") { (m, cores) ->
                if (m == 0) "${cores.size}×?" else "${cores.size}×" + String.format(java.util.Locale.US, "%.1f", m / 1000.0)
            }
            return "$head: $classes " + tr("GHz", "ГГц")
        }

        /** Maximum frequency of core i in MHz (0 when sysfs does not tell): tells the big cores from the small ones. */
        fun coreMaxMhz(i: Int): Int = try {
            File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq").readText().trim().toInt() / 1000
        } catch (_: Exception) {
            0
        }

        private fun file(ctx: Context): File = File(ctx.filesDir, "live_settings.properties")

        /**
         * Reads the file; values it does not hold yet come from the launcher's old SharedPreferences keys (builds up
         * to 0.1.97 kept the upscaler, GPU Turbo and the HUD log switch there), then from the defaults.
         */
        fun load(ctx: Context): LiveSettings {
            val s = LiveSettings()
            val p = Properties()
            val f = file(ctx)
            if (f.exists()) {
                try {
                    f.inputStream().use { p.load(it) }
                } catch (_: Exception) {
                }
            }
            val old = ctx.getSharedPreferences(LogStorage.PREFS_NAME, Context.MODE_PRIVATE)
            fun int(key: String, fallback: Int): Int = p.getProperty(key)?.trim()?.toIntOrNull() ?: fallback
            fun bool(key: String, fallback: Boolean): Boolean =
                p.getProperty(key)?.trim()?.let { it == "true" } ?: fallback
            s.upscaler = int(K_UPSCALER, old.getInt(LogStorage.KEY_UPSCALER, 0)).let { if (it in 1..2) it else 0 }
            s.sharpFsr = int(K_SHARP_FSR, 90).coerceIn(0, 100)
            s.sharpSgsr = int(K_SHARP_SGSR, 100).coerceIn(0, 100)
            s.mtlfxUpscaler = int(K_MTLFX_UPSCALER, MTLFX_OURS).let { if (it == MTLFX_SGSR2) it else MTLFX_OURS }
            // Up to 0.1.235 the value was "true" / "false" (on = what is KEEP AWAKE now).
            s.gpuTurbo = when (val v = p.getProperty(K_GPU_TURBO)?.trim()) {
                null -> if (old.getBoolean(LogStorage.KEY_GPU_TURBO, false)) TURBO_KEEP_AWAKE else TURBO_OFF
                "true" -> TURBO_KEEP_AWAKE
                "false" -> TURBO_OFF
                else -> v.toIntOrNull()?.takeIf { it in TURBO_OFF..TURBO_KEEP_AWAKE } ?: TURBO_OFF
            }
            s.adpf = int(K_ADPF, ADPF_ON).coerceIn(ADPF_OFF, ADPF_EFFICIENT)
            s.lowLatency = bool(K_LOW_LATENCY, false)
            s.padEnabled = bool(K_PAD_ENABLED, true)
            s.padAutoHideSec = int(K_PAD_AUTOHIDE, 5).let { if (it in AUTO_HIDE_SECONDS) it else 5 }
            s.padOpacity = int(K_PAD_OPACITY, 80).coerceIn(20, 100)
            s.controlScheme = int(K_CONTROL_SCHEME, SCHEME_PAD).let { if (it == SCHEME_TOUCH) it else SCHEME_PAD }
            s.lookSens = int(K_LOOK_SENS, 100).coerceIn(LOOK_SENS_MIN, LOOK_SENS_MAX)
            // Without a saved mode: the old HUD log switch of builds up to 0.1.97 if the launcher still has it,
            // otherwise the FPS line.
            val hudFallback = when {
                !old.contains(LogStorage.KEY_HUD_LOG) -> HUD_FPS
                old.getBoolean(LogStorage.KEY_HUD_LOG, true) -> HUD_FULL_LOG
                else -> HUD_FULL
            }
            s.hudMode = int(K_HUD_MODE, hudFallback).coerceIn(HUD_OFF, HUD_FULL_LOG)
            s.frameGen = int(K_FRAME_GEN, 0).let { if (it in FRAME_GEN_VALUES) it else 0 }
            s.fgFlow = int(K_FG_FLOW, 50).let { if (it in FG_FLOW_VALUES) it else 50 }
            s.fgPerformance = bool(K_FG_PERF, true)
            s.gameFgEngine = int(K_GAME_FG_ENGINE, GAME_FG_AUTO).let { if (it in GAME_FG_CHOICES) it else GAME_FG_AUTO }
            // A mask that names every core, or none of this device's, means "no restriction".
            s.cpuMask = (p.getProperty(K_CPU_MASK)?.trim()?.toLongOrNull() ?: 0L) and allCoresMask()
            if (s.cpuMask == allCoresMask()) s.cpuMask = 0L
            s.fpsLimit = int(K_FPS_LIMIT, 0).let { if (it == 0) 0 else it.coerceIn(FPS_LIMIT_MIN, FPS_LIMIT_MAX) }
            // (0.1.102 / 0.1.103 kept this switch in the launcher's preferences.)
            s.widescreen = bool(K_WIDESCREEN, old.getBoolean(LogStorage.KEY_WIDESCREEN, false))
            for (g in GameGraphics.groups) {
                p.getProperty(K_GFX_PREFIX + g.id)?.trim()?.let { saved ->
                    g.levels.firstOrNull { it.matches(saved) }?.let { s.gfxLevels[g.id] = it.key }
                }
            }
            s.population = (int(K_POPULATION, 100).coerceIn(0, 100) / 5) * 5
            return s
        }
    }
}
