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
    var gpuTurbo = false
    /** ADPF performance hint session: ADPF_OFF, ADPF_ON, ADPF_EFFICIENT (on + prefer power efficiency). */
    var adpf = ADPF_OFF
    /**
     * Low latency without frame generation. Off by default: when the GPU is the limit it costs fps (logs 204159 /
     * 204758: about 6 fps); up to 0.1.197 the runtime had it on unless the marker cyport_no_low_latency existed.
     */
    var lowLatency = false
    /** On-screen controller: shown at all, seconds without a touch before it fades out (0 = never), opacity %. */
    var padEnabled = true
    var padAutoHideSec = 5
    var padOpacity = 80
    /** HUD rows over the game: HUD_OFF .. HUD_FULL_LOG. */
    var hudMode = HUD_FULL_LOG
    /**
     * Frame generation: 0 = off, 2 = x2, 3 = x3; LSFG's flow scale in percent; the mode (true = performance: LSFG's
     * performance chain, WFG's Fast flow, Win-FG's Performance preset); the engine (FG_ENGINE_*).
     */
    var frameGen = 0
    var fgFlow = 50
    var fgPerformance = true
    var fgEngine = FG_ENGINE_LSFG
    /**
     * The game's own frame generation (its Frame Generation setting, "MetalFX"; 0.1.201): what makes the generated
     * frame (GAME_FG_CHOICES) and whether it continues past the real frame (extrapolation, no added latency, jumps
     * back when the camera stops) or lies between the previous and the real frame, shown before it (interpolation,
     * what MetalFX does; the default since 0.1.202). LSFG always interpolates.
     */
    var gameFgEngine = GAME_FG_AUTO
    var gameFgExtrapolate = false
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
        p.setProperty(K_GPU_TURBO, gpuTurbo.toString())
        p.setProperty(K_ADPF, adpf.toString())
        p.setProperty(K_LOW_LATENCY, lowLatency.toString())
        p.setProperty(K_PAD_ENABLED, padEnabled.toString())
        p.setProperty(K_PAD_AUTOHIDE, padAutoHideSec.toString())
        p.setProperty(K_PAD_OPACITY, padOpacity.toString())
        p.setProperty(K_HUD_MODE, hudMode.toString())
        p.setProperty(K_FRAME_GEN, frameGen.toString())
        p.setProperty(K_FG_FLOW, fgFlow.toString())
        p.setProperty(K_FG_PERF, fgPerformance.toString())
        p.setProperty(K_FG_ENGINE, fgEngine.toString())
        p.setProperty(K_GAME_FG_ENGINE, gameFgEngine.toString())
        p.setProperty(K_GAME_FG_EXTRAPOLATE, gameFgExtrapolate.toString())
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
        val AUTO_HIDE_SECONDS = listOf(0, 3, 5, 10)
        val AUTO_HIDE_LABELS get() = listOf(tr("NEVER", "НЕТ"), tr("3 S", "3 С"), tr("5 S", "5 С"), tr("10 S", "10 С"))
        val FRAME_GEN_VALUES = listOf(0, 2, 3)
        val FRAME_GEN_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), "X2", "X3")
        val FG_FLOW_VALUES = listOf(25, 50, 75, 100)
        /**
         * Frame generation engines (runtime: graphics/framegen/lsfg_host.hpp, Engine). LSFG needs the player's
         * Lossless.dll; WFG (WinNative) and Win-FG (FidelityFX Optical Flow) are built in.
         */
        const val FG_ENGINE_LSFG = 0
        const val FG_ENGINE_WFG = 1
        const val FG_ENGINE_WINFG = 2
        val FG_ENGINE_VALUES = listOf(FG_ENGINE_LSFG, FG_ENGINE_WFG, FG_ENGINE_WINFG)
        val FG_ENGINE_LABELS = listOf("LSFG", "WFG", "WIN-FG")
        fun fgEngineName(engine: Int): String = FG_ENGINE_LABELS[FG_ENGINE_VALUES.indexOf(engine).coerceAtLeast(0)]
        const val ADPF_OFF = 0
        const val ADPF_ON = 1
        const val ADPF_EFFICIENT = 2
        val ADPF_LABELS get() = listOf(tr("OFF", "ВЫКЛ"), tr("ON", "ВКЛ"), tr("ECO", "ЭКОНОМ"))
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
        /** The third generator is the frame generation engine chosen above (FG_ENGINE_*; "LSFG" up to 0.1.205). */
        val GAME_FG_LABELS get() = listOf("METALFX", tr("CAMERA", "КАМЕРА"), tr("FG ENGINE", "ДВИЖОК FG"))
        fun gameFgIndex(engine: Int): Int = GAME_FG_CHOICES.indexOf(engine).coerceAtLeast(0)

        private const val K_UPSCALER = "upscaler"
        private const val K_SHARP_FSR = "sharp_fsr"
        private const val K_SHARP_SGSR = "sharp_sgsr"
        private const val K_GPU_TURBO = "gpu_turbo"
        private const val K_ADPF = "adpf"
        private const val K_LOW_LATENCY = "low_latency"
        private const val K_PAD_ENABLED = "pad_enabled"
        private const val K_PAD_AUTOHIDE = "pad_autohide_sec"
        private const val K_PAD_OPACITY = "pad_opacity"
        private const val K_HUD_MODE = "hud_mode"
        private const val K_FRAME_GEN = "frame_gen"
        private const val K_FG_FLOW = "fg_flow"
        private const val K_FG_PERF = "fg_performance"
        private const val K_FG_ENGINE = "fg_engine"
        private const val K_GAME_FG_ENGINE = "game_fg_engine"
        // A new key in 0.1.202: 0.1.201 saved "game_fg_extrapolate" = true by default for everyone, and the default
        // is now off (the MetalFX behaviour).
        private const val K_GAME_FG_EXTRAPOLATE = "game_fg_extrapolate2"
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
            s.gpuTurbo = bool(K_GPU_TURBO, old.getBoolean(LogStorage.KEY_GPU_TURBO, false))
            s.adpf = int(K_ADPF, ADPF_OFF).coerceIn(ADPF_OFF, ADPF_EFFICIENT)
            s.lowLatency = bool(K_LOW_LATENCY, false)
            s.padEnabled = bool(K_PAD_ENABLED, true)
            s.padAutoHideSec = int(K_PAD_AUTOHIDE, 5).let { if (it in AUTO_HIDE_SECONDS) it else 5 }
            s.padOpacity = int(K_PAD_OPACITY, 80).coerceIn(20, 100)
            s.hudMode = int(K_HUD_MODE, if (old.getBoolean(LogStorage.KEY_HUD_LOG, true)) HUD_FULL_LOG else HUD_FULL)
                .coerceIn(HUD_OFF, HUD_FULL_LOG)
            s.frameGen = int(K_FRAME_GEN, 0).let { if (it in FRAME_GEN_VALUES) it else 0 }
            s.fgFlow = int(K_FG_FLOW, 50).let { if (it in FG_FLOW_VALUES) it else 50 }
            s.fgPerformance = bool(K_FG_PERF, true)
            s.fgEngine = int(K_FG_ENGINE, FG_ENGINE_LSFG).let { if (it in FG_ENGINE_VALUES) it else FG_ENGINE_LSFG }
            s.gameFgEngine = int(K_GAME_FG_ENGINE, GAME_FG_AUTO).let { if (it in GAME_FG_CHOICES) it else GAME_FG_AUTO }
            s.gameFgExtrapolate = bool(K_GAME_FG_EXTRAPOLATE, false)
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
