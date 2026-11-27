package com.cyport.android

import android.view.Surface

object CyPortJni {
    init {
        System.loadLibrary("cyport")
    }

    @JvmStatic
    external fun nativeRunGame(
        surface: Surface?,
        width: Int,
        height: Int,
        gameRoot: String,
        dataDir: String,
        logPath: String,
        alarmSeconds: Int,
        debugLog: Boolean,
        shaderDebug: Boolean,
        // Only build the recorded PSO library into the pipeline cache; the game is not started.
        psoWarmupOnly: Boolean,
        // Custom Vulkan driver: directory + HAL file name; empty lib = system driver.
        vkDriverDir: String,
        vkDriverLib: String,
        // Mesa Turnip TU_DEBUG value (comma-separated flags), empty = unset.
        tuDebug: String,
        gpuTurbo: Boolean,
        // Normal launch: build missing recorded PSOs first (false = start the game at once).
        psoWarmup: Boolean,
        // GPU profiling, driver shader statistics and ir3 dumps in the log.
        perfDiagnostics: Boolean,
        // Present-time upscaler when the surface is larger than the game: 0 = bilinear, 1 = FSR 1, 2 = SGSR 1.
        outputUpscaler: Int,
        // Turnip TU_AUTOTUNE_ALGO (sysmem vs GMEM per render pass), empty = driver default.
        tuAutotuneAlgo: String,
        // Mesa ir3 IR3_SHADER_DEBUG flags (e.g. "nopreamble"), empty = unset; non-empty uses its own pipeline cache.
        ir3ShaderDebug: String,
        // Frame generation: the player's own Lossless.dll for LSFG (copied into the app's data by the launcher), empty
        // = LSFG unavailable in this run (WFG and Win-FG need nothing). frameGen: 0 = off, 2 = x2, 3 = x3; fgEngine:
        // LiveSettings.FG_ENGINE_* (all changeable in the game).
        lsfgDll: String,
        frameGen: Int,
        fgFlowPercent: Int,
        fgPerformance: Boolean,
        fgEngine: Int,
        // Refresh rate of the display the game is shown on (frame generation paces its frames to it).
        displayHz: Float,
    ): Int

    @JvmStatic
    external fun nativeGetPerfStats(outStats: LongArray)

    @JvmStatic
    external fun nativeGetRecentLog(maxLines: Int): String

    // On-screen controller state -> virtual GCController. buttons: VirtualGamepadButton bits;
    // sticks -1..1 with +y up; triggers 0..1.
    @JvmStatic
    external fun nativeSetGamepadState(buttons: Int, lx: Float, ly: Float, rx: Float, ry: Float, lt: Float, rt: Float)

    // Activity resumed / paused -> game window becomes / resigns key (the game mutes audio in background).
    @JvmStatic
    external fun nativeSetAppFocused(focused: Boolean)

    // SurfaceView lifecycle while the game runs (app sent to background and back).
    @JvmStatic
    external fun nativeSurfaceLost()

    @JvmStatic
    external fun nativeSurfaceAvailable(surface: Surface)

    // The surface kept its window but got buffers of another size (upscaler switched on / off in the game).
    @JvmStatic
    external fun nativeSurfaceResized(width: Int, height: Int)

    // --- In-game settings panel: changed while the game runs ---

    // Present-time upscaler: 0 = bilinear, 1 = FSR 1, 2 = SGSR 1. Only has an effect when the game was launched with
    // an upscaler (the surface is larger than the render size).
    @JvmStatic
    external fun nativeSetPresentUpscaler(mode: Int)

    // Sharpness 0..1 (soft..sharp) of upscaler `mode` (1 = FSR 1, 2 = SGSR 1). May be called before the game starts.
    @JvmStatic
    external fun nativeSetPresentSharpness(mode: Int, amount: Float)

    // out (6 ints): [0] 1 = the last present scaled the frame up, [1] upscaler in use, [2..5] game frame w, h ->
    // w, h on the surface.
    @JvmStatic
    external fun nativeGetPresentState(out: IntArray)

    // Adreno GPU Turbo (KGSL power control) on / off; false = the kernel refused.
    @JvmStatic
    external fun nativeSetGpuTurbo(enable: Boolean): Boolean

    // Memory the game is told the machine has, MiB; 0 = the device's real RAM. Before nativeRunGame.
    @JvmStatic
    external fun nativeSetReportedMemoryMb(mb: Int)

    // Body of the ray tracing self-test process (RtSelftestService, ":rtselftest"): runs the test of the driver
    // (empty lib = system driver), writes its progress file and ends the process. Never returns.
    @JvmStatic
    external fun nativeRtSelftestChild(driverDir: String, driverLib: String, progressFile: String)

    // The screen the game sees gets another size while it runs (widescreen switched in the panel). The game is
    // notified like a macOS app whose window was resized; whether it follows is up to the game.
    @JvmStatic
    external fun nativeSetDisplaySize(width: Int, height: Int)

    // Frame rate limit of the game: 0 = off, otherwise frames per second (5..240). May be called before the game starts.
    @JvmStatic
    external fun nativeSetFpsLimit(fps: Int)

    // Low latency without frame generation (the next frame starts only as early as the GPU can begin it). Before or
    // while the game runs.
    @JvmStatic
    external fun nativeSetLowLatency(on: Boolean)

    // The game's own frame generation (its "MetalFX" Frame Generation setting): engine 0 = auto (motion vectors, else
    // camera), 1 = camera, 2 = motion vectors, 3 = LSFG on the frame without the interface; extrapolate = the generated
    // frame continues past the real one (no added latency) instead of lying halfway before it. Before or while the
    // game runs.
    @JvmStatic
    external fun nativeSetGameFg(engine: Int, extrapolate: Boolean)

    // Which generator made the game's recent generated frames ("" before the game's frame generation ran).
    @JvmStatic
    external fun nativeGetGameFgStatus(): String

    // ADPF performance hint session for the game's frame threads: 0 = off, 1 = on, 2 = on + prefer power efficiency.
    // Before or while the game runs.
    @JvmStatic
    external fun nativeSetAdpf(mode: Int)

    // What the runtime does before the first frame: out[0] = stage (1 warm-up shaders, 2 warm-up pipelines,
    // 3 loading the game, 4 the game starts), out[1] = done, out[2] = total.
    external fun nativeGetStartupProgress(out: IntArray)

    // The game's config variables (GameGraphics). type: 1 bool, 2 int, 3 float; mode: 0 = the value itself,
    // 1 = the game's own value multiplied by `value`. Set / Get return false while the variable is not available.
    /** One line into the runtime's log file (results of on-screen measurements). */
    external fun nativeLogLine(text: String)
    external fun nativeGameVarsReady(): Boolean
    external fun nativeGameVarSet(group: String, name: String, type: Int, mode: Int, value: Float): Boolean
    external fun nativeGameVarReset(group: String, name: String): Boolean
    external fun nativeGameVarGet(group: String, name: String, type: Int, out: FloatArray): Boolean

    // Frame generation: multiplier 0 = off, 2 = x2, 3 = x3; LSFG's flow field resolution in percent (25..100); the
    // mode (performance or quality); the engine (LiveSettings.FG_ENGINE_*: LSFG needs a Lossless.dll at launch).
    @JvmStatic
    external fun nativeSetFrameGen(multiplier: Int, flowPercent: Int, performance: Boolean, engine: Int)

    // The display switched its refresh rate while the game runs (Hz): frame pacing follows it. Any time.
    @JvmStatic
    external fun nativeSetDisplayRate(hz: Float)

    // One line for the panel: what frame generation is doing or why it is not running ("!" first = a failure).
    @JvmStatic
    external fun nativeGetFrameGenStatus(): String

    // CPU cores the game may run on (bit i = core i), applied to every thread of the process; threads created later
    // inherit it. Returns how many threads the kernel refused (0 = applied to all), -1 for an empty mask.
    @JvmStatic
    external fun nativeSetCpuAffinity(mask: Long): Int

    // Orderly exit: saves the pipeline cache (if it gained entries) and flushes the log. Blocks while the cache is
    // written; call it off the UI thread, then end the process.
    @JvmStatic
    external fun nativeShutdown()
}
