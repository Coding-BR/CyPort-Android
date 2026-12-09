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
        // GPU Turbo mode: LiveSettings.TURBO_OFF / TURBO_MAX_CLOCK / TURBO_KEEP_AWAKE.
        gpuTurbo: Int,
        // Normal launch: build missing recorded PSOs first (false = start the game at once).
        psoWarmup: Boolean,
        // GPU profiling, driver shader statistics and ir3 dumps in the log.
        perfDiagnostics: Boolean,

        // Turnip TU_AUTOTUNE_ALGO (sysmem vs GMEM per render pass), empty = driver default.
        tuAutotuneAlgo: String,
        // Mesa ir3 IR3_SHADER_DEBUG flags (e.g. "nopreamble"), empty = unset; non-empty uses its own pipeline cache.
        ir3ShaderDebug: String,
        // Frame generation: the player's own Lossless.dll for LSFG (copied into the app's data by the launcher), empty
        // = frame generation unavailable in this run. frameGen: 0 = off, 2 = x2, 3 = x3 (changeable in the game).
        lsfgDll: String,
        frameGen: Int,
        fgFlowPercent: Int,
        fgPerformance: Boolean,
        // Refresh rate of the display the game is shown on (frame generation paces its frames to it).
        displayHz: Float,
        // A/B switches of the runtime audit, phase 2 (debug mode only; 0 = every new path, no experiment):
        // the AB_LEGACY_* bits, the EXP_* bits and the reported CPU count in EXP_CPU_COUNT_SHIFT.
        abFlags: Int,
        // Forensic GPU breadcrumbs for DEVICE_LOST hunting, every run (Debug tab switch; slower).
        gpuBreadcrumbs: Boolean,
        // Preferred macOS locale exposed to the game through CFLocaleCopyPreferredLanguages.
        gameLocale: String,
    ): Int

    /**
     * Bits of nativeRunGame's abFlags; must match RunnerConfig::kAb* / kExp* (runtime/game/cp2077_runner.hpp).
     * AB_LEGACY_*: the old code path of one change. EXP_*: an experiment of the thread policy matrix.
     */
    const val AB_LEGACY_RECORDING_LOCK = 1
    const val AB_LEGACY_DARWIN_SYNC = 2
    const val AB_LEGACY_RECORD_PATHS = 4
    const val AB_LEGACY_RWLOCK = 8
    const val AB_LEGACY_OBJC = 16
    const val AB_LEGACY_ADPF_MEASURE = 32
    const val AB_LEGACY_RUNTIME_THREADS = 64
    const val AB_LEGACY_SPATIAL_AUDIO = 128
    const val AB_LEGACY_VK_DISPATCH = 256
    const val AB_LEGACY_PRIVATE_MAPPED = 512   // phase 3 M2
    const val AB_LEGACY_ALLOCATION = 1024      // phase 3 M1/M3
    const val AB_LEGACY_MODULE_IDS = 0x800     // 0.1.271: no VK_EXT_shader_module_identifier
    const val EXP_BIG_CORE_AFFINITY = 0x1000
    const val EXP_STAGED_YIELD = 0x2000
    const val EXP_QCOM_UBO_CBUFFERS = 0x4000  // 0.1.272-0.1.278 switch; since 0.1.279 the default, bit ignored
    const val EXP_BC_DECODE = 0x8000  // 0.1.278-0.1.281 test switch; since 0.1.282 the GPU decode runs only when the driver lacks BC (Mali), bit ignored
    const val EXP_NO_ROBUST_IMAGE = 0x100000  // 0.1.280: robustImageAccess left off (Qualcomm driver fps test)
    const val EXP_RAM_8GB = 0x200000  // 0.1.285: behave like an 8 GB phone (GPU memory balloon + 8 GB budgets)
    const val EXP_ARGS_RING_DELAY = 0x400000  // 0.1.294: args ring chunks idle 16 presents (Adreno 830 A/B)
    const val EXP_TURNIP_AUTO = 0x800000  // 0.1.295: Turnip chooses GMEM / sysmem itself (no forced TU_DEBUG=sysmem)
    const val EXP_CPU_COUNT_SHIFT = 16// 4 bits: CPU count told to the game, 0 = the system's
    const val EXP_CPU_COUNT_MASK = 0xF shl EXP_CPU_COUNT_SHIFT

    @JvmStatic
    external fun nativeGetPerfStats(outStats: LongArray)

    @JvmStatic
    external fun nativeGetRecentLog(maxLines: Int): String

    // On-screen controller state -> virtual GCController. buttons: VirtualGamepadButton bits;
    // sticks -1..1 with +y up; triggers 0..1.
    @JvmStatic
    external fun nativeSetGamepadState(buttons: Int, lx: Float, ly: Float, rx: Float, ry: Float, lt: Float, rt: Float)

    // Touch scheme -> the game's mouse and keyboard (AppKit events, docs/touch_controls.md).
    // Relative move in game view points, +dy = down (turns the camera while the game has locked the cursor).
    @JvmStatic
    external fun nativeMouseMove(dx: Float, dy: Float)

    // Cursor to a point of the game picture: 0..1, origin top-left.
    @JvmStatic
    external fun nativeMouseMoveTo(nx: Float, ny: Float)

    // button: 0 left, 1 right, 2 middle.
    @JvmStatic
    external fun nativeMouseButton(button: Int, down: Boolean)

    // Wheel steps, +dy = scroll up.
    @JvmStatic
    external fun nativeMouseScroll(dx: Float, dy: Float)

    // macOS virtual key code (MacKeys); Shift / Control / Option are sent as modifier changes.
    @JvmStatic
    external fun nativeKey(macKeyCode: Int, down: Boolean)

    // 0 = unknown yet, 1 = cursor free (menus), 2 = cursor locked by the game (gameplay).
    @JvmStatic
    external fun nativeGetCursorMode(): Int

    // Activity resumed / paused -> game window becomes / resigns key (the game mutes audio in background).
    @JvmStatic
    external fun nativeSetAppFocused(focused: Boolean)

    // Activity.onTrimMemory(level): the runtime gives back GPU memory it holds without using (returns at once).
    @JvmStatic
    external fun nativeTrimMemory(level: Int)

    // SurfaceView lifecycle while the game runs (app sent to background and back).
    @JvmStatic
    external fun nativeSurfaceLost()

    @JvmStatic
    external fun nativeSurfaceAvailable(surface: Surface)

    // The surface kept its window but got buffers of another size (widescreen switched in the game).
    @JvmStatic
    external fun nativeSurfaceResized(width: Int, height: Int)

    // --- In-game settings panel: changed while the game runs ---


    // Implementation of the game's MetalFX temporal upscaler: LiveSettings.MTLFX_OURS / MTLFX_SGSR2. Before or while
    // the game runs; the switch restarts the upscaler's history.
    @JvmStatic
    external fun nativeSetMtlfxUpscaler(impl: Int)

    // out (6 ints): [0] 1 = the game used the MetalFX temporal upscaler in the last 2 s, [1] implementation that ran
    // (0 ours, 1 SGSR 2), [2..5] its frame w, h -> output w, h.
    @JvmStatic
    external fun nativeGetMtlfxState(out: IntArray)

    // Adreno GPU Turbo (KGSL): LiveSettings.TURBO_OFF / TURBO_MAX_CLOCK / TURBO_KEEP_AWAKE; false = the kernel refused
    // (what is in effect then: the log's CYP_TURBO lines).
    @JvmStatic
    external fun nativeSetGpuTurbo(mode: Int): Boolean

    // Memory the game is told the machine has, MiB; 0 = the device's real RAM. Before nativeRunGame.
    @JvmStatic
    external fun nativeSetReportedMemoryMb(mb: Int)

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

    // Presents stop waiting for the display's refresh (swapchain MAILBOX instead of FIFO): lifts the cap the game's
    // FSR 3 frame generation gets from vsync (half the refresh rate in game frames). Before or while the game runs.
    @JvmStatic
    external fun nativeSetPresentUnlocked(on: Boolean)

    // The game's own frame generation (its "MetalFX" Frame Generation setting): engine 0 = auto (motion vectors, else
    // camera), 1 = camera, 2 = motion vectors, 3 = LSFG on the frame without the interface. Every generator
    // interpolates (the frame between the previous and the real one, shown before it). Before or while the game runs.
    @JvmStatic
    external fun nativeSetGameFg(engine: Int)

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

    // Frame generation (LSFG; it needs a Lossless.dll at launch): multiplier 0 = off, 2 = x2, 3 = x3; LSFG's flow field
    // resolution in percent (25..100); the mode (performance or quality chain).
    @JvmStatic
    external fun nativeSetFrameGen(multiplier: Int, flowPercent: Int, performance: Boolean)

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

    // The SoC's marketing name (SocNames.brand()): the log's device line and the CPU name the game reads. Before
    // nativeRunGame.
    @JvmStatic
    external fun nativeSetSocName(name: String)

    // Orderly exit: saves the pipeline cache (if it gained entries) and flushes the log. Blocks while the cache is
    // written; call it off the UI thread, then end the process.
    @JvmStatic
    external fun nativeShutdown()
}
