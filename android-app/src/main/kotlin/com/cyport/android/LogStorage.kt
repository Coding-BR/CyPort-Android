package com.cyport.android

import android.content.Context
import android.os.Environment
import java.io.File

object LogStorage {
    const val PREFS_NAME = "cyport_prefs"
    const val KEY_GAME_ROOT = "game_root"
    const val KEY_LOG_DIR = "log_dir"                 // until 0.1.252: the log folder setting; removed from prefs on save
    const val KEY_ALARM_SEC = "alarm_sec"
    const val KEY_DEBUG_LOG = "debug_log"
    const val KEY_SHADER_DEBUG = "shader_debug"
    const val KEY_LAST_LOG = "last_log_path"
    const val KEY_RENDER_HEIGHT = "render_height"
    // KEY_UPSCALER, KEY_GPU_TURBO, KEY_HUD_LOG: read once as the starting values of LiveSettings (0.1.98 moved the
    // values the in-game panel changes into a file of their own); no longer written.
    const val KEY_UPSCALER = "output_upscaler"        // 0 = off, 1 = FSR 1, 2 = SGSR 1
    const val KEY_OUTPUT_HEIGHT = "output_height"     // upscaler output height (RESOLUTIONS)
    const val KEY_VK_DRIVER = "vk_driver_id"          // DriverStore id, "" = system driver
    const val KEY_GPU_TURBO = "gpu_turbo"
    const val KEY_PERF_DIAG = "perf_diagnostics"      // GPU profiling / driver stats / ir3 dumps in the log
    const val KEY_GPU_BREADCRUMBS = "gpu_breadcrumbs" // forensic GPU breadcrumbs every run (DEVICE_LOST hunting)
    const val KEY_AB_FLAGS = "ab_flags"               // CyPortJni.AB_* bits: old code paths of the runtime audit (A/B)
    const val KEY_HUD_LOG = "hud_log_rows"            // last log lines in the in-game HUD
    const val KEY_DEBUG_MODE = "debug_mode"           // the debug tab's switch: off = none of its values is applied
    const val KEY_WIDESCREEN = "widescreen"           // 0.1.102-0.1.103 only; now in LiveSettings (read once from here)
    const val KEY_GAME_RAM_MB = "game_ram_mb"         // memory the game is told the machine has, MiB; 0 = real
    const val KEY_PSO_WARMUP = "pso_warmup"           // build missing PSOs before a normal launch
    const val KEY_TU_DEBUG = "tu_debug_flags"         // checked TU_DEBUG flags, comma separated
    const val KEY_TU_DEBUG_EXTRA = "tu_debug_extra"   // free-form extra TU_DEBUG flags
    const val KEY_TU_AUTOTUNE = "tu_autotune_algo"    // TU_AUTOTUNE_ALGO value, "" = driver default
    const val KEY_IR3_DEBUG = "ir3_shader_debug"      // IR3_SHADER_DEBUG value, "" = unset

    const val DEFAULT_GAME_ROOT = "/sdcard/cyport-android/game"

    /** Logs live in the game folder's "logs" subfolder (0.1.253): one path to choose on the SYSTEM tab. */
    const val LOG_SUBDIR = "logs"

    fun gameRoot(ctx: Context): String =
        ctx.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).getString(KEY_GAME_ROOT, null)?.trim()
            ?.takeIf { it.isNotEmpty() } ?: DEFAULT_GAME_ROOT

    /**
     * <game folder>/logs. Before 0.1.253 the folder was a setting of its own (KEY_LOG_DIR, default /sdcard/cyport);
     * that value is no longer read, and logs written there stay where they are. Without all-files access, or while
     * the folder holds no Cyberpunk2077.app (a wrong path must not get a logs folder), logs go to the app's own folder.
     */
    fun getLogsDir(ctx: Context): File {
        val root = File(gameRoot(ctx))
        if (Environment.isExternalStorageManager() && File(root, "Cyberpunk2077.app").isDirectory) {
            val chosen = File(root, LOG_SUBDIR)
            chosen.mkdirs()
            if (chosen.isDirectory) return chosen
        }
        return File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "logs").apply { mkdirs() }
    }
}
