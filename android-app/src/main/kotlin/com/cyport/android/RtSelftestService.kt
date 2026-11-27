package com.cyport.android

import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import android.util.Log

/**
 * Ray tracing self-test of the Vulkan driver (runtime/graphics/vulkan/vk_rt_selftest.cpp) in its own process,
 * ":rtselftest". The game asks for it through JNI (startTest) before its Vulkan device exists, then follows the
 * progress file and kills this process if a step runs out of time. A driver that crashes or hangs in a structure
 * build costs this process, not the game.
 *
 * A fresh process instead of fork() of the game: a forked child of an app process cannot use binder (libbinder
 * aborts), and the system libvulkan reports GPU statistics over binder while the device is created, so every forked
 * test died with SIGABRT during device creation (0.1.179-0.1.183).
 */
class RtSelftestService : Service() {
    companion object {
        private const val TAG = "CYP_RTTEST"
        private const val EXTRA_DRIVER_DIR = "driver_dir"
        private const val EXTRA_DRIVER_LIB = "driver_lib"
        private const val EXTRA_PROGRESS = "progress_file"

        /** Set by GameActivity before nativeRunGame; startTest needs a context. */
        @Volatile
        var appContext: Context? = null

        /** Called by the runtime (JNI, game thread). False = the service could not be started. */
        @JvmStatic
        fun startTest(driverDir: String, driverLib: String, progressFile: String): Boolean {
            val ctx = appContext ?: return false
            return try {
                val i = Intent(ctx, RtSelftestService::class.java)
                    .putExtra(EXTRA_DRIVER_DIR, driverDir)
                    .putExtra(EXTRA_DRIVER_LIB, driverLib)
                    .putExtra(EXTRA_PROGRESS, progressFile)
                ctx.startService(i) != null
            } catch (e: Exception) {
                Log.w(TAG, "startService failed: $e")
                false
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val progress = intent?.getStringExtra(EXTRA_PROGRESS)
        if (progress.isNullOrEmpty()) {
            stopSelf(startId)
            return START_NOT_STICKY
        }
        val dir = intent.getStringExtra(EXTRA_DRIVER_DIR) ?: ""
        val lib = intent.getStringExtra(EXTRA_DRIVER_LIB) ?: ""
        Log.i(TAG, "self-test of ${if (lib.isEmpty()) "the system driver" else "$dir/$lib"}")
        // Off the main thread: the test takes seconds. The native side ends this process when it is done.
        Thread({ CyPortJni.nativeRtSelftestChild(dir, lib, progress) }, "cyp-rt-selftest").start()
        // Not restarted if the process dies (a driver crash): the game has its verdict from the progress file.
        return START_NOT_STICKY
    }
}
