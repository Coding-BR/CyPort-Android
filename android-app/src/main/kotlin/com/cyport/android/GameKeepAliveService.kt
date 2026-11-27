package com.cyport.android

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log

/**
 * Foreground service of the ":game" process. While it runs, Android treats the process as user-visible work, so
 * switching to another app (a call, a messenger) does not put a multi-gigabyte game into the "cached" class that
 * the low-memory killer empties first.
 *
 * Started with plain startService() from GameActivity (the activity is in the foreground at that point), never
 * with startForegroundService(): if startForeground() is refused, the service simply stops and the game runs as it
 * did before 0.1.96, instead of the system killing the process for a missing foreground notification.
 */
class GameKeepAliveService : Service() {
    companion object {
        private const val TAG = "CYP_KEEPALIVE"
        private const val CHANNEL_ID = "cyport_game"
        private const val NOTIFICATION_ID = 2077

        fun start(ctx: Context) {
            try {
                ctx.startService(Intent(ctx, GameKeepAliveService::class.java))
            } catch (e: Exception) {
                Log.w(TAG, "startService failed: $e")
            }
        }

        fun stop(ctx: Context) {
            try {
                ctx.stopService(Intent(ctx, GameKeepAliveService::class.java))
            } catch (e: Exception) {
                Log.w(TAG, "stopService failed: $e")
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        try {
            L10n.load(this)
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL_ID, tr("Game running", "Игра запущена"), NotificationManager.IMPORTANCE_LOW).apply {
                    setShowBadge(false)
                },
            )
            val open = PendingIntent.getActivity(
                this,
                0,
                Intent(this, GameActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT),
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
            )
            val notification = Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("CyPort-Android")
                .setContentText(tr("Cyberpunk 2077 is running", "Cyberpunk 2077 запущен"))
                .setSmallIcon(android.R.drawable.ic_media_play)
                .setOngoing(true)
                .setContentIntent(open)
                .build()
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
        } catch (e: Exception) {
            // Not allowed on this device / Android version: the game keeps running without the service.
            Log.w(TAG, "startForeground refused: $e")
            stopSelf()
        }
        // Not restarted after the process was killed: there is no game to keep alive then.
        return START_NOT_STICKY
    }
}
