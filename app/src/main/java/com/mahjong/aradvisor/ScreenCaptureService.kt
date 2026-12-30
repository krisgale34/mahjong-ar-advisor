package com.mahjong.aradvisor

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.DisplayMetrics
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import kotlin.math.max

/**
 * 通用 Android 8.0–15 高速无损录屏流服务（MediaProjection 5 FPS，兼容低版本系统或偏好更高帧率场景）。
 * 严格遵循 Android 14/15 要求：在 `createVirtualDisplay()` 之前注册 `MediaProjection.Callback`。
 */
class ScreenCaptureService : Service() {

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null

    private var currentW = 0
    private var currentH = 0
    private var currentDpi = DisplayMetrics.DENSITY_DEFAULT
    private var lastFrameMs = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopCapture()
            stopSelf()
            return START_NOT_STICKY
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_RESULT_DATA)
        }

        if (resultCode != Activity.RESULT_OK || resultData == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        startForegroundCompat()
        startProjection(resultCode, resultData)
        return START_NOT_STICKY
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val projection = mediaProjection ?: return
        val (w, h, dpi) = readRealScreenMetrics()
        if (w != currentW || h != currentH) {
            recreateVirtualDisplay(projection, w, h, dpi)
        }
    }

    override fun onDestroy() {
        stopCapture()
        super.onDestroy()
    }

    private fun startForegroundCompat() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun startProjection(resultCode: Int, resultData: Intent) {
        stopCapture()

        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val projection = manager.getMediaProjection(resultCode, resultData) ?: run {
            stopSelf()
            return
        }
        mediaProjection = projection

        val thread = HandlerThread("MahjongScreenCapture").apply { start() }
        workerThread = thread
        val handler = Handler(thread.looper)
        workerHandler = handler

        // Android 14+ 要求在 createVirtualDisplay 之前先注册 Callback
        projection.registerCallback(
            object : MediaProjection.Callback() {
                override fun onStop() {
                    stopCapture()
                    stopSelf()
                }
            },
            handler,
        )

        val (w, h, dpi) = readRealScreenMetrics()
        recreateVirtualDisplay(projection, w, h, dpi)
        isStreaming = true
        streamStateListener?.invoke(true)
        OnDeviceAdvisorController.get(this).startOverlayFromCapture()
    }

    private fun recreateVirtualDisplay(projection: MediaProjection, w: Int, h: Int, dpi: Int) {
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null

        currentW = max(1, w)
        currentH = max(1, h)
        currentDpi = dpi

        val reader = ImageReader.newInstance(currentW, currentH, PixelFormat.RGBA_8888, 2)
        imageReader = reader
        reader.setOnImageAvailableListener(
            { r ->
                val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val now = System.currentTimeMillis()
                    if (now - lastFrameMs < MIN_INTERVAL_MS) return@setOnImageAvailableListener
                    lastFrameMs = now

                    val plane = image.planes[0]
                    val buffer = plane.buffer
                    val pixelStride = plane.pixelStride
                    val rowStride = plane.rowStride
                    val rowPadding = rowStride - pixelStride * image.width
                    val paddedWidth = image.width + if (pixelStride > 0) rowPadding / pixelStride else 0

                    val rawBmp = Bitmap.createBitmap(paddedWidth, image.height, Bitmap.Config.ARGB_8888)
                    buffer.rewind()
                    rawBmp.copyPixelsFromBuffer(buffer)

                    val finalBmp = if (paddedWidth != image.width) {
                        Bitmap.createBitmap(rawBmp, 0, 0, image.width, image.height).also {
                            rawBmp.recycle()
                        }
                    } else {
                        rawBmp
                    }
                    OnDeviceAdvisorController.get(applicationContext).onExternalFrame(finalBmp)
                } catch (_: Throwable) {
                    // 忽略瞬态尺寸切换异常
                } finally {
                    image.close()
                }
            },
            workerHandler,
        )

        virtualDisplay = projection.createVirtualDisplay(
            "MahjongLosslessCapture",
            currentW,
            currentH,
            currentDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            workerHandler,
        )
    }

    private fun stopCapture() {
        val wasStreaming = isStreaming
        isStreaming = false
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        mediaProjection?.stop()
        mediaProjection = null
        workerThread?.quitSafely()
        workerThread = null
        workerHandler = null
        if (wasStreaming) {
            streamStateListener?.invoke(false)
        }
    }

    private fun readRealScreenMetrics(): Triple<Int, Int, Int> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.currentWindowMetrics.bounds
            val dpi = resources.configuration.densityDpi
            Triple(bounds.width(), bounds.height(), dpi)
        } else {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            Triple(dm.widthPixels, dm.heightPixels, dm.densityDpi)
        }
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "同机无损识屏流",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "保持本地 5 FPS 无损麻将画面采集，零联网零上传"
                setShowBadge(false)
            }
            nm.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(): Notification =
        NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher)
            .setContentTitle("麻将军师 · 同机识屏运行中")
            .setContentText("本地离线 5 FPS 无损分析 · 零联网")
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()

    companion object {
        const val ACTION_START = "com.mahjong.aradvisor.ACTION_START_CAPTURE"
        const val ACTION_STOP = "com.mahjong.aradvisor.ACTION_STOP_CAPTURE"
        const val EXTRA_RESULT_CODE = "extra_result_code"
        const val EXTRA_RESULT_DATA = "extra_result_data"
        private const val CHANNEL_ID = "mahjong_screen_capture"
        private const val NOTIFICATION_ID = 2001
        private const val MIN_INTERVAL_MS = 200L

        @Volatile
        var isStreaming: Boolean = false
            private set

        @Volatile
        var streamStateListener: ((Boolean) -> Unit)? = null

        fun buildStartIntent(context: Context, resultCode: Int, data: Intent): Intent =
            Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, data)
            }

        fun buildStopIntent(context: Context): Intent =
            Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_STOP
            }
    }
}
