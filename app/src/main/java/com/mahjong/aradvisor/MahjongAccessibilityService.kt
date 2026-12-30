package com.mahjong.aradvisor

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.RectF
import android.os.Build
import android.view.Display
import android.view.accessibility.AccessibilityEvent
import androidx.annotation.RequiresApi
import kotlin.math.max

/**
 * 同机无障碍控制与免弹窗无损截屏服务：
 *  - Android 11+ (API 30+) 通过 `takeScreenshot()` 直接抓取无损 HardwareBuffer 画面，无需录屏弹窗；
 *  - 通过 `dispatchGesture()` 执行「上滑出牌」或「双击出牌」物理触控手势。
 */
class MahjongAccessibilityService : AccessibilityService() {

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        stateListener?.invoke(true)
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // 无需读取窗口节点树，保持 canRetrieveWindowContent=false 更轻更隐私
    }

    override fun onInterrupt() {
        // 无需额外中断处理
    }

    override fun onDestroy() {
        if (instance === this) {
            instance = null
            stateListener?.invoke(false)
        }
        super.onDestroy()
    }

    @RequiresApi(Build.VERSION_CODES.R)
    fun captureScreen(
        onBitmap: (Bitmap) -> Unit,
        onError: (Int) -> Unit,
    ) {
        try {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                mainExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshot: ScreenshotResult) {
                        val hw = screenshot.hardwareBuffer
                        try {
                            val wrapped = Bitmap.wrapHardwareBuffer(hw, screenshot.colorSpace)
                            val soft = wrapped?.copy(Bitmap.Config.ARGB_8888, false)
                            if (wrapped != null && wrapped !== soft && !wrapped.isRecycled) {
                                wrapped.recycle()
                            }
                            if (soft != null) {
                                onBitmap(soft)
                            } else {
                                onError(ERROR_TAKE_SCREENSHOT_INTERNAL_ERROR)
                            }
                        } catch (_: Throwable) {
                            onError(ERROR_TAKE_SCREENSHOT_INTERNAL_ERROR)
                        } finally {
                            hw.close()
                        }
                    }

                    override fun onFailure(errorCode: Int) {
                        onError(errorCode)
                    }
                },
            )
        } catch (_: Throwable) {
            onError(ERROR_TAKE_SCREENSHOT_INTERNAL_ERROR)
        }
    }

    fun performDiscard(
        tileRect: RectF,
        mode: ScreenFrameAnalyzer.GestureMode,
        onComplete: (Boolean) -> Unit,
    ) {
        val cx = tileRect.centerX()
        val cy = tileRect.centerY()
        val tileH = max(tileRect.height(), 60f)

        val builder = GestureDescription.Builder()
        when (mode) {
            ScreenFrameAnalyzer.GestureMode.SWIPE_UP -> {
                val endY = max(36f, cy - max(tileH * 1.55f, 140f))
                val path = Path().apply {
                    moveTo(cx, cy)
                    lineTo(cx, endY)
                }
                builder.addStroke(GestureDescription.StrokeDescription(path, 0L, 125L))
            }
            ScreenFrameAnalyzer.GestureMode.DOUBLE_TAP -> {
                val tap1 = Path().apply { moveTo(cx, cy) }
                val tap2 = Path().apply { moveTo(cx, max(20f, cy - tileH * 0.14f)) }
                builder.addStroke(GestureDescription.StrokeDescription(tap1, 0L, 50L))
                builder.addStroke(GestureDescription.StrokeDescription(tap2, 115L, 55L))
            }
        }

        val dispatched = try {
            dispatchGesture(
                builder.build(),
                object : GestureResultCallback() {
                    override fun onCompleted(gestureDescription: GestureDescription?) {
                        onComplete(true)
                    }

                    override fun onCancelled(gestureDescription: GestureDescription?) {
                        onComplete(false)
                    }
                },
                null,
            )
        } catch (_: Throwable) {
            false
        }
        if (!dispatched) {
            onComplete(false)
        }
    }

    companion object {
        @Volatile
        var instance: MahjongAccessibilityService? = null
            private set

        @Volatile
        var stateListener: ((Boolean) -> Unit)? = null

        fun isConnected(): Boolean = instance != null
    }
}
