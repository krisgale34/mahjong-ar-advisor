package com.mahjong.aradvisor

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.util.DisplayMetrics
import android.view.WindowManager
import android.widget.Toast
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 同机无损识屏与手势代打中央控制器（单例生命周期安全）：
 *  - 优先复用 Android 11+ `MahjongAccessibilityService.takeScreenshot()` 免弹窗抓图（自适应退避 ~2 FPS）；
 *  - 若用户开启了 `ScreenCaptureService`（MediaProjection 5 FPS），自动无缝切换为高速录屏流；
 *  - 内置严格安全出牌状态机：仅在轮到自己出牌 + 连续 2 帧一致 + 满足思考延迟 + 冷却 >= 1800ms 时触发自动代打。
 */
class OnDeviceAdvisorController private constructor(private val appContext: Context) :
    FloatingOverlayManager.Callbacks,
    TextToSpeech.OnInitListener {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val analyzeExecutor = Executors.newSingleThreadExecutor()
    private val frameBusy = AtomicBoolean(false)

    private val brain: MultiRuleMahjongBrain = MultiRuleMahjongBrain.loadFromAssets(appContext)
    private val analyzer = ScreenFrameAnalyzer(appContext, brain)
    private val overlay = FloatingOverlayManager(appContext, this)
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    @Volatile
    var autoPlayEnabled: Boolean = false
        private set

    @Volatile
    var gestureMode: ScreenFrameAnalyzer.GestureMode = ScreenFrameAnalyzer.GestureMode.SWIPE_UP
        private set

    @Volatile
    var autoDelayMs: Long = 1200L
        private set

    @Volatile
    var showLabels: Boolean = true
        private set

    @Volatile
    var ttsEnabled: Boolean = true
        private set

    @Volatile
    private var calibrationMode: Boolean = false

    @Volatile
    private var running: Boolean = false

    @Volatile
    private var gestureInFlight: Boolean = false

    private var lastSnapshot: ScreenFrameAnalyzer.FrameSnapshot? = null
    private var lastSpokenSig: String = ""
    private var lastDiscardTimeMs: Long = 0L
    private var lastDiscardedHandSig: String = ""
    private var turnStableStartMs: Long = 0L
    private var lastTurnSig: String = ""
    private var a11yPollIntervalMs: Long = BASE_A11Y_INTERVAL_MS

    private var uiSyncListener: (() -> Unit)? = null

    private val a11yPollRunnable = object : Runnable {
        override fun run() {
            if (!running) return
            if (ScreenCaptureService.isStreaming || calibrationMode || gestureInFlight) {
                mainHandler.postDelayed(this, 350L)
                return
            }
            val a11y = MahjongAccessibilityService.instance
            if (a11y != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                a11y.captureScreen(
                    onBitmap = { bmp ->
                        a11yPollIntervalMs = BASE_A11Y_INTERVAL_MS
                        submitBitmapForAnalysis(bmp, isA11ySource = true)
                        if (running) mainHandler.postDelayed(this, a11yPollIntervalMs)
                    },
                    onError = { code ->
                        // ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT = 3
                        a11yPollIntervalMs = if (code == 3) {
                            (a11yPollIntervalMs + 150L).coerceAtMost(1100L)
                        } else {
                            800L
                        }
                        if (running) mainHandler.postDelayed(this, a11yPollIntervalMs)
                    },
                )
            } else {
                refreshOverlay()
                mainHandler.postDelayed(this, 700L)
            }
        }
    }

    init {
        tts = runCatching { TextToSpeech(appContext, this) }.getOrNull()
        MahjongAccessibilityService.stateListener = {
            mainHandler.post {
                refreshOverlay()
                uiSyncListener?.invoke()
            }
        }
        ScreenCaptureService.streamStateListener = {
            mainHandler.post {
                refreshOverlay()
                uiSyncListener?.invoke()
            }
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale.SIMPLIFIED_CHINESE)
            ttsReady = res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED
        }
    }

    fun setUiSyncListener(listener: (() -> Unit)?) {
        uiSyncListener = listener
    }

    fun isRunning(): Boolean = running

    fun currentRuleIndex(): Int = brain.currentMode

    fun currentRuleName(): String = brain.modeNames.getOrElse(brain.currentMode) { "大众/国标" }

    fun ruleNames(): List<String> = brain.modeNames

    fun modelSizeBytes(): Int = brain.modelSizeBytes

    fun modelFloatParams(): Int = brain.totalFloatParams

    fun calibratedCount(): Int = analyzer.calibratedCount()

    fun setRule(modeIdx: Int) {
        brain.switchRule(modeIdx)
        analyzer.reevaluateCurrentRule()
        lastSpokenSig = ""
        refreshOverlay()
        uiSyncListener?.invoke()
    }

    fun setGestureMode(mode: ScreenFrameAnalyzer.GestureMode) {
        gestureMode = mode
        uiSyncListener?.invoke()
    }

    fun setAutoDelayMs(delayMs: Long) {
        autoDelayMs = delayMs.coerceIn(500L, 4000L)
        uiSyncListener?.invoke()
    }

    fun setShowLabels(enabled: Boolean) {
        showLabels = enabled
        refreshOverlay()
        uiSyncListener?.invoke()
    }

    fun setTtsEnabled(enabled: Boolean) {
        ttsEnabled = enabled
        refreshOverlay()
        uiSyncListener?.invoke()
    }

    fun setAutoPlay(enabled: Boolean) {
        autoPlayEnabled = enabled
        if (enabled && !MahjongAccessibilityService.isConnected()) {
            toast("请先开启「无障碍控制服务」以启用自动代打")
            autoPlayEnabled = false
        }
        refreshOverlay()
        uiSyncListener?.invoke()
    }

    fun resetCalibration() {
        analyzer.resetCalibration()
        refreshOverlay()
        uiSyncListener?.invoke()
        toast("已重置自定义牌面校准")
    }

    fun startOverlay(): Boolean {
        if (!overlay.canDrawOverlays()) {
            toast("请先授予「悬浮窗显示」权限")
            return false
        }
        if (!overlay.show()) {
            toast("悬浮窗启动失败，请检查系统权限")
            return false
        }
        running = true
        calibrationMode = false
        a11yPollIntervalMs = BASE_A11Y_INTERVAL_MS
        mainHandler.removeCallbacks(a11yPollRunnable)
        mainHandler.postDelayed(a11yPollRunnable, 200L)
        refreshOverlay()
        uiSyncListener?.invoke()
        return true
    }

    fun startOverlayFromCapture() {
        mainHandler.post {
            if (!running) startOverlay()
            else refreshOverlay()
        }
    }

    fun stopAll() {
        running = false
        autoPlayEnabled = false
        calibrationMode = false
        mainHandler.removeCallbacks(a11yPollRunnable)
        overlay.hide()
        if (ScreenCaptureService.isStreaming) {
            appContext.startService(ScreenCaptureService.buildStopIntent(appContext))
        }
        uiSyncListener?.invoke()
    }

    fun onExternalFrame(bitmap: Bitmap) {
        if (!running || calibrationMode || gestureInFlight) {
            if (!bitmap.isRecycled) bitmap.recycle()
            return
        }
        submitBitmapForAnalysis(bitmap, isA11ySource = false)
    }

    private fun submitBitmapForAnalysis(bitmap: Bitmap, isA11ySource: Boolean) {
        if (!frameBusy.compareAndSet(false, true)) {
            if (!bitmap.isRecycled) bitmap.recycle()
            return
        }
        val (scrW, scrH) = readCurrentScreenSize()
        analyzeExecutor.execute {
            try {
                val snapshot = analyzer.analyzeBitmap(bitmap, scrW, scrH)
                mainHandler.post {
                    if (!running) return@post
                    lastSnapshot = snapshot
                    refreshOverlay()
                    maybeSpeakAdvice(snapshot)
                    maybeAutoDiscard(snapshot, isA11ySource)
                }
            } catch (_: Throwable) {
                // 忽略单帧异常保证后台循环不断流
            } finally {
                if (!bitmap.isRecycled) bitmap.recycle()
                frameBusy.set(false)
            }
        }
    }

    private fun maybeSpeakAdvice(snapshot: ScreenFrameAnalyzer.FrameSnapshot) {
        if (!ttsEnabled || !ttsReady || !snapshot.isLandscape) return
        val adv = snapshot.advice ?: return
        if (!snapshot.isDiscardTurn) return
        val sig = "${snapshot.handSignature}:${adv.recommendedTile}:${brain.currentMode}"
        if (sig == lastSpokenSig) return
        lastSpokenSig = sig
        tts?.speak("打${adv.tileName}", TextToSpeech.QUEUE_FLUSH, null, "mj_adv")
    }

    private fun maybeAutoDiscard(snapshot: ScreenFrameAnalyzer.FrameSnapshot, @Suppress("UNUSED_PARAMETER") isA11ySource: Boolean) {
        if (!autoPlayEnabled || calibrationMode || gestureInFlight) return
        if (!snapshot.isLandscape || !snapshot.isDiscardTurn) {
            turnStableStartMs = 0L
            lastTurnSig = ""
            if (!snapshot.isDiscardTurn) lastDiscardedHandSig = ""
            return
        }
        val recRect = snapshot.recommendedRectScreen ?: return
        if (snapshot.handSignature == lastDiscardedHandSig) return

        val now = System.currentTimeMillis()
        if (snapshot.handSignature != lastTurnSig) {
            lastTurnSig = snapshot.handSignature
            turnStableStartMs = now
            return
        }
        if (now - turnStableStartMs < autoDelayMs) return
        if (now - lastDiscardTimeMs < MIN_DISCARD_COOLDOWN_MS) return

        executeDiscard(recRect, snapshot.advice?.tileName ?: "", snapshot.handSignature)
    }

    private fun executeDiscard(rect: android.graphics.RectF, tileName: String, handSig: String) {
        val a11y = MahjongAccessibilityService.instance
        if (a11y == null) {
            toast("请先开启「无障碍控制服务」")
            return
        }
        if (gestureInFlight) return
        gestureInFlight = true
        lastDiscardTimeMs = System.currentTimeMillis()
        lastDiscardedHandSig = handSig

        a11y.performDiscard(rect, gestureMode) { ok ->
            mainHandler.post {
                gestureInFlight = false
                if (ok && tileName.isNotEmpty()) {
                    toast("已代打：$tileName")
                }
            }
        }
    }

    private fun refreshOverlay() {
        val engineTag = when {
            ScreenCaptureService.isStreaming -> "录屏5FPS"
            MahjongAccessibilityService.isConnected() && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R -> "无障碍截屏"
            else -> "待开截屏"
        }
        overlay.updateState(
            snapshot = lastSnapshot,
            showLabels = showLabels,
            calibrationMode = calibrationMode,
            autoPlay = autoPlayEnabled,
            ruleName = currentRuleName(),
            ttsEnabled = ttsEnabled,
            engineTag = engineTag,
            remainingCounts = brain.remainingCounts(),
            totalSeen = brain.totalSeenCount(),
        )
    }

    private fun readCurrentScreenSize(): Pair<Int, Int> {
        val wm = appContext.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = wm.currentWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            dm.widthPixels to dm.heightPixels
        }
    }

    private fun toast(msg: String) {
        mainHandler.post {
            Toast.makeText(appContext, msg, Toast.LENGTH_SHORT).show()
        }
    }

    // ==================== FloatingOverlayManager.Callbacks ====================

    override fun onManualDiscard() {
        val snap = lastSnapshot
        val rect = snap?.recommendedRectScreen
        if (rect == null || snap.advice == null) {
            toast("尚未锁定推荐弃牌")
            return
        }
        executeDiscard(rect, snap.advice.tileName, snap.handSignature)
    }

    override fun onToggleAutoPlay() {
        setAutoPlay(!autoPlayEnabled)
        toast(if (autoPlayEnabled) "已开启自动代打" else "已关闭自动代打")
    }

    override fun onCycleRule() {
        val next = (brain.currentMode + 1) % MultiRuleMahjongBrain.NUM_MODES
        setRule(next)
        toast("规则已切换：${currentRuleName()}（已保留记牌）")
    }

    override fun onToggleCalibration() {
        calibrationMode = !calibrationMode
        overlay.setCalibrationTouchable(calibrationMode)
        refreshOverlay()
    }

    override fun onResetRound() {
        analyzer.resetRound()
        lastSnapshot = null
        lastSpokenSig = ""
        lastDiscardedHandSig = ""
        turnStableStartMs = 0L
        lastTurnSig = ""
        refreshOverlay()
        toast("已清空记牌，开启新局")
    }

    override fun onToggleTts() {
        setTtsEnabled(!ttsEnabled)
    }

    override fun onStopAll() {
        stopAll()
    }

    override fun onTileCalibrated(tile: ScreenFrameAnalyzer.DetectedTile, trueTileIdx: Int) {
        analyzer.bindCalibration(tile, trueTileIdx)
        calibrationMode = false
        overlay.setCalibrationTouchable(false)
        refreshOverlay()
        uiSyncListener?.invoke()
        toast("已绑定：${MultiRuleMahjongBrain.TILE_NAMES[trueTileIdx]}")
    }

    override fun onCancelCalibration() {
        calibrationMode = false
        overlay.setCalibrationTouchable(false)
        refreshOverlay()
    }

    companion object {
        private const val BASE_A11Y_INTERVAL_MS = 480L
        private const val MIN_DISCARD_COOLDOWN_MS = 1800L

        @Volatile
        private var singleton: OnDeviceAdvisorController? = null

        fun get(context: Context): OnDeviceAdvisorController =
            singleton ?: synchronized(this) {
                singleton ?: OnDeviceAdvisorController(context.applicationContext).also { singleton = it }
            }
    }
}
