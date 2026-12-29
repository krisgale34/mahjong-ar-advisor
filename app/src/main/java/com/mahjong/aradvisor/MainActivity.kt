package com.mahjong.aradvisor

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Size
import android.view.Gravity
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import org.opencv.android.OpenCVLoader
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * 双机物理隔离麻将 AR 军师主入口。
 *
 * 界面结构：
 *  - 底层：CameraX PreviewView（后置摄像头实时拍摄手机 A 屏幕）
 *  - 中层：AROverlayView（逆透视赛博朋克高亮瞄准框 + 四角微调锚点 + 34 牌雷达）
 *  - 顶层 HUD：物理隔离状态条（权重大小/0 联网/已记牌数）+ 6 大腾讯欢乐麻将规则热切换标签
 *  - 左下工具栏：语音开关（TextToSpeech 播报“打七万”）、快速录入牌面皮肤、四角微调、新局重置
 */
class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: AROverlayView
    private lateinit var statusHudText: TextView
    private lateinit var subStatusText: TextView
    private lateinit var voiceButton: Button
    private lateinit var cornerModeButton: Button
    private val ruleButtons = ArrayList<Button>()

    private lateinit var brain: MultiRuleMahjongBrain
    private lateinit var visionPipeline: ScreenARVisionPipeline
    private lateinit var cameraExecutor: ExecutorService

    private var tts: TextToSpeech? = null
    private var ttsReady: Boolean = false
    private var voiceEnabled: Boolean = true
    private var lastSpokenTile: Int = -1
    private var lastSpeakTimeMs: Long = 0L

    private val density by lazy { resources.displayMetrics.density }
    private fun dp(v: Float): Int = (v * density).toInt()

    private val requestCameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                Toast.makeText(this, getString(R.string.camera_permission_rationale), Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        hideSystemBars()

        val openCvOk = OpenCVLoader.initLocal()
        if (!openCvOk) {
            Toast.makeText(this, "OpenCV 本地库初始化失败", Toast.LENGTH_LONG).show()
        }

        brain = MultiRuleMahjongBrain.loadFromAssets(this)
        cameraExecutor = Executors.newSingleThreadExecutor()
        tts = TextToSpeech(this, this)

        buildHudLayout()

        visionPipeline = ScreenARVisionPipeline(this, brain) { packet ->
            runOnUiThread { onVisionFrame(packet) }
        }
        overlayView.onCornerDragged = { cornerIdx, normX, normY ->
            visionPipeline.updateManualCorner(cornerIdx, normX, normY)
            cornerModeButton.text = "锁屏: 手动"
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun hideSystemBars() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    }

    private fun buildHudLayout() {
        val root = FrameLayout(this).apply {
            setBackgroundColor(Color.parseColor("#FF070C14"))
        }

        // 1. CameraX 预览视图
        previewView = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        root.addView(
            previewView,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        // 2. AR 透视高亮覆盖层
        overlayView = AROverlayView(this)
        root.addView(
            overlayView,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        // 3. 顶部半透明 HUD（状态栏 + 6 套腾讯欢乐麻将规则热切换按钮）
        val topContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12f), dp(8f), dp(12f), dp(6f))
            background = GradientDrawable().apply {
                setColor(Color.argb(190, 6, 12, 22))
                cornerRadius = dp(10f).toFloat()
                setStroke(dp(1f), Color.argb(120, 0, 240, 255))
            }
        }

        val kbText = String.format(Locale.US, "%.1fKB", brain.modelSizeBytes / 1024f)
        statusHudText = TextView(this).apply {
            text = "物理隔离模式 · 权重: $kbText (${brain.totalFloatParams}F) · 0 联网 · 已记牌: 0张"
            setTextColor(Color.rgb(0, 255, 224))
            textSize = 13f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        }
        topContainer.addView(statusHudText)

        subStatusText = TextView(this).apply {
            text = "等待后置相机锁定手机 A 屏幕... · 推荐: --"
            setTextColor(Color.rgb(200, 225, 240))
            textSize = 11f
            setPadding(0, dp(2f), 0, dp(4f))
        }
        topContainer.addView(subStatusText)

        val ruleScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
        }
        val ruleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        ruleButtons.clear()
        val displayLabels = arrayOf(
            "大众/国标",
            "血战到底(定缺)",
            "血流成河(清一色)",
            "二人雀神(64张)",
            "红中赖子",
            "广东推倒胡",
        )
        for (idx in displayLabels.indices) {
            val btn = Button(this).apply {
                text = displayLabels[idx]
                textSize = 11f
                isAllCaps = false
                setPadding(dp(10f), dp(2f), dp(10f), dp(2f))
                minHeight = 0
                minimumHeight = 0
                minWidth = 0
                minimumWidth = 0
                setOnClickListener { switchRuleHot(idx) }
            }
            val lp = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                dp(30f),
            ).apply {
                marginEnd = dp(6f)
            }
            ruleButtons.add(btn)
            ruleRow.addView(btn, lp)
        }
        updateRuleChipStyles(0)
        ruleScroll.addView(ruleRow)
        topContainer.addView(ruleScroll)

        root.addView(
            topContainer,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            ).apply {
                setMargins(dp(10f), dp(8f), dp(10f), 0)
            },
        )

        // 4. 左下角控制面板：语音播报 / 快速录入牌面皮肤 / 四角微调 / 新局重置
        val bottomBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8f), dp(6f), dp(8f), dp(6f))
            background = GradientDrawable().apply {
                setColor(Color.argb(185, 6, 12, 22))
                cornerRadius = dp(10f).toFloat()
                setStroke(dp(1f), Color.argb(110, 255, 42, 133))
            }
        }

        voiceButton = createActionButton("语音: 开") {
            voiceEnabled = !voiceEnabled
            voiceButton.text = if (voiceEnabled) "语音: 开" else "语音: 关"
        }
        bottomBar.addView(voiceButton, actionLp())

        val calibBtn = createActionButton("快速录入牌面皮肤") {
            visionPipeline.triggerSkinCalibration()
            Toast.makeText(this, "将在下一清晰帧采集并缓存牌面皮肤特征", Toast.LENGTH_SHORT).show()
        }
        bottomBar.addView(calibBtn, actionLp())

        cornerModeButton = createActionButton("锁屏: 自动") {
            val nextManual = !visionPipeline.isManualMode()
            visionPipeline.setManualMode(nextManual)
            overlayView.setCornerHandlesVisible(nextManual)
            cornerModeButton.text = if (nextManual) "锁屏: 手动" else "锁屏: 自动"
            Toast.makeText(
                this,
                if (nextManual) "已开启四角微调，请拖拽画面 4 个圆点对齐手机 A 屏幕" else "已切回自动识别手机 A 发光屏幕",
                Toast.LENGTH_SHORT,
            ).show()
        }
        bottomBar.addView(cornerModeButton, actionLp())

        val resetBtn = createActionButton("新局重置") {
            brain.resetGame()
            visionPipeline.resetRoundTracking()
            lastSpokenTile = -1
            Toast.makeText(this, "已清空记牌状态，开启新对局", Toast.LENGTH_SHORT).show()
        }
        bottomBar.addView(resetBtn, actionLp(isLast = true))

        root.addView(
            bottomBar,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.START,
            ).apply {
                setMargins(dp(10f), 0, 0, dp(10f))
            },
        )

        setContentView(root)
    }

    private fun createActionButton(label: String, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            textSize = 11f
            isAllCaps = false
            setTextColor(Color.WHITE)
            minHeight = 0
            minimumHeight = 0
            minWidth = 0
            minimumWidth = 0
            setPadding(dp(10f), dp(4f), dp(10f), dp(4f))
            background = GradientDrawable().apply {
                setColor(Color.argb(210, 20, 36, 58))
                cornerRadius = dp(7f).toFloat()
                setStroke(dp(1f), Color.argb(160, 0, 240, 255))
            }
            setOnClickListener { onClick() }
        }

    private fun actionLp(isLast: Boolean = false): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32f)).apply {
            if (!isLast) marginEnd = dp(6f)
        }

    private fun switchRuleHot(modeIdx: Int) {
        brain.switchRule(modeIdx) // 热切换，不清空 H_state 已记牌记忆！
        updateRuleChipStyles(modeIdx)
        val reEval = visionPipeline.reevaluateCurrentHand()
        if (reEval != null) {
            speakDiscard(reEval.recommendedTile, reEval.tileName, force = true)
        }
        Toast.makeText(
            this,
            "已热切换至「${brain.modeNames.getOrElse(modeIdx) { "模式$modeIdx" }}」· 已保留 ${brain.totalSeenCount()} 张记牌记忆",
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun updateRuleChipStyles(activeIdx: Int) {
        for (i in ruleButtons.indices) {
            val active = i == activeIdx
            val btn = ruleButtons[i]
            btn.setTextColor(if (active) Color.rgb(6, 12, 22) else Color.rgb(210, 232, 245))
            btn.background = GradientDrawable().apply {
                setColor(if (active) Color.rgb(0, 240, 255) else Color.argb(175, 18, 30, 48))
                cornerRadius = dp(14f).toFloat()
                setStroke(dp(1f), if (active) Color.WHITE else Color.argb(120, 0, 240, 255))
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val cameraProvider = providerFuture.get()
            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(1280, 720),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    ),
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { it.setAnalyzer(cameraExecutor, visionPipeline) }

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis,
            )
        }, ContextCompat.getMainExecutor(this))
    }

    private fun onVisionFrame(packet: ScreenARVisionPipeline.FramePacket) {
        overlayView.updateFrame(packet)
        val kbText = String.format(Locale.US, "%.1fKB", brain.modelSizeBytes / 1024f)
        val seenCount = packet.advice?.totalSeen ?: brain.totalSeenCount()
        statusHudText.text =
            "物理隔离模式 · 权重: $kbText · 0 联网 · 已记牌: ${seenCount}张 · %.1fFPS"
                .format(Locale.US, packet.fps)

        val adv = packet.advice
        val recText = if (adv != null) {
            "推荐: 打${adv.tileName} (${adv.inferenceMicros}μs)"
        } else {
            "推荐: --"
        }
        subStatusText.text =
            "${packet.statusMessage} · 皮肤:${packet.calibratedCount}/34 · $recText"

        if (adv != null && !packet.isOccluded) {
            speakDiscard(adv.recommendedTile, adv.tileName, force = false)
        }
    }

    private fun speakDiscard(tileIdx: Int, tileName: String, force: Boolean) {
        if (!voiceEnabled || !ttsReady) return
        val now = SystemClock.uptimeMillis()
        if (!force && tileIdx == lastSpokenTile) return
        if (!force && now - lastSpeakTimeMs < 900L) return
        lastSpokenTile = tileIdx
        lastSpeakTimeMs = now
        tts?.speak("打$tileName", TextToSpeech.QUEUE_FLUSH, null, "mahjong_discard")
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val res = tts?.setLanguage(Locale.CHINA)
            ttsReady = res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED
            tts?.setSpeechRate(1.15f)
        }
    }

    override fun onDestroy() {
        cameraExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
        super.onDestroy()
    }
}
