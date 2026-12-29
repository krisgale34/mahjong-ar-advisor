package com.mahjong.aradvisor

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Size
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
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
 * 生产级双机物理隔离麻将 AR 军师主界面（v1.1.0）。
 *
 * UI 层次：
 *  - 底层：CameraX PreviewView（PERFORMANCE 模式，GPU SurfaceView 零拷贝直出）
 *  - 中层：AROverlayView（60/120 FPS 临界阻尼插值 AR 透视框 + 14 槽引导线 + 可折叠 34 牌雷达）
 *  - 顶部玻璃态指挥栏：物理隔离呼吸徽标 + 帧率/耗时遥测 + 雷达/演示快捷开关 + 6 大规则热切换
 *  - 右上战术决策卡片：拟真麻将牌面图标 + 「打 XX」大字主指令 + 余张提示 + Top-3 候选对比
 *  - 左下精简控制坞：语音 / 自动-微调 / 16:9-20:9 / 四角归位 / 皮肤录入（长按重置） / 新局重置
 *  - 居中非侵入式提示胶囊（替代高频 Toast 干扰）
 */
class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: AROverlayView
    private lateinit var airGapBadge: TextView
    private lateinit var telemetryText: TextView
    private lateinit var radarToggleBtn: Button
    private lateinit var demoToggleBtn: Button

    private lateinit var decisionCard: LinearLayout
    private lateinit var heroTileFace: TextView
    private lateinit var heroActionText: TextView
    private lateinit var heroMetaText: TextView
    private lateinit var heroCandidatesText: TextView

    private lateinit var inlineBanner: TextView
    private lateinit var voiceButton: Button
    private lateinit var cornerModeButton: Button
    private lateinit var aspectButton: Button
    private lateinit var resetCornersButton: Button
    private lateinit var calibButton: Button
    private val ruleButtons = ArrayList<Button>()

    private lateinit var brain: MultiRuleMahjongBrain
    private lateinit var visionPipeline: ScreenARVisionPipeline
    private lateinit var cameraExecutor: ExecutorService

    private val uiHandler = Handler(Looper.getMainLooper())
    private val hideBannerRunnable = Runnable {
        inlineBanner.animate().alpha(0f).setDuration(260L).withEndAction {
            inlineBanner.visibility = View.GONE
        }.start()
    }

    private var tts: TextToSpeech? = null
    private var ttsReady: Boolean = false
    private var voiceEnabled: Boolean = true
    private var lastSpokenTile: Int = -1
    private var lastSpeakTimeMs: Long = 0L

    private val density by lazy { resources.displayMetrics.density }
    private fun dp(v: Float): Int = (v * density).toInt()
    private fun dpf(v: Float): Float = v * density

    private val requestCameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                showBanner(getString(R.string.camera_permission_rationale), isWarning = true, durationMs = 5000L)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        hideSystemBars()

        val openCvOk = OpenCVLoader.initLocal()
        brain = MultiRuleMahjongBrain.loadFromAssets(this)
        cameraExecutor = Executors.newSingleThreadExecutor()
        tts = TextToSpeech(this, this)

        buildHudLayout()

        if (!openCvOk) {
            showBanner("OpenCV 本地视觉库初始化失败", isWarning = true, durationMs = 5000L)
        }

        visionPipeline = ScreenARVisionPipeline(this, brain) { packet ->
            runOnUiThread { onVisionFrame(packet) }
        }
        overlayView.onCornerDragged = { cornerIdx, normX, normY ->
            visionPipeline.updateManualCorner(cornerIdx, normX, normY)
            cornerModeButton.text = "微调中"
            resetCornersButton.visibility = View.VISIBLE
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
            setBackgroundColor(Color.parseColor("#FF050A12"))
        }

        // 1. CameraX 预览视图（GPU SurfaceView 零拷贝性能模式）
        previewView = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        root.addView(
            previewView,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        // 2. 60/120 FPS AR 覆盖层
        overlayView = AROverlayView(this)
        root.addView(
            overlayView,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            ),
        )

        // 3. 顶部玻璃态指挥栏
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12f), dp(7f), dp(12f), dp(7f))
            background = glassPanel(bgAlpha = 196, strokeColor = Color.argb(135, 0, 240, 255), radiusDp = 12f)
        }

        val statusRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        airGapBadge = TextView(this).apply {
            text = "● 物理隔离 · 0联网"
            textSize = 10.5f
            setTextColor(Color.rgb(52, 255, 178))
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setPadding(dp(8f), dp(2f), dp(8f), dp(2f))
            background = GradientDrawable().apply {
                setColor(Color.argb(70, 12, 160, 108))
                cornerRadius = dpf(10f)
                setStroke(dp(1f), Color.argb(180, 52, 255, 178))
            }
        }
        statusRow.addView(airGapBadge)

        val kbText = String.format(Locale.US, "%.1fKB", brain.modelSizeBytes / 1024f)
        telemetryText = TextView(this).apply {
            text = "  权重 $kbText (${brain.totalFloatParams}F) · 已记 0 张 · -- FPS"
            setTextColor(Color.rgb(212, 234, 248))
            textSize = 11f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            maxLines = 1
        }
        statusRow.addView(
            telemetryText,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )

        radarToggleBtn = createMiniToggle("雷达: 开", active = true) { btn ->
            val next = !overlayView.isRadarVisible()
            overlayView.setRadarVisible(next)
            styleMiniToggle(btn, if (next) "雷达: 开" else "雷达: 关", next)
        }
        statusRow.addView(
            radarToggleBtn,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(24f)).apply {
                marginEnd = dp(6f)
            },
        )

        demoToggleBtn = createMiniToggle("演示残局", active = false) { btn ->
            val label = visionPipeline.cycleDemoScenario()
            if (label != null) {
                styleMiniToggle(btn, "演示中 · 切下局", true)
                updateRuleChipStyles(brain.currentMode)
                val adv = visionPipeline.reevaluateCurrentHand()
                if (adv != null) {
                    updateDecisionCard(adv)
                    speakDiscard(adv.recommendedTile, adv.tileName, force = true)
                }
                showBanner("已加载演示：$label（可点击顶部规则热切换）", durationMs = 2800L)
            } else {
                styleMiniToggle(btn, "演示残局", false)
                decisionCard.visibility = View.GONE
                lastSpokenTile = -1
                showBanner("已退出残局演示，切回实拍识别模式", durationMs = 2200L)
            }
        }
        statusRow.addView(
            demoToggleBtn,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(24f)),
        )
        topBar.addView(statusRow)

        val ruleScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            setPadding(0, dp(6f), 0, 0)
        }
        val ruleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        ruleButtons.clear()
        val ruleLabels = arrayOf(
            "大众/国标",
            "血战到底 · 定缺",
            "血流成河 · 清一色",
            "二人雀神 · 64张",
            "红中赖子",
            "广东推倒胡",
        )
        for (idx in ruleLabels.indices) {
            val btn = Button(this).apply {
                text = ruleLabels[idx]
                textSize = 11f
                isAllCaps = false
                minHeight = 0; minimumHeight = 0
                minWidth = 0; minimumWidth = 0
                setPadding(dp(11f), dp(2f), dp(11f), dp(2f))
                setOnClickListener {
                    it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    switchRuleHot(idx)
                }
            }
            ruleButtons.add(btn)
            ruleRow.addView(
                btn,
                LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(28f)).apply {
                    marginEnd = dp(6f)
                },
            )
        }
        updateRuleChipStyles(0)
        ruleScroll.addView(ruleRow)
        topBar.addView(ruleScroll)

        root.addView(
            topBar,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            ).apply {
                setMargins(dp(10f), dp(8f), dp(10f), 0)
            },
        )

        // 4. 右上角战术决策 Hero 卡片（拟真牌面 + 主指令 + Top-3 候选对比）
        decisionCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(10f), dp(8f), dp(12f), dp(8f))
            background = glassPanel(bgAlpha = 212, strokeColor = Color.argb(190, 255, 42, 133), radiusDp = 12f)
        }

        val heroTop = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        heroTileFace = TextView(this).apply {
            text = "七万"
            textSize = 13.5f
            gravity = Gravity.CENTER
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setTextColor(Color.rgb(190, 24, 34))
            background = GradientDrawable().apply {
                setColor(Color.rgb(250, 248, 240))
                cornerRadius = dpf(6f)
                setStroke(dp(1.8f), Color.rgb(42, 152, 114))
            }
        }
        heroTop.addView(heroTileFace, LinearLayout.LayoutParams(dp(36f), dp(46f)).apply {
            marginEnd = dp(10f)
        })

        val heroRight = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        heroActionText = TextView(this).apply {
            text = "推荐打 --"
            textSize = 18f
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setTextColor(Color.rgb(0, 255, 224))
        }
        heroMetaText = TextView(this).apply {
            text = "余 - 张 · 推理 --μs"
            textSize = 10.5f
            setTextColor(Color.rgb(210, 228, 242))
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
        }
        heroRight.addView(heroActionText)
        heroRight.addView(heroMetaText)
        heroTop.addView(heroRight)
        decisionCard.addView(heroTop)

        heroCandidatesText = TextView(this).apply {
            text = "#1 --  |  #2 --  |  #3 --"
            textSize = 9.5f
            setTextColor(Color.rgb(176, 212, 232))
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setPadding(0, dp(5f), 0, 0)
        }
        decisionCard.addView(heroCandidatesText)

        root.addView(
            decisionCard,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END,
            ).apply {
                setMargins(0, dp(88f), dp(10f), 0)
            },
        )

        // 5. 居中非侵入式提示胶囊
        inlineBanner = TextView(this).apply {
            visibility = View.GONE
            alpha = 0f
            textSize = 11.5f
            setTextColor(Color.WHITE)
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
            background = glassPanel(bgAlpha = 225, strokeColor = Color.argb(180, 0, 240, 255), radiusDp = 16f)
        }
        root.addView(
            inlineBanner,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.CENTER_HORIZONTAL,
            ).apply {
                setMargins(0, dp(86f), 0, 0)
            },
        )

        // 6. 左下精简控制坞
        val dock = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(7f), dp(5f), dp(7f), dp(5f))
            background = glassPanel(bgAlpha = 196, strokeColor = Color.argb(120, 255, 42, 133), radiusDp = 12f)
        }

        voiceButton = createActionButton("语音: 开", accent = true) {
            voiceEnabled = !voiceEnabled
            voiceButton.text = if (voiceEnabled) "语音: 开" else "语音: 关"
            updateActionButtonStyle(voiceButton, voiceEnabled)
            showBanner(if (voiceEnabled) "已开启离线语音播报" else "已静音语音播报", durationMs = 1500L)
        }
        dock.addView(voiceButton, actionLp())

        cornerModeButton = createActionButton("锁屏: 自动") {
            val nextManual = !visionPipeline.isManualMode()
            visionPipeline.setManualMode(nextManual)
            overlayView.setCornerHandlesVisible(nextManual)
            cornerModeButton.text = if (nextManual) "微调中" else "锁屏: 自动"
            updateActionButtonStyle(cornerModeButton, nextManual, warm = true)
            resetCornersButton.visibility = if (nextManual) View.VISIBLE else View.GONE
            showBanner(
                if (nextManual) "拖拽 4 个圆点对齐手机 A 屏幕，并核对青色 14 槽参考框"
                else "已切回自动屏幕追踪（0.25× 降采样加速）",
                durationMs = 2600L,
            )
        }
        dock.addView(cornerModeButton, actionLp())

        aspectButton = createActionButton("16:9 标准") {
            val preset = visionPipeline.toggleAspectPreset()
            aspectButton.text = preset.label
            showBanner("已切换手牌槽位比例为「${preset.label}」", durationMs = 1800L)
        }
        dock.addView(aspectButton, actionLp())

        resetCornersButton = createActionButton("归位") {
            visionPipeline.resetCornersToDefault()
            showBanner("已重置四角锚点至默认居中位置", durationMs = 1600L)
        }.apply { visibility = View.GONE }
        dock.addView(resetCornersButton, actionLp())

        calibButton = createActionButton("皮肤录入") {
            visionPipeline.triggerSkinCalibration()
            showBanner("将在下一清晰帧以 EMA 融合方式录入牌面特征（长按可恢复默认）", durationMs = 2400L)
        }.apply {
            setOnLongClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                visionPipeline.resetSkinTemplates()
                showBanner("已清除自定义缓存，恢复内置 34 张先验模板", isWarning = true, durationMs = 2200L)
                true
            }
        }
        dock.addView(calibButton, actionLp())

        val resetBtn = createActionButton("新局重置") {
            brain.resetGame()
            visionPipeline.resetRoundTracking()
            lastSpokenTile = -1
            decisionCard.visibility = View.GONE
            showBanner("已清空跨帧记牌记忆 H_state，开启新对局", durationMs = 2000L)
        }
        dock.addView(resetBtn, actionLp(isLast = true))

        root.addView(
            dock,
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

    private fun glassPanel(bgAlpha: Int, strokeColor: Int, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            setColor(Color.argb(bgAlpha, 6, 12, 22))
            cornerRadius = dpf(radiusDp)
            setStroke(dp(1f), strokeColor)
        }

    private fun createMiniToggle(label: String, active: Boolean, onClick: (Button) -> Unit): Button =
        Button(this).apply {
            minHeight = 0; minimumHeight = 0
            minWidth = 0; minimumWidth = 0
            isAllCaps = false
            textSize = 10f
            setPadding(dp(8f), dp(1f), dp(8f), dp(1f))
            styleMiniToggle(this, label, active)
            setOnClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                onClick(this)
            }
        }

    private fun styleMiniToggle(btn: Button, label: String, active: Boolean) {
        btn.text = label
        btn.setTextColor(if (active) Color.rgb(6, 12, 22) else Color.rgb(200, 225, 240))
        btn.background = GradientDrawable().apply {
            setColor(if (active) Color.rgb(0, 240, 255) else Color.argb(135, 22, 36, 56))
            cornerRadius = dpf(12f)
            setStroke(dp(1f), if (active) Color.WHITE else Color.argb(130, 0, 240, 255))
        }
    }

    private fun createActionButton(label: String, accent: Boolean = false, onClick: () -> Unit): Button =
        Button(this).apply {
            text = label
            textSize = 10.5f
            isAllCaps = false
            minHeight = 0; minimumHeight = 0
            minWidth = 0; minimumWidth = 0
            setPadding(dp(9f), dp(2f), dp(9f), dp(2f))
            updateActionButtonStyle(this, accent)
            setOnClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                onClick()
            }
        }

    private fun updateActionButtonStyle(btn: Button, active: Boolean, warm: Boolean = false) {
        btn.setTextColor(if (active) Color.rgb(6, 12, 22) else Color.WHITE)
        val fill = when {
            active && warm -> Color.rgb(255, 196, 40)
            active -> Color.rgb(0, 240, 255)
            else -> Color.argb(205, 18, 32, 52)
        }
        val stroke = when {
            active -> Color.WHITE
            warm -> Color.argb(170, 255, 196, 40)
            else -> Color.argb(150, 0, 240, 255)
        }
        btn.background = GradientDrawable().apply {
            setColor(fill)
            cornerRadius = dpf(8f)
            setStroke(dp(1f), stroke)
        }
    }

    private fun actionLp(isLast: Boolean = false): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30f)).apply {
            if (!isLast) marginEnd = dp(5f)
        }

    private fun showBanner(message: String, isWarning: Boolean = false, durationMs: Long = 2200L) {
        uiHandler.removeCallbacks(hideBannerRunnable)
        inlineBanner.text = message
        inlineBanner.background = glassPanel(
            bgAlpha = 232,
            strokeColor = if (isWarning) Color.rgb(255, 92, 128) else Color.rgb(0, 240, 255),
            radiusDp = 16f,
        )
        inlineBanner.visibility = View.VISIBLE
        inlineBanner.animate().cancel()
        inlineBanner.animate().alpha(1f).setDuration(140L).start()
        uiHandler.postDelayed(hideBannerRunnable, durationMs)
    }

    private fun switchRuleHot(modeIdx: Int) {
        brain.switchRule(modeIdx)
        updateRuleChipStyles(modeIdx)
        val reEval = visionPipeline.reevaluateCurrentHand()
        if (reEval != null) {
            updateDecisionCard(reEval)
            speakDiscard(reEval.recommendedTile, reEval.tileName, force = true)
        }
        val modeName = brain.modeNames.getOrElse(modeIdx) { "模式$modeIdx" }
        showBanner("热切换「$modeName」· 保留 ${brain.totalSeenCount()} 张记牌记忆", durationMs = 2000L)
    }

    private fun updateRuleChipStyles(activeIdx: Int) {
        for (i in ruleButtons.indices) {
            val active = i == activeIdx
            val btn = ruleButtons[i]
            btn.setTextColor(if (active) Color.rgb(6, 12, 22) else Color.rgb(210, 232, 245))
            btn.background = GradientDrawable().apply {
                setColor(if (active) Color.rgb(0, 240, 255) else Color.argb(168, 16, 28, 46))
                cornerRadius = dpf(14f)
                setStroke(dp(1f), if (active) Color.WHITE else Color.argb(120, 0, 240, 255))
            }
        }
    }

    private fun updateDecisionCard(adv: MultiRuleMahjongBrain.AdviceResult) {
        decisionCard.visibility = View.VISIBLE
        val tileIdx = adv.recommendedTile
        heroTileFace.text = formatTileGlyph(tileIdx)
        heroTileFace.setTextColor(tileGlyphColor(tileIdx))
        heroActionText.text = "打 ${adv.tileName}"
        val rem = adv.remainingCounts.getOrElse(tileIdx) { 0 }
        heroMetaText.text = "余 ${rem} 张 · 脑核 ${adv.inferenceMicros}μs"

        val cands = adv.topCandidates
        if (cands.isNotEmpty()) {
            heroCandidatesText.text = buildString {
                for (i in cands.indices) {
                    if (i > 0) append("  |  ")
                    append('#').append(i + 1).append(' ').append(cands[i].tileShort)
                }
            }
        }
    }

    private fun formatTileGlyph(idx: Int): String = when (idx) {
        in 0..8 -> "${NUM_CN[idx]}\n万"
        in 9..17 -> "${NUM_CN[idx - 9]}\n筒"
        in 18..26 -> "${NUM_CN[idx - 18]}\n条"
        else -> MultiRuleMahjongBrain.TILE_SHORT[idx]
    }

    private fun tileGlyphColor(idx: Int): Int = when (idx) {
        in 0..8 -> Color.rgb(194, 24, 34)      // 万：朱砂红
        in 9..17 -> Color.rgb(22, 92, 188)     // 筒：青花蓝
        in 18..26 -> Color.rgb(18, 138, 72)    // 条：翡翠绿
        31 -> Color.rgb(212, 20, 32)           // 红中
        32 -> Color.rgb(14, 148, 66)           // 发财
        33 -> Color.rgb(86, 102, 128)          // 白板
        else -> Color.rgb(32, 38, 48)          // 风牌：墨黑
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

        when {
            packet.isOccluded -> {
                airGapBadge.text = "● 遮挡冻结"
                airGapBadge.setTextColor(Color.rgb(255, 110, 132))
            }
            packet.isDemoMode -> {
                airGapBadge.text = "● 演示 · 0联网"
                airGapBadge.setTextColor(Color.rgb(255, 198, 62))
            }
            else -> {
                airGapBadge.text = "● 物理隔离 · 0联网"
                airGapBadge.setTextColor(Color.rgb(52, 255, 178))
            }
        }

        val kbText = String.format(Locale.US, "%.1fKB", brain.modelSizeBytes / 1024f)
        val seenCount = packet.advice?.totalSeen ?: brain.totalSeenCount()
        telemetryText.text = String.format(
            Locale.US,
            "  权重 %s · 记牌 %d · 皮肤 %d/34 · %.1fFPS · %.1fms",
            kbText,
            seenCount,
            packet.calibratedCount,
            packet.fps,
            packet.processTimeMs,
        )

        val adv = packet.advice
        if (adv != null && !packet.isOccluded) {
            updateDecisionCard(adv)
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
            tts?.setSpeechRate(1.18f)
        }
    }

    override fun onDestroy() {
        uiHandler.removeCallbacks(hideBannerRunnable)
        cameraExecutor.shutdown()
        visionPipeline.release()
        tts?.stop()
        tts?.shutdown()
        super.onDestroy()
    }

    companion object {
        private val NUM_CN = arrayOf("一", "二", "三", "四", "五", "六", "七", "八", "九")
    }
}
