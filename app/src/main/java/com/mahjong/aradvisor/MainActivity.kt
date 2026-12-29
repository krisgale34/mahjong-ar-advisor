package com.mahjong.aradvisor

import android.Manifest
import android.app.AlertDialog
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
import android.widget.ScrollView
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
 * 生产级双机物理隔离麻将 AR 军师主界面（v1.2.0）。
 *
 * 新增实拍体验：
 *  - 移除阻塞屏幕的红色遮挡弹窗，顶部状态徽标动态反映「已锁定 X 张手牌 / 移动防抖 / 寻屏中」。
 *  - 点击取景画面中任意已识别牌面小框，或点击「皮肤校准」，弹出 34 牌网格选择器，
 *    点击真实牌面即可 1 秒绑定自定义皮肤并永久本地缓存（0 联网）。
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
        overlayView.onDetectedTileTapped = { overlay ->
            showTileCalibrationPicker(overlay)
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

        // 1. CameraX 预览视图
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
            text = "● 寻屏中 · 0联网"
            textSize = 10.5f
            setTextColor(Color.rgb(0, 240, 255))
            typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            setPadding(dp(8f), dp(2f), dp(8f), dp(2f))
            background = badgeBg(Color.argb(70, 0, 120, 150), Color.argb(180, 0, 240, 255))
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

        // 4. 右上角战术决策 Hero 卡片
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
            background = glassPanel(bgAlpha = 230, strokeColor = Color.argb(180, 0, 240, 255), radiusDp = 16f)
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
                if (nextManual) "拖拽 4 个圆点对齐手机 A 屏幕；平时推荐自动追踪"
                else "已切回自动识别（圆角屏幕凸包追踪 + 动态手牌分割）",
                durationMs = 2600L,
            )
        }
        dock.addView(cornerModeButton, actionLp())

        aspectButton = createActionButton("16:9 标准") {
            val preset = visionPipeline.toggleAspectPreset()
            aspectButton.text = preset.label
            showBanner("已切换回退槽位比例为「${preset.label}」", durationMs = 1800L)
        }
        dock.addView(aspectButton, actionLp())

        resetCornersButton = createActionButton("归位") {
            visionPipeline.resetCornersToDefault()
            showBanner("已重置四角锚点至默认全画幅", durationMs = 1600L)
        }.apply { visibility = View.GONE }
        dock.addView(resetCornersButton, actionLp())

        calibButton = createActionButton("皮肤校准") {
            showTileCalibrationPicker(null)
        }.apply {
            setOnLongClickListener {
                it.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                visionPipeline.resetSkinTemplates()
                showBanner("已清除自定义校准，恢复内置 34 张渲染模板", isWarning = true, durationMs = 2200L)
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

    /**
     * 34 张牌快速校准弹窗：
     *  - 若用户点击画面中某张已识别牌的小框触发（targetOverlay != null），点击实际牌面即可 1 秒永久绑定该皮肤。
     *  - 若点击底部「皮肤校准」触发（targetOverlay == null），提供清晰指引及一键重置模板入口。
     */
    private fun showTileCalibrationPicker(targetOverlay: ScreenARVisionPipeline.DetectedSlotOverlay?) {
        val currentName = if (targetOverlay != null) {
            MultiRuleMahjongBrain.TILE_NAMES[targetOverlay.tileIdx]
        } else {
            null
        }
        val title = if (targetOverlay?.descriptor != null) {
            "点选实际牌面以永久校准（当前识别为：$currentName）"
        } else {
            "皮肤快速校准（已自定义 ${visionPipeline.calibratedTemplateCount()}/34 张）"
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            setBackgroundColor(Color.rgb(10, 18, 32))
        }

        val hint = TextView(this).apply {
            text = if (targetOverlay?.descriptor != null) {
                "点击下方正确的牌面按钮，即可将该牌面特征永久写入本地缓存："
            } else {
                "直接点击摄像头画面中任意一张已识别手牌底部的小标签（如 3万、7筒），即可 1 秒精准校准该皮肤。"
            }
            setTextColor(Color.rgb(192, 224, 240))
            textSize = 11.5f
            setPadding(0, 0, 0, dp(8f))
        }
        container.addView(hint)

        var dialogRef: AlertDialog? = null

        if (targetOverlay?.descriptor != null) {
            val scroll = ScrollView(this)
            val rowsWrap = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            val rowDefs = arrayOf(
                0..8,
                9..17,
                18..26,
                27..33,
            )
            for (range in rowDefs) {
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                for (tileIdx in range) {
                    val b = Button(this).apply {
                        text = MultiRuleMahjongBrain.TILE_SHORT[tileIdx]
                        textSize = 10.5f
                        isAllCaps = false
                        minHeight = 0; minimumHeight = 0
                        minWidth = 0; minimumWidth = 0
                        setPadding(dp(4f), dp(4f), dp(4f), dp(4f))
                        setTextColor(tileGlyphColor(tileIdx))
                        background = GradientDrawable().apply {
                            setColor(Color.rgb(248, 244, 234))
                            cornerRadius = dpf(5f)
                            setStroke(
                                dp(if (tileIdx == targetOverlay.tileIdx) 2f else 1f),
                                if (tileIdx == targetOverlay.tileIdx) Color.rgb(255, 42, 133) else Color.rgb(80, 140, 130),
                            )
                        }
                        setOnClickListener {
                            val ok = visionPipeline.bindTileSkinFromTap(targetOverlay, tileIdx)
                            if (ok) {
                                showBanner(
                                    "已校准为「${MultiRuleMahjongBrain.TILE_NAMES[tileIdx]}」· 自定义 ${visionPipeline.calibratedTemplateCount()}/34",
                                    durationMs = 2400L,
                                )
                            }
                            dialogRef?.dismiss()
                        }
                    }
                    row.addView(
                        b,
                        LinearLayout.LayoutParams(0, dp(34f), 1f).apply {
                            marginEnd = dp(3f)
                            bottomMargin = dp(4f)
                        },
                    )
                }
                rowsWrap.addView(row)
            }
            scroll.addView(rowsWrap)
            container.addView(scroll)
        }

        val dialog = AlertDialog.Builder(this)
            .setTitle(title)
            .setView(container)
            .setNeutralButton("恢复默认模板") { _, _ ->
                visionPipeline.resetSkinTemplates()
                showBanner("已清除全部自定义皮肤，恢复内置 34 张渲染模板", isWarning = true, durationMs = 2200L)
            }
            .setNegativeButton("关闭", null)
            .create()
        dialogRef = dialog
        dialog.show()
    }

    private fun glassPanel(bgAlpha: Int, strokeColor: Int, radiusDp: Float): GradientDrawable =
        GradientDrawable().apply {
            setColor(Color.argb(bgAlpha, 6, 12, 22))
            cornerRadius = dpf(radiusDp)
            setStroke(dp(1f), strokeColor)
        }

    private fun badgeBg(fill: Int, stroke: Int): GradientDrawable =
        GradientDrawable().apply {
            setColor(fill)
            cornerRadius = dpf(10f)
            setStroke(dp(1f), stroke)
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
        in 0..8 -> Color.rgb(194, 24, 34)
        in 9..17 -> Color.rgb(22, 92, 188)
        in 18..26 -> Color.rgb(18, 138, 72)
        31 -> Color.rgb(212, 20, 32)
        32 -> Color.rgb(14, 148, 66)
        33 -> Color.rgb(86, 102, 128)
        else -> Color.rgb(32, 38, 48)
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
            packet.isDemoMode -> {
                airGapBadge.text = "● 演示 · 0联网"
                airGapBadge.setTextColor(Color.rgb(255, 198, 62))
                airGapBadge.background = badgeBg(Color.argb(72, 150, 100, 12), Color.argb(180, 255, 198, 62))
            }
            packet.isOccluded -> {
                airGapBadge.text = "● 移动防抖"
                airGapBadge.setTextColor(Color.rgb(255, 198, 62))
                airGapBadge.background = badgeBg(Color.argb(72, 150, 100, 12), Color.argb(180, 255, 198, 62))
            }
            packet.handSlotCount >= 4 -> {
                airGapBadge.text = "● 已锁定 ${packet.handSlotCount} 张 · 0联网"
                airGapBadge.setTextColor(Color.rgb(52, 255, 178))
                airGapBadge.background = badgeBg(Color.argb(70, 12, 160, 108), Color.argb(180, 52, 255, 178))
            }
            else -> {
                airGapBadge.text = "● 寻屏中 · 对准麻将"
                airGapBadge.setTextColor(Color.rgb(0, 240, 255))
                airGapBadge.background = badgeBg(Color.argb(66, 0, 120, 150), Color.argb(175, 0, 240, 255))
            }
        }

        val kbText = String.format(Locale.US, "%.1fKB", brain.modelSizeBytes / 1024f)
        val seenCount = packet.advice?.totalSeen ?: brain.totalSeenCount()
        telemetryText.text = String.format(
            Locale.US,
            "  权重 %s · 记牌 %d · 校准 %d/34 · %.1fFPS · %.1fms",
            kbText,
            seenCount,
            packet.calibratedCount,
            packet.fps,
            packet.processTimeMs,
        )

        val adv = packet.advice
        if (adv != null) {
            updateDecisionCard(adv)
            if (!packet.isOccluded) {
                speakDiscard(adv.recommendedTile, adv.tileName, force = false)
            }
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
