package com.mahjong.aradvisor

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * 同机控制中心 + 横屏实测沙盒（v2.0.0）：
 *  - 一键检查并引导开启「悬浮窗」「无障碍截屏与代打」「MediaProjection 高速流（可选）」；
 *  - 实时切换 6 套腾讯欢乐麻将规则、出牌手势（上滑/双击）、自动代打延迟、牌面标签与语音播报；
 *  - 内置 14 张仿真腾讯风格手牌沙盒（支持上滑/双击消牌并自动补摸），可直接实测悬浮识牌与自动代打！
 */
class MainActivity : AppCompatActivity() {

    private lateinit var controller: OnDeviceAdvisorController
    private val dp: Float get() = resources.displayMetrics.density

    private var overlayStatusTv: TextView? = null
    private var a11yStatusTv: TextView? = null
    private var captureStatusTv: TextView? = null
    private var launchBtn: TextView? = null
    private var calibInfoTv: TextView? = null
    private var sandboxBtn: TextView? = null
    private var ruleChips = ArrayList<TextView>()
    private var gestureChips = ArrayList<TextView>()
    private var delayChips = ArrayList<TextView>()
    private var labelToggleBtn: TextView? = null
    private var ttsToggleBtn: TextView? = null
    private var sandboxView: SandboxMahjongHandView? = null
    private var sandboxPresetIdx = 0
    private var sandboxOnlyMode = false
    private var normalDashboardScroll: ScrollView? = null
    private var landscapeSandboxContainer: LinearLayout? = null
    private var rootFrame: LinearLayout? = null

    private val screenCaptureLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == Activity.RESULT_OK && result.data != null) {
                val intent = ScreenCaptureService.buildStartIntent(this, result.resultCode, result.data!!)
                ContextCompat.startForegroundService(this, intent)
                Toast.makeText(this, "已启动 5 FPS 高速无损录屏流", Toast.LENGTH_SHORT).show()
                syncUiState()
            } else {
                Toast.makeText(this, "已取消录屏授权，仍可使用无障碍免弹窗截屏", Toast.LENGTH_SHORT).show()
            }
        }

    private val notifPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { _ ->
            launchMediaProjectionPrompt()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        controller = OnDeviceAdvisorController.get(this)
        buildLayout()
        controller.setUiSyncListener { runOnUiThread { syncUiState() } }
        syncUiState()
    }

    override fun onResume() {
        super.onResume()
        syncUiState()
    }

    override fun onDestroy() {
        controller.setUiSyncListener(null)
        super.onDestroy()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        updateOrientationLayout(newConfig.orientation == Configuration.ORIENTATION_LANDSCAPE)
    }

    private fun buildLayout() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#070C14"))
        }
        rootFrame = root

        val scroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = (14f * dp).toInt()
            setPadding(pad, pad, pad, (24f * dp).toInt())
        }

        // 1. 顶部品牌与物理指标头卡片
        val header = makeCard(borderColor = Color.rgb(0, 240, 255))
        header.addView(TextView(this).apply {
            text = "麻将军师 · 同机无损控制 v2.0.0"
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f)
            typeface = Typeface.DEFAULT_BOLD
        })
        header.addView(TextView(this).apply {
            val kb = String.format("%.2f KB", controller.modelSizeBytes() / 1024f)
            text = "${controller.modelFloatParams()} 参数 ($kb) · 0 联网权限 · 同机无损截屏 + 手势代打"
            setTextColor(Color.rgb(0, 240, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(0, (4f * dp).toInt(), 0, (4f * dp).toInt())
        })
        header.addView(TextView(this).apply {
            text = "放弃手机拍屏幕方案，直接安装于游戏同机系统：无反光、无畸变、无 OpenCV 冗余（~3MB 全架构通用包）。"
            setTextColor(Color.rgb(168, 190, 214))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
        })
        content.addView(header, lpCard())

        // 2. 三项权限/引擎就绪卡片
        val permCard = makeCard()
        permCard.addView(makeSectionTitle("一、 权限与无损截屏引擎"))

        val (ovRow, ovStatus) = makePermissionRow(
            title = "1. 悬浮窗显示（必需）",
            desc = "用于游戏上方绘制空心外框与拖动控制胶囊（不遮挡牌面像素）",
            btnLabel = "去授权",
        ) {
            if (!Settings.canDrawOverlays(this)) {
                val intent = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName"))
                startActivity(intent)
            } else {
                Toast.makeText(this, "悬浮窗权限已就绪", Toast.LENGTH_SHORT).show()
            }
        }
        overlayStatusTv = ovStatus
        permCard.addView(ovRow)

        val (a11yRow, a11yStatus) = makePermissionRow(
            title = "2. 无障碍控制与免弹窗截屏（推荐）",
            desc = "Android 11+ 支持免录屏弹窗抓图，同时提供上滑/双击自动代打能力",
            btnLabel = "去开启",
        ) {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
        a11yStatusTv = a11yStatus
        permCard.addView(a11yRow)

        val (capRow, capStatus) = makePermissionRow(
            title = "3. MediaProjection 高速录屏流（可选 5 FPS）",
            desc = "兼容 Android 8–10 或偏好更高抓帧频率时启用",
            btnLabel = "启用录屏",
        ) {
            if (ScreenCaptureService.isStreaming) {
                startService(ScreenCaptureService.buildStopIntent(this))
                syncUiState()
            } else {
                requestMediaProjection()
            }
        }
        captureStatusTv = capStatus
        permCard.addView(capRow)
        content.addView(permCard, lpCard())

        // 3. 启动 / 沙盒主按钮行
        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val mainLaunch = TextView(this).apply {
            text = "启动同机悬浮军师"
            gravity = Gravity.CENTER
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            typeface = Typeface.DEFAULT_BOLD
            background = roundBg(Color.rgb(212, 30, 102), Color.rgb(255, 130, 180), 12f)
            setPadding(0, (12f * dp).toInt(), 0, (12f * dp).toInt())
            setOnClickListener {
                if (controller.isRunning()) {
                    controller.stopAll()
                } else {
                    if (controller.startOverlay()) {
                        Toast.makeText(this@MainActivity, "悬浮军师已启动，切换至《欢乐麻将》或点击右侧沙盒测试", Toast.LENGTH_LONG).show()
                    }
                }
                syncUiState()
            }
        }
        launchBtn = mainLaunch

        val sandToggle = TextView(this).apply {
            text = "横屏沙盒自测"
            gravity = Gravity.CENTER
            setTextColor(Color.rgb(0, 240, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            typeface = Typeface.DEFAULT_BOLD
            background = roundBg(Color.rgb(16, 36, 56), Color.rgb(0, 240, 255), 12f)
            setPadding((14f * dp).toInt(), (12f * dp).toInt(), (14f * dp).toInt(), (12f * dp).toInt())
            setOnClickListener { enterLandscapeSandbox() }
        }
        sandboxBtn = sandToggle

        actionRow.addView(mainLaunch, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        actionRow.addView(
            sandToggle,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = (10f * dp).toInt()
            },
        )
        content.addView(actionRow, lpCard())

        // 4. 策略与触控参数卡片
        val cfgCard = makeCard()
        cfgCard.addView(makeSectionTitle("二、 规则热切换与代打参数"))

        cfgCard.addView(makeSubLabel("腾讯欢乐麻将规则（切换保留已记牌记忆）："))
        val ruleScroll = HorizontalScrollView(this).apply { isHorizontalScrollBarEnabled = false }
        val ruleStrip = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        ruleChips.clear()
        val names = controller.ruleNames()
        for (i in names.indices) {
            val chip = makeSelectChip(names[i]) {
                controller.setRule(i)
            }
            ruleChips.add(chip)
            ruleStrip.addView(chip, lpChip())
        }
        ruleScroll.addView(ruleStrip)
        cfgCard.addView(ruleScroll)

        cfgCard.addView(makeSubLabel("出牌手势模式："))
        val gRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        gestureChips.clear()
        for (gm in ScreenFrameAnalyzer.GestureMode.values()) {
            val chip = makeSelectChip(gm.label) {
                controller.setGestureMode(gm)
            }
            gestureChips.add(chip)
            gRow.addView(chip, lpChip())
        }
        cfgCard.addView(gRow)

        cfgCard.addView(makeSubLabel("自动代打思考延迟（防误触安全延时）："))
        val dRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        delayChips.clear()
        for (ms in longArrayOf(800L, 1200L, 2000L)) {
            val chip = makeSelectChip("${ms / 1000f}s") {
                controller.setAutoDelayMs(ms)
            }
            delayChips.add(chip)
            dRow.addView(chip, lpChip())
        }
        cfgCard.addView(dRow)

        val toggleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, (10f * dp).toInt(), 0, 0)
        }
        val lBtn = makeSelectChip("牌面小标签:开") {
            controller.setShowLabels(!controller.showLabels)
        }
        val tBtn = makeSelectChip("语音播报:开") {
            controller.setTtsEnabled(!controller.ttsEnabled)
        }
        val rstBtn = makeSelectChip("重置校准") {
            controller.resetCalibration()
        }
        labelToggleBtn = lBtn
        ttsToggleBtn = tBtn
        toggleRow.addView(lBtn, lpChip())
        toggleRow.addView(tBtn, lpChip())
        toggleRow.addView(rstBtn, lpChip())
        cfgCard.addView(toggleRow)

        val cInfo = TextView(this).apply {
            setTextColor(Color.rgb(150, 174, 202))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            setPadding(0, (6f * dp).toInt(), 0, 0)
        }
        calibInfoTv = cInfo
        cfgCard.addView(cInfo)
        content.addView(cfgCard, lpCard())

        // 5. 内置沙盒说明入口卡片
        val tipCard = makeCard()
        tipCard.addView(makeSectionTitle("三、 使用步骤"))
        tipCard.addView(TextView(this).apply {
            text = "1）开启「悬浮窗」+「无障碍控制与免弹窗截屏」；\n" +
                "2）点击「启动同机悬浮军师」后可先点「横屏沙盒自测」，亲眼验证悬浮框锁定与「⚡代打 / 自动:开」上滑消牌；\n" +
                "3）切入《腾讯欢乐麻将》横屏对局即可全自动无损识牌与手势控制；\n" +
                "4）若某张特殊皮肤牌识别不准，点击悬浮条「校准」再点该牌即可永久绑定。"
            setTextColor(Color.rgb(186, 206, 226))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setLineSpacing(4f * dp, 1f)
        })
        content.addView(tipCard, lpCard())

        scroll.addView(content)
        normalDashboardScroll = scroll
        root.addView(scroll)

        // 横屏全屏仿真麻将沙盒（用于无游戏时直接在本机测试截屏识牌 + 手势代打）
        val sbContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0A4F4B"))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }
        val sbTopBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((14f * dp).toInt(), (56f * dp).toInt(), (14f * dp).toInt(), (6f * dp).toInt())
        }
        val sbInfo = TextView(this).apply {
            text = "仿真《欢乐麻将》横屏牌桌（支持手动或「⚡代打」上滑/双击消牌并自动补摸）"
            setTextColor(Color.rgb(218, 250, 240))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val nextPresetBtn = makeSelectChip("切换残局") {
            sandboxPresetIdx = (sandboxPresetIdx + 1) % SandboxMahjongHandView.PRESETS.size
            sandboxView?.loadPreset(sandboxPresetIdx)
        }
        val exitSbBtn = makeSelectChip("退出横屏沙盒") {
            exitLandscapeSandbox()
        }
        sbTopBar.addView(sbInfo)
        sbTopBar.addView(nextPresetBtn, lpChip())
        sbTopBar.addView(exitSbBtn, lpChip())
        sbContainer.addView(sbTopBar)

        val sbView = SandboxMahjongHandView(this) { discardedTile ->
            Toast.makeText(this, "沙盒已打出：${MultiRuleMahjongBrain.TILE_NAMES[discardedTile]}，已自动补摸新牌", Toast.LENGTH_SHORT).show()
        }
        sandboxView = sbView
        sbContainer.addView(
            sbView,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )
        landscapeSandboxContainer = sbContainer
        root.addView(sbContainer)

        setContentView(root)
        updateOrientationLayout(resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE)
    }

    private fun enterLandscapeSandbox() {
        sandboxOnlyMode = true
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        updateOrientationLayout(true)
        if (!controller.isRunning() && Settings.canDrawOverlays(this)) {
            controller.startOverlay()
        }
    }

    private fun exitLandscapeSandbox() {
        sandboxOnlyMode = false
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        updateOrientationLayout(false)
    }

    private fun updateOrientationLayout(isLandscape: Boolean) {
        val showSandbox = isLandscape || sandboxOnlyMode
        normalDashboardScroll?.visibility = if (showSandbox) View.GONE else View.VISIBLE
        landscapeSandboxContainer?.visibility = if (showSandbox) View.VISIBLE else View.GONE
    }

    private fun requestMediaProjection() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notifPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            return
        }
        launchMediaProjectionPrompt()
    }

    private fun launchMediaProjectionPrompt() {
        val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        screenCaptureLauncher.launch(mgr.createScreenCaptureIntent())
    }

    private fun syncUiState() {
        val hasOverlay = Settings.canDrawOverlays(this)
        val hasA11y = MahjongAccessibilityService.isConnected()
        val hasStream = ScreenCaptureService.isStreaming

        overlayStatusTv?.text = if (hasOverlay) "● 已授权" else "○ 未授权"
        overlayStatusTv?.setTextColor(if (hasOverlay) Color.rgb(0, 240, 175) else Color.rgb(255, 118, 128))

        a11yStatusTv?.text = if (hasA11y) "● 已连接" else "○ 未开启"
        a11yStatusTv?.setTextColor(if (hasA11y) Color.rgb(0, 240, 175) else Color.rgb(255, 196, 80))

        captureStatusTv?.text = if (hasStream) "● 5FPS 运行中" else "○ 待启用"
        captureStatusTv?.setTextColor(if (hasStream) Color.rgb(0, 240, 255) else Color.rgb(160, 182, 206))

        val isRunning = controller.isRunning()
        launchBtn?.text = if (isRunning) "停止同机悬浮军师" else "启动同机悬浮军师"
        launchBtn?.background = roundBg(
            if (isRunning) Color.rgb(52, 66, 88) else Color.rgb(212, 30, 102),
            if (isRunning) Color.rgb(130, 160, 196) else Color.rgb(255, 130, 180),
            12f,
        )

        val curRule = controller.currentRuleIndex()
        for (i in ruleChips.indices) {
            styleChip(ruleChips[i], i == curRule)
        }
        val gmValues = ScreenFrameAnalyzer.GestureMode.values()
        for (i in gestureChips.indices) {
            styleChip(gestureChips[i], gmValues[i] == controller.gestureMode)
        }
        val delays = longArrayOf(800L, 1200L, 2000L)
        for (i in delayChips.indices) {
            styleChip(delayChips[i], delays[i] == controller.autoDelayMs)
        }
        labelToggleBtn?.text = if (controller.showLabels) "牌面小标签:开" else "牌面小标签:关"
        styleChip(labelToggleBtn, controller.showLabels)
        ttsToggleBtn?.text = if (controller.ttsEnabled) "语音播报:开" else "语音播报:关"
        styleChip(ttsToggleBtn, controller.ttsEnabled)
        calibInfoTv?.text = "已绑定自定义牌面模板：${controller.calibratedCount()} / 34 张（本地持久化保存）"
    }

    private fun makeCard(borderColor: Int = Color.argb(95, 86, 128, 176)): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundBg(Color.rgb(13, 22, 36), borderColor, 14f)
            val pad = (14f * dp).toInt()
            setPadding(pad, (12f * dp).toInt(), pad, (12f * dp).toInt())
        }

    private fun makeSectionTitle(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextColor(Color.WHITE)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
        typeface = Typeface.DEFAULT_BOLD
        setPadding(0, 0, 0, (8f * dp).toInt())
    }

    private fun makeSubLabel(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextColor(Color.rgb(168, 192, 218))
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
        setPadding(0, (8f * dp).toInt(), 0, (4f * dp).toInt())
    }

    private fun makePermissionRow(
        title: String,
        desc: String,
        btnLabel: String,
        onClick: () -> Unit,
    ): Pair<LinearLayout, TextView> {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, (6f * dp).toInt(), 0, (6f * dp).toInt())
        }
        val info = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        info.addView(TextView(this).apply {
            text = title
            setTextColor(Color.rgb(230, 240, 252))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = Typeface.DEFAULT_BOLD
        })
        info.addView(TextView(this).apply {
            text = desc
            setTextColor(Color.rgb(142, 166, 192))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
        })
        val status = TextView(this).apply {
            text = "○ 未开启"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, (2f * dp).toInt(), 0, 0)
        }
        info.addView(status)

        val btn = TextView(this).apply {
            text = btnLabel
            setTextColor(Color.rgb(0, 240, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = Typeface.DEFAULT_BOLD
            background = roundBg(Color.rgb(18, 40, 62), Color.rgb(0, 240, 255), 8f)
            setPadding((12f * dp).toInt(), (7f * dp).toInt(), (12f * dp).toInt(), (7f * dp).toInt())
            setOnClickListener { onClick() }
        }
        row.addView(info)
        row.addView(
            btn,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = (8f * dp).toInt()
            },
        )
        return row to status
    }

    private fun makeSelectChip(label: String, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding((11f * dp).toInt(), (6f * dp).toInt(), (11f * dp).toInt(), (6f * dp).toInt())
            setOnClickListener { onClick() }
        }

    private fun styleChip(chip: TextView?, active: Boolean) {
        chip ?: return
        chip.setTextColor(if (active) Color.rgb(8, 20, 34) else Color.rgb(210, 226, 244))
        chip.background = roundBg(
            if (active) Color.rgb(0, 240, 255) else Color.rgb(22, 34, 54),
            if (active) Color.rgb(120, 252, 255) else Color.argb(120, 86, 128, 176),
            8f,
        )
    }

    private fun roundBg(fill: Int, stroke: Int, radiusDp: Float): GradientDrawable = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = radiusDp * dp
        setStroke((1f * dp).toInt(), stroke)
    }

    private fun lpCard(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = (12f * dp).toInt()
        }

    private fun lpChip(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = (6f * dp).toInt()
        }

    /**
     * 横屏仿真腾讯欢乐麻将 14 张手牌视图（无第二台手机亦可直接验证悬浮识别、外框对齐与自动上滑/双击出牌）。
     */
    private class SandboxMahjongHandView(
        context: Context,
        private val onDiscardTile: (Int) -> Unit,
    ) : View(context) {
        private val dp = context.resources.displayMetrics.density
        private val hand = ArrayList<Int>(14)
        private val tileRects = ArrayList<RectF>(14)
        private var drawCursor = 0
        private var selectedIdx = -1
        private var downIdx = -1
        private var downY = 0f

        private val ivoryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(236, 233, 226) }
        private val bevelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(25, 108, 52) }
        private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 1.4f * dp
            color = Color.rgb(165, 162, 152)
        }
        private val inkPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            typeface = Typeface.create(Typeface.SERIF, Typeface.BOLD)
            textAlign = Paint.Align.LEFT
        }
        private val textBounds = Rect()
        private val feltPaint = Paint().apply { color = Color.rgb(12, 92, 86) }

        init {
            loadPreset(0)
        }

        fun loadPreset(idx: Int) {
            hand.clear()
            hand.addAll(PRESETS[idx % PRESETS.size].toList())
            selectedIdx = -1
            invalidate()
        }

        private fun layoutRects() {
            tileRects.clear()
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f || hand.isEmpty()) return

            val tileH = (h * 0.44f).coerceIn(72f * dp, 138f * dp)
            val tileW = tileH * 0.74f
            val gap = (tileW * 0.03f).coerceAtLeast(1.5f)
            val drawGap = if (hand.size >= 2 && hand.size % 3 == 2) tileW * 0.28f else 0f
            val totalW = hand.size * tileW + (hand.size - 1) * gap + drawGap
            val startX = (w - totalW) * 0.5f
            val topY = h - tileH - (10f * dp)

            var cx = startX
            for (i in hand.indices) {
                if (i == hand.size - 1 && drawGap > 0f) cx += drawGap
                val lift = if (i == selectedIdx) tileH * 0.14f else 0f
                tileRects.add(RectF(cx, topY - lift, cx + tileW, topY + tileH - lift))
                cx += tileW + gap
            }
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), feltPaint)
            layoutRects()
            for (i in hand.indices) {
                val r = tileRects[i]
                // 绿色顶部 3D 牌背沿 + 象牙白牌面（与真实腾讯欢乐麻将一致，供分割器精准切缝）
                canvas.drawRoundRect(r.left, r.top - 5f * dp, r.right, r.top + 8f * dp, 4f * dp, 4f * dp, bevelPaint)
                canvas.drawRoundRect(r, 4f * dp, 4f * dp, ivoryPaint)
                canvas.drawRoundRect(r, 4f * dp, 4f * dp, borderPaint)
                drawTileFace(canvas, hand[i], r)
            }
        }

        private fun drawTileFace(canvas: Canvas, tileIdx: Int, r: RectF) {
            val padX = r.width() * 0.11f
            val padY = r.height() * 0.10f
            val innerL = r.left + padX
            val innerT = r.top + padY
            val innerW = r.width() - padX * 2f
            val innerH = r.height() - padY * 2f
            val cx = innerL + innerW * 0.5f
            val cy = innerT + innerH * 0.5f

            when (tileIdx) {
                in 0..8 -> {
                    val nums = arrayOf("一", "二", "三", "四", "伍", "六", "七", "八", "九")
                    drawCenteredGlyph(canvas, nums[tileIdx], cx, innerT + innerH * 0.25f, innerH * 0.43f, COL_INK)
                    drawCenteredGlyph(canvas, "萬", cx, innerT + innerH * 0.72f, innerH * 0.46f, COL_RED)
                }
                in 9..17 -> drawTongFace(canvas, tileIdx - 8, innerL, innerT, innerW, innerH)
                in 18..26 -> drawTiaoFace(canvas, tileIdx - 17, innerL, innerT, innerW, innerH)
                27 -> drawCenteredGlyph(canvas, "東", cx, cy, innerH * 0.66f, COL_INK)
                28 -> drawCenteredGlyph(canvas, "南", cx, cy, innerH * 0.66f, COL_INK)
                29 -> drawCenteredGlyph(canvas, "西", cx, cy, innerH * 0.66f, COL_INK)
                30 -> drawCenteredGlyph(canvas, "北", cx, cy, innerH * 0.66f, COL_INK)
                31 -> drawCenteredGlyph(canvas, "中", cx, cy, innerH * 0.66f, COL_RED)
                32 -> drawCenteredGlyph(canvas, "發", cx, cy, innerH * 0.66f, COL_GREEN)
                33 -> {
                    val bp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        style = Paint.Style.STROKE
                        strokeWidth = 2f * dp
                        color = COL_INK
                    }
                    canvas.drawRect(innerL + innerW * 0.08f, innerT + innerH * 0.08f, innerL + innerW * 0.92f, innerT + innerH * 0.92f, bp)
                    canvas.drawRect(innerL + innerW * 0.18f, innerT + innerH * 0.18f, innerL + innerW * 0.82f, innerT + innerH * 0.82f, bp)
                }
            }
        }

        private fun drawCenteredGlyph(canvas: Canvas, glyph: String, cx: Float, cy: Float, size: Float, color: Int) {
            inkPaint.color = color
            inkPaint.textSize = size
            inkPaint.getTextBounds(glyph, 0, glyph.length, textBounds)
            val gx = cx - textBounds.width() * 0.5f - textBounds.left
            val gy = cy + textBounds.height() * 0.5f - textBounds.bottom
            canvas.drawText(glyph, gx, gy, inkPaint)
        }

        private fun drawRing(canvas: Canvas, cx: Float, cy: Float, radius: Float, color: Int) {
            val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { this.color = color }
            canvas.drawCircle(cx, cy, radius, p)
            p.color = Color.rgb(236, 233, 226)
            canvas.drawCircle(cx, cy, radius * 0.48f, p)
            p.color = color
            canvas.drawCircle(cx, cy, radius * 0.28f, p)
        }

        private fun drawTongFace(canvas: Canvas, rank: Int, l: Float, t: Float, w: Float, h: Float) {
            fun px(fx: Float) = l + w * fx
            fun py(fy: Float) = t + h * fy
            when (rank) {
                1 -> {
                    val p = Paint(Paint.ANTI_ALIAS_FLAG)
                    p.color = COL_DGREEN; canvas.drawCircle(px(0.5f), py(0.5f), w * 0.36f, p)
                    p.color = Color.rgb(236, 233, 226); canvas.drawCircle(px(0.5f), py(0.5f), w * 0.23f, p)
                    p.color = COL_RED; canvas.drawCircle(px(0.5f), py(0.5f), w * 0.17f, p)
                    p.color = COL_DGREEN; canvas.drawCircle(px(0.5f), py(0.5f), w * 0.06f, p)
                }
                2 -> { drawRing(canvas, px(0.5f), py(0.25f), w * 0.20f, COL_DGREEN); drawRing(canvas, px(0.5f), py(0.74f), w * 0.20f, COL_DGREEN) }
                3 -> { drawRing(canvas, px(0.26f), py(0.20f), w * 0.16f, COL_DGREEN); drawRing(canvas, px(0.5f), py(0.5f), w * 0.16f, COL_RED); drawRing(canvas, px(0.74f), py(0.80f), w * 0.16f, COL_DGREEN) }
                4 -> { for (fx in floatArrayOf(0.29f, 0.71f)) for (fy in floatArrayOf(0.25f, 0.74f)) drawRing(canvas, px(fx), py(fy), w * 0.16f, COL_DGREEN) }
                5 -> { for (fx in floatArrayOf(0.28f, 0.72f)) for (fy in floatArrayOf(0.20f, 0.80f)) drawRing(canvas, px(fx), py(fy), w * 0.15f, COL_DGREEN); drawRing(canvas, px(0.5f), py(0.5f), w * 0.15f, COL_RED) }
                6 -> { for (fx in floatArrayOf(0.34f, 0.66f)) { drawRing(canvas, px(fx), py(0.20f), w * 0.145f, COL_DGREEN); drawRing(canvas, px(fx), py(0.53f), w * 0.145f, COL_RED); drawRing(canvas, px(fx), py(0.80f), w * 0.145f, COL_RED) } }
                7 -> { drawRing(canvas, px(0.24f), py(0.18f), w * 0.12f, COL_DGREEN); drawRing(canvas, px(0.50f), py(0.26f), w * 0.12f, COL_DGREEN); drawRing(canvas, px(0.76f), py(0.34f), w * 0.12f, COL_DGREEN); for (fx in floatArrayOf(0.30f, 0.70f)) for (fy in floatArrayOf(0.58f, 0.82f)) drawRing(canvas, px(fx), py(fy), w * 0.125f, COL_RED) }
                8 -> { for (fx in floatArrayOf(0.30f, 0.70f)) for (fy in floatArrayOf(0.14f, 0.38f, 0.62f, 0.86f)) drawRing(canvas, px(fx), py(fy), w * 0.125f, COL_DGREEN) }
                else -> { val cols = intArrayOf(COL_INK, COL_RED, COL_DGREEN); for ((ri, fy) in floatArrayOf(0.20f, 0.50f, 0.80f).withIndex()) for (fx in floatArrayOf(0.22f, 0.50f, 0.78f)) drawRing(canvas, px(fx), py(fy), w * 0.12f, cols[ri]) }
            }
        }

        private fun drawTiaoFace(canvas: Canvas, rank: Int, l: Float, t: Float, w: Float, h: Float) {
            val p = Paint(Paint.ANTI_ALIAS_FLAG)
            fun stick(fx: Float, fy0: Float, fy1: Float, color: Int) {
                p.color = color
                val sw = w * 0.13f
                canvas.drawRoundRect(l + w * fx - sw * 0.5f, t + h * fy0, l + w * fx + sw * 0.5f, t + h * fy1, sw * 0.4f, sw * 0.4f, p)
            }
            when (rank) {
                1 -> { p.color = COL_GREEN; canvas.drawCircle(l + w * 0.5f, t + h * 0.42f, w * 0.24f, p); p.color = COL_RED; canvas.drawCircle(l + w * 0.5f, t + h * 0.26f, w * 0.11f, p); stick(0.5f, 0.55f, 0.86f, COL_GREEN) }
                2 -> { stick(0.5f, 0.12f, 0.44f, COL_DGREEN); stick(0.5f, 0.56f, 0.88f, COL_DGREEN) }
                3 -> { stick(0.5f, 0.12f, 0.44f, COL_DGREEN); stick(0.26f, 0.56f, 0.88f, COL_DGREEN); stick(0.74f, 0.56f, 0.88f, COL_DGREEN) }
                4 -> { for (fx in floatArrayOf(0.26f, 0.74f)) { stick(fx, 0.12f, 0.44f, COL_DGREEN); stick(fx, 0.56f, 0.88f, COL_DGREEN) } }
                5 -> { for (fx in floatArrayOf(0.26f, 0.74f)) { stick(fx, 0.12f, 0.44f, COL_DGREEN); stick(fx, 0.56f, 0.88f, COL_DGREEN) }; stick(0.5f, 0.34f, 0.66f, COL_RED) }
                6 -> { for (fx in floatArrayOf(0.25f, 0.50f, 0.75f)) { stick(fx, 0.12f, 0.44f, COL_DGREEN); stick(fx, 0.56f, 0.88f, COL_DGREEN) } }
                7 -> { stick(0.5f, 0.08f, 0.32f, COL_RED); for (fx in floatArrayOf(0.25f, 0.50f, 0.75f)) { stick(fx, 0.38f, 0.60f, COL_DGREEN); stick(fx, 0.66f, 0.88f, COL_DGREEN) } }
                8 -> { for (fx in floatArrayOf(0.24f, 0.76f)) { stick(fx, 0.14f, 0.45f, COL_DGREEN); stick(fx, 0.56f, 0.86f, COL_DGREEN) }; stick(0.42f, 0.24f, 0.42f, COL_DGREEN); stick(0.58f, 0.24f, 0.42f, COL_DGREEN); stick(0.42f, 0.58f, 0.76f, COL_DGREEN); stick(0.58f, 0.58f, 0.76f, COL_DGREEN) }
                else -> { for (fx in floatArrayOf(0.22f, 0.50f, 0.78f)) { val c = if (fx == 0.50f) COL_RED else COL_DGREEN; stick(fx, 0.08f, 0.31f, c); stick(fx, 0.37f, 0.61f, c); stick(fx, 0.67f, 0.90f, c) } }
            }
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    downIdx = hitIndex(event.x, event.y)
                    downY = event.y
                    return downIdx >= 0
                }
                MotionEvent.ACTION_UP -> {
                    val idx = downIdx
                    downIdx = -1
                    if (idx !in hand.indices) return false
                    val dy = downY - event.y
                    if (dy >= max(36f * dp, height * 0.12f)) {
                        // 上滑直接出牌并自动补摸新牌
                        discardAt(idx)
                    } else if (abs(dy) < 18f * dp) {
                        if (selectedIdx == idx) {
                            discardAt(idx)
                        } else {
                            selectedIdx = idx
                            invalidate()
                        }
                    }
                    return true
                }
                else -> return false
            }
        }

        private fun hitIndex(x: Float, y: Float): Int {
            for (i in tileRects.indices) {
                if (tileRects[i].contains(x, y)) return i
            }
            return -1
        }

        private fun discardAt(idx: Int) {
            val discarded = hand.removeAt(idx)
            selectedIdx = -1
            val drawTile = DRAW_POOL[drawCursor % DRAW_POOL.size]
            drawCursor++
            hand.add(drawTile)
            invalidate()
            onDiscardTile(discarded)
        }

        companion object {
            private const val COL_INK = 0xFF1F2329.toInt()
            private const val COL_DGREEN = 0xFF195E2C.toInt()
            private const val COL_GREEN = 0xFF1A7D38.toInt()
            private const val COL_RED = 0xFFB81A24.toInt()

            val PRESETS = arrayOf(
                intArrayOf(7, 19, 20, 23, 26, 10, 10, 12, 12, 13, 13, 14, 28, 1),
                intArrayOf(4, 20, 26, 9, 9, 13, 14, 17, 27, 28, 29, 30, 31, 31),
                intArrayOf(33, 33, 33, 3, 3, 20, 20, 24, 24, 10, 11, 11, 12, 12),
                intArrayOf(0, 1, 2, 6, 7, 8, 12, 13, 19, 20, 21, 23, 24, 25),
            )
            private val DRAW_POOL = intArrayOf(2, 5, 11, 14, 21, 22, 24, 3, 10, 13, 25, 4, 12, 20)
        }
    }
}
