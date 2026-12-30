package com.mahjong.aradvisor

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.GridLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.abs

/**
 * 双窗口悬浮管理系统（Window 1 全屏空心标记 + Window 2 可拖动控制胶囊）。
 * 额外内置悬浮态的「34 牌皮肤绑定选择器」与「可折叠 34 牌剩余雷达」。
 */
class FloatingOverlayManager(
    private val context: Context,
    private val callbacks: Callbacks,
) {
    interface Callbacks {
        fun onManualDiscard()
        fun onToggleAutoPlay()
        fun onCycleRule()
        fun onToggleCalibration()
        fun onResetRound()
        fun onToggleTts()
        fun onStopAll()
        fun onTileCalibrated(tile: ScreenFrameAnalyzer.DetectedTile, trueTileIdx: Int)
        fun onCancelCalibration()
    }

    private val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val dp = context.resources.displayMetrics.density

    private var targetView: FloatingTargetOverlayView? = null
    private var targetParams: WindowManager.LayoutParams? = null
    private var podRoot: LinearLayout? = null
    private var podParams: WindowManager.LayoutParams? = null
    private var pickerView: View? = null

    private var statusTv: TextView? = null
    private var recBadgeTv: TextView? = null
    private var autoBtn: TextView? = null
    private var ruleBtn: TextView? = null
    private var calibBtn: TextView? = null
    private var radarBtn: TextView? = null
    private var ttsBtn: TextView? = null
    private var radarScroll: HorizontalScrollView? = null
    private var radarCells: Array<TextView?> = arrayOfNulls(MultiRuleMahjongBrain.NUM_TILES)
    private var radarVisible = false

    private var showing = false

    fun isShowing(): Boolean = showing

    fun canDrawOverlays(): Boolean = Settings.canDrawOverlays(context)

    fun show(): Boolean {
        if (showing) return true
        if (!canDrawOverlays()) return false

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        // Window 1: 全屏穿透标记层
        val tv = FloatingTargetOverlayView(context).apply {
            setTileTapListener { tapped ->
                setCalibrationTouchable(false)
                showCalibrationPicker(tapped)
            }
        }
        val tParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }

        // Window 2: 可拖动顶部控制胶囊 + 可折叠 34 牌雷达
        val pod = buildControlPod()
        val pParams = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            x = 0
            y = (10f * dp).toInt()
        }

        return try {
            wm.addView(tv, tParams)
            wm.addView(pod, pParams)
            targetView = tv
            targetParams = tParams
            podRoot = pod
            podParams = pParams
            showing = true
            true
        } catch (_: Throwable) {
            safeRemove(tv)
            safeRemove(pod)
            targetView = null
            podRoot = null
            showing = false
            false
        }
    }

    fun hide() {
        dismissCalibrationPicker()
        targetView?.let { safeRemove(it) }
        podRoot?.let { safeRemove(it) }
        targetView = null
        targetParams = null
        podRoot = null
        podParams = null
        showing = false
    }

    fun setCalibrationTouchable(enabled: Boolean) {
        val tv = targetView ?: return
        val params = targetParams ?: return
        params.flags = if (enabled) {
            params.flags and WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE.inv()
        } else {
            params.flags or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
        }
        runCatching { wm.updateViewLayout(tv, params) }
    }

    fun updateState(
        snapshot: ScreenFrameAnalyzer.FrameSnapshot?,
        showLabels: Boolean,
        calibrationMode: Boolean,
        autoPlay: Boolean,
        ruleName: String,
        ttsEnabled: Boolean,
        engineTag: String,
        remainingCounts: IntArray,
        totalSeen: Int,
    ) {
        targetView?.updateSnapshot(snapshot, showLabels, calibrationMode)

        val advice = snapshot?.advice
        val statusMsg = when {
            calibrationMode -> "校准中 · 点牌绑定"
            snapshot != null -> "${snapshot.statusText} · 已记${totalSeen} · $engineTag"
            else -> "同机无损就绪 · $engineTag"
        }
        statusTv?.text = statusMsg

        if (advice != null) {
            recBadgeTv?.text = "打 ${advice.tileName}"
            recBadgeTv?.visibility = View.VISIBLE
        } else {
            recBadgeTv?.visibility = View.GONE
        }

        autoBtn?.apply {
            text = if (autoPlay) "自动:开" else "自动:关"
            background = chipBg(
                if (autoPlay) Color.argb(235, 16, 163, 127) else Color.argb(200, 34, 48, 70),
                if (autoPlay) Color.rgb(0, 255, 210) else Color.argb(140, 120, 150, 190),
            )
        }
        ruleBtn?.text = ruleName.take(4)
        calibBtn?.background = chipBg(
            if (calibrationMode) Color.argb(235, 196, 145, 10) else Color.argb(200, 34, 48, 70),
            if (calibrationMode) Color.rgb(255, 224, 90) else Color.argb(140, 120, 150, 190),
        )
        ttsBtn?.text = if (ttsEnabled) "音" else "静"
        ttsBtn?.setTextColor(if (ttsEnabled) Color.rgb(0, 240, 255) else Color.argb(160, 170, 185, 205))

        for (i in 0 until MultiRuleMahjongBrain.NUM_TILES) {
            val cell = radarCells[i] ?: continue
            val rem = if (i < remainingCounts.size) remainingCounts[i] else 4
            cell.text = "${MultiRuleMahjongBrain.TILE_SHORT[i]}\n$rem"
            cell.setTextColor(
                when {
                    rem == 0 -> Color.rgb(120, 130, 148)
                    rem == 1 -> Color.rgb(255, 92, 138)
                    rem == 4 -> Color.rgb(110, 255, 196)
                    else -> Color.rgb(218, 232, 248)
                },
            )
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun buildControlPod(): LinearLayout {
        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                setColor(Color.argb(226, 9, 17, 30))
                cornerRadius = 14f * dp
                setStroke((1.2f * dp).toInt(), Color.argb(170, 0, 240, 255))
            }
            setPadding((8f * dp).toInt(), (5f * dp).toInt(), (8f * dp).toInt(), (5f * dp).toInt())
        }

        val row = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val handle = TextView(context).apply {
            text = "⠿"
            setTextColor(Color.rgb(0, 240, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setPadding((3f * dp).toInt(), 0, (6f * dp).toInt(), 0)
        }

        val infoCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 0, (6f * dp).toInt(), 0)
        }
        val status = TextView(context).apply {
            text = "同机无损就绪"
            setTextColor(Color.rgb(200, 248, 255))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
            maxLines = 1
        }
        val recBadge = TextView(context).apply {
            text = "打 --"
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = Typeface.DEFAULT_BOLD
            background = chipBg(Color.rgb(206, 20, 94), Color.rgb(255, 110, 170))
            setPadding((6f * dp).toInt(), (1f * dp).toInt(), (6f * dp).toInt(), (1f * dp).toInt())
            visibility = View.GONE
        }
        infoCol.addView(status)
        infoCol.addView(recBadge)
        statusTv = status
        recBadgeTv = recBadge

        val discardBtn = makeActionChip("⚡代打", Color.rgb(212, 30, 102), Color.rgb(255, 130, 180)) {
            callbacks.onManualDiscard()
        }
        val auto = makeActionChip("自动:关", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            callbacks.onToggleAutoPlay()
        }
        val rule = makeActionChip("大众国标", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            callbacks.onCycleRule()
        }
        val calib = makeActionChip("校准", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            callbacks.onToggleCalibration()
        }
        val newRound = makeActionChip("新局", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            callbacks.onResetRound()
        }
        val radar = makeActionChip("雷达", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            radarVisible = !radarVisible
            radarScroll?.visibility = if (radarVisible) View.VISIBLE else View.GONE
        }
        val tts = makeActionChip("音", Color.argb(200, 34, 48, 70), Color.argb(140, 120, 150, 190)) {
            callbacks.onToggleTts()
        }
        val close = makeActionChip("✕", Color.argb(210, 74, 24, 38), Color.rgb(255, 110, 128)) {
            callbacks.onStopAll()
        }

        autoBtn = auto
        ruleBtn = rule
        calibBtn = calib
        radarBtn = radar
        ttsBtn = tts

        row.addView(handle)
        row.addView(infoCol)
        for (btn in listOf(discardBtn, auto, rule, calib, newRound, radar, tts, close)) {
            val lp = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                marginStart = (4f * dp).toInt()
            }
            row.addView(btn, lp)
        }
        root.addView(row)

        // 折叠态 34 牌剩余数量雷达条
        val rScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            visibility = View.GONE
            setPadding(0, (5f * dp).toInt(), 0, 0)
        }
        val rStrip = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        for (i in 0 until MultiRuleMahjongBrain.NUM_TILES) {
            val cell = TextView(context).apply {
                text = "${MultiRuleMahjongBrain.TILE_SHORT[i]}\n4"
                gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 9f)
                setTextColor(Color.rgb(205, 224, 242))
                background = GradientDrawable().apply {
                    setColor(Color.argb(180, 18, 30, 48))
                    cornerRadius = 4f * dp
                }
                val lp = LinearLayout.LayoutParams((28f * dp).toInt(), (30f * dp).toInt()).apply {
                    marginEnd = (2.5f * dp).toInt()
                }
                layoutParams = lp
            }
            radarCells[i] = cell
            rStrip.addView(cell)
        }
        rScroll.addView(rStrip)
        radarScroll = rScroll
        root.addView(rScroll)

        // 拖动手柄 & 信息区支持任意移动胶囊位置
        var downX = 0f
        var downY = 0f
        var origX = 0
        var origY = 0
        var moved = false
        val dragListener = View.OnTouchListener { _, ev ->
            val lp = podParams ?: return@OnTouchListener false
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = ev.rawX
                    downY = ev.rawY
                    origX = lp.x
                    origY = lp.y
                    moved = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - downX).toInt()
                    val dy = (ev.rawY - downY).toInt()
                    if (abs(dx) > 4 || abs(dy) > 4) moved = true
                    lp.x = origX + dx
                    lp.y = (origY + dy).coerceAtLeast(0)
                    runCatching { wm.updateViewLayout(root, lp) }
                    true
                }
                MotionEvent.ACTION_UP -> moved
                else -> false
            }
        }
        handle.setOnTouchListener(dragListener)
        infoCol.setOnTouchListener(dragListener)

        return root
    }

    private fun showCalibrationPicker(tappedTile: ScreenFrameAnalyzer.DetectedTile) {
        dismissCalibrationPicker()

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        val backdrop = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(180, 4, 8, 16))
            setOnClickListener {
                dismissCalibrationPicker()
                callbacks.onCancelCalibration()
            }
        }

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = GradientDrawable().apply {
                setColor(Color.rgb(12, 22, 38))
                cornerRadius = 16f * dp
                setStroke((1.5f * dp).toInt(), Color.rgb(0, 240, 255))
            }
            setPadding((14f * dp).toInt(), (12f * dp).toInt(), (14f * dp).toInt(), (12f * dp).toInt())
            isClickable = true
        }

        val title = TextView(context).apply {
            text = "当前识别为「${MultiRuleMahjongBrain.TILE_NAMES[tappedTile.tileIdx]}」，请选择实际牌面："
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, 0, 0, (10f * dp).toInt())
        }
        card.addView(title)

        val grid = GridLayout(context).apply {
            columnCount = 9
        }
        for (i in 0 until MultiRuleMahjongBrain.NUM_TILES) {
            val btn = TextView(context).apply {
                text = MultiRuleMahjongBrain.TILE_SHORT[i]
                gravity = Gravity.CENTER
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(
                    when (i) {
                        in 0..8 -> Color.rgb(255, 168, 168)
                        in 9..17 -> Color.rgb(156, 224, 255)
                        in 18..26 -> Color.rgb(156, 250, 188)
                        31 -> Color.rgb(255, 110, 130)
                        32 -> Color.rgb(110, 245, 160)
                        else -> Color.rgb(240, 244, 252)
                    },
                )
                background = chipBg(Color.rgb(24, 38, 60), Color.argb(120, 90, 130, 180))
                val lp = GridLayout.LayoutParams().apply {
                    width = (44f * dp).toInt()
                    height = (36f * dp).toInt()
                    setMargins((2f * dp).toInt(), (2f * dp).toInt(), (2f * dp).toInt(), (2f * dp).toInt())
                }
                layoutParams = lp
                setOnClickListener {
                    dismissCalibrationPicker()
                    callbacks.onTileCalibrated(tappedTile, i)
                }
            }
            grid.addView(btn)
        }
        card.addView(grid)

        val cancelBtn = makeActionChip("取消", Color.rgb(66, 30, 42), Color.rgb(255, 120, 140)) {
            dismissCalibrationPicker()
            callbacks.onCancelCalibration()
        }.apply {
            setPadding((18f * dp).toInt(), (6f * dp).toInt(), (18f * dp).toInt(), (6f * dp).toInt())
        }
        val cancelLp = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply {
            gravity = Gravity.END
            topMargin = (10f * dp).toInt()
        }
        card.addView(cancelBtn, cancelLp)
        backdrop.addView(card)

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        )
        runCatching {
            wm.addView(backdrop, params)
            pickerView = backdrop
        }
    }

    private fun dismissCalibrationPicker() {
        pickerView?.let { safeRemove(it) }
        pickerView = null
    }

    private fun makeActionChip(label: String, bgColor: Int, strokeColor: Int, onClick: () -> Unit): TextView =
        TextView(context).apply {
            text = label
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            background = chipBg(bgColor, strokeColor)
            setPadding((8f * dp).toInt(), (5f * dp).toInt(), (8f * dp).toInt(), (5f * dp).toInt())
            setOnClickListener { onClick() }
        }

    private fun chipBg(fill: Int, stroke: Int): GradientDrawable = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = 7f * dp
        setStroke((1f * dp).toInt(), stroke)
    }

    private fun safeRemove(view: View) {
        runCatching { wm.removeViewImmediate(view) }
    }
}
