package com.mahjong.aradvisor

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.sin

/**
 * 全屏穿透式悬浮标定层（Window 1）：
 *
 * **零画面污染原则（防止自拍/自截干扰识别）**：
 *  - 所有牌框均严格绘制于 `tileRect` 外扩 `3dp` 的**空心细边框**（牌面内部 0 填充、0 遮挡）；
 *  - 牌名小标签与「荐 打XX」指示箭头严格绘制于 `tileRect.top - 6dp` 上方空白区；
 *  - 常规模式 `FLAG_NOT_TOUCHABLE` 100% 透传游戏触控；仅在用户主动点击「校准」后短暂开启单次点选。
 */
class FloatingTargetOverlayView(context: Context) : View(context) {

    private val dp = context.resources.displayMetrics.density

    private var tiles: List<ScreenFrameAnalyzer.DetectedTile> = emptyList()
    private var recommendedSlot: Int = -1
    private var recommendedLabel: String = ""
    private var showLabels: Boolean = true
    private var calibrationMode: Boolean = false
    private var onTileTapped: ((ScreenFrameAnalyzer.DetectedTile) -> Unit)? = null

    private val outerCyanPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.6f * dp
        color = Color.argb(195, 0, 240, 255)
    }
    private val recOuterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3.2f * dp
        color = Color.rgb(255, 42, 133)
    }
    private val recInnerRimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * dp
        color = Color.rgb(0, 255, 224)
    }
    private val calibBoxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.4f * dp
        color = Color.rgb(255, 204, 0)
    }
    private val pillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(225, 8, 16, 30)
    }
    private val recPillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.rgb(206, 20, 94)
    }
    private val bannerBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(232, 14, 24, 42)
    }
    private val bannerStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * dp
        color = Color.rgb(255, 204, 0)
    }
    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        textSize = 10.5f * dp
        color = Color.rgb(205, 252, 255)
        isFakeBoldText = true
    }
    private val recTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        textSize = 11.5f * dp
        color = Color.WHITE
        isFakeBoldText = true
    }
    private val bannerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        textSize = 13f * dp
        color = Color.rgb(255, 220, 90)
        isFakeBoldText = true
    }

    private val scratchRect = RectF()
    private val pillRect = RectF()
    private val arrowPath = Path()
    private var pulsePhase = 0f

    fun updateSnapshot(
        snapshot: ScreenFrameAnalyzer.FrameSnapshot?,
        showTileLabels: Boolean,
        isCalibrationMode: Boolean,
    ) {
        tiles = snapshot?.tiles ?: emptyList()
        recommendedSlot = snapshot?.recommendedSlot ?: -1
        recommendedLabel = snapshot?.advice?.tileName ?: ""
        showLabels = showTileLabels
        calibrationMode = isCalibrationMode
        invalidate()
    }

    fun setTileTapListener(listener: ((ScreenFrameAnalyzer.DetectedTile) -> Unit)?) {
        onTileTapped = listener
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!calibrationMode) return false
        if (event.action == MotionEvent.ACTION_UP) {
            val tx = event.x
            val ty = event.y
            val hit = tiles.firstOrNull { t ->
                val pad = 8f * dp
                tx >= t.rectScreen.left - pad &&
                    tx <= t.rectScreen.right + pad &&
                    ty >= t.rectScreen.top - pad &&
                    ty <= t.rectScreen.bottom + pad
            }
            if (hit != null) {
                onTileTapped?.invoke(hit)
                return true
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        if (calibrationMode) {
            val bw = (width * 0.56f).coerceIn(220f * dp, 440f * dp)
            val bh = 38f * dp
            val bx = (width - bw) * 0.5f
            val by = 18f * dp
            pillRect.set(bx, by, bx + bw, by + bh)
            canvas.drawRoundRect(pillRect, 12f * dp, 12f * dp, bannerBgPaint)
            canvas.drawRoundRect(pillRect, 12f * dp, 12f * dp, bannerStrokePaint)
            val fm = bannerTextPaint.fontMetrics
            canvas.drawText(
                "校准模式：请点按下方任意一张识别有误的牌",
                width * 0.5f,
                by + bh * 0.5f - (fm.ascent + fm.descent) * 0.5f,
                bannerTextPaint,
            )
        }

        if (tiles.isEmpty()) return

        val expand = 3f * dp
        val gapAbove = 6f * dp
        val shorts = MultiRuleMahjongBrain.TILE_SHORT
        val nowPulse = (sin(System.currentTimeMillis() / 160.0) * 0.5 + 0.5).toFloat()
        pulsePhase = nowPulse
        recOuterPaint.strokeWidth = (2.8f + nowPulse * 1.1f) * dp

        for (i in tiles.indices) {
            val tile = tiles[i]
            val isRec = (i == recommendedSlot && !calibrationMode)
            scratchRect.set(
                tile.rectScreen.left - expand,
                tile.rectScreen.top - expand,
                tile.rectScreen.right + expand,
                tile.rectScreen.bottom + expand,
            )

            // 严格仅画牌外空心细框，绝不填充牌面内部像素
            when {
                calibrationMode -> canvas.drawRoundRect(scratchRect, 4f * dp, 4f * dp, calibBoxPaint)
                isRec -> {
                    canvas.drawRoundRect(scratchRect, 5f * dp, 5f * dp, recOuterPaint)
                    scratchRect.inset(-1.8f * dp, -1.8f * dp)
                    canvas.drawRoundRect(scratchRect, 6f * dp, 6f * dp, recInnerRimPaint)
                }
                else -> canvas.drawRoundRect(scratchRect, 3.5f * dp, 3.5f * dp, outerCyanPaint)
            }

            if (showLabels || isRec || calibrationMode) {
                val text = if (isRec && recommendedLabel.isNotEmpty()) {
                    "打${shorts[tile.tileIdx]}"
                } else {
                    shorts[tile.tileIdx]
                }
                val tp = if (isRec) recTextPaint else labelTextPaint
                val bg = if (isRec) recPillBgPaint else pillBgPaint
                val textW = tp.measureText(text)
                val pw = textW + 8f * dp
                val ph = (if (isRec) 19f else 15.5f) * dp
                val cx = tile.rectScreen.centerX()
                val bottomY = (tile.rectScreen.top - gapAbove).coerceAtLeast(ph + 4f * dp)
                val py0 = bottomY - ph
                pillRect.set(cx - pw * 0.5f, py0, cx + pw * 0.5f, bottomY)
                canvas.drawRoundRect(pillRect, 4.5f * dp, 4.5f * dp, bg)
                val fm = tp.fontMetrics
                canvas.drawText(
                    text,
                    cx,
                    py0 + ph * 0.5f - (fm.ascent + fm.descent) * 0.5f,
                    tp,
                )

                if (isRec) {
                    val tipY = (bottomY + 5f * dp).coerceAtMost(tile.rectScreen.top - 1f * dp)
                    arrowPath.reset()
                    arrowPath.moveTo(cx - 4.5f * dp, bottomY)
                    arrowPath.lineTo(cx + 4.5f * dp, bottomY)
                    arrowPath.lineTo(cx, tipY)
                    arrowPath.close()
                    canvas.drawPath(arrowPath, recPillBgPaint)
                }
            }
        }

        // 推荐牌框呼吸动效（仅在存在推荐框时轻微刷新）
        if (recommendedSlot in tiles.indices && !calibrationMode) {
            postInvalidateDelayed(90L)
        }
    }
}
