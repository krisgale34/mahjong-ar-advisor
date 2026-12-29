package com.mahjong.aradvisor

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * 生产级 60/120 FPS 零分配 AR 覆盖层：
 *  - 帧率无关临界阻尼插值（alpha = 1 - exp(-dt * 20)），消除 10Hz 视觉输入引起的跳动。
 *  - 拖拽角点时 0ms 即时响应 + 精准十字准星放大标尺 + 触觉反馈。
 *  - 手动微调模式下自动叠加 14 张手牌透视引导线框，对齐腾讯欢乐麻将全面屏/标准屏。
 *  - `onDraw()` 零堆内存分配（预分配 RectF/Path/FloatArray/文案查表数组 + 渐变缓存）。
 *  - 可折叠 34 张牌剩余张数小雷达（万/筒/条/字 分行徽标 + 绝张红警示 + 推荐牌高亮框）。
 */
class AROverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    var onCornerDragged: ((cornerIdx: Int, normX: Float, normY: Float) -> Unit)? = null

    private var packet: ScreenARVisionPipeline.FramePacket? = null
    private var showHandlesAlways: Boolean = false
    private var radarVisible: Boolean = true
    private var radarAlphaFactor: Float = 1f
    private var draggingCornerIdx: Int = -1

    // 60/120 FPS 插值状态
    private var hasInitializedSmooth: Boolean = false
    private var hasInitializedReticle: Boolean = false
    private var lastFrameUptimeMs: Long = 0L

    private val targetViewCorners = FloatArray(8)
    private val smoothViewCorners = FloatArray(8)
    private val targetReticlePts = FloatArray(8)
    private val smoothReticlePts = FloatArray(8)
    private val slotQuadPts = FloatArray(8)
    private val sxBuf = FloatArray(4)
    private val syBuf = FloatArray(4)

    // 预分配绘图几何与渐变缓存（onDraw 零分配）
    private val quadPath = Path()
    private val guidePath = Path()
    private val badgeRect = RectF()
    private val radarPanelRect = RectF()
    private val radarCellRect = RectF()
    private val occRect = RectF()
    private var cachedShaderTopY = -1000f
    private var cachedShaderBotY = -1000f
    private var cachedShaderLeftX = -1000f
    private var cachedReticleShader: LinearGradient? = null

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density

    // 赛博朋克霓虹画笔
    private val screenBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.6f)
        color = Color.argb(150, 0, 240, 255)
    }

    private val guideSlotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.1f)
        color = Color.argb(115, 0, 240, 255)
        pathEffect = DashPathEffect(floatArrayOf(dp(4f), dp(3f)), 0f)
    }

    private val reticleGlowOuter = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(13f)
        color = Color.argb(80, 255, 42, 133)
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleGlowMid = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(5.2f)
        color = Color.argb(190, 0, 240, 255)
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleCore = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.0f)
        color = Color.WHITE
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val cornerBracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(3.4f)
        color = Color.rgb(0, 255, 213)
        strokeCap = Paint.Cap.ROUND
    }

    private val scanlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.0f)
        color = Color.argb(200, 0, 255, 213)
    }

    private val crosshairPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.4f)
        color = Color.argb(220, 255, 198, 40)
    }

    private val handleOuterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(90, 0, 240, 255)
    }

    private val handleInnerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.rgb(0, 240, 255)
    }

    private val handleStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.0f)
        color = Color.WHITE
    }

    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(232, 9, 16, 30)
    }

    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.6f)
        color = Color.rgb(255, 42, 133)
    }

    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 224)
        textSize = dp(13.5f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        textAlign = Paint.Align.CENTER
    }

    private val handleLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(10.5f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val radarBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(200, 7, 13, 24)
    }

    private val radarBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.2f)
        color = Color.argb(150, 0, 240, 255)
    }

    private val radarCellPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val radarCellHiPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.8f)
        color = Color.rgb(255, 42, 133)
    }

    private val radarTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(8.5f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val radarSuitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(120, 220, 245)
        textSize = dp(8.5f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val radarTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 240, 255)
        textSize = dp(9.2f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val occlusionBannerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(215, 130, 18, 42)
    }

    private val occlusionBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.5f)
        color = Color.rgb(255, 92, 128)
    }

    private val occlusionTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(12.5f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    fun updateFrame(framePacket: ScreenARVisionPipeline.FramePacket) {
        packet = framePacket
        postInvalidateOnAnimation()
    }

    fun setCornerHandlesVisible(visible: Boolean) {
        showHandlesAlways = visible
        postInvalidateOnAnimation()
    }

    fun setRadarVisible(visible: Boolean) {
        radarVisible = visible
        postInvalidateOnAnimation()
    }

    fun isRadarVisible(): Boolean = radarVisible

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val p = packet ?: return
        if (width == 0 || height == 0 || p.camWidth == 0 || p.camHeight == 0) return

        val nowMs = SystemClock.uptimeMillis()
        val dtSec = if (lastFrameUptimeMs == 0L) 0.016f else ((nowMs - lastFrameUptimeMs) / 1000f).coerceIn(0.001f, 0.05f)
        lastFrameUptimeMs = nowMs
        val lerpAlpha = 1f - exp(-dtSec * 20f)

        val vw = width.toFloat()
        val vh = height.toFloat()
        val cw = p.camWidth.toFloat()
        val ch = p.camHeight.toFloat()

        // 与 CameraX PreviewView.ScaleType.FILL_CENTER 严格对齐的映射参数
        val scale = max(vw / cw, vh / ch)
        val offsetX = (vw - cw * scale) * 0.5f
        val offsetY = (vh - ch * scale) * 0.5f

        // 1. 更新手机 A 屏幕四角目标坐标并执行临界阻尼插值
        if (draggingCornerIdx < 0) {
            for (i in 0 until 4) {
                targetViewCorners[i * 2] = p.cornerQuadCam[i * 2] * scale + offsetX
                targetViewCorners[i * 2 + 1] = p.cornerQuadCam[i * 2 + 1] * scale + offsetY
            }
        }
        if (!hasInitializedSmooth) {
            System.arraycopy(targetViewCorners, 0, smoothViewCorners, 0, 8)
            hasInitializedSmooth = true
        } else if (draggingCornerIdx < 0) {
            for (i in 0 until 8) {
                smoothViewCorners[i] += (targetViewCorners[i] - smoothViewCorners[i]) * lerpAlpha
            }
        }

        // 绘制发光屏幕轮廓
        screenBorderPaint.color = when {
            p.isOccluded -> Color.argb(195, 255, 71, 105)
            p.isManualMode -> Color.argb(200, 255, 196, 40)
            p.isAutoLocked -> Color.argb(175, 0, 240, 255)
            else -> Color.argb(120, 140, 165, 195)
        }
        quadPath.reset()
        quadPath.moveTo(smoothViewCorners[0], smoothViewCorners[1])
        quadPath.lineTo(smoothViewCorners[2], smoothViewCorners[3])
        quadPath.lineTo(smoothViewCorners[4], smoothViewCorners[5])
        quadPath.lineTo(smoothViewCorners[6], smoothViewCorners[7])
        quadPath.close()
        canvas.drawPath(quadPath, screenBorderPaint)

        // 2. 手动微调或失锁状态时，投影 14 张手牌透视引导线框帮助精准对齐
        val showGuide = showHandlesAlways || p.isManualMode || !p.isAutoLocked
        if (showGuide && !p.isOccluded) {
            drawHandSlotWireframe(canvas, p.handSlotsStd, p.invHomography, scale, offsetX, offsetY)
        }

        // 3. 逆透视变换 H_std_to_cam 投射赛博朋克推荐弃牌 AR 高亮瞄准框
        val advice = p.advice
        val slotRect = p.slotRectStd
        if (advice != null && slotRect != null && !p.isOccluded) {
            projectRectThroughInverseH(slotRect, p.invHomography, scale, offsetX, offsetY, targetReticlePts)
            if (!hasInitializedReticle) {
                System.arraycopy(targetReticlePts, 0, smoothReticlePts, 0, 8)
                hasInitializedReticle = true
            } else {
                for (i in 0 until 8) {
                    smoothReticlePts[i] += (targetReticlePts[i] - smoothReticlePts[i]) * lerpAlpha
                }
            }
            drawCyberpunkReticle(canvas, smoothReticlePts, advice.tileName, nowMs)
        } else {
            hasInitializedReticle = false
            if (p.isOccluded) {
                val bannerW = dp(256f)
                val bannerH = dp(36f)
                val rx = (vw - bannerW) * 0.5f
                val ry = vh * 0.45f
                occRect.set(rx, ry, rx + bannerW, ry + bannerH)
                canvas.drawRoundRect(occRect, dp(18f), dp(18f), occlusionBannerPaint)
                canvas.drawRoundRect(occRect, dp(18f), dp(18f), occlusionBorderPaint)
                canvas.drawText("⚠ 手指遮挡 / 强反光 · 已冻结记牌", vw * 0.5f, ry + dp(23f), occlusionTextPaint)
            }
        }

        // 4. 四角拖拽锚点与精确十字放大标尺
        if (showGuide) {
            for (i in 0 until 4) {
                val x = smoothViewCorners[i * 2]
                val y = smoothViewCorners[i * 2 + 1]
                val active = draggingCornerIdx == i
                if (active) {
                    val arm = dp(46f)
                    canvas.drawLine(x - arm, y, x + arm, y, crosshairPaint)
                    canvas.drawLine(x, y - arm, x, y + arm, crosshairPaint)
                }
                val outerR = if (active) dp(20f) else dp(13.5f)
                handleOuterPaint.color = if (active) {
                    Color.argb(140, 255, 196, 40)
                } else {
                    Color.argb(90, 0, 240, 255)
                }
                canvas.drawCircle(x, y, outerR, handleOuterPaint)
                canvas.drawCircle(x, y, dp(6.5f), handleInnerPaint)
                canvas.drawCircle(x, y, dp(6.5f), handleStrokePaint)

                val labelY = if (active) y - dp(26f) else y - dp(12f)
                canvas.drawText(CORNER_LABELS[i], x, labelY, handleLabelPaint)
            }
        }

        // 5. 可折叠 34 张牌剩余张数小雷达（平滑淡入/滑出）
        val targetAlpha = if (radarVisible && advice != null) 1f else 0f
        radarAlphaFactor += (targetAlpha - radarAlphaFactor) * (1f - exp(-dtSec * 14f))
        if (advice != null && radarAlphaFactor > 0.03f) {
            drawRemainingTileRadar(canvas, advice.remainingCounts, advice.recommendedTile, radarAlphaFactor)
        }

        // 持续 60/120 FPS 驱动扫描线与呼吸光晕
        if (hasInitializedReticle || abs(targetAlpha - radarAlphaFactor) > 0.01f || draggingCornerIdx >= 0) {
            postInvalidateOnAnimation()
        }
    }

    private fun drawHandSlotWireframe(
        canvas: Canvas,
        slots: Array<RectF>,
        invH: FloatArray,
        scale: Float,
        offsetX: Float,
        offsetY: Float,
    ) {
        guidePath.reset()
        for (i in slots.indices) {
            projectRectThroughInverseH(slots[i], invH, scale, offsetX, offsetY, slotQuadPts)
            guidePath.moveTo(slotQuadPts[0], slotQuadPts[1])
            guidePath.lineTo(slotQuadPts[2], slotQuadPts[3])
            guidePath.lineTo(slotQuadPts[4], slotQuadPts[5])
            guidePath.lineTo(slotQuadPts[6], slotQuadPts[7])
            guidePath.close()
        }
        canvas.drawPath(guidePath, guideSlotPaint)
    }

    private fun projectRectThroughInverseH(
        r: RectF,
        invH: FloatArray,
        scale: Float,
        offsetX: Float,
        offsetY: Float,
        outPts: FloatArray,
    ) {
        sxBuf[0] = r.left;  syBuf[0] = r.top
        sxBuf[1] = r.right; syBuf[1] = r.top
        sxBuf[2] = r.right; syBuf[2] = r.bottom
        sxBuf[3] = r.left;  syBuf[3] = r.bottom
        for (i in 0 until 4) {
            val rawD = invH[6] * sxBuf[i] + invH[7] * syBuf[i] + invH[8]
            val denom = if (abs(rawD) > 1e-6f) rawD else 1f
            val cx = (invH[0] * sxBuf[i] + invH[1] * syBuf[i] + invH[2]) / denom
            val cy = (invH[3] * sxBuf[i] + invH[4] * syBuf[i] + invH[5]) / denom
            outPts[i * 2] = cx * scale + offsetX
            outPts[i * 2 + 1] = cy * scale + offsetY
        }
    }

    private fun drawCyberpunkReticle(canvas: Canvas, pts: FloatArray, tileName: String, nowMs: Long) {
        val t = nowMs % 1800L
        val pulse = (0.5 + 0.5 * sin(t / 1800.0 * Math.PI * 2.0)).toFloat()

        quadPath.reset()
        quadPath.moveTo(pts[0], pts[1])
        quadPath.lineTo(pts[2], pts[3])
        quadPath.lineTo(pts[4], pts[5])
        quadPath.lineTo(pts[6], pts[7])
        quadPath.close()

        val topY = minOf(pts[1], pts[3])
        val botY = maxOf(pts[5], pts[7])
        // 仅当边框位移 > 4px 时重建 LinearGradient，避免 60/120 FPS 频繁分配 Shader
        if (cachedReticleShader == null ||
            abs(pts[0] - cachedShaderLeftX) > 4f ||
            abs(topY - cachedShaderTopY) > 4f ||
            abs(botY - cachedShaderBotY) > 4f
        ) {
            cachedShaderLeftX = pts[0]
            cachedShaderTopY = topY
            cachedShaderBotY = botY
            cachedReticleShader = LinearGradient(
                pts[0], topY, pts[4], botY,
                Color.argb(72, 255, 42, 133),
                Color.argb(56, 0, 240, 255),
                Shader.TileMode.CLAMP,
            )
            reticleFill.shader = cachedReticleShader
        }
        reticleFill.alpha = (165 + pulse * 90).toInt()
        canvas.drawPath(quadPath, reticleFill)

        // 多层霓虹呼吸辉光
        reticleGlowOuter.alpha = (60 + pulse * 85).toInt()
        reticleGlowMid.alpha = (150 + pulse * 95).toInt()
        canvas.drawPath(quadPath, reticleGlowOuter)
        canvas.drawPath(quadPath, reticleGlowMid)
        canvas.drawPath(quadPath, reticleCore)

        // 透视方向四角战术准星折线
        val frac = 0.27f
        for (i in 0 until 4) {
            val prev = (i + 3) % 4
            val next = (i + 1) % 4
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            canvas.drawLine(
                x + (pts[prev * 2] - x) * frac,
                y + (pts[prev * 2 + 1] - y) * frac,
                x, y, cornerBracketPaint,
            )
            canvas.drawLine(
                x, y,
                x + (pts[next * 2] - x) * frac,
                y + (pts[next * 2 + 1] - y) * frac,
                cornerBracketPaint,
            )
        }

        // 框内平滑激光扫描线
        val s = t / 1800f
        canvas.drawLine(
            pts[0] + (pts[6] - pts[0]) * s,
            pts[1] + (pts[7] - pts[1]) * s,
            pts[2] + (pts[4] - pts[2]) * s,
            pts[3] + (pts[5] - pts[3]) * s,
            scanlinePaint,
        )

        // 悬浮“打 XX”赛博徽章
        val label = BADGE_LABELS[packet?.advice?.recommendedTile ?: 0]
        val tw = badgeTextPaint.measureText(label)
        val bw = tw + dp(20f)
        val bh = dp(26f)
        val cx = ((pts[0] + pts[2]) * 0.5f).coerceIn(bw * 0.5f + dp(6f), width - bw * 0.5f - dp(6f))
        val cy = (topY - dp(15f) - bh * 0.5f).coerceAtLeast(bh * 0.5f + dp(6f))
        badgeRect.set(cx - bw * 0.5f, cy - bh * 0.5f, cx + bw * 0.5f, cy + bh * 0.5f)
        canvas.drawRoundRect(badgeRect, dp(8f), dp(8f), badgeBgPaint)
        canvas.drawRoundRect(badgeRect, dp(8f), dp(8f), badgeBorderPaint)
        canvas.drawText(label, cx, cy + dp(4.8f), badgeTextPaint)
    }

    /** 零分配渲染右下角 34 张牌剩余张数小雷达。 */
    private fun drawRemainingTileRadar(canvas: Canvas, remaining: IntArray, recTile: Int, factor: Float) {
        val cols = 9
        val suitLabelW = dp(14f)
        val cellW = dp(22f)
        val cellH = dp(18f)
        val gap = dp(2f)
        val pad = dp(6f)
        val titleH = dp(14f)

        val panelW = pad * 2 + suitLabelW + cols * cellW + (cols - 1) * gap
        val panelH = pad * 2 + titleH + 4 * cellH + 3 * gap
        val slideOffset = (1f - factor) * dp(24f)
        val left = width - panelW - dp(10f) + slideOffset
        val top = height - panelH - dp(10f)

        val alphaScale = (factor * 255f).toInt().coerceIn(0, 255)
        radarBgPaint.alpha = (202 * alphaScale) / 255
        radarBorderPaint.alpha = (155 * alphaScale) / 255
        radarTitlePaint.alpha = alphaScale
        radarSuitPaint.alpha = alphaScale

        radarPanelRect.set(left, top, left + panelW, top + panelH)
        canvas.drawRoundRect(radarPanelRect, dp(9f), dp(9f), radarBgPaint)
        canvas.drawRoundRect(radarPanelRect, dp(9f), dp(9f), radarBorderPaint)
        canvas.drawText("34牌剩余雷达 · 绝张标红", left + pad, top + dp(12f), radarTitlePaint)

        for (r in 0 until 4) {
            val y = top + pad + titleH + r * (cellH + gap)
            canvas.drawText(SUIT_LABELS[r], left + pad + dp(5f), y + dp(12.2f), radarSuitPaint)
            val cnt = ROW_COUNTS[r]
            val rowOff = ROW_OFFSETS[r]
            for (c in 0 until cnt) {
                val tileIdx = rowOff + c
                val rem = remaining[tileIdx].coerceIn(0, 4)
                val x = left + pad + suitLabelW + c * (cellW + gap)
                radarCellRect.set(x, y, x + cellW, y + cellH)
                radarCellPaint.color = when {
                    rem == 0 -> Color.argb((190 * alphaScale) / 255, 118, 22, 44)
                    rem <= 2 -> Color.argb((188 * alphaScale) / 255, 134, 88, 12)
                    else -> Color.argb((170 * alphaScale) / 255, 10, 78, 98)
                }
                canvas.drawRoundRect(radarCellRect, dp(3.5f), dp(3.5f), radarCellPaint)
                if (tileIdx == recTile) {
                    radarCellHiPaint.alpha = alphaScale
                    canvas.drawRoundRect(radarCellRect, dp(3.5f), dp(3.5f), radarCellHiPaint)
                }
                radarTextPaint.color = when {
                    rem == 0 -> Color.argb(alphaScale, 255, 128, 148)
                    rem <= 2 -> Color.argb(alphaScale, 255, 224, 126)
                    else -> Color.argb(alphaScale, 196, 252, 255)
                }
                canvas.drawText(RADAR_CELL_TEXT[tileIdx][rem], x + cellW * 0.5f, y + dp(12.2f), radarTextPaint)
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val p = packet ?: return false
        if (!showHandlesAlways && !p.isManualMode && p.isAutoLocked) {
            return false
        }
        val vw = width.toFloat().coerceAtLeast(1f)
        val vh = height.toFloat().coerceAtLeast(1f)
        val cw = p.camWidth.toFloat().coerceAtLeast(1f)
        val ch = p.camHeight.toFloat().coerceAtLeast(1f)
        val scale = max(vw / cw, vh / ch)
        val offsetX = (vw - cw * scale) * 0.5f
        val offsetY = (vh - ch * scale) * 0.5f

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                var hit = -1
                var bestDist = dp(44f)
                for (i in 0 until 4) {
                    val d = hypot(event.x - smoothViewCorners[i * 2], event.y - smoothViewCorners[i * 2 + 1])
                    if (d < bestDist) {
                        bestDist = d
                        hit = i
                    }
                }
                if (hit >= 0) {
                    draggingCornerIdx = hit
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    postInvalidateOnAnimation()
                    return true
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (draggingCornerIdx >= 0) {
                    val normX = ((event.x - offsetX) / scale / cw).coerceIn(0.02f, 0.98f)
                    val normY = ((event.y - offsetY) / scale / ch).coerceIn(0.02f, 0.98f)
                    // 0ms 即时跟手反馈，消除拖拽延迟
                    val vx = normX * cw * scale + offsetX
                    val vy = normY * ch * scale + offsetY
                    targetViewCorners[draggingCornerIdx * 2] = vx
                    targetViewCorners[draggingCornerIdx * 2 + 1] = vy
                    smoothViewCorners[draggingCornerIdx * 2] = vx
                    smoothViewCorners[draggingCornerIdx * 2 + 1] = vy
                    onCornerDragged?.invoke(draggingCornerIdx, normX, normY)
                    postInvalidateOnAnimation()
                    return true
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (draggingCornerIdx >= 0) {
                    draggingCornerIdx = -1
                    performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    postInvalidateOnAnimation()
                    return true
                }
            }
        }
        return super.onTouchEvent(event)
    }

    companion object {
        private val CORNER_LABELS = arrayOf("左上 TL", "右上 TR", "右下 BR", "左下 BL")
        private val SUIT_LABELS = arrayOf("万", "筒", "条", "字")
        private val ROW_COUNTS = intArrayOf(9, 9, 9, 7)
        private val ROW_OFFSETS = intArrayOf(0, 9, 18, 27)
        private val BADGE_LABELS = Array(34) { idx -> "打 ${MultiRuleMahjongBrain.TILE_NAMES[idx]}" }
        private val RADAR_CELL_TEXT: Array<Array<String>> = Array(34) { idx ->
            val shortPrefix = when (idx) {
                in 0..8 -> "${(idx % 9) + 1}"
                in 9..17 -> "${(idx % 9) + 1}"
                in 18..26 -> "${(idx % 9) + 1}"
                else -> MultiRuleMahjongBrain.TILE_SHORT[idx]
            }
            Array(5) { rem -> if (idx < 27) "$shortPrefix:$rem" else "$shortPrefix$rem" }
        }
    }
}
