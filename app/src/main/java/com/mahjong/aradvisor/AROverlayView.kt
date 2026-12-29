package com.mahjong.aradvisor

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * 赛博朋克 AR 透视瞄准框 + 手动四角微调锚点 + 34 张牌剩余张数小雷达。
 *
 * 通过逆透视变换矩阵 H_std_to_cam（3×3）与 PreviewView FILL_CENTER 坐标变换，
 * 将 1280×720 标准视图中推荐弃牌的槽位精确映射回手机 B 的实时取景画面上，
 * 即使手机 B 轻微晃动也能严丝合缝贴合手机 A 屏幕上的目标牌面。
 */
class AROverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    var onCornerDragged: ((cornerIdx: Int, normX: Float, normY: Float) -> Unit)? = null

    private var packet: ScreenARVisionPipeline.FramePacket? = null
    private var showHandlesAlways: Boolean = false
    private var draggingCornerIdx: Int = -1
    private val viewCorners = FloatArray(8)
    private val quadPts = FloatArray(8)
    private val quadPath = Path()

    private val density = resources.displayMetrics.density
    private fun dp(v: Float): Float = v * density

    // 赛博朋克霓虹画笔
    private val screenBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.8f)
        color = Color.argb(150, 0, 240, 255)
    }

    private val reticleGlowOuter = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(12f)
        color = Color.argb(85, 255, 42, 133)
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleGlowMid = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(5.5f)
        color = Color.argb(180, 0, 240, 255)
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleCore = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2.2f)
        color = Color.WHITE
        strokeJoin = Paint.Join.ROUND
    }

    private val reticleFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val cornerBracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(3.5f)
        color = Color.rgb(0, 255, 213)
        strokeCap = Paint.Cap.ROUND
    }

    private val scanlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2f)
        color = Color.argb(190, 0, 255, 213)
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
        strokeWidth = dp(2f)
        color = Color.WHITE
    }

    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(225, 10, 18, 32)
    }

    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.6f)
        color = Color.rgb(255, 42, 133)
    }

    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 224)
        textSize = dp(14f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val radarBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(192, 6, 12, 22)
    }

    private val radarBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.2f)
        color = Color.argb(145, 0, 240, 255)
    }

    private val radarCellPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val radarCellHiPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1.5f)
        color = Color.rgb(255, 42, 133)
    }

    private val radarTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(8.5f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val radarTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 240, 255)
        textSize = dp(9f)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    private val occlusionBannerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.argb(200, 120, 20, 40)
    }

    private val occlusionTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = dp(12f)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    fun updateFrame(framePacket: ScreenARVisionPipeline.FramePacket) {
        packet = framePacket
        postInvalidateOnAnimation()
    }

    fun setCornerHandlesVisible(visible: Boolean) {
        showHandlesAlways = visible
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val p = packet ?: return
        if (width == 0 || height == 0 || p.camWidth == 0 || p.camHeight == 0) return

        val vw = width.toFloat()
        val vh = height.toFloat()
        val cw = p.camWidth.toFloat()
        val ch = p.camHeight.toFloat()

        // 与 CameraX PreviewView.ScaleType.FILL_CENTER 严格对齐的映射参数
        val scale = max(vw / cw, vh / ch)
        val offsetX = (vw - cw * scale) * 0.5f
        val offsetY = (vh - ch * scale) * 0.5f

        fun camToViewX(cx: Float): Float = cx * scale + offsetX
        fun camToViewY(cy: Float): Float = cy * scale + offsetY

        // 1. 绘制手机 A 发光屏幕锁定框（四角轮廓）
        for (i in 0 until 4) {
            viewCorners[i * 2] = camToViewX(p.cornerQuadCam[i * 2])
            viewCorners[i * 2 + 1] = camToViewY(p.cornerQuadCam[i * 2 + 1])
        }
        screenBorderPaint.color = when {
            p.isOccluded -> Color.argb(180, 255, 71, 105)
            p.isManualMode -> Color.argb(185, 255, 184, 0)
            p.isAutoLocked -> Color.argb(165, 0, 240, 255)
            else -> Color.argb(110, 140, 160, 190)
        }
        quadPath.reset()
        quadPath.moveTo(viewCorners[0], viewCorners[1])
        quadPath.lineTo(viewCorners[2], viewCorners[3])
        quadPath.lineTo(viewCorners[4], viewCorners[5])
        quadPath.lineTo(viewCorners[6], viewCorners[7])
        quadPath.close()
        canvas.drawPath(quadPath, screenBorderPaint)

        // 2. 通过逆透视矩阵 H_std_to_cam 绘制赛博朋克推荐弃牌 AR 高亮瞄准框
        val advice = p.advice
        val slotRect = p.slotRectStd
        if (advice != null && slotRect != null && !p.isOccluded) {
            projectRectThroughInverseH(slotRect, p.invHomography, scale, offsetX, offsetY, quadPts)
            drawCyberpunkReticle(canvas, quadPts, advice.tileName)
        } else if (p.isOccluded) {
            val bannerW = dp(240f)
            val bannerH = dp(32f)
            val rx = (vw - bannerW) * 0.5f
            val ry = vh * 0.45f
            canvas.drawRoundRect(RectF(rx, ry, rx + bannerW, ry + bannerH), dp(16f), dp(16f), occlusionBannerPaint)
            canvas.drawText("⚠ 手指遮挡中 · 已冻结记牌", vw * 0.5f, ry + dp(21f), occlusionTextPaint)
        }

        // 3. 四角拖拽锚点（手动微调模式或自动失锁时显现）
        if (showHandlesAlways || p.isManualMode || !p.isAutoLocked) {
            val labels = arrayOf("TL", "TR", "BR", "BL")
            for (i in 0 until 4) {
                val x = viewCorners[i * 2]
                val y = viewCorners[i * 2 + 1]
                val r = if (draggingCornerIdx == i) dp(18f) else dp(13f)
                handleOuterPaint.color = if (draggingCornerIdx == i) {
                    Color.argb(135, 255, 184, 0)
                } else {
                    Color.argb(85, 0, 240, 255)
                }
                canvas.drawCircle(x, y, r, handleOuterPaint)
                canvas.drawCircle(x, y, dp(6.5f), handleInnerPaint)
                canvas.drawCircle(x, y, dp(6.5f), handleStrokePaint)
                canvas.drawText(labels[i], x, y - dp(10f), radarTextPaint)
            }
        }

        // 4. 右下角 34 张牌剩余张数小雷达
        if (advice != null) {
            drawRemainingTileRadar(canvas, advice.remainingCounts, advice.recommendedTile)
        }
    }

    private fun projectRectThroughInverseH(
        r: RectF,
        invH: FloatArray,
        scale: Float,
        offsetX: Float,
        offsetY: Float,
        outPts: FloatArray,
    ) {
        val sx = floatArrayOf(r.left, r.right, r.right, r.left)
        val sy = floatArrayOf(r.top, r.top, r.bottom, r.bottom)
        for (i in 0 until 4) {
            val denom = (invH[6] * sx[i] + invH[7] * sy[i] + invH[8]).takeIf { abs(it) > 1e-6f } ?: 1f
            val cx = (invH[0] * sx[i] + invH[1] * sy[i] + invH[2]) / denom
            val cy = (invH[3] * sx[i] + invH[4] * sy[i] + invH[5]) / denom
            outPts[i * 2] = cx * scale + offsetX
            outPts[i * 2 + 1] = cy * scale + offsetY
        }
    }

    private fun drawCyberpunkReticle(canvas: Canvas, pts: FloatArray, tileName: String) {
        val t = SystemClock.uptimeMillis() % 1800L
        val pulse = (0.5 + 0.5 * sin(t / 1800.0 * Math.PI * 2.0)).toFloat()

        quadPath.reset()
        quadPath.moveTo(pts[0], pts[1])
        quadPath.lineTo(pts[2], pts[3])
        quadPath.lineTo(pts[4], pts[5])
        quadPath.lineTo(pts[6], pts[7])
        quadPath.close()

        // 半透明渐变填充
        val topY = minOf(pts[1], pts[3])
        val botY = maxOf(pts[5], pts[7])
        reticleFill.shader = LinearGradient(
            pts[0], topY, pts[4], botY,
            Color.argb((45 + pulse * 35).toInt(), 255, 42, 133),
            Color.argb((30 + pulse * 30).toInt(), 0, 240, 255),
            Shader.TileMode.CLAMP,
        )
        canvas.drawPath(quadPath, reticleFill)

        // 多层霓虹辉光描边
        reticleGlowOuter.alpha = (65 + pulse * 75).toInt()
        reticleGlowMid.alpha = (145 + pulse * 85).toInt()
        canvas.drawPath(quadPath, reticleGlowOuter)
        canvas.drawPath(quadPath, reticleGlowMid)
        canvas.drawPath(quadPath, reticleCore)

        // 透视方向四角战术准星折线
        val frac = 0.26f
        for (i in 0 until 4) {
            val prev = (i + 3) % 4
            val next = (i + 1) % 4
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            val px = x + (pts[prev * 2] - x) * frac
            val py = y + (pts[prev * 2 + 1] - y) * frac
            val nx = x + (pts[next * 2] - x) * frac
            val ny = y + (pts[next * 2 + 1] - y) * frac
            canvas.drawLine(px, py, x, y, cornerBracketPaint)
            canvas.drawLine(x, y, nx, ny, cornerBracketPaint)
        }

        // 框内动态扫描线
        val s = (t / 1800f)
        val lx = pts[0] + (pts[6] - pts[0]) * s
        val ly = pts[1] + (pts[7] - pts[1]) * s
        val rx = pts[2] + (pts[4] - pts[2]) * s
        val ry = pts[3] + (pts[5] - pts[3]) * s
        canvas.drawLine(lx, ly, rx, ry, scanlinePaint)

        // 悬浮“打XX”赛博徽章
        val label = "打 $tileName"
        val tw = badgeTextPaint.measureText(label)
        val bw = tw + dp(20f)
        val bh = dp(26f)
        val cx = (pts[0] + pts[2]) * 0.5f
        val cy = topY - dp(14f) - bh * 0.5f
        val badgeRect = RectF(cx - bw * 0.5f, cy - bh * 0.5f, cx + bw * 0.5f, cy + bh * 0.5f)
        canvas.drawRoundRect(badgeRect, dp(8f), dp(8f), badgeBgPaint)
        canvas.drawRoundRect(badgeRect, dp(8f), dp(8f), badgeBorderPaint)
        canvas.drawText(label, cx - tw * 0.5f, cy + dp(5f), badgeTextPaint)
    }

    /** 绘制右下角 34 张牌剩余张数小雷达（万 / 筒 / 条 / 字）。 */
    private fun drawRemainingTileRadar(canvas: Canvas, remaining: IntArray, recTile: Int) {
        val cols = 9
        val cellW = dp(22f)
        val cellH = dp(18f)
        val gap = dp(2f)
        val pad = dp(6f)
        val titleH = dp(14f)

        val panelW = pad * 2 + cols * cellW + (cols - 1) * gap
        val panelH = pad * 2 + titleH + 4 * cellH + 3 * gap
        val left = width - panelW - dp(10f)
        val top = height - panelH - dp(10f)

        val panelRect = RectF(left, top, left + panelW, top + panelH)
        canvas.drawRoundRect(panelRect, dp(8f), dp(8f), radarBgPaint)
        canvas.drawRoundRect(panelRect, dp(8f), dp(8f), radarBorderPaint)
        canvas.drawText("34牌剩余雷达 (绝张标红)", left + pad, top + dp(12f), radarTitlePaint)

        val rowCounts = intArrayOf(9, 9, 9, 7)
        val rowOffsets = intArrayOf(0, 9, 18, 27)
        val labels = arrayOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "东", "南", "西", "北", "中", "发", "白")
        val suitPrefix = arrayOf("W", "P", "S", "")

        for (r in 0 until 4) {
            val y = top + pad + titleH + r * (cellH + gap)
            val cnt = rowCounts[r]
            for (c in 0 until cnt) {
                val tileIdx = rowOffsets[r] + c
                val rem = remaining[tileIdx]
                val x = left + pad + c * (cellW + gap)
                val rect = RectF(x, y, x + cellW, y + cellH)
                radarCellPaint.color = when {
                    rem <= 0 -> Color.argb(180, 115, 22, 42)
                    rem <= 2 -> Color.argb(180, 130, 86, 10)
                    else -> Color.argb(165, 10, 74, 92)
                }
                canvas.drawRoundRect(rect, dp(3f), dp(3f), radarCellPaint)
                if (tileIdx == recTile) {
                    canvas.drawRoundRect(rect, dp(3f), dp(3f), radarCellHiPaint)
                }
                val txt = if (r < 3) "${suitPrefix[r]}${labels[c]}:$rem" else "${labels[9 + c]}$rem"
                radarTextPaint.color = when {
                    rem <= 0 -> Color.rgb(255, 120, 140)
                    rem <= 2 -> Color.rgb(255, 220, 120)
                    else -> Color.rgb(190, 250, 255)
                }
                canvas.drawText(txt, x + cellW * 0.5f, y + dp(12.2f), radarTextPaint)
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
                var bestDist = dp(40f)
                for (i in 0 until 4) {
                    val d = hypot(event.x - viewCorners[i * 2], event.y - viewCorners[i * 2 + 1])
                    if (d < bestDist) {
                        bestDist = d
                        hit = i
                    }
                }
                if (hit >= 0) {
                    draggingCornerIdx = hit
                    invalidate()
                    return true
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (draggingCornerIdx >= 0) {
                    val normX = ((event.x - offsetX) / scale / cw).coerceIn(0.02f, 0.98f)
                    val normY = ((event.y - offsetY) / scale / ch).coerceIn(0.02f, 0.98f)
                    onCornerDragged?.invoke(draggingCornerIdx, normX, normY)
                    return true
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (draggingCornerIdx >= 0) {
                    draggingCornerIdx = -1
                    invalidate()
                    return true
                }
            }
        }
        return super.onTouchEvent(event)
    }
}
