package com.mahjong.aradvisor

import android.content.Context
import android.content.SharedPreferences
import android.graphics.RectF
import android.media.Image
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * 双机物理视觉管线（CameraX 10 FPS + OpenCV 4.10）：
 *  1. YUV_420_888 安全转换与旋转对齐（兼容不同厂商 rowStride / pixelStride）。
 *  2. 自动检测「手机 A」发光屏幕四角轮廓（支持手动拖拽四角微调锚点）。
 *  3. 透视矫正拉平为 1280×720 标准视图，并输出逆透视矩阵 H_std_to_cam（3×3）供 AR 层贴合。
 *  4. 高斯去摩尔纹 + LAB/CLAHE 抗反光与高光抑制。
 *  5. 裁剪腾讯欢乐麻将 14 张手牌槽位（13 张 standing + 偏移的第 14 张摸牌槽）与牌河区域。
 *  6. YCrCb 肤色手指遮挡检测 + 帧间亮度突变检测 + 连续 2 帧一致防抖。
 *  7. 8×8 DCT 感知哈希（pHash）+ 6 维 HSV 颜色特征识别，支持“快速录入牌面皮肤”离线持久化缓存。
 */
class ScreenARVisionPipeline(
    context: Context,
    private val brain: MultiRuleMahjongBrain,
    private val onResult: (FramePacket) -> Unit,
) : ImageAnalysis.Analyzer {

    data class FramePacket(
        val advice: MultiRuleMahjongBrain.AdviceResult?,
        val recommendedSlot: Int,
        val slotRectStd: RectF?,
        val cornerQuadCam: FloatArray,      // 8 floats: [x0,y0, x1,y1, x2,y2, x3,y3] in camera analysis coords
        val invHomography: FloatArray,      // 9 floats: row-major 3x3 H_std_to_cam
        val camWidth: Int,
        val camHeight: Int,
        val isAutoLocked: Boolean,
        val isManualMode: Boolean,
        val isOccluded: Boolean,
        val fps: Float,
        val handSlotCount: Int,
        val calibratedCount: Int,
        val statusMessage: String,
    )

    private data class TileTemplate(
        var pHash: Long,
        var redRatio: Float,
        var greenRatio: Float,
        var blueRatio: Float,
        var darkRatio: Float,
        var hueCos: Float,
        var hueSin: Float,
        var isUserCalibrated: Boolean = false,
    )

    private data class TileFeature(
        val pHash: Long,
        val redRatio: Float,
        val greenRatio: Float,
        val blueRatio: Float,
        val darkRatio: Float,
        val hueCos: Float,
        val hueSin: Float,
        val stdDev: Double,
    )

    private val prefs: SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val templates = Array(NUM_TILES) { idx -> buildDefaultTemplate(idx) }

    // 手动/自动四角控制状态（归一化坐标 [0..1]，顺序 TL, TR, BR, BL）
    @Volatile
    private var manualMode: Boolean = false
    private val manualCornersNorm = floatArrayOf(
        0.08f, 0.08f,
        0.92f, 0.08f,
        0.92f, 0.92f,
        0.08f, 0.92f,
    )
    private var smoothedCornersCam: FloatArray? = null
    private var lastAutoLockOk: Boolean = false

    // 10 FPS 节流与统计
    private var lastProcessMs: Long = 0L
    private var emaFps: Float = 0f

    // 遮挡检测与连续 2 帧一致防抖状态
    private var prevHandMeanLuma: Double = -1.0
    private var pendingHandHist: IntArray? = null
    private var pendingConsistencyCount: Int = 0
    private var committedHandHist: IntArray? = null
    private val committedRiverHist = IntArray(NUM_TILES)
    private var lastAdvice: MultiRuleMahjongBrain.AdviceResult? = null
    private var lastSlotIdx: Int = -1
    private var lastSlotRect: RectF? = null

    // 一键皮肤校准挂起标志
    @Volatile
    private var pendingCalibration: Boolean = false
    private var calibrationNextTileIdx: Int = 0

    // 预计算 1280×720 腾讯欢乐麻将标准手牌 14 槽位 & 牌河网格
    private val handSlotRectsStd: Array<Rect> = buildTencentHandSlots()
    private val riverGridRectsStd: List<Rect> = buildTencentRiverGrid()
    private val handRoiStd = Rect(70, 560, 1140, 145)
    private val riverRoiStd = Rect(310, 175, 660, 345)

    // 复用 CLAHE 抗反光算子与动态 NV21 缓冲区
    private val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
    private val gaussianKernel = Size(3.0, 3.0)
    private var dynamicNv21 = ByteArray(0)

    init {
        loadTemplatesFromPrefs()
    }

    /** 切换手动微调 / 自动追踪模式。 */
    @Synchronized
    fun setManualMode(enabled: Boolean) {
        manualMode = enabled
    }

    fun isManualMode(): Boolean = manualMode

    /** 由 AROverlayView 拖拽角点时回调（归一化坐标 0..1）。 */
    @Synchronized
    fun updateManualCorner(cornerIndex: Int, normX: Float, normY: Float) {
        if (cornerIndex !in 0..3) return
        manualMode = true
        manualCornersNorm[cornerIndex * 2] = normX.coerceIn(0.02f, 0.98f)
        manualCornersNorm[cornerIndex * 2 + 1] = normY.coerceIn(0.02f, 0.98f)
    }

    /** 重置新一局记牌河基准与防抖状态。 */
    @Synchronized
    fun resetRoundTracking() {
        committedRiverHist.fill(0)
        committedHandHist = null
        pendingHandHist = null
        pendingConsistencyCount = 0
        prevHandMeanLuma = -1.0
        lastAdvice = null
        lastSlotIdx = -1
        lastSlotRect = null
    }

    /**
     * 触发“快速录入牌面皮肤”：
     *  - 若当前画面展示腾讯麻将图鉴/全牌面（>= 10 个有效牌槽），按槽位批量写入离线缓存。
     *  - 若当前在牌桌对局手牌中，则按顺序采样更新未校准模板并立即持久化至 SharedPreferences。
     */
    fun triggerSkinCalibration() {
        pendingCalibration = true
    }

    fun calibratedTemplateCount(): Int = templates.count { it.isUserCalibrated }

    override fun analyze(image: ImageProxy) {
        val now = System.currentTimeMillis()
        if (now - lastProcessMs < MIN_FRAME_INTERVAL_MS) {
            image.close()
            return
        }
        val dt = (now - lastProcessMs).coerceAtLeast(1L)
        lastProcessMs = now
        val instFps = 1000f / dt.toFloat()
        emaFps = if (emaFps == 0f) instFps else emaFps * 0.7f + instFps * 0.3f

        var bgrMat: Mat? = null
        var warpedMat: Mat? = null
        var cleanMat: Mat? = null
        var hCamToStd: Mat? = null
        var hStdToCam: Mat? = null
        var srcPts: MatOfPoint2f? = null
        var dstPts: MatOfPoint2f? = null

        try {
            val raw = imageProxyToBgrMat(image) ?: return
            bgrMat = raw
            val camW = raw.cols()
            val camH = raw.rows()

            // 1. 屏幕四角检测 / 手动锚点
            val cornersCam = resolveScreenCorners(raw, camW, camH)
            srcPts = MatOfPoint2f(
                Point(cornersCam[0].toDouble(), cornersCam[1].toDouble()),
                Point(cornersCam[2].toDouble(), cornersCam[3].toDouble()),
                Point(cornersCam[4].toDouble(), cornersCam[5].toDouble()),
                Point(cornersCam[6].toDouble(), cornersCam[7].toDouble()),
            )
            dstPts = MatOfPoint2f(
                Point(0.0, 0.0),
                Point((STD_WIDTH - 1).toDouble(), 0.0),
                Point((STD_WIDTH - 1).toDouble(), (STD_HEIGHT - 1).toDouble()),
                Point(0.0, (STD_HEIGHT - 1).toDouble()),
            )

            // 2. 正逆透视变换矩阵（1280×720 <-> 相机帧）
            hCamToStd = Imgproc.getPerspectiveTransform(srcPts, dstPts)
            hStdToCam = Imgproc.getPerspectiveTransform(dstPts, srcPts)
            val invH = FloatArray(9)
            val invBuf = DoubleArray(9)
            hStdToCam.get(0, 0, invBuf)
            for (k in 0 until 9) invH[k] = invBuf[k].toFloat()

            // 3. 拉平为标准 1280×720 并做高斯去摩尔纹 + LAB/CLAHE 抗反光
            warpedMat = Mat()
            Imgproc.warpPerspective(
                raw,
                warpedMat,
                hCamToStd,
                Size(STD_WIDTH.toDouble(), STD_HEIGHT.toDouble()),
                Imgproc.INTER_LINEAR,
            )
            cleanMat = denoiseAndAntiGlare(warpedMat)

            // 4. 手指遮挡与亮度突变检测
            val isOccluded = detectFingerOcclusion(cleanMat)

            var statusMsg = when {
                isOccluded -> "检测到手指遮挡/反光闪烁，已冻结记牌"
                manualMode -> "手动四角锁定 · 10FPS 实时推演"
                lastAutoLockOk -> "自动屏幕锁定 · 10FPS 实时推演"
                else -> "未检测到亮屏矩形，可点击[四角微调]拖拽锚点"
            }

            if (!isOccluded) {
                if (pendingCalibration) {
                    pendingCalibration = false
                    val captured = captureSkinTemplates(cleanMat)
                    statusMsg = "已快速录入 $captured 张牌面皮肤模板（累计 ${calibratedTemplateCount()}/34）"
                }

                // 5. 裁剪 14 个手牌槽位与牌河区域，执行 pHash + HSV 识别
                val slotTiles = IntArray(HAND_SLOTS) { -1 }
                val obsHand = IntArray(NUM_TILES)
                var validSlots = 0
                for (s in 0 until HAND_SLOTS) {
                    val feat = extractTileFeature(cleanMat, handSlotRectsStd[s]) ?: continue
                    val tileIdx = matchTile(feat)
                    if (tileIdx >= 0) {
                        slotTiles[s] = tileIdx
                        obsHand[tileIdx]++
                        validSlots++
                    }
                }

                // 6. 连续 2 帧手牌一致防抖后再提交脑核记牌与出牌推演
                if (validSlots >= 4) {
                    val pend = pendingHandHist
                    if (pend != null && pend.contentEquals(obsHand)) {
                        pendingConsistencyCount++
                    } else {
                        pendingHandHist = obsHand.copyOf()
                        pendingConsistencyCount = 1
                    }

                    if (pendingConsistencyCount >= 2) {
                        val obsRiver = recognizeRiverHistogram(cleanMat)
                        val riverDelta = IntArray(NUM_TILES)
                        var deltaSum = 0
                        for (i in 0 until NUM_TILES) {
                            val d = (obsRiver[i] - committedRiverHist[i]).coerceIn(0, 4)
                            riverDelta[i] = d
                            deltaSum += d
                        }

                        val handChanged = committedHandHist == null || !committedHandHist!!.contentEquals(obsHand)
                        if (handChanged || deltaSum > 0) {
                            for (i in 0 until NUM_TILES) {
                                committedRiverHist[i] = max(committedRiverHist[i], obsRiver[i]).coerceAtMost(4)
                            }
                            committedHandHist = obsHand.copyOf()
                            val advice = brain.inferStep(obsHand, riverDelta)
                            lastAdvice = advice
                            val chosenSlot = findBestSlotForTile(slotTiles, advice.recommendedTile)
                            lastSlotIdx = chosenSlot
                            lastSlotRect = if (chosenSlot >= 0) rectToRectF(handSlotRectsStd[chosenSlot]) else null
                        }
                    }
                }

                val handCountNow = validSlots
                onResult(
                    FramePacket(
                        advice = lastAdvice,
                        recommendedSlot = lastSlotIdx,
                        slotRectStd = lastSlotRect,
                        cornerQuadCam = cornersCam.copyOf(),
                        invHomography = invH,
                        camWidth = camW,
                        camHeight = camH,
                        isAutoLocked = lastAutoLockOk,
                        isManualMode = manualMode,
                        isOccluded = false,
                        fps = emaFps,
                        handSlotCount = handCountNow,
                        calibratedCount = calibratedTemplateCount(),
                        statusMessage = statusMsg,
                    ),
                )
            } else {
                onResult(
                    FramePacket(
                        advice = lastAdvice,
                        recommendedSlot = lastSlotIdx,
                        slotRectStd = lastSlotRect,
                        cornerQuadCam = cornersCam.copyOf(),
                        invHomography = invH,
                        camWidth = camW,
                        camHeight = camH,
                        isAutoLocked = lastAutoLockOk,
                        isManualMode = manualMode,
                        isOccluded = true,
                        fps = emaFps,
                        handSlotCount = 0,
                        calibratedCount = calibratedTemplateCount(),
                        statusMessage = statusMsg,
                    ),
                )
            }
        } finally {
            dstPts?.release()
            srcPts?.release()
            hStdToCam?.release()
            hCamToStd?.release()
            cleanMat?.release()
            warpedMat?.release()
            bgrMat?.release()
            image.close()
        }
    }

    /** 规则热切换后用已防抖的当前手牌立即重算推荐弃牌（riverDelta=0，绝不重复记牌）。 */
    @Synchronized
    fun reevaluateCurrentHand(): MultiRuleMahjongBrain.AdviceResult? {
        val hand = committedHandHist ?: return null
        val advice = brain.inferStep(hand, IntArray(NUM_TILES))
        lastAdvice = advice
        return advice
    }

    private fun resolveScreenCorners(bgr: Mat, camW: Int, camH: Int): FloatArray {
        if (manualMode) {
            lastAutoLockOk = false
            return FloatArray(8) { idx ->
                if (idx % 2 == 0) manualCornersNorm[idx] * camW else manualCornersNorm[idx] * camH
            }
        }
        val detected = detectPhoneScreenQuad(bgr)
        if (detected != null) {
            lastAutoLockOk = true
            val prev = smoothedCornersCam
            if (prev == null) {
                smoothedCornersCam = detected
            } else {
                val alpha = 0.35f
                for (i in 0 until 8) {
                    prev[i] = prev[i] * (1f - alpha) + detected[i] * alpha
                }
            }
            val s = smoothedCornersCam!!
            for (i in 0 until 4) {
                manualCornersNorm[i * 2] = (s[i * 2] / camW).coerceIn(0.01f, 0.99f)
                manualCornersNorm[i * 2 + 1] = (s[i * 2 + 1] / camH).coerceIn(0.01f, 0.99f)
            }
            return s
        }
        lastAutoLockOk = false
        return smoothedCornersCam ?: FloatArray(8) { idx ->
            if (idx % 2 == 0) manualCornersNorm[idx] * camW else manualCornersNorm[idx] * camH
        }
    }

    /** 自动寻找画面中面积 >15% 的最亮发光四边形（手机 A 屏幕）。 */
    private fun detectPhoneScreenQuad(bgr: Mat): FloatArray? {
        val gray = Mat()
        val blur = Mat()
        val edges = Mat()
        val bright = Mat()
        val combined = Mat()
        val hierarchy = Mat()
        val contours = ArrayList<MatOfPoint>()
        try {
            Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.GaussianBlur(gray, blur, Size(5.0, 5.0), 0.0)
            Imgproc.Canny(blur, edges, 50.0, 150.0)
            Imgproc.threshold(blur, bright, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
            Core.bitwise_or(edges, bright, combined)
            val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
            Imgproc.morphologyEx(combined, combined, Imgproc.MORPH_CLOSE, kernel)
            kernel.release()

            Imgproc.findContours(combined, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val minArea = bgr.cols().toDouble() * bgr.rows().toDouble() * 0.15
            var bestArea = minArea
            var bestQuad: Array<Point>? = null

            for (c in contours) {
                val area = Imgproc.contourArea(c)
                if (area < bestArea) {
                    c.release()
                    continue
                }
                val c2f = MatOfPoint2f(*c.toArray())
                val approx = MatOfPoint2f()
                try {
                    val peri = Imgproc.arcLength(c2f, true)
                    Imgproc.approxPolyDP(c2f, approx, 0.025 * peri, true)
                    val pts = approx.toArray()
                    if (pts.size == 4) {
                        val approxInt = MatOfPoint(*pts)
                        val isConvex = Imgproc.isContourConvex(approxInt)
                        approxInt.release()
                        if (isConvex) {
                            bestArea = area
                            bestQuad = pts
                        }
                    }
                } finally {
                    approx.release()
                    c2f.release()
                    c.release()
                }
            }

            return bestQuad?.let { orderQuadCorners(it) }
        } finally {
            hierarchy.release()
            combined.release()
            bright.release()
            edges.release()
            blur.release()
            gray.release()
        }
    }

    /** 严格按 [TL, TR, BR, BL] 排序四个角点，防止透视矩阵镜像翻转。 */
    private fun orderQuadCorners(pts: Array<Point>): FloatArray {
        val sortedBySum = pts.sortedBy { it.x + it.y }
        val tl = sortedBySum.first()
        val br = sortedBySum.last()
        val sortedByDiff = pts.sortedBy { it.y - it.x }
        val tr = sortedByDiff.first()
        val bl = sortedByDiff.last()
        return floatArrayOf(
            tl.x.toFloat(), tl.y.toFloat(),
            tr.x.toFloat(), tr.y.toFloat(),
            br.x.toFloat(), br.y.toFloat(),
            bl.x.toFloat(), bl.y.toFloat(),
        )
    }

    /** 高斯滤波抑制 LCD/OLED 摩尔纹，再通过 LAB 通道 CLAHE + 高光裁剪降低屏幕反光干扰。 */
    private fun denoiseAndAntiGlare(src: Mat): Mat {
        val blurred = Mat()
        val lab = Mat()
        val dst = Mat()
        val channels = ArrayList<Mat>(3)
        try {
            Imgproc.GaussianBlur(src, blurred, gaussianKernel, 0.8)
            Imgproc.cvtColor(blurred, lab, Imgproc.COLOR_BGR2Lab)
            Core.split(lab, channels)
            // 抑制局部强反光过曝点
            Imgproc.threshold(channels[0], channels[0], 242.0, 242.0, Imgproc.THRESH_TRUNC)
            clahe.apply(channels[0], channels[0])
            Core.merge(channels, lab)
            Imgproc.cvtColor(lab, dst, Imgproc.COLOR_Lab2BGR)
            return dst
        } finally {
            for (ch in channels) ch.release()
            lab.release()
            blurred.release()
        }
    }

    /** YCrCb 肤色占比 + 帧间手牌区亮度突变检测，防止手划屏幕导致误记牌。 */
    private fun detectFingerOcclusion(cleanStd: Mat): Boolean {
        val handCrop = Mat(cleanStd, handRoiStd)
        val riverCrop = Mat(cleanStd, riverRoiStd)
        val handYcc = Mat()
        val riverYcc = Mat()
        val handMask = Mat()
        val riverMask = Mat()
        val gray = Mat()
        try {
            Imgproc.cvtColor(handCrop, handYcc, Imgproc.COLOR_BGR2YCrCb)
            Imgproc.cvtColor(riverCrop, riverYcc, Imgproc.COLOR_BGR2YCrCb)
            Core.inRange(handYcc, SKIN_LOWER, SKIN_UPPER, handMask)
            Core.inRange(riverYcc, SKIN_LOWER, SKIN_UPPER, riverMask)

            val handSkinRatio = Core.countNonZero(handMask).toDouble() / (handMask.rows() * handMask.cols()).toDouble()
            val riverSkinRatio = Core.countNonZero(riverMask).toDouble() / (riverMask.rows() * riverMask.cols()).toDouble()

            Imgproc.cvtColor(handCrop, gray, Imgproc.COLOR_BGR2GRAY)
            val meanLuma = Core.mean(gray).`val`[0]
            val lumaSpike = prevHandMeanLuma >= 0.0 && abs(meanLuma - prevHandMeanLuma) > 38.0
            prevHandMeanLuma = meanLuma

            return handSkinRatio > 0.09 || riverSkinRatio > 0.09 || lumaSpike
        } finally {
            gray.release()
            riverMask.release()
            handMask.release()
            riverYcc.release()
            handYcc.release()
            riverCrop.release()
            handCrop.release()
        }
    }

    private fun recognizeRiverHistogram(cleanStd: Mat): IntArray {
        val hist = IntArray(NUM_TILES)
        for (rect in riverGridRectsStd) {
            val feat = extractTileFeature(cleanStd, rect) ?: continue
            val tileIdx = matchTile(feat)
            if (tileIdx >= 0 && hist[tileIdx] < 4) {
                hist[tileIdx]++
            }
        }
        return hist
    }

    /** 提取单张麻将槽位的 8×8 DCT pHash 与 6 维 HSV 颜色特征；若为空桌布/低对比度槽位则返回 null。 */
    private fun extractTileFeature(cleanStd: Mat, rect: Rect): TileFeature? {
        val safeX = rect.x.coerceIn(0, cleanStd.cols() - 4)
        val safeY = rect.y.coerceIn(0, cleanStd.rows() - 4)
        val safeW = rect.width.coerceAtMost(cleanStd.cols() - safeX)
        val safeH = rect.height.coerceAtMost(cleanStd.rows() - safeY)
        val crop = Mat(cleanStd, Rect(safeX, safeY, safeW, safeH))
        val gray = Mat()
        val resized = Mat()
        val dctInput = Mat()
        val dctOut = Mat()
        val hsv = Mat()
        val redMask1 = Mat()
        val redMask2 = Mat()
        val redMask = Mat()
        val greenMask = Mat()
        val blueMask = Mat()
        val darkMask = Mat()
        try {
            Imgproc.cvtColor(crop, gray, Imgproc.COLOR_BGR2GRAY)
            val meanMat = org.opencv.core.MatOfDouble()
            val stdMat = org.opencv.core.MatOfDouble()
            Core.meanStdDev(gray, meanMat, stdMat)
            val meanVal = meanMat.get(0, 0)[0]
            val stdVal = stdMat.get(0, 0)[0]
            meanMat.release()
            stdMat.release()

            // 过滤空槽位（腾讯麻将桌布通常偏暗绿/深蓝且纹理方差低）
            if (meanVal < 85.0 || stdVal < 18.0) return null

            // 8×8 DCT 感知哈希
            Imgproc.resize(gray, resized, Size(32.0, 32.0), 0.0, 0.0, Imgproc.INTER_AREA)
            resized.convertTo(dctInput, CvType.CV_32F)
            Core.dct(dctInput, dctOut)

            val block = FloatArray(64)
            var idx = 0
            for (r in 0 until 8) {
                for (c in 0 until 8) {
                    block[idx++] = dctOut.get(r, c)[0].toFloat()
                }
            }
            val acSorted = block.copyOfRange(1, 64).sortedArray()
            val median = acSorted[acSorted.size / 2]
            var hash = 0L
            for (b in 0 until 64) {
                if (block[b] > median) {
                    hash = hash or (1L shl b)
                }
            }

            // 6 维 HSV 颜色占比与墨迹分布
            Imgproc.cvtColor(crop, hsv, Imgproc.COLOR_BGR2HSV)
            Core.inRange(hsv, Scalar(0.0, 70.0, 60.0), Scalar(12.0, 255.0, 255.0), redMask1)
            Core.inRange(hsv, Scalar(165.0, 70.0, 60.0), Scalar(180.0, 255.0, 255.0), redMask2)
            Core.bitwise_or(redMask1, redMask2, redMask)
            Core.inRange(hsv, Scalar(38.0, 55.0, 55.0), Scalar(85.0, 255.0, 255.0), greenMask)
            Core.inRange(hsv, Scalar(95.0, 65.0, 55.0), Scalar(132.0, 255.0, 255.0), blueMask)
            Core.inRange(hsv, Scalar(0.0, 0.0, 0.0), Scalar(180.0, 255.0, 75.0), darkMask)

            val totalPx = (crop.rows() * crop.cols()).toFloat().coerceAtLeast(1f)
            val redRatio = Core.countNonZero(redMask) / totalPx
            val greenRatio = Core.countNonZero(greenMask) / totalPx
            val blueRatio = Core.countNonZero(blueMask) / totalPx
            val darkRatio = Core.countNonZero(darkMask) / totalPx

            val meanHsv = Core.mean(hsv).`val`
            val hueRad = meanHsv[0] * (2.0 * Math.PI / 180.0)
            return TileFeature(
                pHash = hash,
                redRatio = redRatio,
                greenRatio = greenRatio,
                blueRatio = blueRatio,
                darkRatio = darkRatio,
                hueCos = cos(hueRad).toFloat(),
                hueSin = sin(hueRad).toFloat(),
                stdDev = stdVal,
            )
        } finally {
            darkMask.release()
            blueMask.release()
            greenMask.release()
            redMask.release()
            redMask2.release()
            redMask1.release()
            hsv.release()
            dctOut.release()
            dctInput.release()
            resized.release()
            gray.release()
            crop.release()
        }
    }

    /** 融合 pHash 汉明距离与 HSV 颜色特征余弦/L1 距离进行最近邻牌面匹配。 */
    private fun matchTile(feat: TileFeature): Int {
        var bestIdx = -1
        var bestDist = Float.MAX_VALUE
        for (i in 0 until NUM_TILES) {
            val tpl = templates[i]
            val hamming = java.lang.Long.bitCount(feat.pHash xor tpl.pHash) / 64f
            val colorDist =
                abs(feat.redRatio - tpl.redRatio) * 2.2f +
                    abs(feat.greenRatio - tpl.greenRatio) * 2.0f +
                    abs(feat.blueRatio - tpl.blueRatio) * 2.0f +
                    abs(feat.darkRatio - tpl.darkRatio) * 1.4f +
                    hypot(feat.hueCos - tpl.hueCos, feat.hueSin - tpl.hueSin) * 0.25f

            val dist = if (tpl.isUserCalibrated) {
                hamming * 0.65f + colorDist * 0.35f
            } else {
                // 未校准时提高颜色先验权重
                hamming * 0.30f + colorDist * 0.70f
            }
            if (dist < bestDist) {
                bestDist = dist
                bestIdx = i
            }
        }
        return if (bestDist <= 0.72f) bestIdx else -1
    }

    /** 优先命中右侧第 14 张摸牌槽，否则定位手牌中最右侧的对应牌槽。 */
    private fun findBestSlotForTile(slotTiles: IntArray, targetTile: Int): Int {
        if (targetTile < 0) return -1
        if (slotTiles[HAND_SLOTS - 1] == targetTile) return HAND_SLOTS - 1
        for (s in HAND_SLOTS - 2 downTo 0) {
            if (slotTiles[s] == targetTile) return s
        }
        return -1
    }

    /** 一键快速录入牌面皮肤：提取当前画面有效牌槽特征并持久化至本地 SharedPreferences。 */
    private fun captureSkinTemplates(cleanStd: Mat): Int {
        var captured = 0
        for (s in 0 until HAND_SLOTS) {
            val feat = extractTileFeature(cleanStd, handSlotRectsStd[s]) ?: continue
            val tileIdx = calibrationNextTileIdx % NUM_TILES
            calibrationNextTileIdx = (calibrationNextTileIdx + 1) % NUM_TILES
            templates[tileIdx] = TileTemplate(
                pHash = feat.pHash,
                redRatio = feat.redRatio,
                greenRatio = feat.greenRatio,
                blueRatio = feat.blueRatio,
                darkRatio = feat.darkRatio,
                hueCos = feat.hueCos,
                hueSin = feat.hueSin,
                isUserCalibrated = true,
            )
            saveTemplateToPrefs(tileIdx, templates[tileIdx])
            captured++
        }
        return captured
    }

    private fun saveTemplateToPrefs(idx: Int, t: TileTemplate) {
        prefs.edit()
            .putString(
                "tpl_$idx",
                "${t.pHash},${t.redRatio},${t.greenRatio},${t.blueRatio},${t.darkRatio},${t.hueCos},${t.hueSin}",
            )
            .apply()
    }

    private fun loadTemplatesFromPrefs() {
        for (i in 0 until NUM_TILES) {
            val raw = prefs.getString("tpl_$i", null) ?: continue
            val parts = raw.split(",")
            if (parts.size != 7) continue
            runCatching {
                templates[i] = TileTemplate(
                    pHash = parts[0].toLong(),
                    redRatio = parts[1].toFloat(),
                    greenRatio = parts[2].toFloat(),
                    blueRatio = parts[3].toFloat(),
                    darkRatio = parts[4].toFloat(),
                    hueCos = parts[5].toFloat(),
                    hueSin = parts[6].toFloat(),
                    isUserCalibrated = true,
                )
            }
        }
    }

    /** 内置 34 张腾讯麻将牌面初始颜色先验（万偏红墨、筒偏蓝红绿、条偏绿、风偏黑、中发白红/绿/素白）。 */
    private fun buildDefaultTemplate(idx: Int): TileTemplate {
        val rank = idx % 9
        return when (idx) {
            in 0..8 -> TileTemplate(
                pHash = (0x0F0F0F0F0F0F0F0FL xor (rank.toLong() * 0x11111L)),
                redRatio = 0.14f,
                greenRatio = 0.01f,
                blueRatio = 0.01f,
                darkRatio = 0.12f + rank * 0.01f,
                hueCos = 1.0f,
                hueSin = 0.05f,
            )
            in 9..17 -> TileTemplate(
                pHash = (0x3333CCCC3333CCCCL xor (rank.toLong() * 0x22222L)),
                redRatio = if (rank == 0 || rank >= 6) 0.11f else 0.05f,
                greenRatio = 0.09f,
                blueRatio = 0.11f,
                darkRatio = 0.08f,
                hueCos = -0.35f,
                hueSin = 0.90f,
            )
            in 18..26 -> TileTemplate(
                pHash = (0x5555AAAA5555AAAAL xor (rank.toLong() * 0x33333L)),
                redRatio = if (rank in listOf(0, 4, 6, 8)) 0.06f else 0.01f,
                greenRatio = 0.18f + (rank % 4) * 0.02f,
                blueRatio = 0.02f,
                darkRatio = 0.06f,
                hueCos = -0.50f,
                hueSin = 0.85f,
            )
            31 -> TileTemplate(0x00187E7E7E180000L, 0.24f, 0.0f, 0.0f, 0.02f, 1.0f, 0.0f) // 红中
            32 -> TileTemplate(0x003C66667E663C00L, 0.0f, 0.24f, 0.0f, 0.02f, -0.5f, 0.86f) // 发财
            33 -> TileTemplate(0xFF818181818181FFuL.toLong(), 0.0f, 0.0f, 0.08f, 0.03f, -0.7f, -0.7f) // 白板
            else -> TileTemplate(
                pHash = (0x18183C3C7E181800L xor ((idx - 27).toLong() * 0x44444L)),
                redRatio = 0.0f,
                greenRatio = 0.01f,
                blueRatio = 0.02f,
                darkRatio = 0.20f,
                hueCos = 0.0f,
                hueSin = 0.0f,
            )
        }
    }

    /** 腾讯欢乐麻将横屏标准 1280×720 下方 14 张手牌槽位（第 14 张摸牌槽右移间隙）。 */
    private fun buildTencentHandSlots(): Array<Rect> {
        val slots = ArrayList<Rect>(HAND_SLOTS)
        val tileW = 73
        val tileH = 112
        val gap = 3
        val startX = 96
        val startY = 582
        for (i in 0 until 13) {
            slots.add(Rect(startX + i * (tileW + gap), startY, tileW, tileH))
        }
        // 第 14 张摸牌槽带腾讯麻将典型间隔
        slots.add(Rect(startX + 13 * (tileW + gap) + 22, startY, tileW, tileH))
        return slots.toTypedArray()
    }

    /** 中央四家牌河采样网格（6×4×2 紧凑高频区域，兼容血战/血流/大众/二人）。 */
    private fun buildTencentRiverGrid(): List<Rect> {
        val cells = ArrayList<Rect>(32)
        val cellW = 48
        val cellH = 54
        // 底部己方与顶部对家河牌（6×2 each）
        for (row in 0 until 2) {
            for (col in 0 until 6) {
                cells.add(Rect(486 + col * 52, 412 + row * 56, cellW, cellH))
                cells.add(Rect(486 + col * 52, 184 + row * 56, cellW, cellH))
            }
        }
        // 左右两家牌河采样
        for (row in 0 until 4) {
            cells.add(Rect(352, 240 + row * 56, cellW, cellH))
            cells.add(Rect(880, 240 + row * 56, cellW, cellH))
        }
        return cells
    }

    /** 将 CameraX YUV_420_888 安全转为 NV21 -> BGR，并按 rotationDegrees 旋转至正置方向。 */
    private fun imageProxyToBgrMat(imageProxy: ImageProxy): Mat? {
        val img: Image = imageProxy.image ?: return null
        val width = img.width
        val height = img.height
        val ySize = width * height
        val uvSize = ySize / 2
        val totalSize = ySize + uvSize
        if (dynamicNv21.size < totalSize) {
            dynamicNv21 = ByteArray(totalSize)
        }

        val yPlane = img.planes[0]
        val uPlane = img.planes[1]
        val vPlane = img.planes[2]

        copyPlaneY(yPlane.buffer, yPlane.rowStride, width, height, dynamicNv21)
        copyInterleavedVU(
            uPlane.buffer, uPlane.rowStride, uPlane.pixelStride,
            vPlane.buffer, vPlane.rowStride, vPlane.pixelStride,
            width / 2, height / 2,
            dynamicNv21, ySize,
        )

        val yuvMat = Mat(height + height / 2, width, CvType.CV_8UC1)
        val bgr = Mat()
        try {
            yuvMat.put(0, 0, dynamicNv21, 0, totalSize)
            Imgproc.cvtColor(yuvMat, bgr, Imgproc.COLOR_YUV2BGR_NV21)
        } finally {
            yuvMat.release()
        }

        val rot = imageProxy.imageInfo.rotationDegrees
        return when (rot) {
            90 -> rotateMat(bgr, Core.ROTATE_90_CLOCKWISE)
            180 -> rotateMat(bgr, Core.ROTATE_180)
            270 -> rotateMat(bgr, Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> bgr
        }
    }

    private fun rotateMat(src: Mat, code: Int): Mat {
        val dst = Mat()
        Core.rotate(src, dst, code)
        src.release()
        return dst
    }

    private fun copyPlaneY(buf: ByteBuffer, rowStride: Int, width: Int, height: Int, out: ByteArray) {
        buf.rewind()
        if (rowStride == width) {
            buf.get(out, 0, width * height)
            return
        }
        val rowTmp = ByteArray(rowStride)
        var dstPos = 0
        for (r in 0 until height) {
            val len = min(rowStride, buf.remaining())
            buf.get(rowTmp, 0, len)
            System.arraycopy(rowTmp, 0, out, dstPos, width)
            dstPos += width
        }
    }

    private fun copyInterleavedVU(
        uBuf: ByteBuffer, uRowStride: Int, uPxStride: Int,
        vBuf: ByteBuffer, vRowStride: Int, vPxStride: Int,
        uvW: Int, uvH: Int,
        out: ByteArray, dstOffset: Int,
    ) {
        uBuf.rewind()
        vBuf.rewind()
        var pos = dstOffset
        for (r in 0 until uvH) {
            val uRowBase = r * uRowStride
            val vRowBase = r * vRowStride
            for (c in 0 until uvW) {
                val vIdx = vRowBase + c * vPxStride
                val uIdx = uRowBase + c * uPxStride
                out[pos++] = vBuf.get(vIdx)
                out[pos++] = uBuf.get(uIdx)
            }
        }
    }

    private fun rectToRectF(r: Rect): RectF =
        RectF(r.x.toFloat(), r.y.toFloat(), (r.x + r.width).toFloat(), (r.y + r.height).toFloat())

    companion object {
        const val STD_WIDTH = 1280
        const val STD_HEIGHT = 720
        const val HAND_SLOTS = 14
        private const val NUM_TILES = MultiRuleMahjongBrain.NUM_TILES
        private const val MIN_FRAME_INTERVAL_MS = 100L // 10 FPS 实时帧分析节流
        private const val PREFS_NAME = "mahjong_ar_skin_templates"
        private val SKIN_LOWER = Scalar(0.0, 133.0, 77.0)
        private val SKIN_UPPER = Scalar(255.0, 173.0, 127.0)
    }
}
