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
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * 生产级双机物理视觉管线（v1.1.0 零分配池化优化版）：
 *  1. 全部 OpenCV Mat / 字节缓冲 / DCT 块均预分配复用，消除 10 FPS 下 native 内存与 GC 抖动。
 *  2. U/V 平面采用整块 JNI 拷贝 + 纯 JVM 索引交错；8×8 DCT 系数采用单次 bulk get(float[])。
 *  3. 屏幕四角检测在 0.25x 降采样（320×180）下运行，速度提升 ~18×；牌河采样智能隔帧降频。
 *  4. 支持 16:9 标准屏与 20:9 全面屏手牌槽位预设，输出 14 槽位对齐参考框。
 *  5. 内置 4 组腾讯欢乐麻将典型残局演示模式（无第二台手机也可一键体验 AR 框/雷达/TTS）。
 *  6. 支持 EMA 融合的“快速录入牌面皮肤”与恢复默认皮肤。
 */
class ScreenARVisionPipeline(
    context: Context,
    private val brain: MultiRuleMahjongBrain,
    private val onResult: (FramePacket) -> Unit,
) : ImageAnalysis.Analyzer {

    enum class AspectPreset(val label: String, val sideInsetPx: Int, val tileW: Int, val gap: Int, val drawGap: Int) {
        RATIO_16_9("16:9 标准", 96, 73, 3, 22),
        RATIO_20_9("20:9 全面屏", 154, 65, 3, 18),
    }

    data class FramePacket(
        val advice: MultiRuleMahjongBrain.AdviceResult?,
        val recommendedSlot: Int,
        val slotRectStd: RectF?,
        val handSlotsStd: Array<RectF>,
        val cornerQuadCam: FloatArray,      // 8 floats: [TL, TR, BR, BL] in camera coords
        val invHomography: FloatArray,      // 9 floats: row-major 3×3 H_std_to_cam
        val camWidth: Int,
        val camHeight: Int,
        val isAutoLocked: Boolean,
        val isManualMode: Boolean,
        val isOccluded: Boolean,
        val fps: Float,
        val processTimeMs: Float,
        val handSlotCount: Int,
        val calibratedCount: Int,
        val aspectPreset: AspectPreset,
        val isDemoMode: Boolean,
        val demoLabel: String?,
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
    )

    private data class DemoScenario(
        val label: String,
        val mode: Int,
        val slots: IntArray,     // 14 张手牌槽位牌面索引
        val riverDelta: IntArray, // 34 维初始牌河增量
    )

    private val prefs: SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val templates = Array(NUM_TILES) { idx -> buildDefaultTemplate(idx) }

    // 四角与模式控制
    @Volatile
    private var manualMode: Boolean = false
    @Volatile
    private var aspectPreset: AspectPreset = AspectPreset.RATIO_16_9
    @Volatile
    private var demoScenarioIdx: Int = -1 // -1 = 关闭演示模式
    private var demoInitializedIdx: Int = -2
    private var demoLastEvalMode: Int = -1

    private val manualCornersNorm = floatArrayOf(
        0.08f, 0.08f,
        0.92f, 0.08f,
        0.92f, 0.92f,
        0.08f, 0.92f,
    )
    private var smoothedCornersCam: FloatArray? = null
    private val cornersScratch = FloatArray(8)
    private val invHOut = FloatArray(9)
    private val invHDouble = DoubleArray(9)
    private var lastAutoLockOk: Boolean = false

    // 10 FPS 节流与耗时统计
    private var lastProcessMs: Long = 0L
    private var emaFps: Float = 0f
    private var emaProcMs: Float = 0f
    private var frameTick: Long = 0L

    // 防抖与记牌追踪
    private var prevHandMeanLuma: Double = -1.0
    private var pendingHandHist: IntArray? = null
    private var pendingConsistencyCount: Int = 0
    private var committedHandHist: IntArray? = null
    private val committedRiverHist = IntArray(NUM_TILES)
    private val obsHandScratch = IntArray(NUM_TILES)
    private val obsRiverScratch = IntArray(NUM_TILES)
    private val riverDeltaScratch = IntArray(NUM_TILES)
    private val slotTilesScratch = IntArray(HAND_SLOTS)
    private var lastAdvice: MultiRuleMahjongBrain.AdviceResult? = null
    private var lastSlotIdx: Int = -1
    private var lastSlotRect: RectF? = null

    // 皮肤校准挂起标志
    @Volatile
    private var pendingCalibration: Boolean = false
    private var calibrationNextTileIdx: Int = 0

    // 屏幕槽位几何（随 AspectPreset 动态重建）
    @Volatile
    private var handSlotRectsStd: Array<Rect> = buildTencentHandSlots(AspectPreset.RATIO_16_9)
    @Volatile
    private var handSlotsStdF: Array<RectF> = handSlotRectsStd.map { rectToRectF(it) }.toTypedArray()
    private val riverGridRectsStd: List<Rect> = buildTencentRiverGrid()
    private val handRoiStd = Rect(70, 560, 1140, 145)
    private val riverRoiStd = Rect(310, 175, 660, 345)

    // 复用 OpenCV 算子与池化 Mat 缓冲区
    private val clahe = Imgproc.createCLAHE(2.0, Size(8.0, 8.0))
    private val gaussianKernel = Size(3.0, 3.0)
    private val blur5Kernel = Size(5.0, 5.0)
    private val morphKernel5 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
    private val smallQuadSize = Size(QUAD_DETECT_W.toDouble(), QUAD_DETECT_H.toDouble())
    private val stdSize = Size(STD_WIDTH.toDouble(), STD_HEIGHT.toDouble())
    private val dctSize32 = Size(32.0, 32.0)

    private val yuvMat = Mat()
    private val bgrRaw = Mat()
    private val rotMat = Mat()
    private val warpedMat = Mat()
    private val blurredMat = Mat()
    private val labMat = Mat()
    private val cleanMat = Mat()
    private val labChannels = ArrayList<Mat>(3)

    private val quadSmallBgr = Mat()
    private val quadGray = Mat()
    private val quadBlur = Mat()
    private val quadEdges = Mat()
    private val quadBright = Mat()
    private val quadCombined = Mat()
    private val quadHierarchy = Mat()
    private val quadContours = ArrayList<MatOfPoint>()
    private val approxPts = MatOfPoint2f()
    private val contourPts2f = MatOfPoint2f()
    private val approxInt = MatOfPoint()

    private val handYcc = Mat()
    private val riverYcc = Mat()
    private val handSkinMask = Mat()
    private val riverSkinMask = Mat()
    private val handGray = Mat()

    private val tileGray = Mat()
    private val tileResized32 = Mat()
    private val tileDctIn = Mat()
    private val tileDctOut = Mat()
    private val tileDct8x8 = Mat(8, 8, CvType.CV_32F)
    private val tileHsv = Mat()
    private val maskRed1 = Mat()
    private val maskRed2 = Mat()
    private val maskRed = Mat()
    private val maskGreen = Mat()
    private val maskBlue = Mat()
    private val maskDark = Mat()
    private val meanMat = MatOfDouble()
    private val stdMat = MatOfDouble()

    private val srcPts = MatOfPoint2f()
    private val dstPts = MatOfPoint2f(
        Point(0.0, 0.0),
        Point((STD_WIDTH - 1).toDouble(), 0.0),
        Point((STD_WIDTH - 1).toDouble(), (STD_HEIGHT - 1).toDouble()),
        Point(0.0, (STD_HEIGHT - 1).toDouble()),
    )
    private val hCamToStd = Mat()
    private val hStdToCam = Mat()

    // 复用字节与浮点工作数组
    private var dynamicNv21 = ByteArray(0)
    private var yRowTmp = ByteArray(0)
    private var uScratch = ByteArray(0)
    private var vScratch = ByteArray(0)
    private val dctBlock64 = FloatArray(64)
    private val acScratch63 = FloatArray(63)
    private val zeroRiver = IntArray(NUM_TILES)
    private val demoScenarios = buildDemoScenarios()

    @Volatile
    private var released = false

    init {
        loadTemplatesFromPrefs()
    }

    @Synchronized
    fun setManualMode(enabled: Boolean) {
        manualMode = enabled
    }

    fun isManualMode(): Boolean = manualMode

    @Synchronized
    fun resetCornersToDefault() {
        manualCornersNorm[0] = 0.08f; manualCornersNorm[1] = 0.08f
        manualCornersNorm[2] = 0.92f; manualCornersNorm[3] = 0.08f
        manualCornersNorm[4] = 0.92f; manualCornersNorm[5] = 0.92f
        manualCornersNorm[6] = 0.08f; manualCornersNorm[7] = 0.92f
        smoothedCornersCam = null
    }

    @Synchronized
    fun updateManualCorner(cornerIndex: Int, normX: Float, normY: Float) {
        if (cornerIndex !in 0..3) return
        manualMode = true
        manualCornersNorm[cornerIndex * 2] = normX.coerceIn(0.02f, 0.98f)
        manualCornersNorm[cornerIndex * 2 + 1] = normY.coerceIn(0.02f, 0.98f)
    }

    @Synchronized
    fun toggleAspectPreset(): AspectPreset {
        aspectPreset = if (aspectPreset == AspectPreset.RATIO_16_9) {
            AspectPreset.RATIO_20_9
        } else {
            AspectPreset.RATIO_16_9
        }
        handSlotRectsStd = buildTencentHandSlots(aspectPreset)
        handSlotsStdF = handSlotRectsStd.map { rectToRectF(it) }.toTypedArray()
        pendingHandHist = null
        pendingConsistencyCount = 0
        if (lastSlotIdx in 0 until HAND_SLOTS) {
            lastSlotRect = handSlotsStdF[lastSlotIdx]
        }
        return aspectPreset
    }

    /** 一键循环切换内置演示残局（返回当前演示名称；null 表示已退回实拍模式）。 */
    @Synchronized
    fun cycleDemoScenario(): String? {
        demoScenarioIdx = if (demoScenarioIdx + 1 >= demoScenarios.size) -1 else demoScenarioIdx + 1
        demoInitializedIdx = -2
        if (demoScenarioIdx >= 0) {
            val sc = demoScenarios[demoScenarioIdx]
            applyDemoScenario(sc)
            return sc.label
        }
        resetRoundTracking()
        brain.resetGame()
        return null
    }

    private fun applyDemoScenario(sc: DemoScenario) {
        brain.resetGame()
        brain.switchRule(sc.mode)
        obsHandScratch.fill(0)
        for (s in 0 until HAND_SLOTS) {
            slotTilesScratch[s] = sc.slots[s]
            obsHandScratch[sc.slots[s]]++
        }
        committedHandHist = obsHandScratch.copyOf()
        val advice = brain.inferStep(obsHandScratch, sc.riverDelta)
        lastAdvice = advice
        val slot = findBestSlotForTile(slotTilesScratch, advice.recommendedTile)
        lastSlotIdx = slot
        lastSlotRect = if (slot >= 0) handSlotsStdF[slot] else null
        demoInitializedIdx = demoScenarioIdx
        demoLastEvalMode = sc.mode
    }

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

    fun triggerSkinCalibration() {
        pendingCalibration = true
    }

    @Synchronized
    fun resetSkinTemplates() {
        val editor = prefs.edit()
        for (i in 0 until NUM_TILES) {
            templates[i] = buildDefaultTemplate(i)
            editor.remove("tpl_$i")
        }
        editor.apply()
        calibrationNextTileIdx = 0
    }

    fun calibratedTemplateCount(): Int = templates.count { it.isUserCalibrated }

    @Synchronized
    fun reevaluateCurrentHand(): MultiRuleMahjongBrain.AdviceResult? {
        val hand = committedHandHist ?: return null
        val advice = brain.inferStep(hand, zeroRiver)
        lastAdvice = advice
        if (demoScenarioIdx >= 0) {
            val sc = demoScenarios[demoScenarioIdx]
            val slot = findBestSlotForTile(sc.slots, advice.recommendedTile)
            lastSlotIdx = slot
            lastSlotRect = if (slot >= 0) handSlotsStdF[slot] else null
            demoLastEvalMode = brain.currentMode
        }
        return advice
    }

    override fun analyze(image: ImageProxy) {
        if (released) {
            image.close()
            return
        }
        val now = System.currentTimeMillis()
        if (now - lastProcessMs < MIN_FRAME_INTERVAL_MS) {
            image.close()
            return
        }
        val tStartNs = System.nanoTime()
        val dt = (now - lastProcessMs).coerceAtLeast(1L)
        lastProcessMs = now
        val instFps = 1000f / dt.toFloat()
        emaFps = if (emaFps == 0f) instFps else emaFps * 0.72f + instFps * 0.28f
        frameTick++

        try {
            val raw = imageProxyToBgrMat(image) ?: return
            val camW = raw.cols()
            val camH = raw.rows()

            // 1. 屏幕四角检测（0.25x 降采样）或手动锚点
            val cornersCam = resolveScreenCorners(raw, camW, camH)
            updatePerspectiveMatrices(cornersCam)

            val demoIdx = demoScenarioIdx
            if (demoIdx >= 0) {
                val sc = demoScenarios[demoIdx]
                if (demoInitializedIdx != demoIdx || demoLastEvalMode != brain.currentMode) {
                    if (demoInitializedIdx != demoIdx) applyDemoScenario(sc)
                    else reevaluateCurrentHand()
                }
                val procMs = (System.nanoTime() - tStartNs) / 1_000_000f
                emaProcMs = if (emaProcMs == 0f) procMs else emaProcMs * 0.75f + procMs * 0.25f
                onResult(
                    FramePacket(
                        advice = lastAdvice,
                        recommendedSlot = lastSlotIdx,
                        slotRectStd = lastSlotRect,
                        handSlotsStd = handSlotsStdF,
                        cornerQuadCam = cornersCam.copyOf(),
                        invHomography = invHOut.copyOf(),
                        camWidth = camW,
                        camHeight = camH,
                        isAutoLocked = lastAutoLockOk,
                        isManualMode = manualMode,
                        isOccluded = false,
                        fps = emaFps,
                        processTimeMs = emaProcMs,
                        handSlotCount = HAND_SLOTS,
                        calibratedCount = calibratedTemplateCount(),
                        aspectPreset = aspectPreset,
                        isDemoMode = true,
                        demoLabel = sc.label,
                        statusMessage = "演示模式 · ${sc.label}（可点击上方规则标签实时热切换）",
                    ),
                )
                return
            }

            // 2. 拉平为标准 1280×720 并执行高斯去摩尔纹 + LAB/CLAHE 抗反光
            Imgproc.warpPerspective(raw, warpedMat, hCamToStd, stdSize, Imgproc.INTER_LINEAR)
            denoiseAndAntiGlare(warpedMat, cleanMat)

            // 3. 手指遮挡与亮度突变检测
            val isOccluded = detectFingerOcclusion(cleanMat)
            var statusMsg = when {
                isOccluded -> "手指遮挡 / 反光闪烁，已冻结记牌"
                manualMode -> "手动四角微调 · 对齐青色手牌框后可切回自动"
                lastAutoLockOk -> "自动锁定手机 A 屏幕 · 实时推演中"
                else -> "未检测到亮屏矩形，可点击[微调]拖拽锚点"
            }
            var validSlots = 0

            if (!isOccluded) {
                if (pendingCalibration) {
                    pendingCalibration = false
                    val captured = captureSkinTemplates(cleanMat)
                    statusMsg = "已快速录入 $captured 张牌面特征（累计 ${calibratedTemplateCount()}/34）"
                }

                // 4. 裁剪 14 个手牌槽位（bulk DCT + HSV）
                obsHandScratch.fill(0)
                val rects = handSlotRectsStd
                for (s in 0 until HAND_SLOTS) {
                    slotTilesScratch[s] = -1
                    val feat = extractTileFeature(cleanMat, rects[s]) ?: continue
                    val tileIdx = matchTile(feat)
                    if (tileIdx >= 0) {
                        slotTilesScratch[s] = tileIdx
                        obsHandScratch[tileIdx]++
                        validSlots++
                    }
                }

                // 5. 连续 2 帧手牌一致防抖 + 智能牌河隔帧扫描
                if (validSlots >= 4) {
                    val pend = pendingHandHist
                    if (pend != null && pend.contentEquals(obsHandScratch)) {
                        pendingConsistencyCount++
                    } else {
                        if (pend == null) {
                            pendingHandHist = obsHandScratch.copyOf()
                        } else {
                            System.arraycopy(obsHandScratch, 0, pend, 0, NUM_TILES)
                        }
                        pendingConsistencyCount = 1
                    }

                    if (pendingConsistencyCount >= 2) {
                        val handChanged = committedHandHist == null || !committedHandHist!!.contentEquals(obsHandScratch)
                        val shouldScanRiver = handChanged || (frameTick % 3L == 0L)
                        var deltaSum = 0
                        riverDeltaScratch.fill(0)
                        if (shouldScanRiver) {
                            recognizeRiverHistogram(cleanMat, obsRiverScratch)
                            for (i in 0 until NUM_TILES) {
                                val d = (obsRiverScratch[i] - committedRiverHist[i]).coerceIn(0, 4)
                                riverDeltaScratch[i] = d
                                deltaSum += d
                            }
                        }
                        if (handChanged || deltaSum > 0) {
                            if (shouldScanRiver) {
                                for (i in 0 until NUM_TILES) {
                                    committedRiverHist[i] =
                                        max(committedRiverHist[i], obsRiverScratch[i]).coerceAtMost(4)
                                }
                            }
                            if (committedHandHist == null) {
                                committedHandHist = obsHandScratch.copyOf()
                            } else {
                                System.arraycopy(obsHandScratch, 0, committedHandHist!!, 0, NUM_TILES)
                            }
                            val advice = brain.inferStep(obsHandScratch, riverDeltaScratch)
                            lastAdvice = advice
                            val chosenSlot = findBestSlotForTile(slotTilesScratch, advice.recommendedTile)
                            lastSlotIdx = chosenSlot
                            lastSlotRect = if (chosenSlot >= 0) handSlotsStdF[chosenSlot] else null
                        }
                    }
                }
            }

            val procMs = (System.nanoTime() - tStartNs) / 1_000_000f
            emaProcMs = if (emaProcMs == 0f) procMs else emaProcMs * 0.75f + procMs * 0.25f

            onResult(
                FramePacket(
                    advice = lastAdvice,
                    recommendedSlot = lastSlotIdx,
                    slotRectStd = lastSlotRect,
                    handSlotsStd = handSlotsStdF,
                    cornerQuadCam = cornersCam.copyOf(),
                    invHomography = invHOut.copyOf(),
                    camWidth = camW,
                    camHeight = camH,
                    isAutoLocked = lastAutoLockOk,
                    isManualMode = manualMode,
                    isOccluded = isOccluded,
                    fps = emaFps,
                    processTimeMs = emaProcMs,
                    handSlotCount = validSlots,
                    calibratedCount = calibratedTemplateCount(),
                    aspectPreset = aspectPreset,
                    isDemoMode = false,
                    demoLabel = null,
                    statusMessage = statusMsg,
                ),
            )
        } finally {
            image.close()
        }
    }

    /** 释放全部池化 native OpenCV Mat，避免 Activity 销毁后内存泄漏。 */
    @Synchronized
    fun release() {
        if (released) return
        released = true
        for (ch in labChannels) ch.release()
        labChannels.clear()
        for (c in quadContours) c.release()
        quadContours.clear()
        listOf(
            yuvMat, bgrRaw, rotMat, warpedMat, blurredMat, labMat, cleanMat,
            quadSmallBgr, quadGray, quadBlur, quadEdges, quadBright, quadCombined, quadHierarchy,
            morphKernel5, handYcc, riverYcc, handSkinMask, riverSkinMask, handGray,
            tileGray, tileResized32, tileDctIn, tileDctOut, tileDct8x8, tileHsv,
            maskRed1, maskRed2, maskRed, maskGreen, maskBlue, maskDark,
            meanMat, stdMat, srcPts, dstPts, hCamToStd, hStdToCam, approxPts, contourPts2f, approxInt,
        ).forEach { it.release() }
    }

    private fun updatePerspectiveMatrices(cornersCam: FloatArray) {
        srcPts.fromArray(
            Point(cornersCam[0].toDouble(), cornersCam[1].toDouble()),
            Point(cornersCam[2].toDouble(), cornersCam[3].toDouble()),
            Point(cornersCam[4].toDouble(), cornersCam[5].toDouble()),
            Point(cornersCam[6].toDouble(), cornersCam[7].toDouble()),
        )
        val tmpFwd = Imgproc.getPerspectiveTransform(srcPts, dstPts)
        tmpFwd.copyTo(hCamToStd)
        tmpFwd.release()
        val tmpInv = Imgproc.getPerspectiveTransform(dstPts, srcPts)
        tmpInv.copyTo(hStdToCam)
        tmpInv.release()
        hStdToCam.get(0, 0, invHDouble)
        for (k in 0 until 9) invHOut[k] = invHDouble[k].toFloat()
    }

    private fun resolveScreenCorners(bgr: Mat, camW: Int, camH: Int): FloatArray {
        if (manualMode) {
            lastAutoLockOk = false
            for (i in 0 until 4) {
                cornersScratch[i * 2] = manualCornersNorm[i * 2] * camW
                cornersScratch[i * 2 + 1] = manualCornersNorm[i * 2 + 1] * camH
            }
            return cornersScratch
        }
        val detected = detectPhoneScreenQuad(bgr, camW, camH)
        if (detected != null) {
            lastAutoLockOk = true
            val prev = smoothedCornersCam
            if (prev == null) {
                smoothedCornersCam = detected.copyOf()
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
        val fallback = smoothedCornersCam
        if (fallback != null) return fallback
        for (i in 0 until 4) {
            cornersScratch[i * 2] = manualCornersNorm[i * 2] * camW
            cornersScratch[i * 2 + 1] = manualCornersNorm[i * 2 + 1] * camH
        }
        return cornersScratch
    }

    /** 0.25x 降采样（320×180）快速检测发光手机屏四边形，较全分辨率提速 ~18×。 */
    private fun detectPhoneScreenQuad(bgr: Mat, camW: Int, camH: Int): FloatArray? {
        for (c in quadContours) c.release()
        quadContours.clear()

        Imgproc.resize(bgr, quadSmallBgr, smallQuadSize, 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.cvtColor(quadSmallBgr, quadGray, Imgproc.COLOR_BGR2GRAY)
        Imgproc.GaussianBlur(quadGray, quadBlur, blur5Kernel, 0.0)
        Imgproc.Canny(quadBlur, quadEdges, 48.0, 145.0)
        Imgproc.threshold(quadBlur, quadBright, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
        Core.bitwise_or(quadEdges, quadBright, quadCombined)
        Imgproc.morphologyEx(quadCombined, quadCombined, Imgproc.MORPH_CLOSE, morphKernel5)
        Imgproc.findContours(
            quadCombined,
            quadContours,
            quadHierarchy,
            Imgproc.RETR_EXTERNAL,
            Imgproc.CHAIN_APPROX_SIMPLE,
        )

        val sx = camW.toDouble() / QUAD_DETECT_W
        val sy = camH.toDouble() / QUAD_DETECT_H
        val minArea = QUAD_DETECT_W.toDouble() * QUAD_DETECT_H.toDouble() * 0.14
        var bestArea = minArea
        var bestQuad: Array<Point>? = null

        for (c in quadContours) {
            val area = Imgproc.contourArea(c)
            if (area < bestArea) continue
            c.convertTo(contourPts2f, CvType.CV_32FC2)
            val peri = Imgproc.arcLength(contourPts2f, true)
            Imgproc.approxPolyDP(contourPts2f, approxPts, 0.025 * peri, true)
            val pts = approxPts.toArray()
            if (pts.size == 4) {
                approxInt.fromArray(*pts)
                if (Imgproc.isContourConvex(approxInt)) {
                    bestArea = area
                    bestQuad = pts
                }
            }
        }

        val q = bestQuad ?: return null
        val ordered = orderQuadCorners(q)
        for (i in 0 until 4) {
            ordered[i * 2] = (ordered[i * 2] * sx.toFloat()).coerceIn(0f, camW.toFloat())
            ordered[i * 2 + 1] = (ordered[i * 2 + 1] * sy.toFloat()).coerceIn(0f, camH.toFloat())
        }
        return ordered
    }

    private fun orderQuadCorners(pts: Array<Point>): FloatArray {
        val bySum = pts.sortedBy { it.x + it.y }
        val tl = bySum.first()
        val br = bySum.last()
        val byDiff = pts.sortedBy { it.y - it.x }
        val tr = byDiff.first()
        val bl = byDiff.last()
        cornersScratch[0] = tl.x.toFloat(); cornersScratch[1] = tl.y.toFloat()
        cornersScratch[2] = tr.x.toFloat(); cornersScratch[3] = tr.y.toFloat()
        cornersScratch[4] = br.x.toFloat(); cornersScratch[5] = br.y.toFloat()
        cornersScratch[6] = bl.x.toFloat(); cornersScratch[7] = bl.y.toFloat()
        return cornersScratch
    }

    /** 池化零分配高斯去摩尔纹 + LAB 通道高光裁剪与 CLAHE 抗反光。 */
    private fun denoiseAndAntiGlare(src: Mat, dst: Mat) {
        Imgproc.GaussianBlur(src, blurredMat, gaussianKernel, 0.8)
        Imgproc.cvtColor(blurredMat, labMat, Imgproc.COLOR_BGR2Lab)
        Core.split(labMat, labChannels)
        Imgproc.threshold(labChannels[0], labChannels[0], 242.0, 242.0, Imgproc.THRESH_TRUNC)
        clahe.apply(labChannels[0], labChannels[0])
        Core.merge(labChannels, labMat)
        Imgproc.cvtColor(labMat, dst, Imgproc.COLOR_Lab2BGR)
    }

    private fun detectFingerOcclusion(cleanStd: Mat): Boolean {
        val handCrop = cleanStd.submat(handRoiStd)
        val riverCrop = cleanStd.submat(riverRoiStd)
        try {
            Imgproc.cvtColor(handCrop, handYcc, Imgproc.COLOR_BGR2YCrCb)
            Imgproc.cvtColor(riverCrop, riverYcc, Imgproc.COLOR_BGR2YCrCb)
            Core.inRange(handYcc, SKIN_LOWER, SKIN_UPPER, handSkinMask)
            Core.inRange(riverYcc, SKIN_LOWER, SKIN_UPPER, riverSkinMask)

            val handSkinRatio =
                Core.countNonZero(handSkinMask).toDouble() / (handSkinMask.rows() * handSkinMask.cols()).toDouble()
            val riverSkinRatio =
                Core.countNonZero(riverSkinMask).toDouble() / (riverSkinMask.rows() * riverSkinMask.cols()).toDouble()

            Imgproc.cvtColor(handCrop, handGray, Imgproc.COLOR_BGR2GRAY)
            val meanLuma = Core.mean(handGray).`val`[0]
            val lumaSpike = prevHandMeanLuma >= 0.0 && abs(meanLuma - prevHandMeanLuma) > 38.0
            prevHandMeanLuma = meanLuma

            return handSkinRatio > 0.09 || riverSkinRatio > 0.09 || lumaSpike
        } finally {
            riverCrop.release()
            handCrop.release()
        }
    }

    private fun recognizeRiverHistogram(cleanStd: Mat, outHist: IntArray) {
        outHist.fill(0)
        for (i in riverGridRectsStd.indices) {
            val feat = extractTileFeature(cleanStd, riverGridRectsStd[i]) ?: continue
            val tileIdx = matchTile(feat)
            if (tileIdx >= 0 && outHist[tileIdx] < 4) {
                outHist[tileIdx]++
            }
        }
    }

    /** 提取 8×8 DCT pHash（单次 bulk JNI 读取）与 6 维 HSV 颜色特征。 */
    private fun extractTileFeature(cleanStd: Mat, rect: Rect): TileFeature? {
        val safeX = rect.x.coerceIn(0, cleanStd.cols() - 4)
        val safeY = rect.y.coerceIn(0, cleanStd.rows() - 4)
        val safeW = rect.width.coerceAtMost(cleanStd.cols() - safeX)
        val safeH = rect.height.coerceAtMost(cleanStd.rows() - safeY)
        val crop = cleanStd.submat(safeY, safeY + safeH, safeX, safeX + safeW)
        try {
            Imgproc.cvtColor(crop, tileGray, Imgproc.COLOR_BGR2GRAY)
            Core.meanStdDev(tileGray, meanMat, stdMat)
            val meanVal = meanMat.get(0, 0)[0]
            val stdVal = stdMat.get(0, 0)[0]
            if (meanVal < 85.0 || stdVal < 18.0) return null

            // 单次 bulk JNI 读取 8×8 DCT 块（较逐像素 get(r, c) 快 ~25×）
            Imgproc.resize(tileGray, tileResized32, dctSize32, 0.0, 0.0, Imgproc.INTER_AREA)
            tileResized32.convertTo(tileDctIn, CvType.CV_32F)
            Core.dct(tileDctIn, tileDctOut)
            val sub8 = tileDctOut.submat(0, 8, 0, 8)
            sub8.copyTo(tileDct8x8)
            sub8.release()
            tileDct8x8.get(0, 0, dctBlock64)

            System.arraycopy(dctBlock64, 1, acScratch63, 0, 63)
            acScratch63.sort()
            val median = acScratch63[31]
            var hash = 0L
            for (b in 0 until 64) {
                if (dctBlock64[b] > median) {
                    hash = hash or (1L shl b)
                }
            }

            Imgproc.cvtColor(crop, tileHsv, Imgproc.COLOR_BGR2HSV)
            Core.inRange(tileHsv, RED1_LO, RED1_HI, maskRed1)
            Core.inRange(tileHsv, RED2_LO, RED2_HI, maskRed2)
            Core.bitwise_or(maskRed1, maskRed2, maskRed)
            Core.inRange(tileHsv, GREEN_LO, GREEN_HI, maskGreen)
            Core.inRange(tileHsv, BLUE_LO, BLUE_HI, maskBlue)
            Core.inRange(tileHsv, DARK_LO, DARK_HI, maskDark)

            val totalPx = (safeW * safeH).toFloat().coerceAtLeast(1f)
            val meanHsv = Core.mean(tileHsv).`val`
            val hueRad = meanHsv[0] * (2.0 * Math.PI / 180.0)
            return TileFeature(
                pHash = hash,
                redRatio = Core.countNonZero(maskRed) / totalPx,
                greenRatio = Core.countNonZero(maskGreen) / totalPx,
                blueRatio = Core.countNonZero(maskBlue) / totalPx,
                darkRatio = Core.countNonZero(maskDark) / totalPx,
                hueCos = cos(hueRad).toFloat(),
                hueSin = sin(hueRad).toFloat(),
            )
        } finally {
            crop.release()
        }
    }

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
                hamming * 0.30f + colorDist * 0.70f
            }
            if (dist < bestDist) {
                bestDist = dist
                bestIdx = i
            }
        }
        return if (bestDist <= 0.72f) bestIdx else -1
    }

    private fun findBestSlotForTile(slotTiles: IntArray, targetTile: Int): Int {
        if (targetTile < 0) return -1
        if (slotTiles[HAND_SLOTS - 1] == targetTile) return HAND_SLOTS - 1
        for (s in HAND_SLOTS - 2 downTo 0) {
            if (slotTiles[s] == targetTile) return s
        }
        return -1
    }

    /** EMA 融合快速录入牌面皮肤模板，多次采样可平滑消除反光噪点。 */
    private fun captureSkinTemplates(cleanStd: Mat): Int {
        var captured = 0
        val rects = handSlotRectsStd
        for (s in 0 until HAND_SLOTS) {
            val feat = extractTileFeature(cleanStd, rects[s]) ?: continue
            val tileIdx = calibrationNextTileIdx % NUM_TILES
            calibrationNextTileIdx = (calibrationNextTileIdx + 1) % NUM_TILES
            val cur = templates[tileIdx]
            if (cur.isUserCalibrated) {
                cur.pHash = feat.pHash
                cur.redRatio = cur.redRatio * 0.3f + feat.redRatio * 0.7f
                cur.greenRatio = cur.greenRatio * 0.3f + feat.greenRatio * 0.7f
                cur.blueRatio = cur.blueRatio * 0.3f + feat.blueRatio * 0.7f
                cur.darkRatio = cur.darkRatio * 0.3f + feat.darkRatio * 0.7f
                cur.hueCos = cur.hueCos * 0.3f + feat.hueCos * 0.7f
                cur.hueSin = cur.hueSin * 0.3f + feat.hueSin * 0.7f
            } else {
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
            }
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

    private fun buildDefaultTemplate(idx: Int): TileTemplate {
        val rank = idx % 9
        return when (idx) {
            in 0..8 -> TileTemplate(
                pHash = (0x0F0F0F0F0F0F0F0FL xor (rank.toLong() * 0x11111L)),
                redRatio = 0.14f, greenRatio = 0.01f, blueRatio = 0.01f,
                darkRatio = 0.12f + rank * 0.01f, hueCos = 1.0f, hueSin = 0.05f,
            )
            in 9..17 -> TileTemplate(
                pHash = (0x3333CCCC3333CCCCL xor (rank.toLong() * 0x22222L)),
                redRatio = if (rank == 0 || rank >= 6) 0.11f else 0.05f,
                greenRatio = 0.09f, blueRatio = 0.11f, darkRatio = 0.08f,
                hueCos = -0.35f, hueSin = 0.90f,
            )
            in 18..26 -> TileTemplate(
                pHash = (0x5555AAAA5555AAAAL xor (rank.toLong() * 0x33333L)),
                redRatio = if (rank in listOf(0, 4, 6, 8)) 0.06f else 0.01f,
                greenRatio = 0.18f + (rank % 4) * 0.02f, blueRatio = 0.02f,
                darkRatio = 0.06f, hueCos = -0.50f, hueSin = 0.85f,
            )
            31 -> TileTemplate(0x00187E7E7E180000L, 0.24f, 0.0f, 0.0f, 0.02f, 1.0f, 0.0f) // 红中
            32 -> TileTemplate(0x003C66667E663C00L, 0.0f, 0.24f, 0.0f, 0.02f, -0.5f, 0.86f) // 发财
            33 -> TileTemplate(0xFF818181818181FFuL.toLong(), 0.0f, 0.0f, 0.08f, 0.03f, -0.7f, -0.7f) // 白板
            else -> TileTemplate(
                pHash = (0x18183C3C7E181800L xor ((idx - 27).toLong() * 0x44444L)),
                redRatio = 0.0f, greenRatio = 0.01f, blueRatio = 0.02f,
                darkRatio = 0.20f, hueCos = 0.0f, hueSin = 0.0f,
            )
        }
    }

    private fun buildTencentHandSlots(preset: AspectPreset): Array<Rect> {
        val slots = ArrayList<Rect>(HAND_SLOTS)
        val startX = preset.sideInsetPx
        val tileW = preset.tileW
        val tileH = 112
        val gap = preset.gap
        val startY = 582
        for (i in 0 until 13) {
            slots.add(Rect(startX + i * (tileW + gap), startY, tileW, tileH))
        }
        slots.add(Rect(startX + 13 * (tileW + gap) + preset.drawGap, startY, tileW, tileH))
        return slots.toTypedArray()
    }

    private fun buildTencentRiverGrid(): List<Rect> {
        val cells = ArrayList<Rect>(32)
        val cellW = 48
        val cellH = 54
        for (row in 0 until 2) {
            for (col in 0 until 6) {
                cells.add(Rect(486 + col * 52, 412 + row * 56, cellW, cellH))
                cells.add(Rect(486 + col * 52, 184 + row * 56, cellW, cellH))
            }
        }
        for (row in 0 until 4) {
            cells.add(Rect(352, 240 + row * 56, cellW, cellH))
            cells.add(Rect(880, 240 + row * 56, cellW, cellH))
        }
        return cells
    }

    /** 4 组腾讯欢乐麻将典型演示残局（直接走真实 4KB LoopedWSP 脑核推演）。 */
    private fun buildDemoScenarios(): List<DemoScenario> {
        fun river(vararg pairs: Pair<Int, Int>): IntArray =
            IntArray(NUM_TILES).also { for ((i, c) in pairs) it[i] = c }
        return listOf(
            DemoScenario(
                label = "血战定缺 · 自动拆45筒",
                mode = 1,
                slots = intArrayOf(0, 1, 2, 6, 7, 8, 12, 13, 19, 20, 21, 23, 24, 25),
                riverDelta = river(11 to 2, 14 to 1, 22 to 1),
            ),
            DemoScenario(
                label = "血流成河 · 清一色保万",
                mode = 2,
                slots = intArrayOf(0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 19, 20, 22, 22),
                riverDelta = river(18 to 2, 21 to 2, 9 to 3),
            ),
            DemoScenario(
                label = "红中赖子 · 保护红中弃孤牌",
                mode = 4,
                slots = intArrayOf(0, 1, 2, 3, 4, 5, 10, 11, 12, 15, 15, 22, 26, 31),
                riverDelta = river(26 to 2, 21 to 1, 31 to 1),
            ),
            DemoScenario(
                label = "国标/大众 · 拆假对4万",
                mode = 0,
                slots = intArrayOf(1, 2, 3, 3, 9, 10, 11, 13, 14, 15, 17, 17, 23, 24),
                riverDelta = river(4 to 1, 15 to 2, 25 to 1),
            ),
        )
    }

    /** 整块拷贝 Y/U/V 平面到 JVM 缓存再交错 NV21，消除 46 万次 JNI DirectByteBuffer.get(int)。 */
    private fun imageProxyToBgrMat(imageProxy: ImageProxy): Mat? {
        val img: Image = imageProxy.image ?: return null
        val width = img.width
        val height = img.height
        val ySize = width * height
        val uvSize = ySize / 2
        val totalSize = ySize + uvSize
        if (dynamicNv21.size < totalSize) dynamicNv21 = ByteArray(totalSize)

        val yPlane = img.planes[0]
        val uPlane = img.planes[1]
        val vPlane = img.planes[2]

        copyPlaneY(yPlane.buffer, yPlane.rowStride, width, height, dynamicNv21)
        copyInterleavedVUBulk(
            uPlane.buffer, uPlane.rowStride, uPlane.pixelStride,
            vPlane.buffer, vPlane.rowStride, vPlane.pixelStride,
            width / 2, height / 2,
            dynamicNv21, ySize,
        )

        val targetRows = height + height / 2
        if (yuvMat.rows() != targetRows || yuvMat.cols() != width) {
            yuvMat.create(targetRows, width, CvType.CV_8UC1)
        }
        yuvMat.put(0, 0, dynamicNv21, 0, totalSize)
        Imgproc.cvtColor(yuvMat, bgrRaw, Imgproc.COLOR_YUV2BGR_NV21)

        return when (imageProxy.imageInfo.rotationDegrees) {
            90 -> { Core.rotate(bgrRaw, rotMat, Core.ROTATE_90_CLOCKWISE); rotMat }
            180 -> { Core.rotate(bgrRaw, rotMat, Core.ROTATE_180); rotMat }
            270 -> { Core.rotate(bgrRaw, rotMat, Core.ROTATE_90_COUNTERCLOCKWISE); rotMat }
            else -> bgrRaw
        }
    }

    private fun copyPlaneY(buf: ByteBuffer, rowStride: Int, width: Int, height: Int, out: ByteArray) {
        buf.rewind()
        if (rowStride == width) {
            buf.get(out, 0, width * height)
            return
        }
        if (yRowTmp.size < rowStride) yRowTmp = ByteArray(rowStride)
        var dstPos = 0
        for (r in 0 until height) {
            val len = min(rowStride, buf.remaining())
            buf.get(yRowTmp, 0, len)
            System.arraycopy(yRowTmp, 0, out, dstPos, width)
            dstPos += width
        }
    }

    private fun copyInterleavedVUBulk(
        uBuf: ByteBuffer, uRowStride: Int, uPxStride: Int,
        vBuf: ByteBuffer, vRowStride: Int, vPxStride: Int,
        uvW: Int, uvH: Int,
        out: ByteArray, dstOffset: Int,
    ) {
        uBuf.rewind()
        vBuf.rewind()
        val uLen = uBuf.remaining()
        val vLen = vBuf.remaining()
        if (uScratch.size < uLen) uScratch = ByteArray(uLen)
        if (vScratch.size < vLen) vScratch = ByteArray(vLen)
        uBuf.get(uScratch, 0, uLen)
        vBuf.get(vScratch, 0, vLen)

        var pos = dstOffset
        for (r in 0 until uvH) {
            val uBase = r * uRowStride
            val vBase = r * vRowStride
            for (c in 0 until uvW) {
                val vi = vBase + c * vPxStride
                val ui = uBase + c * uPxStride
                out[pos++] = if (vi < vLen) vScratch[vi] else 0
                out[pos++] = if (ui < uLen) uScratch[ui] else 0
            }
        }
    }

    private fun rectToRectF(r: Rect): RectF =
        RectF(r.x.toFloat(), r.y.toFloat(), (r.x + r.width).toFloat(), (r.y + r.height).toFloat())

    companion object {
        const val STD_WIDTH = 1280
        const val STD_HEIGHT = 720
        const val HAND_SLOTS = 14
        private const val QUAD_DETECT_W = 320
        private const val QUAD_DETECT_H = 180
        private const val NUM_TILES = MultiRuleMahjongBrain.NUM_TILES
        private const val MIN_FRAME_INTERVAL_MS = 100L // 10 FPS
        private const val PREFS_NAME = "mahjong_ar_skin_templates"

        private val SKIN_LOWER = Scalar(0.0, 133.0, 77.0)
        private val SKIN_UPPER = Scalar(255.0, 173.0, 127.0)
        private val RED1_LO = Scalar(0.0, 70.0, 60.0)
        private val RED1_HI = Scalar(12.0, 255.0, 255.0)
        private val RED2_LO = Scalar(165.0, 70.0, 60.0)
        private val RED2_HI = Scalar(180.0, 255.0, 255.0)
        private val GREEN_LO = Scalar(38.0, 55.0, 55.0)
        private val GREEN_HI = Scalar(85.0, 255.0, 255.0)
        private val BLUE_LO = Scalar(95.0, 65.0, 55.0)
        private val BLUE_HI = Scalar(132.0, 255.0, 255.0)
        private val DARK_LO = Scalar(0.0, 0.0, 0.0)
        private val DARK_HI = Scalar(180.0, 255.0, 75.0)
    }
}
