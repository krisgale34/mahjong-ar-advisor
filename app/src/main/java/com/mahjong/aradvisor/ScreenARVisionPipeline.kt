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
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * 生产级双机物理视觉管线（v1.2.0 实拍识别彻底重构版）：
 *  1. 彻底移除误报率极高的静态 YCrCb 肤色遮挡检测（不再把暖色麻将牌/木桌/金色罗盘误报为手指遮挡）；
 *     改为轻量帧间运动瞬态防抖（140×36 缩略图，静止 100ms 自动恢复）。
 *  2. 圆角 OLED 屏幕适配：基于亮屏掩码凸包极值投影提取四角，避免 approxPolyDP 失效；
 *     近景特写无外边框时自动平滑贴合全画面 [0..camW, 0..camH]。
 *  3. 动态手牌行 & 牌河自动分割：在 HSV 象牙白牌面掩码上自动聚合并切分黏连牌面，
 *     不再死锁固定像素槽位，适配微信欢乐麻将小程序/不同机型比例与拍摄距离。
 *  4. 接入抗偏色 34 张牌面真实分类器（MahjongTileClassifier），并输出每张已识别牌的
 *     `DetectedSlotOverlay` 供屏幕实时回显与「点哪张校哪张」1 秒精确校准。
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

    data class DetectedSlotOverlay(
        val rectStd: RectF,
        val tileIdx: Int,
        val confidence: Float,
        val descriptor: MahjongTileClassifier.TileDescriptor?,
    )

    data class FramePacket(
        val advice: MultiRuleMahjongBrain.AdviceResult?,
        val recommendedSlot: Int,
        val slotRectStd: RectF?,
        val handSlotsStd: Array<RectF>,
        val detectedSlots: List<DetectedSlotOverlay>,
        val cornerQuadCam: FloatArray,      // 8 floats: [TL, TR, BR, BL] in camera coords
        val invHomography: FloatArray,      // 9 floats: row-major 3×3 H_std_to_cam
        val camWidth: Int,
        val camHeight: Int,
        val isAutoLocked: Boolean,
        val isManualMode: Boolean,
        val isOccluded: Boolean,            // 仅在剧烈运动瞬态时为 true（100ms 自恢复）
        val fps: Float,
        val processTimeMs: Float,
        val handSlotCount: Int,
        val calibratedCount: Int,
        val aspectPreset: AspectPreset,
        val isDemoMode: Boolean,
        val demoLabel: String?,
        val statusMessage: String,
    )

    private data class DemoScenario(
        val label: String,
        val mode: Int,
        val slots: IntArray,
        val riverDelta: IntArray,
    )

    private val prefs: SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val classifier = MahjongTileClassifier(prefs)

    // 四角与模式控制
    @Volatile
    private var manualMode: Boolean = false
    @Volatile
    private var aspectPreset: AspectPreset = AspectPreset.RATIO_16_9
    @Volatile
    private var demoScenarioIdx: Int = -1
    private var demoInitializedIdx: Int = -2
    private var demoLastEvalMode: Int = -1

    private val manualCornersNorm = floatArrayOf(
        0.02f, 0.02f,
        0.98f, 0.02f,
        0.98f, 0.98f,
        0.02f, 0.98f,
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

    // 运动防抖 & 记牌状态
    private var hasPrevMotion: Boolean = false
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
    private var lastDetectedSlots: List<DetectedSlotOverlay> = emptyList()

    // 预设 14 槽位（仅作动态分割失败时的回退与手动微调青色引导线框）
    @Volatile
    private var handSlotRectsStd: Array<Rect> = buildTencentHandSlots(AspectPreset.RATIO_16_9)
    @Volatile
    private var handSlotsStdF: Array<RectF> = handSlotRectsStd.map { rectToRectF(it) }.toTypedArray()

    // 复用 OpenCV 算子与池化 Mat
    private val clahe = Imgproc.createCLAHE(1.8, Size(8.0, 8.0))
    private val gaussianKernel = Size(3.0, 3.0)
    private val blur5Kernel = Size(5.0, 5.0)
    private val morphKernel7 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0))
    private val morphHandClose = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 11.0))
    private val morphOpen3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
    private val morphRiverClose = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 7.0))
    private val smallQuadSize = Size(QUAD_DETECT_W.toDouble(), QUAD_DETECT_H.toDouble())
    private val handSegSmallSize = Size(HAND_SEG_W.toDouble(), HAND_SEG_H.toDouble())
    private val stdSize = Size(STD_WIDTH.toDouble(), STD_HEIGHT.toDouble())
    private val motionThumbSize = Size(MOTION_W.toDouble(), MOTION_H.toDouble())
    private val descSize = Size(MahjongTileClassifier.DESC_W.toDouble(), MahjongTileClassifier.DESC_H.toDouble())
    private val motionRoiStd = Rect(80, 420, 1120, 285)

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
    private val quadBright = Mat()
    private val quadHierarchy = Mat()
    private val quadContours = ArrayList<MatOfPoint>()
    private val hullIndices = MatOfInt()

    private val motionGray = Mat()
    private val currMotionThumb = Mat()
    private val prevMotionThumb = Mat()
    private val diffMotionThumb = Mat()

    private val handSegSmallMat = Mat(HAND_SEG_H, HAND_SEG_W, CvType.CV_8UC3)
    private val handSegSmallRgb = ByteArray(HAND_SEG_W * HAND_SEG_H * 3)
    private val riverHsv = Mat()
    private val riverMask = Mat()
    private val riverHierarchy = Mat()
    private val riverContours = ArrayList<MatOfPoint>()
    private val tileResized = Mat(MahjongTileClassifier.DESC_H, MahjongTileClassifier.DESC_W, CvType.CV_8UC3)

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
    private val rgbScratch24x32 = ByteArray(MahjongTileClassifier.DESC_W * MahjongTileClassifier.DESC_H * 3)
    private val zeroRiver = IntArray(NUM_TILES)
    private val demoScenarios = buildDemoScenarios()

    @Volatile
    private var released = false

    @Synchronized
    fun setManualMode(enabled: Boolean) {
        manualMode = enabled
    }

    fun isManualMode(): Boolean = manualMode

    @Synchronized
    fun resetCornersToDefault() {
        manualCornersNorm[0] = 0.02f; manualCornersNorm[1] = 0.02f
        manualCornersNorm[2] = 0.98f; manualCornersNorm[3] = 0.02f
        manualCornersNorm[4] = 0.98f; manualCornersNorm[5] = 0.98f
        manualCornersNorm[6] = 0.02f; manualCornersNorm[7] = 0.98f
        smoothedCornersCam = null
    }

    @Synchronized
    fun updateManualCorner(cornerIndex: Int, normX: Float, normY: Float) {
        if (cornerIndex !in 0..3) return
        manualMode = true
        manualCornersNorm[cornerIndex * 2] = normX.coerceIn(0.01f, 0.99f)
        manualCornersNorm[cornerIndex * 2 + 1] = normY.coerceIn(0.01f, 0.99f)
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
        if (lastSlotIdx in handSlotsStdF.indices && demoScenarioIdx >= 0) {
            lastSlotRect = handSlotsStdF[lastSlotIdx]
        }
        return aspectPreset
    }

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
        val overlays = ArrayList<DetectedSlotOverlay>(HAND_SLOTS)
        for (s in 0 until HAND_SLOTS) {
            val tile = sc.slots[s]
            slotTilesScratch[s] = tile
            obsHandScratch[tile]++
            overlays.add(DetectedSlotOverlay(handSlotsStdF[s], tile, 0.99f, null))
        }
        lastDetectedSlots = overlays
        committedHandHist = obsHandScratch.copyOf()
        val advice = brain.inferStep(obsHandScratch, sc.riverDelta)
        lastAdvice = advice
        val slot = findBestSlotForTile(slotTilesScratch, advice.recommendedTile, HAND_SLOTS)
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
        hasPrevMotion = false
        lastAdvice = null
        lastSlotIdx = -1
        lastSlotRect = null
        lastDetectedSlots = emptyList()
    }

    /** 点击画面任意一张已识别牌面后，将其实测特征绑定给指定真实牌面并持久化。 */
    @Synchronized
    fun bindTileSkinFromTap(overlay: DetectedSlotOverlay, trueTileIdx: Int): Boolean {
        val desc = overlay.descriptor ?: return false
        classifier.bindUserTemplate(trueTileIdx, desc)
        pendingHandHist = null
        pendingConsistencyCount = 0
        committedHandHist = null
        return true
    }

    @Synchronized
    fun resetSkinTemplates() {
        classifier.resetUserTemplates()
        pendingHandHist = null
        pendingConsistencyCount = 0
    }

    fun calibratedTemplateCount(): Int = classifier.calibratedCount()

    @Synchronized
    fun reevaluateCurrentHand(): MultiRuleMahjongBrain.AdviceResult? {
        val hand = committedHandHist ?: return null
        val advice = brain.inferStep(hand, zeroRiver)
        lastAdvice = advice
        if (demoScenarioIdx >= 0) {
            val sc = demoScenarios[demoScenarioIdx]
            val slot = findBestSlotForTile(sc.slots, advice.recommendedTile, HAND_SLOTS)
            lastSlotIdx = slot
            lastSlotRect = if (slot >= 0) handSlotsStdF[slot] else null
            demoLastEvalMode = brain.currentMode
        } else {
            val count = min(lastDetectedSlots.size, HAND_SLOTS)
            for (i in 0 until count) slotTilesScratch[i] = lastDetectedSlots[i].tileIdx
            val slot = findBestSlotForTile(slotTilesScratch, advice.recommendedTile, count)
            lastSlotIdx = slot
            lastSlotRect = if (slot in 0 until count) lastDetectedSlots[slot].rectStd else null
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

            // 1. 屏幕四角检测（圆角 OLED 凸包极值投影 + 近景全屏自动回退）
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
                        detectedSlots = lastDetectedSlots,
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
                        statusMessage = "演示模式 · ${sc.label}",
                    ),
                )
                return
            }

            // 2. 透视拉平至 1280×720 并做轻度去摩尔纹与对比度均衡
            Imgproc.warpPerspective(raw, warpedMat, hCamToStd, stdSize, Imgproc.INTER_LINEAR)
            denoiseAndAntiGlare(warpedMat, cleanMat)

            // 3. 轻量帧间运动瞬态防抖（替代静态肤色误报；静止 100ms 立即恢复）
            val isMoving = detectMotionTransient(cleanMat)
            var validSlots = lastDetectedSlots.size
            var statusMsg: String

            if (!isMoving) {
                // 4. 动态手牌行分割 + 回退固定槽位比对，取识别张数更多者
                val (dynDetected, detectedRowTopY) = detectDynamicHandTiles(cleanMat)
                val finalDetected = if (dynDetected.size >= 4) {
                    dynDetected
                } else {
                    val fixedDetected = detectFixedHandSlots(cleanMat)
                    if (fixedDetected.size > dynDetected.size) fixedDetected else dynDetected
                }

                lastDetectedSlots = finalDetected
                validSlots = finalDetected.size
                obsHandScratch.fill(0)
                for (i in finalDetected.indices) {
                    val tile = finalDetected[i].tileIdx
                    slotTilesScratch[i] = tile
                    obsHandScratch[tile]++
                }

                // 5. 连续 2 帧手牌一致防抖 + 动态牌河隔帧扫描
                if (validSlots >= 4) {
                    val pend = pendingHandHist
                    if (pend != null && pend.contentEquals(obsHandScratch)) {
                        pendingConsistencyCount++
                    } else {
                        if (pend == null) pendingHandHist = obsHandScratch.copyOf()
                        else System.arraycopy(obsHandScratch, 0, pend, 0, NUM_TILES)
                        pendingConsistencyCount = 1
                    }

                    if (pendingConsistencyCount >= 2) {
                        val handChanged = committedHandHist == null || !committedHandHist!!.contentEquals(obsHandScratch)
                        val shouldScanRiver = handChanged || (frameTick % 3L == 0L)
                        var deltaSum = 0
                        riverDeltaScratch.fill(0)
                        if (shouldScanRiver) {
                            detectDynamicRiverTiles(cleanMat, detectedRowTopY, obsRiverScratch)
                            for (i in 0 until NUM_TILES) {
                                val d = (obsRiverScratch[i] - committedRiverHist[i]).coerceIn(0, 4)
                                riverDeltaScratch[i] = d
                                deltaSum += d
                            }
                        }
                        if (handChanged || deltaSum > 0) {
                            if (shouldScanRiver) {
                                for (i in 0 until NUM_TILES) {
                                    committedRiverHist[i] = max(committedRiverHist[i], obsRiverScratch[i]).coerceAtMost(4)
                                }
                            }
                            if (committedHandHist == null) committedHandHist = obsHandScratch.copyOf()
                            else System.arraycopy(obsHandScratch, 0, committedHandHist!!, 0, NUM_TILES)
                            val advice = brain.inferStep(obsHandScratch, riverDeltaScratch)
                            lastAdvice = advice
                        }
                    }

                    // 每帧实时刷新推荐牌对应屏幕框，保证推荐框紧密跟随手牌
                    val adv = lastAdvice
                    if (adv != null) {
                        val chosenSlot = findBestSlotForTile(slotTilesScratch, adv.recommendedTile, validSlots)
                        lastSlotIdx = chosenSlot
                        lastSlotRect = if (chosenSlot in 0 until validSlots) finalDetected[chosenSlot].rectStd else null
                    }
                } else {
                    lastSlotIdx = -1
                    lastSlotRect = null
                }

                statusMsg = when {
                    validSlots >= 4 -> "已识别 $validSlots 张手牌（点击任意牌面标签可 1 秒校准）"
                    manualMode -> "手动微调中 · 请拖拽四角框住手牌区域"
                    lastAutoLockOk -> "已锁屏，正在搜寻象牙白麻将手牌行..."
                    else -> "近景全画面扫描中 · 请将手机 A 手牌完整入镜"
                }
            } else {
                statusMsg = "画面晃动 / 出牌动作中 · 防抖暂缓记牌"
            }

            val procMs = (System.nanoTime() - tStartNs) / 1_000_000f
            emaProcMs = if (emaProcMs == 0f) procMs else emaProcMs * 0.75f + procMs * 0.25f

            onResult(
                FramePacket(
                    advice = lastAdvice,
                    recommendedSlot = lastSlotIdx,
                    slotRectStd = lastSlotRect,
                    handSlotsStd = handSlotsStdF,
                    detectedSlots = lastDetectedSlots,
                    cornerQuadCam = cornersCam.copyOf(),
                    invHomography = invHOut.copyOf(),
                    camWidth = camW,
                    camHeight = camH,
                    isAutoLocked = lastAutoLockOk,
                    isManualMode = manualMode,
                    isOccluded = isMoving,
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

    @Synchronized
    fun release() {
        if (released) return
        released = true
        for (ch in labChannels) ch.release()
        labChannels.clear()
        for (c in quadContours) c.release()
        quadContours.clear()
        for (c in riverContours) c.release()
        riverContours.clear()
        listOf(
            yuvMat, bgrRaw, rotMat, warpedMat, blurredMat, labMat, cleanMat,
            quadSmallBgr, quadGray, quadBlur, quadBright, quadHierarchy, hullIndices,
            morphKernel7, morphHandClose, morphOpen3, morphRiverClose,
            motionGray, currMotionThumb, prevMotionThumb, diffMotionThumb,
            handSegSmallMat, riverHsv, riverMask, riverHierarchy, tileResized,
            srcPts, dstPts, hCamToStd, hStdToCam,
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
                val alpha = 0.32f
                for (i in 0 until 8) {
                    prev[i] = prev[i] * (1f - alpha) + detected[i] * alpha
                }
            }
            val s = smoothedCornersCam!!
            for (i in 0 until 4) {
                manualCornersNorm[i * 2] = (s[i * 2] / camW).coerceIn(0.0f, 1.0f)
                manualCornersNorm[i * 2 + 1] = (s[i * 2 + 1] / camH).coerceIn(0.0f, 1.0f)
            }
            return s
        }
        lastAutoLockOk = false
        val fallback = smoothedCornersCam
        if (fallback != null) return fallback
        // 近景特写未见暗边框时，默认全画面铺满避免裁切两侧手牌
        cornersScratch[0] = 0f; cornersScratch[1] = 0f
        cornersScratch[2] = camW.toFloat(); cornersScratch[3] = 0f
        cornersScratch[4] = camW.toFloat(); cornersScratch[5] = camH.toFloat()
        cornersScratch[6] = 0f; cornersScratch[7] = camH.toFloat()
        return cornersScratch
    }

    /**
     * 基于亮屏/黑边框双模式掩码 + 凸包极值投影提取手机 A 四角：
     *  - 亮桌面/木桌（外边框均值 >= 58）：提取深色手机边框轮廓并剔除贴边背景，四角向质心微收 1.5%；
     *  - 暗环境（外边框均值 < 58）：使用 Otsu 亮屏掩码（近景亮屏 > 72% 直接全画幅）。
     */
    private fun detectPhoneScreenQuad(bgr: Mat, camW: Int, camH: Int): FloatArray? {
        for (c in quadContours) c.release()
        quadContours.clear()

        Imgproc.resize(bgr, quadSmallBgr, smallQuadSize, 0.0, 0.0, Imgproc.INTER_AREA)
        Imgproc.cvtColor(quadSmallBgr, quadGray, Imgproc.COLOR_BGR2GRAY)
        Imgproc.GaussianBlur(quadGray, quadBlur, blur5Kernel, 0.0)

        val totalPx = (QUAD_DETECT_W * QUAD_DETECT_H).toDouble()

        // 统计外圈 4px 平均亮度以判断亮桌面/木桌 vs 暗环境
        var borderSum = 0.0
        var borderCnt = 0
        for (x in 0 until QUAD_DETECT_W step 2) {
            for (dy in 0 until 4) {
                borderSum += quadBlur.get(dy, x)[0]
                borderSum += quadBlur.get(QUAD_DETECT_H - 1 - dy, x)[0]
                borderCnt += 2
            }
        }
        for (y in 4 until QUAD_DETECT_H - 4 step 2) {
            for (dx in 0 until 4) {
                borderSum += quadBlur.get(y, dx)[0]
                borderSum += quadBlur.get(y, QUAD_DETECT_W - 1 - dx)[0]
                borderCnt += 2
            }
        }
        val borderMeanLuma = if (borderCnt > 0) borderSum / borderCnt else 0.0
        val brightDeskMode = borderMeanLuma >= 58.0

        if (brightDeskMode) {
            val bezelThresh = min(56.0, borderMeanLuma - 22.0)
            Imgproc.threshold(quadBlur, quadBright, bezelThresh, 255.0, Imgproc.THRESH_BINARY_INV)
            Imgproc.morphologyEx(quadBright, quadBright, Imgproc.MORPH_CLOSE, morphKernel7)
        } else {
            Imgproc.threshold(quadBlur, quadBright, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
            Imgproc.morphologyEx(quadBright, quadBright, Imgproc.MORPH_CLOSE, morphKernel7)
            val brightRatio = Core.countNonZero(quadBright).toDouble() / totalPx
            // 若亮屏占据画面 > 72%，多半为近景特写铺满镜头，直接返回全画幅避免切掉边牌
            if (brightRatio > 0.72) {
                cornersScratch[0] = 0f; cornersScratch[1] = 0f
                cornersScratch[2] = camW.toFloat(); cornersScratch[3] = 0f
                cornersScratch[4] = camW.toFloat(); cornersScratch[5] = camH.toFloat()
                cornersScratch[6] = 0f; cornersScratch[7] = camH.toFloat()
                return cornersScratch
            }
        }

        Imgproc.findContours(
            quadBright,
            quadContours,
            quadHierarchy,
            Imgproc.RETR_EXTERNAL,
            Imgproc.CHAIN_APPROX_SIMPLE,
        )

        val minArea = totalPx * 0.16
        val minEdge = min(QUAD_DETECT_W, QUAD_DETECT_H) * 0.22
        var bestArea = minArea
        var bestPts: FloatArray? = null

        for (c in quadContours) {
            val area = Imgproc.contourArea(c)
            if (area < bestArea) continue
            if (brightDeskMode) {
                val brRect = Imgproc.boundingRect(c)
                var bordersTouched = 0
                if (brRect.x <= 2) bordersTouched++
                if (brRect.y <= 2) bordersTouched++
                if (brRect.x + brRect.width >= QUAD_DETECT_W - 2) bordersTouched++
                if (brRect.y + brRect.height >= QUAD_DETECT_H - 2) bordersTouched++
                if (bordersTouched >= 3) continue
            }
            Imgproc.convexHull(c, hullIndices)
            val hullIdxArr = hullIndices.toArray()
            val cArr = c.toArray()
            if (hullIdxArr.size < 4 || cArr.isEmpty()) continue

            var tl = cArr[hullIdxArr[0]]; var tr = tl; var br = tl; var bl = tl
            var minSum = Double.MAX_VALUE; var maxSum = -Double.MAX_VALUE
            var minDiff = Double.MAX_VALUE; var maxDiff = -Double.MAX_VALUE
            for (hi in hullIdxArr) {
                val p = cArr[hi]
                val s = p.x + p.y
                val d = p.y - p.x
                if (s < minSum) { minSum = s; tl = p }
                if (s > maxSum) { maxSum = s; br = p }
                if (d < minDiff) { minDiff = d; tr = p }
                if (d > maxDiff) { maxDiff = d; bl = p }
            }

            // 校验四角边长与面积，排除退化三角形/长条
            val eTop = hypot(tr.x - tl.x, tr.y - tl.y)
            val eRight = hypot(br.x - tr.x, br.y - tr.y)
            val eBot = hypot(bl.x - br.x, bl.y - br.y)
            val eLeft = hypot(tl.x - bl.x, tl.y - bl.y)
            if (min(min(eTop, eRight), min(eBot, eLeft)) < minEdge) continue

            // 鞋带公式计算四边形面积
            val quadArea = 0.5 * abs(
                (tl.x * tr.y - tr.x * tl.y) +
                    (tr.x * br.y - br.x * tr.y) +
                    (br.x * bl.y - bl.x * br.y) +
                    (bl.x * tl.y - tl.x * bl.y),
            )
            if (quadArea < minArea) continue

            bestArea = area
            val sx = camW.toFloat() / QUAD_DETECT_W
            val sy = camH.toFloat() / QUAD_DETECT_H
            var x0 = tl.x.toFloat() * sx; var y0 = tl.y.toFloat() * sy
            var x1 = tr.x.toFloat() * sx; var y1 = tr.y.toFloat() * sy
            var x2 = br.x.toFloat() * sx; var y2 = br.y.toFloat() * sy
            var x3 = bl.x.toFloat() * sx; var y3 = bl.y.toFloat() * sy
            if (brightDeskMode) {
                val cx = (x0 + x1 + x2 + x3) * 0.25f
                val cy = (y0 + y1 + y2 + y3) * 0.25f
                val inset = 0.015f
                x0 += (cx - x0) * inset; y0 += (cy - y0) * inset
                x1 += (cx - x1) * inset; y1 += (cy - y1) * inset
                x2 += (cx - x2) * inset; y2 += (cy - y2) * inset
                x3 += (cx - x3) * inset; y3 += (cy - y3) * inset
            }
            bestPts = floatArrayOf(
                x0.coerceIn(0f, camW.toFloat()), y0.coerceIn(0f, camH.toFloat()),
                x1.coerceIn(0f, camW.toFloat()), y1.coerceIn(0f, camH.toFloat()),
                x2.coerceIn(0f, camW.toFloat()), y2.coerceIn(0f, camH.toFloat()),
                x3.coerceIn(0f, camW.toFloat()), y3.coerceIn(0f, camH.toFloat()),
            )
        }
        return bestPts
    }

    private fun denoiseAndAntiGlare(src: Mat, dst: Mat) {
        Imgproc.GaussianBlur(src, blurredMat, gaussianKernel, 0.7)
        Imgproc.cvtColor(blurredMat, labMat, Imgproc.COLOR_BGR2Lab)
        Core.split(labMat, labChannels)
        Imgproc.threshold(labChannels[0], labChannels[0], 246.0, 246.0, Imgproc.THRESH_TRUNC)
        clahe.apply(labChannels[0], labChannels[0])
        Core.merge(labChannels, labMat)
        Imgproc.cvtColor(labMat, dst, Imgproc.COLOR_Lab2BGR)
    }

    /**
     * 纯帧间运动瞬态检测（无任何肤色假设，彻底根除暖色麻将牌误报遮挡问题）：
     *  - 仅在手晃或挥手抓牌那一瞬间返回 true，静止 100ms 立即恢复识别。
     */
    private fun detectMotionTransient(cleanStd: Mat): Boolean {
        val crop = cleanStd.submat(motionRoiStd)
        try {
            Imgproc.cvtColor(crop, motionGray, Imgproc.COLOR_BGR2GRAY)
            Imgproc.resize(motionGray, currMotionThumb, motionThumbSize, 0.0, 0.0, Imgproc.INTER_AREA)
            val moving = if (hasPrevMotion &&
                prevMotionThumb.rows() == currMotionThumb.rows() &&
                prevMotionThumb.cols() == currMotionThumb.cols()
            ) {
                Core.absdiff(currMotionThumb, prevMotionThumb, diffMotionThumb)
                Imgproc.threshold(diffMotionThumb, diffMotionThumb, 32.0, 255.0, Imgproc.THRESH_BINARY)
                val ratio = Core.countNonZero(diffMotionThumb).toDouble() / (MOTION_W * MOTION_H).toDouble()
                ratio > 0.18
            } else {
                false
            }
            currMotionThumb.copyTo(prevMotionThumb)
            hasPrevMotion = true
            return moving
        } finally {
            crop.release()
        }
    }

    /**
     * 动态手牌行分割（自适应任意拍摄距离与腾讯欢乐麻将界面布局）：
     * 在 y ∈ [370, 714] 提取象牙白牌身连通域 -> 按水平行聚类 -> 按单牌宽高比切分黏连牌块。
     */
    private fun detectDynamicHandTiles(cleanStd: Mat): Pair<List<DetectedSlotOverlay>, Int> {
        Imgproc.resize(cleanStd, handSegSmallMat, handSegSmallSize, 0.0, 0.0, Imgproc.INTER_AREA)
        handSegSmallMat.get(0, 0, handSegSmallRgb)
        val boxesSmall = MahjongTileClassifier.detectHandBoxesFromRgb(
            rgb = handSegSmallRgb,
            width = HAND_SEG_W,
            height = HAND_SEG_H,
            isBgr = true,
            maxTiles = HAND_SLOTS,
        )
        if (boxesSmall.isEmpty()) return emptyList<DetectedSlotOverlay>() to 560

        val sx = STD_WIDTH.toFloat() / HAND_SEG_W
        val sy = STD_HEIGHT.toFloat() / HAND_SEG_H
        val results = ArrayList<DetectedSlotOverlay>(boxesSmall.size)
        var rowTopY = STD_HEIGHT
        for (bs in boxesSmall) {
            val b = MahjongTileClassifier.TileBox(bs.x * sx, bs.y * sy, bs.w * sx, bs.h * sy)
            val top = b.y.toInt()
            if (top < rowTopY) rowTopY = top
            val ov = classifyBox(cleanStd, b) ?: continue
            results.add(ov)
        }
        return results to rowTopY
    }

    /** 固定预设 14 槽位回退检测（用于暗色主题/自定义深色牌背兜底）。 */
    private fun detectFixedHandSlots(cleanStd: Mat): List<DetectedSlotOverlay> {
        val out = ArrayList<DetectedSlotOverlay>(HAND_SLOTS)
        val rects = handSlotRectsStd
        for (i in rects.indices) {
            val r = rects[i]
            val box = MahjongTileClassifier.TileBox(r.x.toFloat(), r.y.toFloat(), r.width.toFloat(), r.height.toFloat())
            val ov = classifyBox(cleanStd, box) ?: continue
            out.add(ov)
        }
        return out
    }

    /** 动态中央四家牌河采样（避免固定网格漏掉实际出牌）。 */
    private fun detectDynamicRiverTiles(cleanStd: Mat, handRowTopY: Int, outHist: IntArray) {
        outHist.fill(0)
        val rx0 = 250
        val rx1 = 1030
        val ry0 = 125
        val ry1 = (handRowTopY - 16).coerceIn(320, 540)
        if (ry1 - ry0 < 40) return
        val roi = cleanStd.submat(ry0, ry1, rx0, rx1)
        for (c in riverContours) c.release()
        riverContours.clear()
        try {
            Imgproc.cvtColor(roi, riverHsv, Imgproc.COLOR_BGR2HSV)
            Core.inRange(riverHsv, IVORY_LO, IVORY_HI, riverMask)
            Imgproc.morphologyEx(riverMask, riverMask, Imgproc.MORPH_CLOSE, morphRiverClose)
            Imgproc.morphologyEx(riverMask, riverMask, Imgproc.MORPH_OPEN, morphOpen3)
            Imgproc.findContours(riverMask, riverContours, riverHierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)

            val raw = ArrayList<MahjongTileClassifier.TileBox>(40)
            for (c in riverContours) {
                val r = Imgproc.boundingRect(c)
                if (r.height in 26..96 && r.width >= 20) {
                    raw.add(
                        MahjongTileClassifier.TileBox(
                            x = (r.x + rx0).toFloat(),
                            y = (r.y + ry0).toFloat(),
                            w = r.width.toFloat(),
                            h = r.height.toFloat(),
                        ),
                    )
                }
            }
            if (raw.isEmpty()) return
            val boxes = MahjongTileClassifier.subdivideTileRow(raw, 40)
            for (b in boxes) {
                val ov = classifyBox(cleanStd, b) ?: continue
                if (ov.confidence >= 0.40f && outHist[ov.tileIdx] < 4) {
                    outHist[ov.tileIdx]++
                }
            }
        } finally {
            roi.release()
        }
    }

    /** 裁剪单张牌内框 [11%..89%] × [10%..90%]，缩放至 24×32 并交由真实分类器识别。 */
    private fun classifyBox(cleanStd: Mat, box: MahjongTileClassifier.TileBox): DetectedSlotOverlay? {
        val ix0 = (box.x + box.w * 0.11f).toInt().coerceIn(0, cleanStd.cols() - 8)
        val iy0 = (box.y + box.h * 0.10f).toInt().coerceIn(0, cleanStd.rows() - 8)
        val ix1 = (box.x + box.w * 0.89f).toInt().coerceIn(ix0 + 6, cleanStd.cols())
        val iy1 = (box.y + box.h * 0.90f).toInt().coerceIn(iy0 + 6, cleanStd.rows())
        val crop = cleanStd.submat(iy0, iy1, ix0, ix1)
        try {
            Imgproc.resize(crop, tileResized, descSize, 0.0, 0.0, Imgproc.INTER_AREA)
            tileResized.get(0, 0, rgbScratch24x32)
            val desc = classifier.extractDescriptor(rgbScratch24x32, isBgr = true) ?: return null
            val res = classifier.classify(desc)
            if (res.tileIdx < 0) return null
            return DetectedSlotOverlay(
                rectStd = RectF(box.x, box.y, box.x + box.w, box.y + box.h),
                tileIdx = res.tileIdx,
                confidence = res.confidence,
                descriptor = desc,
            )
        } finally {
            crop.release()
        }
    }

    private fun findBestSlotForTile(slotTiles: IntArray, targetTile: Int, count: Int): Int {
        if (targetTile < 0 || count <= 0) return -1
        for (s in count - 1 downTo 0) {
            if (slotTiles[s] == targetTile) return s
        }
        return -1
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
        private const val HAND_SEG_W = 960
        private const val HAND_SEG_H = 540
        private const val MOTION_W = 140
        private const val MOTION_H = 36
        private const val NUM_TILES = MultiRuleMahjongBrain.NUM_TILES
        private const val MIN_FRAME_INTERVAL_MS = 100L
        private const val PREFS_NAME = "mahjong_ar_skin_templates"

        // 宽容象牙白/浅米黄牌面 HSV 阈值（抗暖冷色偏，同时排除绿/蓝桌布）
        private val IVORY_LO = Scalar(0.0, 0.0, 118.0)
        private val IVORY_HI = Scalar(180.0, 105.0, 255.0)
    }
}
