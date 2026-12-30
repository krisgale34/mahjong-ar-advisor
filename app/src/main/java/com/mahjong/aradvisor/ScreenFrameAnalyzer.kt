package com.mahjong.aradvisor

import android.content.Context
import android.content.SharedPreferences
import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 纯 Kotlin 同机无损截屏分析器（零 OpenCV、零透视畸变）。
 *
 * 流程：
 *  1. 竖屏非对局界面直接跳过，避免误识别；
 *  2. 降采样至宽 <= 960 的 RGB 工作缓冲执行 `detectHandBoxesFromRgb`（干净上下倒角带 + 整数 N 周期切缝）；
 *  3. 按全分辨率原图精确裁剪每张牌内框 [11%..89%] × [10%..90%]，区域均值缩放至 24×32 后白平衡分类；
 *  4. 连续 2 帧手牌一致防抖 + 每 3 帧扫描一次中央四家牌河增量，驱动 4KB 循环权重引擎推演；
 *  5. 自动判定是否轮到自己出牌（`count % 3 == 2` 或最右侧存在明显摸牌间隙）。
 */
class ScreenFrameAnalyzer(
    context: Context,
    private val brain: MultiRuleMahjongBrain,
) {
    enum class GestureMode(val label: String) {
        SWIPE_UP("上滑出牌"),
        DOUBLE_TAP("双击出牌"),
    }

    data class DetectedTile(
        val rectScreen: RectF,
        val tileIdx: Int,
        val confidence: Float,
        val descriptor: MahjongTileClassifier.TileDescriptor,
    )

    data class FrameSnapshot(
        val isLandscape: Boolean,
        val tiles: List<DetectedTile>,
        val recommendedSlot: Int,
        val recommendedRectScreen: RectF?,
        val advice: MultiRuleMahjongBrain.AdviceResult?,
        val isDiscardTurn: Boolean,
        val handSignature: String,
        val analysisMs: Float,
        val statusText: String,
        val calibratedCount: Int,
    )

    private val prefs: SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val classifier = MahjongTileClassifier(prefs)

    // 复用工作缓冲区，降低持续截屏时的 GC 压力
    private var segPixels = IntArray(0)
    private var segRgb = ByteArray(0)
    private val cropRgb24x32 = ByteArray(MahjongTileClassifier.DESC_W * MahjongTileClassifier.DESC_H * 3)
    private var cropRowBuf = IntArray(0)

    private var frameTick = 0L
    private var pendingHandHist: IntArray? = null
    private var pendingCount = 0
    private var committedHandHist: IntArray? = null
    private val committedRiverHist = IntArray(NUM_TILES)
    private val obsHandScratch = IntArray(NUM_TILES)
    private val obsRiverScratch = IntArray(NUM_TILES)
    private val riverDeltaScratch = IntArray(NUM_TILES)
    private val zeroRiver = IntArray(NUM_TILES)
    private var lastAdvice: MultiRuleMahjongBrain.AdviceResult? = null

    fun calibratedCount(): Int = classifier.calibratedCount()

    @Synchronized
    fun bindCalibration(tile: DetectedTile, trueTileIdx: Int) {
        classifier.bindUserTemplate(trueTileIdx, tile.descriptor)
        pendingHandHist = null
        pendingCount = 0
        committedHandHist = null
    }

    @Synchronized
    fun resetCalibration() {
        classifier.resetUserTemplates()
        pendingHandHist = null
        pendingCount = 0
        committedHandHist = null
    }

    @Synchronized
    fun resetRound() {
        brain.resetGame()
        pendingHandHist = null
        pendingCount = 0
        committedHandHist = null
        committedRiverHist.fill(0)
        lastAdvice = null
        frameTick = 0L
    }

    @Synchronized
    fun reevaluateCurrentRule(): MultiRuleMahjongBrain.AdviceResult? {
        val hand = committedHandHist ?: return lastAdvice
        val adv = brain.inferStep(hand, zeroRiver)
        lastAdvice = adv
        return adv
    }

    @Synchronized
    fun analyzeBitmap(inputBitmap: Bitmap, screenW: Int, screenH: Int): FrameSnapshot {
        val startNs = System.nanoTime()
        val working = if (inputBitmap.config == Bitmap.Config.HARDWARE) {
            inputBitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            inputBitmap
        }
        val ownWorking = working !== inputBitmap

        try {
            if (working == null || working.isRecycled || working.width < working.height) {
                return FrameSnapshot(
                    isLandscape = false,
                    tiles = emptyList(),
                    recommendedSlot = -1,
                    recommendedRectScreen = null,
                    advice = lastAdvice,
                    isDiscardTurn = false,
                    handSignature = "",
                    analysisMs = (System.nanoTime() - startNs) / 1_000_000f,
                    statusText = "等待横屏对局",
                    calibratedCount = calibratedCount(),
                )
            }

            frameTick++
            val srcW = working.width
            val srcH = working.height
            val segW = min(MAX_SEG_WIDTH, srcW)
            val segH = max(1, (segW.toLong() * srcH / srcW).toInt())

            val segBitmap = if (srcW == segW && srcH == segH) {
                working
            } else {
                Bitmap.createScaledBitmap(working, segW, segH, true)
            }
            val ownSeg = segBitmap !== working

            val handBoxesSeg: List<MahjongTileClassifier.TileBox>
            var handRowTopSeg = segH
            try {
                ensureSegBuffers(segW, segH)
                segBitmap.getPixels(segPixels, 0, segW, 0, 0, segW, segH)
                var pOut = 0
                val total = segW * segH
                for (i in 0 until total) {
                    val c = segPixels[i]
                    segRgb[pOut++] = ((c shr 16) and 0xFF).toByte()
                    segRgb[pOut++] = ((c shr 8) and 0xFF).toByte()
                    segRgb[pOut++] = (c and 0xFF).toByte()
                }
                handBoxesSeg = MahjongTileClassifier.detectHandBoxesFromRgb(
                    rgb = segRgb,
                    width = segW,
                    height = segH,
                    isBgr = false,
                    maxTiles = MAX_HAND_TILES,
                )
                for (b in handBoxesSeg) {
                    val top = b.y.toInt()
                    if (top < handRowTopSeg) handRowTopSeg = top
                }
            } finally {
                if (ownSeg && !segBitmap.isRecycled) segBitmap.recycle()
            }

            if (handBoxesSeg.isEmpty()) {
                return FrameSnapshot(
                    isLandscape = true,
                    tiles = emptyList(),
                    recommendedSlot = -1,
                    recommendedRectScreen = null,
                    advice = lastAdvice,
                    isDiscardTurn = false,
                    handSignature = "",
                    analysisMs = (System.nanoTime() - startNs) / 1_000_000f,
                    statusText = "扫描手牌中...",
                    calibratedCount = calibratedCount(),
                )
            }

            val sxFull = srcW.toFloat() / segW
            val syFull = srcH.toFloat() / segH
            val sxScr = screenW.toFloat() / segW
            val syScr = screenH.toFloat() / segH

            val detected = ArrayList<DetectedTile>(handBoxesSeg.size)
            obsHandScratch.fill(0)
            for (bs in handBoxesSeg) {
                val fullX = bs.x * sxFull
                val fullY = bs.y * syFull
                val fullW = bs.w * sxFull
                val fullH = bs.h * syFull
                if (!sampleTileInner24x32(working, fullX, fullY, fullW, fullH, cropRgb24x32)) continue
                val desc = classifier.extractDescriptor(cropRgb24x32, isBgr = false) ?: continue
                val match = classifier.classify(desc)
                if (match.tileIdx < 0) continue
                val rectScr = RectF(
                    bs.x * sxScr,
                    bs.y * syScr,
                    (bs.x + bs.w) * sxScr,
                    (bs.y + bs.h) * syScr,
                )
                detected.add(DetectedTile(rectScr, match.tileIdx, match.confidence, desc))
                obsHandScratch[match.tileIdx]++
            }

            val isDiscardTurn = isMyDiscardTurn(detected)
            val sig = buildSignature(detected)

            var advice = lastAdvice
            if (detected.size >= 4) {
                val pend = pendingHandHist
                if (pend != null && pend.contentEquals(obsHandScratch)) {
                    pendingCount++
                } else {
                    if (pend == null) pendingHandHist = obsHandScratch.copyOf()
                    else System.arraycopy(obsHandScratch, 0, pend, 0, NUM_TILES)
                    pendingCount = 1
                }

                if (pendingCount >= 2) {
                    val handChanged = committedHandHist == null || !committedHandHist!!.contentEquals(obsHandScratch)
                    val shouldScanRiver = handChanged || (frameTick % 3L == 0L)
                    riverDeltaScratch.fill(0)
                    var riverDeltaSum = 0
                    if (shouldScanRiver) {
                        val riverBoxesSeg = MahjongTileClassifier.detectRiverBoxesFromRgb(
                            rgb = segRgb,
                            width = segW,
                            height = segH,
                            handRowTopY = handRowTopSeg,
                            isBgr = false,
                        )
                        obsRiverScratch.fill(0)
                        for (rb in riverBoxesSeg) {
                            val rfx = rb.x * sxFull
                            val rfy = rb.y * syFull
                            val rfw = rb.w * sxFull
                            val rfh = rb.h * syFull
                            if (!sampleTileInner24x32(working, rfx, rfy, rfw, rfh, cropRgb24x32)) continue
                            val rDesc = classifier.extractDescriptor(cropRgb24x32, isBgr = false) ?: continue
                            val rMatch = classifier.classify(rDesc)
                            if (rMatch.tileIdx >= 0 && rMatch.confidence >= 0.42f && obsRiverScratch[rMatch.tileIdx] < 4) {
                                obsRiverScratch[rMatch.tileIdx]++
                            }
                        }
                        for (i in 0 until NUM_TILES) {
                            val d = (obsRiverScratch[i] - committedRiverHist[i]).coerceIn(0, 4)
                            riverDeltaScratch[i] = d
                            riverDeltaSum += d
                        }
                    }

                    if (handChanged || riverDeltaSum > 0) {
                        if (shouldScanRiver) {
                            for (i in 0 until NUM_TILES) {
                                committedRiverHist[i] = max(committedRiverHist[i], obsRiverScratch[i]).coerceAtMost(4)
                            }
                        }
                        if (committedHandHist == null) committedHandHist = obsHandScratch.copyOf()
                        else System.arraycopy(obsHandScratch, 0, committedHandHist!!, 0, NUM_TILES)
                        advice = brain.inferStep(obsHandScratch, riverDeltaScratch)
                        lastAdvice = advice
                    }
                }
            }

            var recSlot = -1
            var recRect: RectF? = null
            if (advice != null && detected.isNotEmpty()) {
                for (i in detected.size - 1 downTo 0) {
                    if (detected[i].tileIdx == advice.recommendedTile) {
                        recSlot = i
                        recRect = detected[i].rectScreen
                        break
                    }
                }
            }

            val status = when {
                detected.isEmpty() -> "未锁定有效手牌"
                isDiscardTurn && advice != null -> "轮到出牌 · 荐打${advice.tileName}"
                advice != null -> "锁定 ${detected.size} 张 · 荐${advice.tileName}"
                else -> "锁定 ${detected.size} 张 · 待稳定"
            }

            return FrameSnapshot(
                isLandscape = true,
                tiles = detected,
                recommendedSlot = recSlot,
                recommendedRectScreen = recRect,
                advice = advice,
                isDiscardTurn = isDiscardTurn,
                handSignature = sig,
                analysisMs = (System.nanoTime() - startNs) / 1_000_000f,
                statusText = status,
                calibratedCount = calibratedCount(),
            )
        } finally {
            if (ownWorking && working != null && !working.isRecycled) {
                working.recycle()
            }
        }
    }

    private fun ensureSegBuffers(w: Int, h: Int) {
        val needed = w * h
        if (segPixels.size != needed) segPixels = IntArray(needed)
        if (segRgb.size != needed * 3) segRgb = ByteArray(needed * 3)
    }

    private fun sampleTileInner24x32(
        src: Bitmap,
        boxX: Float,
        boxY: Float,
        boxW: Float,
        boxH: Float,
        outRgb: ByteArray,
    ): Boolean {
        val sw = src.width
        val sh = src.height
        val ix0 = (boxX + boxW * 0.11f).toInt().coerceIn(0, max(0, sw - 6))
        val iy0 = (boxY + boxH * 0.10f).toInt().coerceIn(0, max(0, sh - 6))
        val ix1 = (boxX + boxW * 0.89f).toInt().coerceIn(min(sw, ix0 + 6), sw)
        val iy1 = (boxY + boxH * 0.90f).toInt().coerceIn(min(sh, iy0 + 6), sh)
        val cw = ix1 - ix0
        val ch = iy1 - iy0
        if (cw < 4 || ch < 4) return false

        val need = cw * ch
        if (cropRowBuf.size < need) cropRowBuf = IntArray(need)
        src.getPixels(cropRowBuf, 0, cw, ix0, iy0, cw, ch)

        val dw = MahjongTileClassifier.DESC_W
        val dh = MahjongTileClassifier.DESC_H
        for (dy in 0 until dh) {
            val y0 = (dy * ch) / dh
            val y1 = max(y0 + 1, ((dy + 1) * ch) / dh).coerceAtMost(ch)
            for (dx in 0 until dw) {
                val x0 = (dx * cw) / dw
                val x1 = max(x0 + 1, ((dx + 1) * cw) / dw).coerceAtMost(cw)
                var rs = 0
                var gs = 0
                var bs = 0
                var cnt = 0
                for (yy in y0 until y1) {
                    val row = yy * cw
                    for (xx in x0 until x1) {
                        val c = cropRowBuf[row + xx]
                        rs += (c shr 16) and 0xFF
                        gs += (c shr 8) and 0xFF
                        bs += c and 0xFF
                        cnt++
                    }
                }
                val o = (dy * dw + dx) * 3
                val inv = if (cnt > 0) cnt else 1
                outRgb[o] = (rs / inv).toByte()
                outRgb[o + 1] = (gs / inv).toByte()
                outRgb[o + 2] = (bs / inv).toByte()
            }
        }
        return true
    }

    private fun isMyDiscardTurn(tiles: List<DetectedTile>): Boolean {
        if (tiles.size < 2) return false
        if (tiles.size % 3 == 2) return true
        if (tiles.size >= 5) {
            val widths = tiles.map { it.rectScreen.width() }.sorted()
            val medW = widths[widths.size / 2]
            val gap = tiles.last().rectScreen.left - tiles[tiles.size - 2].rectScreen.right
            if (gap >= medW * 0.16f) return true
        }
        return false
    }

    private fun buildSignature(tiles: List<DetectedTile>): String = buildString(tiles.size * 4) {
        for (i in tiles.indices) {
            if (i > 0) append(',')
            append(tiles[i].tileIdx)
        }
    }

    companion object {
        private const val PREFS_NAME = "mahjong_ar_skin_templates"
        private const val NUM_TILES = MultiRuleMahjongBrain.NUM_TILES
        private const val MAX_HAND_TILES = 14
        private const val MAX_SEG_WIDTH = 960
    }
}
