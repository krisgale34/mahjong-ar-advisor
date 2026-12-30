package com.mahjong.aradvisor

import android.content.SharedPreferences
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import java.util.ArrayDeque
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * 抗偏色、零占位符的 34 张腾讯欢乐麻将牌面分类器 & 纯 Kotlin 手牌缝隙分割器（v1.2.0）。
 *
 * 针对实拍《腾讯欢乐麻将》真实美术特征校准：
 *  1. 筒子（9..17）：真实配色为深绿 + 朱红 + 炭黑（几乎无蓝！），采用精确同心圆环模板。
 *  2. 条子（18..26）：包含一索孔雀、五/七/九条红芯、八条双层 M/W 折竹等真实造型。
 *  3. 万字（0..8）：繁体「萬」/ 简体「万」双变体，上黑下红分区门控。
 *  4. 字牌（27..33）：东南西北粗楷墨迹、红中、发财、白板（纯白 + 黑双线框双变体）。
 *  5. 内置 `detectHandBoxesFromRgb`：基于低饱和高亮象牙白掩码 + 主手牌行聚类 +
 *     **列 70 分位亮度谷值（seam valley）精准切缝**，可从 13 张无缝紧贴的手牌中逐张切出，
 *     并在 Android 运行时与 JVM 真实截图基准测试间 100% 共享同一套算法。
 */
class MahjongTileClassifier(
    private val prefs: SharedPreferences? = null,
    private val glyphRenderer: ((topGlyph: String, botGlyph: String?, topColor: Int, botColor: Int) -> ByteArray?)? = null,
) {
    data class TileBox(
        val x: Float,
        val y: Float,
        val w: Float,
        val h: Float,
    )

    data class TileDescriptor(
        val grid80: FloatArray,      // 8×10 zero-mean L2-normalized ink
        val topGrid32: FloatArray,   // 8×4 zero-mean L2-normalized top-half ink
        val zoneColor: FloatArray,   // 12 floats: [top(R,G,B,D), mid(R,G,B,D), bot(R,G,B,D)]
        val centerInkRatio: Float,
        val vertAnisotropy: Float,
        val pipCountNorm: Float,     // min(count, 10) / 10f
        val totalRed: Float,
        val totalGreen: Float,
        val totalBlue: Float,
        val totalDark: Float,
        val innerCoreInkRatio: Float = centerInkRatio,
        val midBandMinInk: Float = 0.25f,
    ) {
        fun serialize(): String = buildString(960) {
            appendArray(grid80); append('|')
            appendArray(topGrid32); append('|')
            appendArray(zoneColor); append('|')
            append(f4(centerInkRatio)).append(',')
            append(f4(vertAnisotropy)).append(',')
            append(f4(pipCountNorm)).append(',')
            append(f4(totalRed)).append(',')
            append(f4(totalGreen)).append(',')
            append(f4(totalBlue)).append(',')
            append(f4(totalDark)).append(',')
            append(f4(innerCoreInkRatio)).append(',')
            append(f4(midBandMinInk))
        }

        private fun StringBuilder.appendArray(arr: FloatArray) {
            for (i in arr.indices) {
                if (i > 0) append(',')
                append(f4(arr[i]))
            }
        }

        private fun f4(v: Float): String = ((v * 1000f).roundToInt() / 1000f).toString()

        companion object {
            fun deserialize(raw: String): TileDescriptor? = runCatching {
                val sections = raw.split('|')
                if (sections.size != 4) return null
                val g80 = sections[0].split(',').map { it.toFloat() }.toFloatArray()
                val t32 = sections[1].split(',').map { it.toFloat() }.toFloatArray()
                val zc = sections[2].split(',').map { it.toFloat() }.toFloatArray()
                val sc = sections[3].split(',').map { it.toFloat() }
                if (g80.size != 80 || t32.size != 32 || zc.size != 12 || sc.size < 7) return null
                val inner = if (sc.size >= 8) sc[7] else sc[0]
                val midGap = if (sc.size >= 9) sc[8] else 0.25f
                TileDescriptor(g80, t32, zc, sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], inner, midGap)
            }.getOrNull()
        }
    }

    data class MatchResult(
        val tileIdx: Int,
        val score: Float,
        val confidence: Float,
    )

    private val canonicalTemplates: Array<MutableList<TileDescriptor>> =
        Array(NUM_TILES) { ArrayList(3) }
    private val userTemplates: Array<TileDescriptor?> = arrayOfNulls(NUM_TILES)

    init {
        initCanonicalTemplates()
        loadUserTemplates()
    }

    fun calibratedCount(): Int = userTemplates.count { it != null }

    fun bindUserTemplate(tileIdx: Int, desc: TileDescriptor) {
        if (tileIdx !in 0 until NUM_TILES) return
        userTemplates[tileIdx] = desc
        prefs?.edit()?.putString("v2_tpl_$tileIdx", desc.serialize())?.apply()
    }

    fun resetUserTemplates() {
        val ed = prefs?.edit()
        for (i in 0 until NUM_TILES) {
            userTemplates[i] = null
            ed?.remove("v2_tpl_$i")
        }
        ed?.apply()
    }

    private fun loadUserTemplates() {
        val p = prefs ?: return
        for (i in 0 until NUM_TILES) {
            val raw = p.getString("v2_tpl_$i", null) ?: continue
            TileDescriptor.deserialize(raw)?.let { userTemplates[i] = it }
        }
    }

    /**
     * 对内框 `24×32` RGB/BGR 提取局部白平衡归一化特征描述符。
     * 若为深色桌面或高饱和绿/蓝/红桌布则返回 null。
     */
    fun extractDescriptor(bytes: ByteArray, isBgr: Boolean = false): TileDescriptor? {
        if (bytes.size < DESC_W * DESC_H * 3) return null

        val rs = IntArray(PIXELS)
        val gs = IntArray(PIXELS)
        val bs = IntArray(PIXELS)

        for (p in 0 until PIXELS) {
            val o = p * 3
            val c0 = bytes[o].toInt() and 0xFF
            val c1 = bytes[o + 1].toInt() and 0xFF
            val c2 = bytes[o + 2].toInt() and 0xFF
            rs[p] = if (isBgr) c2 else c0
            gs[p] = c1
            bs[p] = if (isBgr) c0 else c2
        }

        val sortedR = rs.copyOf().also { it.sort() }
        val sortedG = gs.copyOf().also { it.sort() }
        val sortedB = bs.copyOf().also { it.sort() }
        val qIdx = (PIXELS * 3) / 4
        val bgR = sortedR[qIdx]
        val bgG = sortedG[qIdx]
        val bgB = sortedB[qIdx]
        val bgLuma = (bgR * 30 + bgG * 59 + bgB * 11) / 100
        val bgMin = min(bgR, min(bgG, bgB))
        val bgMax = max(bgR, max(bgG, bgB))

        // 过滤深色底或高饱和绿/青/蓝/大红桌布背景（保留冷光/暖光色偏下的象牙白牌面）
        if (bgLuma < 80) return null
        if ((bgG > bgR + 28 || bgB > bgR + 28) && ((bgMax - bgMin) > 62 || bgMin < 130)) return null
        if (bgR > bgG + 55 && bgR > bgB + 55) return null

        val gainR = 240f / max(bgR, 40)
        val gainG = 240f / max(bgG, 40)
        val gainB = 240f / max(bgB, 40)

        val ink = FloatArray(PIXELS)
        val darkInk = FloatArray(PIXELS)
        val darkRowSum = FloatArray(17)
        val zoneColor = FloatArray(12)
        val zonePixels = floatArrayOf(11f * DESC_W, 10f * DESC_W, 11f * DESC_W)
        var centerInkSum = 0f
        var centerCount = 0
        var innerCoreSum = 0f
        var innerCoreCount = 0
        var totRed = 0f; var totGreen = 0f; var totBlue = 0f; var totDark = 0f

        var bx0 = DESC_W; var by0 = DESC_H; var bx1 = -1; var by1 = -1
        var minMidRowInk = 1f

        for (y in 0 until DESC_H) {
            val z = when {
                y <= 10 -> 0
                y <= 20 -> 1
                else -> 2
            }
            val zBase = z * 4
            var rowInkSum = 0f
            for (x in 0 until DESC_W) {
                val p = y * DESC_W + x
                val r = (rs[p] * gainR).coerceIn(0f, 255f)
                val g = (gs[p] * gainG).coerceIn(0f, 255f)
                val b = (bs[p] * gainB).coerceIn(0f, 255f)
                val cMin = min(r, min(g, b))
                val cMax = max(r, max(g, b))
                val luma = (r * 0.30f + g * 0.59f + b * 0.11f)
                val w = max(
                    ((228f - cMin) / 140f).coerceIn(0f, 1f),
                    ((224f - luma) / 120f).coerceIn(0f, 1f),
                )
                // 忽略右上角腾讯麻将蓝色「赖」小角标，避免干扰红中/白板/万字特征
                val isLaiCorner = (x >= 14 && y <= 10 && b > r + 24f && g > r + 8f)
                val effW = if (isLaiCorner) 0f else w
                ink[p] = effW
                rowInkSum += effW

                if (effW > 0.30f) {
                    if (x < bx0) bx0 = x
                    if (x > bx1) bx1 = x
                    if (y < by0) by0 = y
                    if (y > by1) by1 = y
                }
                if (x in 6..17 && y in 8..23) {
                    centerInkSum += effW
                    centerCount++
                }
                // 白板纯空心检测区：避开腾讯双线黑框与右上蓝「赖」角标
                if (x in 8..15 && y in 11..20) {
                    innerCoreSum += effW
                    innerCoreCount++
                }

                if (!isLaiCorner) {
                    val isRed = (r - max(g, b) > 32f && r > 90f)
                    val isGreen = (g - r > 18f && g - b > 6f && g > 65f)
                    val isBlue = (b - r > 28f && b > g + 16f && b > 75f)
                    val isDark = (!isRed && !isGreen && !isBlue && effW > 0.38f && (cMax - cMin) < 42f)

                    if (isRed) { zoneColor[zBase + 0] += 1f; totRed += 1f }
                    if (isGreen) { zoneColor[zBase + 1] += 1f; totGreen += 1f }
                    if (isBlue) { zoneColor[zBase + 2] += 1f; totBlue += 1f }
                    if (isDark) { zoneColor[zBase + 3] += 1f; totDark += 1f }
                    // 仅记录上半区非红色墨迹（万字顶部黑字数字专用裁剪，隔离下方红色「萬」）
                    if (!isRed && y <= 16 && effW > 0.25f) {
                        darkInk[p] = effW
                        darkRowSum[y] += effW
                    }
                }
            }
            if (y in 13..18) {
                val rAvg = rowInkSum / DESC_W.toFloat()
                if (rAvg < minMidRowInk) minMidRowInk = rAvg
            }
        }

        for (z in 0 until 3) {
            val inv = 1f / zonePixels[z]
            for (c in 0 until 4) zoneColor[z * 4 + c] *= inv
        }
        val invAll = 1f / PIXELS.toFloat()
        totRed *= invAll; totGreen *= invAll; totBlue *= invAll; totDark *= invAll

        var gradX = 0f
        var gradY = 0f
        for (y in 0 until DESC_H - 1) {
            val row = y * DESC_W
            for (x in 0 until DESC_W - 1) {
                val cur = ink[row + x]
                gradX += abs(ink[row + x + 1] - cur)
                gradY += abs(ink[row + DESC_W + x] - cur)
            }
        }
        val vertAniso = gradX / (gradX + gradY + 1e-4f)
        val pipCount = countConnectedComponents(ink, 0.44f, 4)

        val x0: Int; val y0: Int; val x1: Int; val y1: Int
        if (bx1 >= bx0 && by1 >= by0 && (bx1 - bx0) >= 3 && (by1 - by0) >= 3) {
            x0 = max(0, bx0 - 1); y0 = max(0, by0 - 1)
            x1 = min(DESC_W - 1, bx1 + 1); y1 = min(DESC_H - 1, by1 + 1)
        } else {
            x0 = 0; y0 = 0; x1 = DESC_W - 1; y1 = DESC_H - 1
        }
        val grid80 = resampleNormalize(ink, x0, y0, x1, y1, 8, 10)
        // 万字上部数字紧致裁剪：提取 y in 0..16 中首个非空连续黑字行段，彻底避开下方「萬」边缘与空白行
        var dy0 = -1; var dy1 = -1
        var dx0 = DESC_W; var dx1 = -1
        var blankRun = 0
        for (yy in 0..16) {
            if (darkRowSum[yy] >= 0.45f) {
                if (dy0 < 0) dy0 = yy
                dy1 = yy
                blankRun = 0
            } else if (dy0 >= 0) {
                blankRun++
                if (blankRun >= 2) break
            }
        }
        if (dy0 >= 0 && dy1 >= dy0) {
            for (yy in dy0..dy1) {
                val row = yy * DESC_W
                for (xx in 0 until DESC_W) {
                    if (darkInk[row + xx] > 0.25f) {
                        if (xx < dx0) dx0 = xx
                        if (xx > dx1) dx1 = xx
                    }
                }
            }
        }
        val topGrid32 = if (dy0 >= 0 && dx1 >= dx0 && (dx1 - dx0) >= 3 && (dy1 - dy0) >= 1 && totRed > 0.03f && totGreen < 0.04f) {
            resampleNormalize(darkInk, max(0, dx0), dy0, min(DESC_W - 1, dx1), dy1, 8, 4)
        } else {
            resampleNormalize(ink, x0, y0, x1, min(DESC_H - 1, max(y0 + 6, (y0 + y1) / 2)), 8, 4)
        }

        return TileDescriptor(
            grid80 = grid80,
            topGrid32 = topGrid32,
            zoneColor = zoneColor,
            centerInkRatio = if (centerCount > 0) centerInkSum / centerCount else 0f,
            vertAnisotropy = vertAniso,
            pipCountNorm = min(pipCount, 10) / 10f,
            totalRed = totRed,
            totalGreen = totGreen,
            totalBlue = totBlue,
            totalDark = totDark,
            innerCoreInkRatio = if (innerCoreCount > 0) innerCoreSum / innerCoreCount else 0f,
            midBandMinInk = minMidRowInk,
        )
    }

    /** 结构门控 + 空间 ZNCC + 分区色度混合分类（针对腾讯真实深绿/红/黑配色校准）。 */
    fun classify(desc: TileDescriptor): MatchResult {
        // 腾讯白板：纯白或黑双线空心框内部核心区（8..15 × 11..20）几乎无墨迹
        if (userTemplates[33] == null &&
            desc.innerCoreInkRatio < 0.048f &&
            desc.totalRed < 0.025f &&
            desc.totalGreen < 0.028f
        ) {
            return MatchResult(tileIdx = 33, score = 0.96f, confidence = 0.96f)
        }

        val topRed = desc.zoneColor[0]; val topDark = desc.zoneColor[3]
        val midRed = desc.zoneColor[4]; val botRed = desc.zoneColor[8]
        val midDark = desc.zoneColor[7]; val botDark = desc.zoneColor[11]

        var bestIdx = -1
        var bestScore = -10f
        var secondScore = -10f

        for (i in 0 until NUM_TILES) {
            val userTpl = userTemplates[i]
            var tileScore = -10f
            if (userTpl != null) {
                tileScore = scorePair(desc, userTpl, i, topRed, topDark, midRed, botRed, midDark, botDark) + 0.22f
            }
            val variants = canonicalTemplates[i]
            for (v in variants.indices) {
                val s = scorePair(desc, variants[v], i, topRed, topDark, midRed, botRed, midDark, botDark)
                if (s > tileScore) tileScore = s
            }
            if (tileScore > bestScore) {
                secondScore = bestScore
                bestScore = tileScore
                bestIdx = i
            } else if (tileScore > secondScore) {
                secondScore = tileScore
            }
        }

        if (bestIdx < 0 || bestScore < 0.16f) {
            return MatchResult(tileIdx = -1, score = bestScore, confidence = 0f)
        }
        val margin = (bestScore - secondScore).coerceIn(0f, 0.4f)
        val conf = ((bestScore * 0.65f) + margin * 0.9f).coerceIn(0.05f, 0.99f)
        return MatchResult(tileIdx = bestIdx, score = bestScore, confidence = conf)
    }

    private fun scorePair(
        d: TileDescriptor,
        t: TileDescriptor,
        tileIdx: Int,
        topRed: Float,
        topDark: Float,
        midRed: Float,
        botRed: Float,
        midDark: Float,
        botDark: Float,
    ): Float {
        val zncc = dot(d.grid80, t.grid80)
        val topZncc = dot(d.topGrid32, t.topGrid32)
        var colorL1 = 0f
        for (k in 0 until 12) colorL1 += abs(d.zoneColor[k] - t.zoneColor[k])
        val colorSim = (1f - colorL1 * 0.72f).coerceIn(-1f, 1f)
        val anisoSim = 1f - abs(d.vertAnisotropy - t.vertAnisotropy) * 2.2f
        val pipSim = 1f - abs(d.pipCountNorm - t.pipCountNorm) * 1.15f

        val isWan = tileIdx in 0..8
        val isTong = tileIdx in 9..17
        val isTiao = tileIdx in 18..26
        val isWind = tileIdx in 27..30
        val isZhong = tileIdx == 31
        val isFa = tileIdx == 32
        val isBai = tileIdx == 33

        var structBonus = 0f
        when {
            isWan -> {
                // 万字特征：下段红「萬/万」，上段偏黑数字，几乎无绿
                if (botRed > 0.038f && (topDark + midDark * 0.3f) > topRed && d.totalGreen < 0.045f) {
                    structBonus += 0.28f
                } else if (d.totalGreen > 0.06f || botRed < 0.015f) {
                    structBonus -= 0.28f
                }
            }
            isZhong -> {
                // 红中特征：全红且几乎无黑/绿
                if (d.totalRed > 0.055f && topRed > 0.02f && midRed > 0.04f && d.totalDark < 0.05f && d.totalGreen < 0.04f) {
                    structBonus += 0.34f
                } else {
                    structBonus -= 0.30f
                }
            }
            isFa -> {
                // 发财特征：绿色书法单连通块、无中间水平白断层（排除双圆上下分开的二筒）、几乎无红
                if (d.totalGreen > 0.08f && d.totalRed < 0.025f && d.pipCountNorm <= 0.15f && d.vertAnisotropy < 0.54f && d.midBandMinInk >= 0.08f) {
                    structBonus += 0.28f
                } else if (d.totalRed > 0.04f || d.totalGreen < 0.025f || d.midBandMinInk < 0.06f || d.pipCountNorm >= 0.25f) {
                    structBonus -= 0.30f
                }
            }
            isWind -> {
                // 东南西北：三段纯黑墨迹，几乎无红无绿
                if (d.totalDark > 0.08f && (topDark + midDark + botDark) > 0.22f && d.totalRed < 0.025f && d.totalGreen < 0.035f) {
                    structBonus += 0.30f
                } else {
                    structBonus -= 0.28f
                }
            }
            isBai -> {
                if (d.innerCoreInkRatio < 0.055f && d.totalRed < 0.025f && d.totalGreen < 0.028f) {
                    structBonus += 0.32f
                } else {
                    structBonus -= 0.34f
                }
            }
            isTiao -> {
                val rank = tileIdx - 17 // 1..9
                // 条子特征：绿竹为主、竖向梯度占比偏高（>0.54）
                if (d.totalGreen > 0.045f && d.vertAnisotropy >= 0.54f) structBonus += 0.16f
                if (d.totalDark > 0.12f && d.totalGreen < 0.02f) structBonus -= 0.25f
                if (topDark > 0.06f && botRed > 0.06f && d.totalGreen < 0.03f) structBonus -= 0.25f
                if (rank == 1) {
                    if (d.totalRed < 0.010f && d.vertAnisotropy > 0.58f) structBonus -= 0.26f
                } else if (rank in intArrayOf(2, 3, 4, 6, 8)) {
                    if (d.totalRed > 0.040f) structBonus -= 0.35f
                    if (d.totalRed < 0.015f) structBonus += 0.06f
                } else {
                    // 5/7/9 条含红竹特征
                    if (d.totalRed < 0.020f) structBonus -= 0.28f
                    else {
                        if (rank == 5 && midRed > topRed + 0.02f && botRed < 0.05f) structBonus += 0.10f
                        if (rank == 7 && topRed > botRed + 0.02f && botRed < 0.04f) structBonus += 0.10f
                        if (rank == 9 && topRed > 0.02f && midRed > 0.03f && botRed > 0.02f) structBonus += 0.12f
                    }
                }
            }
            isTong -> {
                val rank = tileIdx - 8 // 1..9
                // 腾讯真实筒子：深绿/炭黑/朱红圆形，各向异性接近各向同性（<=0.55）
                if (d.vertAnisotropy <= 0.545f) structBonus += 0.14f
                if (d.totalDark > 0.12f && d.totalRed < 0.02f && d.totalGreen < 0.02f) structBonus -= 0.25f
                if (topDark > 0.06f && botRed > 0.06f && d.totalGreen < 0.025f && midRed < 0.025f) structBonus -= 0.22f
                if (rank in intArrayOf(2, 4, 8)) {
                    if (d.totalRed > 0.040f) structBonus -= 0.35f
                    if (d.totalRed < 0.015f) structBonus += 0.06f
                } else {
                    // 1/3/5/6/7/9 筒含红圈
                    if (d.totalRed < 0.020f) structBonus -= 0.28f
                    else {
                        if (rank == 5 && midRed > 0.08f && botRed < 0.18f && topRed < 0.05f) structBonus += 0.12f
                        if ((rank == 6 || rank == 7) && botRed >= 0.22f && topRed < 0.06f) structBonus += 0.12f
                        if (rank == 9 && midRed >= 0.12f && (topRed >= 0.04f || topDark >= 0.08f)) structBonus += 0.12f
                    }
                }
            }
        }

        return when {
            isWan -> topZncc * 0.54f + zncc * 0.18f + colorSim * 0.18f + anisoSim * 0.05f + pipSim * 0.05f + structBonus
            isWind || isZhong || isFa -> zncc * 0.68f + topZncc * 0.12f + colorSim * 0.14f + anisoSim * 0.06f + structBonus
            else -> zncc * 0.44f + topZncc * 0.10f + colorSim * 0.30f + anisoSim * 0.12f + pipSim * 0.04f + structBonus
        }
    }

    private fun countConnectedComponents(ink: FloatArray, thresh: Float, minPixels: Int): Int {
        val visited = BooleanArray(PIXELS)
        val queue = ArrayDeque<Int>(32)
        var components = 0
        for (start in 0 until PIXELS) {
            if (visited[start] || ink[start] < thresh) continue
            visited[start] = true
            queue.clear()
            queue.add(start)
            var size = 0
            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                size++
                val x = cur % DESC_W
                val y = cur / DESC_W
                if (x > 0 && !visited[cur - 1] && ink[cur - 1] >= thresh) { visited[cur - 1] = true; queue.add(cur - 1) }
                if (x + 1 < DESC_W && !visited[cur + 1] && ink[cur + 1] >= thresh) { visited[cur + 1] = true; queue.add(cur + 1) }
                if (y > 0 && !visited[cur - DESC_W] && ink[cur - DESC_W] >= thresh) { visited[cur - DESC_W] = true; queue.add(cur - DESC_W) }
                if (y + 1 < DESC_H && !visited[cur + DESC_W] && ink[cur + DESC_W] >= thresh) { visited[cur + DESC_W] = true; queue.add(cur + DESC_W) }
            }
            if (size >= minPixels) components++
        }
        return components
    }

    private fun resampleNormalize(
        ink: FloatArray,
        x0: Int,
        y0: Int,
        x1: Int,
        y1: Int,
        gw: Int,
        gh: Int,
    ): FloatArray {
        val out = FloatArray(gw * gh)
        val spanW = max(1, x1 - x0 + 1).toFloat()
        val spanH = max(1, y1 - y0 + 1).toFloat()
        var mean = 0f
        for (gy in 0 until gh) {
            val sy0 = (y0 + (gy * spanH) / gh).toInt().coerceIn(0, DESC_H - 1)
            val sy1 = (y0 + ((gy + 1) * spanH) / gh).toInt().coerceIn(sy0, DESC_H - 1)
            for (gx in 0 until gw) {
                val sx0 = (x0 + (gx * spanW) / gw).toInt().coerceIn(0, DESC_W - 1)
                val sx1 = (x0 + ((gx + 1) * spanW) / gw).toInt().coerceIn(sx0, DESC_W - 1)
                var sum = 0f
                var cnt = 0
                for (yy in sy0..sy1) {
                    val row = yy * DESC_W
                    for (xx in sx0..sx1) {
                        sum += ink[row + xx]
                        cnt++
                    }
                }
                val v = if (cnt > 0) sum / cnt else 0f
                out[gy * gw + gx] = v
                mean += v
            }
        }
        mean /= out.size.toFloat()
        var normSq = 0f
        for (i in out.indices) {
            val d = out[i] - mean
            out[i] = d
            normSq += d * d
        }
        val norm = sqrt(normSq)
        if (norm > 1e-4f) {
            val inv = 1f / norm
            for (i in out.indices) out[i] *= inv
        }
        return out
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += a[i] * b[i]
        return s
    }

    // ==================== 模板构建（注入式字体渲染器 / Android Canvas / JVM 点阵回退） ====================

    private fun initCanonicalTemplates() {
        val numerals = arrayOf("一", "二", "三", "四", "五", "六", "七", "八", "九")
        for (r in 0 until 9) {
            addRenderedCharTemplate(r, numerals[r], "萬", COL_INK, COL_RED)
            addRenderedCharTemplate(r, numerals[r], "万", COL_INK, COL_RED)
        }
        // 腾讯欢乐麻将 5 万常写作繁体大写「伍萬」
        addRenderedCharTemplate(4, "伍", "萬", COL_INK, COL_RED)
        addRenderedCharTemplate(4, "伍", "万", COL_INK, COL_RED)
        for (r in 1..9) {
            extractDescriptor(renderTongTile(r), isBgr = false)?.let { canonicalTemplates[8 + r].add(it) }
        }
        // 腾讯 9 筒真实配色：上黑下绿中红
        run {
            val buf = makeCanvasRgb()
            val cols = intArrayOf(COL_INK, COL_RED, COL_DGREEN)
            for ((ri, ry) in intArrayOf(6, 16, 26).withIndex()) {
                for (cx in intArrayOf(5, 12, 19)) {
                    drawConcentricRing(buf, cx.toFloat(), ry.toFloat(), 2.7f, cols[ri])
                }
            }
            extractDescriptor(buf, isBgr = false)?.let { canonicalTemplates[17].add(it) }
        }
        for (r in 1..9) {
            extractDescriptor(renderTiaoTile(r), isBgr = false)?.let { canonicalTemplates[17 + r].add(it) }
        }
        addSingleCharTemplate(27, "東", COL_INK)
        addSingleCharTemplate(27, "东", COL_INK)
        addSingleCharTemplate(28, "南", COL_INK)
        addSingleCharTemplate(29, "西", COL_INK)
        addSingleCharTemplate(30, "北", COL_INK)
        addSingleCharTemplate(31, "中", COL_RED)
        addSingleCharTemplate(32, "發", COL_GREEN)
        addSingleCharTemplate(32, "发", COL_GREEN)
        // 白板：纯白 + 腾讯真实黑双线框（常规 & 加粗双线）
        extractDescriptor(makeCanvasRgb(), isBgr = false)?.let { canonicalTemplates[33].add(it) }
        val blackFramed = makeCanvasRgb()
        drawRectBorder(blackFramed, 2, 4, DESC_W - 3, DESC_H - 5, COL_INK)
        drawRectBorder(blackFramed, 4, 6, DESC_W - 5, DESC_H - 7, COL_INK)
        extractDescriptor(blackFramed, isBgr = false)?.let { canonicalTemplates[33].add(it) }
        val thickFramed = makeCanvasRgb()
        drawRectBorder(thickFramed, 2, 3, DESC_W - 3, DESC_H - 4, COL_INK)
        drawRectBorder(thickFramed, 3, 4, DESC_W - 4, DESC_H - 5, COL_INK)
        drawRectBorder(thickFramed, 5, 6, DESC_W - 6, DESC_H - 7, COL_INK)
        extractDescriptor(thickFramed, isBgr = false)?.let { canonicalTemplates[33].add(it) }
    }

    private fun addRenderedCharTemplate(tileIdx: Int, topGlyph: String, botGlyph: String, topColor: Int, botColor: Int) {
        val injected = glyphRenderer?.invoke(topGlyph, botGlyph, topColor, botColor)
        if (injected != null) {
            extractDescriptor(injected, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
            return
        }
        val serif = renderWanViaAndroidCanvas(topGlyph, botGlyph, topColor, botColor, useSans = false)
        val sans = renderWanViaAndroidCanvas(topGlyph, botGlyph, topColor, botColor, useSans = true)
        if (serif != null) {
            extractDescriptor(serif, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
        }
        if (sans != null) {
            extractDescriptor(sans, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
        }
        if (serif == null && sans == null) {
            extractDescriptor(renderFallbackWan(tileIdx % 9, topColor, botColor), isBgr = false)
                ?.let { canonicalTemplates[tileIdx].add(it) }
        }
    }

    private fun addSingleCharTemplate(tileIdx: Int, glyph: String, color: Int) {
        val injected = glyphRenderer?.invoke(glyph, null, color, color)
        if (injected != null) {
            extractDescriptor(injected, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
            return
        }
        val serif = renderSingleViaAndroidCanvas(glyph, color, useSans = false)
        val sans = renderSingleViaAndroidCanvas(glyph, color, useSans = true)
        if (serif != null) {
            extractDescriptor(serif, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
        }
        if (sans != null) {
            extractDescriptor(sans, isBgr = false)?.let { canonicalTemplates[tileIdx].add(it) }
        }
        if (serif == null && sans == null) {
            extractDescriptor(renderFallbackHonor(tileIdx, color), isBgr = false)
                ?.let { canonicalTemplates[tileIdx].add(it) }
        }
    }

    private fun renderWanViaAndroidCanvas(
        topGlyph: String,
        botGlyph: String,
        topColor: Int,
        botColor: Int,
        useSans: Boolean = false,
    ): ByteArray? =
        runCatching {
            val bmp = Bitmap.createBitmap(CANVAS_W, CANVAS_H, Bitmap.Config.ARGB_8888)
            if (bmp.width != CANVAS_W || bmp.height != CANVAS_H) return null
            val canvas = Canvas(bmp)
            canvas.drawColor(Color.rgb(COL_BG_R, COL_BG_G, COL_BG_B))
            val baseTypeface = if (useSans) Typeface.SANS_SERIF else Typeface.SERIF
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                textAlign = Paint.Align.LEFT
                typeface = Typeface.create(baseTypeface, Typeface.BOLD)
            }
            val bounds = Rect()
            paint.color = topColor
            paint.textSize = 38f
            paint.getTextBounds(topGlyph, 0, topGlyph.length, bounds)
            if (bounds.width() > 0 && bounds.height() > 0) {
                val tx = (CANVAS_W - bounds.width()) * 0.5f - bounds.left
                val ty = 22f + bounds.height() * 0.5f - bounds.bottom
                canvas.drawText(topGlyph, tx, ty, paint)
            } else {
                paint.textAlign = Paint.Align.CENTER
                canvas.drawText(topGlyph, CANVAS_W * 0.5f, 34f, paint)
                paint.textAlign = Paint.Align.LEFT
            }
            paint.color = botColor
            paint.textSize = 42f
            paint.getTextBounds(botGlyph, 0, botGlyph.length, bounds)
            if (bounds.width() > 0 && bounds.height() > 0) {
                val bx = (CANVAS_W - bounds.width()) * 0.5f - bounds.left
                val by = 62f + bounds.height() * 0.5f - bounds.bottom
                canvas.drawText(botGlyph, bx, by, paint)
            } else {
                paint.textAlign = Paint.Align.CENTER
                canvas.drawText(botGlyph, CANVAS_W * 0.5f, 77f, paint)
            }
            downsampleBitmapTo24x32(bmp)
        }.getOrNull()

    private fun renderSingleViaAndroidCanvas(
        glyph: String,
        color: Int,
        useSans: Boolean = false,
    ): ByteArray? =
        runCatching {
            val bmp = Bitmap.createBitmap(CANVAS_W, CANVAS_H, Bitmap.Config.ARGB_8888)
            if (bmp.width != CANVAS_W || bmp.height != CANVAS_H) return null
            val canvas = Canvas(bmp)
            canvas.drawColor(Color.rgb(COL_BG_R, COL_BG_G, COL_BG_B))
            val baseTypeface = if (useSans) Typeface.SANS_SERIF else Typeface.SERIF
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                this.color = color
                textSize = 58f
                textAlign = Paint.Align.LEFT
                typeface = Typeface.create(baseTypeface, Typeface.BOLD)
            }
            val bounds = Rect()
            paint.getTextBounds(glyph, 0, glyph.length, bounds)
            if (bounds.width() > 0 && bounds.height() > 0) {
                val gx = (CANVAS_W - bounds.width()) * 0.5f - bounds.left
                val gy = CANVAS_H * 0.5f + bounds.height() * 0.5f - bounds.bottom
                canvas.drawText(glyph, gx, gy, paint)
            } else {
                paint.textAlign = Paint.Align.CENTER
                val fm = paint.fontMetrics
                val baseline = CANVAS_H * 0.5f - (fm.ascent + fm.descent) * 0.5f
                canvas.drawText(glyph, CANVAS_W * 0.5f, baseline, paint)
            }
            downsampleBitmapTo24x32(bmp)
        }.getOrNull()

    private fun downsampleBitmapTo24x32(bmp: Bitmap): ByteArray {
        val pixels = IntArray(CANVAS_W * CANVAS_H)
        bmp.getPixels(pixels, 0, CANVAS_W, 0, 0, CANVAS_W, CANVAS_H)
        bmp.recycle()
        val out = ByteArray(PIXELS * 3)
        for (y in 0 until DESC_H) {
            val y0 = (y * CANVAS_H) / DESC_H
            val y1 = max(y0 + 1, ((y + 1) * CANVAS_H) / DESC_H)
            for (x in 0 until DESC_W) {
                val x0 = (x * CANVAS_W) / DESC_W
                val x1 = max(x0 + 1, ((x + 1) * CANVAS_W) / DESC_W)
                var rs = 0; var gs = 0; var bs = 0; var cnt = 0
                for (yy in y0 until min(y1, CANVAS_H)) {
                    val row = yy * CANVAS_W
                    for (xx in x0 until min(x1, CANVAS_W)) {
                        val c = pixels[row + xx]
                        rs += (c shr 16) and 0xFF
                        gs += (c shr 8) and 0xFF
                        bs += c and 0xFF
                        cnt++
                    }
                }
                val o = (y * DESC_W + x) * 3
                out[o] = (rs / cnt).toByte()
                out[o + 1] = (gs / cnt).toByte()
                out[o + 2] = (bs / cnt).toByte()
            }
        }
        return out
    }

    companion object {
        const val NUM_TILES = MultiRuleMahjongBrain.NUM_TILES
        const val DESC_W = 24
        const val DESC_H = 32
        private const val PIXELS = DESC_W * DESC_H
        private const val CANVAS_W = 64
        private const val CANVAS_H = 88

        private const val COL_BG_R = 236
        private const val COL_BG_G = 233
        private const val COL_BG_B = 226
        private const val COL_INK = 0xFF1F2329.toInt()
        private const val COL_DGREEN = 0xFF195E2C.toInt()
        private const val COL_GREEN = 0xFF1A7D38.toInt()
        private const val COL_RED = 0xFFB81A24.toInt()

        /**
         * 纯 Kotlin 象牙白手牌行检测 + 干净上下倒角谷值周期切缝器（Android 与 JVM 实拍基准共享）。
         *
         * 针对腾讯欢乐麻将 13 张无缝紧贴站立手牌与 16:9 / 20:9 宽屏布局优化：
         *  1. 在底部 y in 0.74H..(H-2) 查找低饱和象牙白行（兼容弹窗压暗与暖色偏光），彻底避开中屏结算弹窗；
         *  2. 仅用**顶部与底部无图案倒角带**统计列象牙白覆盖率与亮度，避免 2条/9条/4筒/中 等竖直图案把单张牌切碎；
         *  3. 对宽连续牌块执行**整数张数 N 周期相位寻优**（候选单牌宽高比 0.60..0.98），只在期望切缝 ±8% 极小窗内吸附暗谷，
         *     杜绝贪心切进牌面圆环或丢弃最右摸牌。
         */
        fun detectHandBoxesFromRgb(
            rgb: ByteArray,
            width: Int,
            height: Int,
            isBgr: Boolean = false,
            maxTiles: Int = 14,
        ): List<TileBox> {
            val scanY0 = (height * 0.74f).toInt().coerceIn(0, height - 1)
            val scanY1 = (height - 2).coerceAtLeast(scanY0 + 1)

            fun isIvoryAt(x: Int, y: Int): Boolean {
                val o = (y * width + x) * 3
                val c0 = rgb[o].toInt() and 0xFF
                val c1 = rgb[o + 1].toInt() and 0xFF
                val c2 = rgb[o + 2].toInt() and 0xFF
                val r = if (isBgr) c2 else c0
                val g = c1
                val b = if (isBgr) c0 else c2
                val mn = min(r, min(g, b))
                val mx = max(r, max(g, b))
                return mn >= 95 && (mx - mn) <= 72
            }

            fun lumaAt(x: Int, y: Int): Int {
                val o = (y * width + x) * 3
                val c0 = rgb[o].toInt() and 0xFF
                val c1 = rgb[o + 1].toInt() and 0xFF
                val c2 = rgb[o + 2].toInt() and 0xFF
                val r = if (isBgr) c2 else c0
                val g = c1
                val b = if (isBgr) c0 else c2
                return (r * 30 + g * 59 + b * 11) / 100
            }

            // 1. 按行统计象牙白覆盖率，允许合并 <= 6px 的横条/按钮缝隙
            val rowFill = FloatArray(height)
            for (y in scanY0 until scanY1) {
                var cnt = 0
                for (x in 0 until width step 2) {
                    if (isIvoryAt(x, y)) cnt++
                }
                rowFill[y] = cnt.toFloat() / (width / 2f)
            }

            var bestY0 = -1; var bestY1 = -1; var bestScore = 0f
            var y = scanY0
            val minBandH = max(16, (height * 0.08f).toInt())
            val maxBandH = (height * 0.25f).toInt()
            val maxRowDip = max(2, (height * 0.008f).roundToInt())
            while (y < scanY1) {
                if (rowFill[y] >= 0.40f) {
                    val s = y
                    var dip = 0
                    while (y < scanY1) {
                        if (rowFill[y] >= 0.34f) {
                            dip = 0
                            y++
                        } else if (dip < maxRowDip) {
                            dip++
                            y++
                        } else {
                            break
                        }
                    }
                    val e = y - dip
                    val bh = e - s
                    if (bh in minBandH..maxBandH) {
                        var sum = 0f
                        for (k in s until e) sum += rowFill[k]
                        val bottomWeight = 0.45f + 1.15f * ((s + e) * 0.5f / height)
                        val score = sum * bottomWeight
                        if (score > bestScore) {
                            bestScore = score
                            bestY0 = s
                            bestY1 = e
                        }
                    }
                } else {
                    y++
                }
            }
            if (bestY0 < 0) return emptyList()

            val bandH = (bestY1 - bestY0).toFloat()

            // 2. 仅采样上下干净无图案倒角带：top [0.06..0.16] + bot [0.92..0.98]
            val ty0 = (bestY0 + (bandH * 0.06f).toInt()).coerceIn(0, height - 1)
            val ty1 = (bestY0 + max(ty0 - bestY0 + 1, (bandH * 0.16f).toInt())).coerceIn(ty0 + 1, height)
            val by0 = (bestY1 - max(2, (bandH * 0.08f).toInt())).coerceIn(0, height - 1)
            val by1 = (bestY1 - max(1, (bandH * 0.02f).toInt())).coerceIn(by0 + 1, height)
            val bevelSamples = (ty1 - ty0) + (by1 - by0)

            val yTrim0 = (bestY0 + (bandH * 0.08f).toInt()).coerceIn(0, height - 1)
            val yTrim1 = (bestY1 - (bandH * 0.06f).toInt()).coerceIn(yTrim0 + 1, height)
            val sampleH = max(1, yTrim1 - yTrim0)

            val colFill = FloatArray(width)
            val colBevelLuma = FloatArray(width)
            val colEdgeDark = FloatArray(width)

            for (x in 0 until width) {
                var iv = 0
                var bLuma = 0
                for (yy in ty0 until ty1) {
                    if (isIvoryAt(x, yy)) iv++
                    bLuma += lumaAt(x, yy)
                }
                for (yy in by0 until by1) {
                    if (isIvoryAt(x, yy)) iv++
                    bLuma += lumaAt(x, yy)
                }
                colFill[x] = iv.toFloat() / max(1, bevelSamples)
                colBevelLuma[x] = bLuma.toFloat() / max(1, bevelSamples)

                var lSum = 0
                var darkCnt = 0
                for (yy in yTrim0 until yTrim1) {
                    val l = lumaAt(x, yy)
                    lSum += l
                    if (l < 155) darkCnt++
                }
                colEdgeDark[x] = (255f - (lSum.toFloat() / sampleH)) * 0.55f + (darkCnt.toFloat() / sampleH) * 140f
            }

            // 3. 按干净倒角带 colFill >= 0.45 提取连续牌块（桥接随牌高缩放的细暗缝，保留摸牌间隙）
            val maxColGap = max(2, (bandH * 0.055f).roundToInt())
            val rawRuns = ArrayList<TileBox>(16)
            var x = 0
            while (x < width) {
                if (colFill[x] >= 0.45f) {
                    val sx = x
                    var gap = 0
                    while (x < width) {
                        if (colFill[x] >= 0.40f) {
                            gap = 0
                            x++
                        } else if (gap < maxColGap) {
                            gap++
                            x++
                        } else {
                            break
                        }
                    }
                    val ex = x - gap
                    val rw = ex - sx
                    if (rw >= (bandH * 0.48f).toInt()) {
                        rawRuns.add(TileBox(sx.toFloat(), bestY0.toFloat(), rw.toFloat(), bandH))
                    }
                } else {
                    x++
                }
            }
            if (rawRuns.isEmpty()) return emptyList()

            // 过滤与主牌块簇隔离较远的窄边角/头像噪点（例如超宽屏最左侧白边）
            val filteredRuns = if (rawRuns.size > 1) {
                val anchor = rawRuns.maxByOrNull { it.w }!!
                var clusterL = anchor.x
                var clusterR = anchor.x + anchor.w
                var changed = true
                while (changed) {
                    changed = false
                    for (r in rawRuns) {
                        val rR = r.x + r.w
                        val gapDist = when {
                            rR < clusterL -> clusterL - rR
                            r.x > clusterR -> r.x - clusterR
                            else -> 0f
                        }
                        if (gapDist <= bandH * 0.90f && (r.x < clusterL || rR > clusterR)) {
                            if (r.x < clusterL) { clusterL = r.x; changed = true }
                            if (rR > clusterR) { clusterR = rR; changed = true }
                        }
                    }
                }
                rawRuns.filter { r ->
                    val rR = r.x + r.w
                    val gapDist = when {
                        rR < clusterL -> clusterL - rR
                        r.x > clusterR -> r.x - clusterR
                        else -> 0f
                    }
                    gapDist <= bandH * 0.90f || r.w >= bandH * 0.65f
                }
            } else {
                rawRuns
            }
            if (filteredRuns.isEmpty()) return emptyList()

            return subdivideTileRowWithSeams(filteredRuns, colEdgeDark, colBevelLuma, bandH, maxTiles)
        }

        /**
         * 基于**整数张数 N 周期相位寻优 + 干净倒角带局部暗谷吸附**精准切分紧贴牌块。
         * 对每个宽度 >= 1.35 * bandH 的连续块，遍历所有合法单牌宽高比（0.60..0.98）的整数 N，
         * 选出在期望切缝处倒角暗谷信噪比最高的 N。
         */
        fun subdivideTileRowWithSeams(
            runs: List<TileBox>,
            colEdgeDark: FloatArray,
            colTopBand: FloatArray,
            bandH: Float,
            maxTiles: Int = 14,
        ): List<TileBox> {
            val out = ArrayList<TileBox>(maxTiles)
            val maxXIdx = colTopBand.size - 1
            for (b in runs.sortedBy { it.x }) {
                if (b.w < bandH * 1.35f) {
                    out.add(b)
                    continue
                }
                val sx = b.x.roundToInt().coerceIn(0, maxXIdx)
                val ex = (b.x + b.w).roundToInt().coerceIn(sx + 1, colTopBand.size)
                val rw = (ex - sx).toFloat()

                var bestN = (rw / (bandH * 0.75f)).roundToInt().coerceIn(2, maxTiles)
                var bestScore = -1e9f

                for (n in 2..maxTiles) {
                    val uw = rw / n
                    val ratio = uw / max(1f, bandH)
                    if (ratio < 0.60f || ratio > 0.98f) continue
                    val snapR = max(2, (uw * 0.09f).toInt())
                    val d1 = max(2, (uw * 0.055f).roundToInt())
                    val d2 = d1 + 1
                    var dipSum = 0f
                    for (k in 1 until n) {
                        val center = (sx + k * uw).roundToInt()
                        val lo = max(sx + 2, center - snapR)
                        val hi = min(ex - 3, center + snapR)
                        var bestDip = -1e9f
                        for (px in lo..hi) {
                            val leftRef = (colTopBand[max(sx, px - d1)] + colTopBand[max(sx, px - d2)]) * 0.5f
                            val rightRef = (colTopBand[min(ex - 1, px + d1)] + colTopBand[min(ex - 1, px + d2)]) * 0.5f
                            val bevelDip = (leftRef + rightRef) * 0.5f - colTopBand[px]
                            val edgeBonus = if (px in colEdgeDark.indices) colEdgeDark[px] * 0.08f else 0f
                            val scorePx = bevelDip + edgeBonus
                            if (scorePx > bestDip) bestDip = scorePx
                        }
                        dipSum += bestDip
                    }
                    val avgDip = dipSum / (n - 1)
                    // 温和宽高比先验：腾讯 16:9 约 0.72..0.77，20:9 约 0.71..0.85，避免异常极窄/极宽 N 干扰
                    val arPenalty = if (ratio in 0.68f..0.88f) 0f else abs(ratio - 0.76f) * 35f
                    val total = avgDip - arPenalty
                    if (total > bestScore) {
                        bestScore = total
                        bestN = n
                    }
                }

                val step = rw / bestN
                val snapR = max(2, (step * 0.09f).toInt())
                val d1 = max(2, (step * 0.055f).roundToInt())
                val d2 = d1 + 1
                val minTilePx = max(6, (step * 0.62f).toInt())
                val cuts = IntArray(bestN + 1)
                cuts[0] = sx
                cuts[bestN] = ex
                for (k in 1 until bestN) {
                    val center = (sx + k * step).roundToInt()
                    val lo = (center - snapR).coerceIn(cuts[k - 1] + minTilePx, maxXIdx)
                    val hi = (center + snapR).coerceIn(lo, min(cuts[bestN] - minTilePx, maxXIdx))
                    var bestPos = center.coerceIn(lo, hi)
                    var bestDip = -1e9f
                    for (px in lo..hi) {
                        val leftRef = (colTopBand[max(sx, px - d1)] + colTopBand[max(sx, px - d2)]) * 0.5f
                        val rightRef = (colTopBand[min(ex - 1, px + d1)] + colTopBand[min(ex - 1, px + d2)]) * 0.5f
                        val bevelDip = (leftRef + rightRef) * 0.5f - colTopBand[px]
                        val edgeBonus = if (px in colEdgeDark.indices) colEdgeDark[px] * 0.08f else 0f
                        val s = bevelDip + edgeBonus
                        if (s > bestDip) {
                            bestDip = s
                            bestPos = px
                        }
                    }
                    cuts[k] = bestPos
                }
                for (k in 0 until bestN) {
                    val cx0 = cuts[k].toFloat()
                    val cw = (cuts[k + 1] - cuts[k]).toFloat()
                    if (cw >= 8f) out.add(TileBox(cx0, b.y, cw, b.h))
                }
            }
            return if (out.size > maxTiles) out.subList(0, maxTiles).toList() else out
        }

        /** 简易宽高比切分（保留给单元测试与无列亮度缓冲的场景）。 */
        fun subdivideTileRow(boxes: List<TileBox>, maxTiles: Int = 14): List<TileBox> {
            if (boxes.isEmpty()) return emptyList()
            val sortedH = boxes.map { it.h }.sorted()
            val medH = sortedH[sortedH.size / 2]
            val singleWidths = boxes
                .filter { val ar = it.h / max(1f, it.w); ar in 1.05f..1.90f }
                .map { it.w }
                .sorted()
            val unitW = if (singleWidths.isNotEmpty()) singleWidths[singleWidths.size / 2] else medH * 0.72f

            val out = ArrayList<TileBox>(maxTiles)
            for (b in boxes.sortedBy { it.x }) {
                if (b.w > unitW * 1.55f) {
                    val count = (b.w / unitW).roundToInt().coerceIn(2, maxTiles)
                    val sw = b.w / count
                    for (k in 0 until count) out.add(TileBox(b.x + k * sw, b.y, sw, b.h))
                } else {
                    out.add(b)
                }
            }
            return if (out.size > maxTiles) out.subList(0, maxTiles).toList() else out
        }

        /**
         * 纯 Kotlin 四家牌河检测器（无 OpenCV 依赖）：
         * 在中央牌河 ROI x ∈ [0.22W, 0.78W]、y ∈ [0.18H, handRowTopY - 0.03H] 内
         * 以 2px 步长执行低饱和象牙白连通域 BFS，过滤合规牌面宽高后做横向黏连拆分。
         */
        fun detectRiverBoxesFromRgb(
            rgb: ByteArray,
            width: Int,
            height: Int,
            handRowTopY: Int,
            isBgr: Boolean = false,
            maxTiles: Int = 44,
        ): List<TileBox> {
            val rx0 = (width * 0.22f).toInt().coerceIn(0, width - 1)
            val rx1 = (width * 0.78f).toInt().coerceIn(rx0 + 1, width)
            val ry0 = (height * 0.18f).toInt().coerceIn(0, height - 1)
            val ry1 = (handRowTopY - (height * 0.03f).toInt()).coerceIn(ry0 + 1, height)
            val gw = (rx1 - rx0 + 1) / 2
            val gh = (ry1 - ry0 + 1) / 2
            if (gw <= 4 || gh <= 4) return emptyList()

            val mask = BooleanArray(gw * gh)
            for (gy in 0 until gh) {
                val y = ry0 + gy * 2
                val rowOff = gy * gw
                val imgRow = y * width
                for (gx in 0 until gw) {
                    val x = rx0 + gx * 2
                    val o = (imgRow + x) * 3
                    if (o + 2 >= rgb.size) continue
                    val c0 = rgb[o].toInt() and 0xFF
                    val c1 = rgb[o + 1].toInt() and 0xFF
                    val c2 = rgb[o + 2].toInt() and 0xFF
                    val r = if (isBgr) c2 else c0
                    val g = c1
                    val b = if (isBgr) c0 else c2
                    val mn = min(r, min(g, b))
                    val mx = max(r, max(g, b))
                    if (mn >= 115 && (mx - mn) <= 62) {
                        mask[rowOff + gx] = true
                    }
                }
            }

            val visited = BooleanArray(gw * gh)
            val queue = IntArray(gw * gh)
            val minH = height * 0.045f
            val maxH = height * 0.135f
            val minW = width * 0.022f
            val raw = ArrayList<TileBox>(32)

            for (start in mask.indices) {
                if (!mask[start] || visited[start]) continue
                visited[start] = true
                var head = 0
                var tail = 0
                queue[tail++] = start
                var bx0 = start % gw; var bx1 = bx0
                var by0 = start / gw; var by1 = by0
                while (head < tail) {
                    val cur = queue[head++]
                    val cx = cur % gw
                    val cy = cur / gw
                    if (cx < bx0) bx0 = cx
                    if (cx > bx1) bx1 = cx
                    if (cy < by0) by0 = cy
                    if (cy > by1) by1 = cy
                    if (cx > 0 && mask[cur - 1] && !visited[cur - 1]) { visited[cur - 1] = true; queue[tail++] = cur - 1 }
                    if (cx + 1 < gw && mask[cur + 1] && !visited[cur + 1]) { visited[cur + 1] = true; queue[tail++] = cur + 1 }
                    if (cy > 0 && mask[cur - gw] && !visited[cur - gw]) { visited[cur - gw] = true; queue[tail++] = cur - gw }
                    if (cy + 1 < gh && mask[cur + gw] && !visited[cur + gw]) { visited[cur + gw] = true; queue[tail++] = cur + gw }
                }
                val bw = (bx1 - bx0 + 1) * 2f
                val bh = (by1 - by0 + 1) * 2f
                if (bh in minH..maxH && bw >= minW && tail >= 24) {
                    raw.add(TileBox(rx0 + bx0 * 2f, ry0 + by0 * 2f, bw, bh))
                }
            }
            if (raw.isEmpty()) return emptyList()
            return subdivideTileRow(raw, maxTiles = maxTiles)
        }

        // ====== 真实腾讯欢乐麻将风格几何模板绘制器 ======

        fun makeCanvasRgb(bgR: Int = COL_BG_R, bgG: Int = COL_BG_G, bgB: Int = COL_BG_B): ByteArray {
            val out = ByteArray(PIXELS * 3)
            for (i in 0 until PIXELS) {
                out[i * 3] = bgR.toByte()
                out[i * 3 + 1] = bgG.toByte()
                out[i * 3 + 2] = bgB.toByte()
            }
            return out
        }

        private fun putPx(buf: ByteArray, x: Int, y: Int, color: Int) {
            if (x !in 0 until DESC_W || y !in 0 until DESC_H) return
            val o = (y * DESC_W + x) * 3
            buf[o] = ((color shr 16) and 0xFF).toByte()
            buf[o + 1] = ((color shr 8) and 0xFF).toByte()
            buf[o + 2] = (color and 0xFF).toByte()
        }

        private fun drawConcentricRing(buf: ByteArray, cx: Float, cy: Float, rOuter: Float, outerColor: Int, innerColor: Int = outerColor) {
            drawFilledCircle(buf, cx, cy, rOuter, outerColor)
            drawFilledCircle(buf, cx, cy, rOuter * 0.48f, ColorRgbPack(COL_BG_R, COL_BG_G, COL_BG_B))
            drawFilledCircle(buf, cx, cy, rOuter * 0.28f, innerColor)
        }

        private fun ColorRgbPack(r: Int, g: Int, b: Int): Int =
            ((r and 0xFF) shl 16) or ((g and 0xFF) shl 8) or (b and 0xFF)

        private fun drawFilledCircle(buf: ByteArray, cx: Float, cy: Float, radius: Float, color: Int) {
            val x0 = max(0, (cx - radius).toInt())
            val x1 = min(DESC_W - 1, (cx + radius).toInt() + 1)
            val y0 = max(0, (cy - radius).toInt())
            val y1 = min(DESC_H - 1, (cy + radius).toInt() + 1)
            val r2 = radius * radius
            for (y in y0..y1) {
                for (x in x0..x1) {
                    val dx = x - cx
                    val dy = y - cy
                    if (dx * dx + dy * dy <= r2) putPx(buf, x, y, color)
                }
            }
        }

        private fun drawRectFill(buf: ByteArray, x0: Int, y0: Int, x1: Int, y1: Int, color: Int) {
            for (y in max(0, y0)..min(DESC_H - 1, y1)) {
                for (x in max(0, x0)..min(DESC_W - 1, x1)) putPx(buf, x, y, color)
            }
        }

        private fun drawRectBorder(buf: ByteArray, x0: Int, y0: Int, x1: Int, y1: Int, color: Int) {
            for (x in x0..x1) { putPx(buf, x, y0, color); putPx(buf, x, y1, color) }
            for (y in y0..y1) { putPx(buf, x0, y, color); putPx(buf, x1, y, color) }
        }

        /** 腾讯欢乐麻将真实配色筒子：深绿 / 炭黑 / 朱红同心圆环。 */
        fun renderTongTile(rank: Int, bgR: Int = COL_BG_R, bgG: Int = COL_BG_G, bgB: Int = COL_BG_B): ByteArray {
            val buf = makeCanvasRgb(bgR, bgG, bgB)
            when (rank) {
                1 -> {
                    drawFilledCircle(buf, 12f, 16f, 8.0f, COL_DGREEN)
                    drawFilledCircle(buf, 12f, 16f, 5.2f, ColorRgbPack(bgR, bgG, bgB))
                    drawFilledCircle(buf, 12f, 16f, 4.0f, COL_RED)
                    drawFilledCircle(buf, 12f, 16f, 1.5f, COL_DGREEN)
                }
                2 -> {
                    drawConcentricRing(buf, 12f, 8.0f, 4.4f, COL_DGREEN)
                    drawConcentricRing(buf, 12f, 23.5f, 4.4f, COL_DGREEN)
                }
                3 -> {
                    drawConcentricRing(buf, 6.2f, 6.2f, 3.6f, COL_DGREEN)
                    drawConcentricRing(buf, 12f, 16f, 3.6f, COL_RED)
                    drawConcentricRing(buf, 17.8f, 25.8f, 3.6f, COL_DGREEN)
                }
                4 -> {
                    drawConcentricRing(buf, 6.8f, 8.0f, 3.7f, COL_DGREEN)
                    drawConcentricRing(buf, 17.2f, 8.0f, 3.7f, COL_DGREEN)
                    drawConcentricRing(buf, 6.8f, 23.5f, 3.7f, COL_DGREEN)
                    drawConcentricRing(buf, 17.2f, 23.5f, 3.7f, COL_DGREEN)
                }
                5 -> {
                    drawConcentricRing(buf, 6.5f, 6.5f, 3.4f, COL_DGREEN)
                    drawConcentricRing(buf, 17.5f, 6.5f, 3.4f, COL_DGREEN)
                    drawConcentricRing(buf, 12f, 16f, 3.4f, COL_RED)
                    drawConcentricRing(buf, 6.5f, 25.5f, 3.4f, COL_DGREEN)
                    drawConcentricRing(buf, 17.5f, 25.5f, 3.4f, COL_DGREEN)
                }
                6 -> {
                    drawConcentricRing(buf, 8.2f, 6.5f, 3.4f, COL_DGREEN)
                    drawConcentricRing(buf, 15.8f, 6.5f, 3.4f, COL_DGREEN)
                    drawConcentricRing(buf, 8.2f, 17f, 3.5f, COL_RED)
                    drawConcentricRing(buf, 15.8f, 17f, 3.5f, COL_RED)
                    drawConcentricRing(buf, 8.2f, 25.5f, 3.5f, COL_RED)
                    drawConcentricRing(buf, 15.8f, 25.5f, 3.5f, COL_RED)
                }
                7 -> {
                    drawConcentricRing(buf, 5.5f, 5.5f, 2.7f, COL_DGREEN)
                    drawConcentricRing(buf, 12f, 8.2f, 2.7f, COL_DGREEN)
                    drawConcentricRing(buf, 18.5f, 11.0f, 2.7f, COL_DGREEN)
                    drawConcentricRing(buf, 7f, 18.5f, 2.8f, COL_RED)
                    drawConcentricRing(buf, 17f, 18.5f, 2.8f, COL_RED)
                    drawConcentricRing(buf, 7f, 26f, 2.8f, COL_RED)
                    drawConcentricRing(buf, 17f, 26f, 2.8f, COL_RED)
                }
                8 -> {
                    for (ry in intArrayOf(4, 12, 19, 27)) {
                        drawConcentricRing(buf, 7f, ry.toFloat(), 2.8f, COL_DGREEN)
                        drawConcentricRing(buf, 17f, ry.toFloat(), 2.8f, COL_DGREEN)
                    }
                }
                else -> {
                    val cols = intArrayOf(COL_DGREEN, COL_RED, COL_RED)
                    for ((ri, ry) in intArrayOf(6, 16, 26).withIndex()) {
                        for (cx in intArrayOf(5, 12, 19)) {
                            drawConcentricRing(buf, cx.toFloat(), ry.toFloat(), 2.7f, cols[ri])
                        }
                    }
                }
            }
            return buf
        }

        /** 腾讯欢乐麻将真实配色条子（含一索孔雀、五/七/九条红芯、八条双层 M/W 折竹）。 */
        fun renderTiaoTile(rank: Int, bgR: Int = COL_BG_R, bgG: Int = COL_BG_G, bgB: Int = COL_BG_B): ByteArray {
            val buf = makeCanvasRgb(bgR, bgG, bgB)
            fun stick(cx: Int, y0: Int, y1: Int, color: Int) {
                drawRectFill(buf, cx - 1, y0, cx + 1, y1, color)
            }
            when (rank) {
                1 -> {
                    drawFilledCircle(buf, 12f, 13f, 5.5f, COL_GREEN)
                    drawFilledCircle(buf, 12f, 8.5f, 2.6f, COL_RED)
                    stick(12, 17, 27, COL_GREEN)
                    drawRectFill(buf, 7, 24, 17, 27, COL_GREEN)
                }
                2 -> { stick(12, 4, 14, COL_DGREEN); stick(12, 18, 28, COL_DGREEN) }
                3 -> { stick(12, 4, 14, COL_DGREEN); stick(6, 18, 28, COL_DGREEN); stick(18, 18, 28, COL_DGREEN) }
                4 -> { stick(6, 4, 14, COL_DGREEN); stick(18, 4, 14, COL_DGREEN); stick(6, 18, 28, COL_DGREEN); stick(18, 18, 28, COL_DGREEN) }
                5 -> {
                    stick(6, 4, 14, COL_DGREEN); stick(18, 4, 14, COL_DGREEN)
                    stick(12, 11, 21, COL_RED)
                    stick(6, 18, 28, COL_DGREEN); stick(18, 18, 28, COL_DGREEN)
                }
                6 -> {
                    for (cx in intArrayOf(6, 12, 18)) {
                        stick(cx, 4, 14, COL_DGREEN)
                        stick(cx, 18, 28, COL_DGREEN)
                    }
                }
                7 -> {
                    stick(12, 3, 10, COL_RED)
                    for (cx in intArrayOf(6, 12, 18)) {
                        stick(cx, 12, 19, COL_DGREEN)
                        stick(cx, 21, 28, COL_DGREEN)
                    }
                }
                8 -> {
                    // 腾讯真实八条：上下两层 M/W 绿色折竹
                    drawRectFill(buf, 4, 5, 6, 14, COL_DGREEN)
                    drawRectFill(buf, 18, 5, 20, 14, COL_DGREEN)
                    drawRectFill(buf, 9, 8, 11, 13, COL_DGREEN)
                    drawRectFill(buf, 13, 8, 15, 13, COL_DGREEN)
                    drawRectFill(buf, 6, 11, 10, 13, COL_DGREEN)
                    drawRectFill(buf, 14, 11, 18, 13, COL_DGREEN)

                    drawRectFill(buf, 4, 18, 6, 27, COL_DGREEN)
                    drawRectFill(buf, 18, 18, 20, 27, COL_DGREEN)
                    drawRectFill(buf, 9, 19, 11, 24, COL_DGREEN)
                    drawRectFill(buf, 13, 19, 15, 24, COL_DGREEN)
                    drawRectFill(buf, 6, 18, 10, 20, COL_DGREEN)
                    drawRectFill(buf, 14, 18, 18, 20, COL_DGREEN)
                }
                else -> {
                    for (cx in intArrayOf(5, 12, 19)) {
                        val c = if (cx == 12) COL_RED else COL_DGREEN
                        stick(cx, 3, 10, c)
                        stick(cx, 12, 19, c)
                        stick(cx, 21, 28, c)
                    }
                }
            }
            return buf
        }

        fun renderFallbackWan(rankIdx: Int, topColor: Int = COL_INK, botColor: Int = COL_RED, bgR: Int = COL_BG_R, bgG: Int = COL_BG_G, bgB: Int = COL_BG_B): ByteArray {
            val buf = makeCanvasRgb(bgR, bgG, bgB)
            blitGlyph(buf, WAN_GLYPHS[rankIdx.coerceIn(0, 8)], 4, 2, 2, topColor)
            blitGlyph(buf, GLYPH_WAN, 4, 17, 2, botColor)
            return buf
        }

        fun renderFallbackHonor(tileIdx: Int, color: Int, bgR: Int = COL_BG_R, bgG: Int = COL_BG_G, bgB: Int = COL_BG_B): ByteArray {
            val buf = makeCanvasRgb(bgR, bgG, bgB)
            val glyph = when (tileIdx) {
                27 -> GLYPH_EAST
                28 -> GLYPH_SOUTH
                29 -> GLYPH_WEST
                30 -> GLYPH_NORTH
                31 -> GLYPH_ZHONG
                32 -> GLYPH_FA
                else -> return buf
            }
            blitGlyph(buf, glyph, 4, 6, 2, color)
            return buf
        }

        private fun blitGlyph(buf: ByteArray, rows: Array<String>, ox: Int, oy: Int, scale: Int, color: Int) {
            for (r in rows.indices) {
                val line = rows[r]
                for (c in line.indices) {
                    if (line[c] == '#') {
                        drawRectFill(buf, ox + c * scale, oy + r * scale, ox + (c + 1) * scale - 1, oy + (r + 1) * scale - 1, color)
                    }
                }
            }
        }

        private val GLYPH_WAN = arrayOf(
            "########",
            "   #    ",
            "  ######",
            "  #    #",
            " #     #",
            "#     ##",
        )
        private val WAN_GLYPHS = arrayOf(
            arrayOf("        ", "        ", "########", "########", "        ", "        "),
            arrayOf("        ", " ###### ", "        ", "        ", "########", "        "),
            arrayOf(" ###### ", "        ", "  ####  ", "        ", "########", "        "),
            arrayOf("########", "# #  # #", "# #  # #", "# #  # #", "#      #", "########"),
            arrayOf("########", "   #    ", " ###### ", "  #   # ", "  #   # ", "########"),
            arrayOf("   ##   ", "########", "        ", "  #  #  ", " #    # ", "#      #"),
            arrayOf("  #     ", "  #  ###", "#####   ", "  #     ", "  #     ", "  ######"),
            arrayOf("  #  #  ", "  #  #  ", " #    # ", " #    # ", "#      #", "#      #"),
            arrayOf("   #    ", "########", "  #    #", "  #    #", " #     #", "#    ###"),
        )
        private val GLYPH_EAST = arrayOf(
            "   ##   ", "########", " # ## # ", " ###### ", " # ## # ", " ###### ", "   ##   ", " # ## # ", "#  ##  #", "   ##   ",
        )
        private val GLYPH_SOUTH = arrayOf(
            "   ##   ", "########", "   ##   ", " ###### ", " # ## # ", " # ## # ", " ###### ", " # ## # ", " # ## # ", " #   ## ",
        )
        private val GLYPH_WEST = arrayOf(
            "########", "   ##   ", "########", "# #  # #", "# #  # #", "# #  # #", "#      #", "#      #", "#      #", "########",
        )
        private val GLYPH_NORTH = arrayOf(
            "  #  #  ", "  #  #  ", "###  # #", "  #  ## ", "  #  #  ", "  #  #  ", "  #  #  ", "###  #  ", "# #  # #", "  #   ##",
        )
        private val GLYPH_ZHONG = arrayOf(
            "   ##   ", "   ##   ", "########", "#  ##  #", "#  ##  #", "########", "   ##   ", "   ##   ", "   ##   ", "   ##   ",
        )
        private val GLYPH_FA = arrayOf(
            " #   #  ", "###### #", "  #     ", " ###### ", "  #  #  ", " ###### ", "  #  #  ", " # ## # ", "# #  # #", "#      #",
        )
    }
}
