package com.mahjong.aradvisor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * 验证 v1.2.0 真实 34 牌分类器的白平衡鲁棒性、桌布拒识、点按绑定覆盖与连续手牌切分能力。
 */
class MahjongVisionClassifierTest {

    private lateinit var classifier: MahjongTileClassifier

    @Before
    fun setUp() {
        classifier = MahjongTileClassifier(prefs = null)
    }

    private fun tintColorShift(rgb: ByteArray, rMul: Float, gMul: Float, bMul: Float): ByteArray {
        val out = ByteArray(rgb.size)
        for (i in rgb.indices step 3) {
            val r = ((rgb[i].toInt() and 0xFF) * rMul).toInt().coerceIn(0, 255)
            val g = ((rgb[i + 1].toInt() and 0xFF) * gMul).toInt().coerceIn(0, 255)
            val b = ((rgb[i + 2].toInt() and 0xFF) * bMul).toInt().coerceIn(0, 255)
            out[i] = r.toByte()
            out[i + 1] = g.toByte()
            out[i + 2] = b.toByte()
        }
        return out
    }

    @Test
    fun rejectsGreenAndBlueTableFelt() {
        val greenFelt = MahjongTileClassifier.makeCanvasRgb(bgR = 26, bgG = 128, bgB = 82)
        val blueFelt = MahjongTileClassifier.makeCanvasRgb(bgR = 22, bgG = 78, bgB = 148)
        val darkBorder = MahjongTileClassifier.makeCanvasRgb(bgR = 28, bgG = 30, bgB = 34)
        assertNull("Green table felt must be rejected", classifier.extractDescriptor(greenFelt))
        assertNull("Blue table felt must be rejected", classifier.extractDescriptor(blueFelt))
        assertNull("Dark screen bezel must be rejected", classifier.extractDescriptor(darkBorder))
    }

    @Test
    fun classifiesCanonicalAndWarmCoolShiftedTiles() {
        val samples = ArrayList<Pair<Int, ByteArray>>()
        for (r in 0..8) samples.add(r to MahjongTileClassifier.renderFallbackWan(r))
        for (r in 1..9) samples.add((8 + r) to MahjongTileClassifier.renderTongTile(r))
        for (r in 1..9) samples.add((17 + r) to MahjongTileClassifier.renderTiaoTile(r))
        samples.add(27 to MahjongTileClassifier.renderFallbackHonor(27, 0xFF22262E.toInt()))
        samples.add(28 to MahjongTileClassifier.renderFallbackHonor(28, 0xFF22262E.toInt()))
        samples.add(29 to MahjongTileClassifier.renderFallbackHonor(29, 0xFF22262E.toInt()))
        samples.add(30 to MahjongTileClassifier.renderFallbackHonor(30, 0xFF22262E.toInt()))
        samples.add(31 to MahjongTileClassifier.renderFallbackHonor(31, 0xFFC61D2A.toInt()))
        samples.add(32 to MahjongTileClassifier.renderFallbackHonor(32, 0xFF148A45.toInt()))
        samples.add(33 to MahjongTileClassifier.makeCanvasRgb())

        // 1. 标准白平衡
        var exactHits = 0
        for ((expected, rgb) in samples) {
            val desc = classifier.extractDescriptor(rgb)
            assertNotNull("Tile $expected descriptor must not be null", desc)
            val res = classifier.classify(desc!!)
            if (res.tileIdx == expected) exactHits++
        }
        assertTrue("Expected >= 30/34 exact hits under neutral WB, got $exactHits/34", exactHits >= 30)

        // 2. 暖黄 OLED 屏偏色（R*1.04, G*0.95, B*0.74 — 过去会被误判成手指肤色遮挡！）
        var warmHits = 0
        for ((expected, rgb) in samples) {
            val warm = tintColorShift(rgb, 1.04f, 0.95f, 0.74f)
            val desc = classifier.extractDescriptor(warm)
            assertNotNull("Warm OLED tile $expected must NOT be rejected as felt/occlusion", desc)
            val res = classifier.classify(desc!!)
            if (res.tileIdx == expected) warmHits++
        }
        assertTrue("Expected >= 28/34 exact hits under warm OLED shift, got $warmHits/34", warmHits >= 28)

        // 3. 冷蓝灯偏色（R*0.80, G*0.96, B*1.05）
        var coolHits = 0
        for ((expected, rgb) in samples) {
            val cool = tintColorShift(rgb, 0.80f, 0.96f, 1.05f)
            val desc = classifier.extractDescriptor(cool)
            assertNotNull("Cool screen tile $expected must NOT be rejected", desc)
            val res = classifier.classify(desc!!)
            if (res.tileIdx == expected) coolHits++
        }
        assertTrue("Expected >= 28/34 exact hits under cool shift, got $coolHits/34", coolHits >= 28)
    }

    @Test
    fun bindUserTemplateOverridesCustomSkin() {
        // 构造一个与内置样式差异较大的自定义皮肤色块（如橙金主题「红中」）
        val customSkin = MahjongTileClassifier.renderFallbackHonor(31, 0xFFD84218.toInt(), bgR = 236, bgG = 224, bgB = 198)
        val desc = classifier.extractDescriptor(customSkin)!!
        classifier.bindUserTemplate(31, desc)
        assertEquals(1, classifier.calibratedCount())
        val res = classifier.classify(desc)
        assertEquals(31, res.tileIdx)

        // 验证序列化/反序列化无损
        val ser = desc.serialize()
        val restored = MahjongTileClassifier.TileDescriptor.deserialize(ser)
        assertNotNull(restored)
        assertEquals(31, classifier.classify(restored!!).tileIdx)

        classifier.resetUserTemplates()
        assertEquals(0, classifier.calibratedCount())
    }

    @Test
    fun subdividesContiguousHandRunInto14Tiles() {
        // 模拟 13 张紧密黏连的站立牌（总宽 910, 高 104 => unitW≈70）+ 右侧 1 张分离摸牌（宽 70, 高 104）
        val boxes = listOf(
            MahjongTileClassifier.TileBox(x = 100f, y = 580f, w = 910f, h = 104f),
            MahjongTileClassifier.TileBox(x = 1034f, y = 580f, w = 70f, h = 104f),
        )
        val split = MahjongTileClassifier.subdivideTileRow(boxes, maxTiles = 14)
        assertEquals(14, split.size)
        // 验证第 14 张摸牌槽坐标准确保留
        assertEquals(1034f, split[13].x, 0.5f)
        assertEquals(70f, split[13].w, 0.5f)
    }

    @Test
    fun classifiesWuWanVariantWithInjectedRenderer() {
        val wuSeen = mutableListOf<String>()
        val customClassifier = MahjongTileClassifier(
            prefs = null,
            glyphRenderer = { top, bot, topCol, botCol ->
                if (top == "伍" && bot != null) {
                    wuSeen.add(bot)
                    MahjongTileClassifier.renderFallbackWan(4, topCol, botCol)
                } else {
                    null
                }
            },
        )
        assertTrue("Expected 伍萬/伍万 variant registration", wuSeen.contains("萬") && wuSeen.contains("万"))
        val sample = MahjongTileClassifier.renderFallbackWan(4, 0xFF1F2329.toInt(), 0xFFB81A24.toInt())
        val desc = customClassifier.extractDescriptor(sample)
        assertNotNull(desc)
        assertEquals(4, customClassifier.classify(desc!!).tileIdx)
    }

    @Test
    fun detectsRiverTilesWithoutOpenCv() {
        val w = 640
        val h = 360
        val rgb = ByteArray(w * h * 3)
        // 填充青绿色麻将桌布
        for (i in 0 until w * h) {
            rgb[i * 3] = 18
            rgb[i * 3 + 1] = 108
            rgb[i * 3 + 2] = 94
        }
        // 在中央牌河 ROI 内放置 3 张独立象牙白弃牌（30×40）
        val xs = intArrayOf(210, 260, 310)
        val y0 = 150
        for (x0 in xs) {
            for (y in y0 until y0 + 38) {
                for (x in x0 until x0 + 28) {
                    val o = (y * w + x) * 3
                    rgb[o] = 236.toByte()
                    rgb[o + 1] = 233.toByte()
                    rgb[o + 2] = 226.toByte()
                }
            }
        }
        val boxes = MahjongTileClassifier.detectRiverBoxesFromRgb(rgb, w, h, handRowTopY = 290, isBgr = false)
        assertEquals(3, boxes.size)
        assertEquals(210f, boxes[0].x, 4f)
        assertEquals(260f, boxes[1].x, 4f)
        assertEquals(310f, boxes[2].x, 4f)
    }
}
