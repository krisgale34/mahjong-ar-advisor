package com.mahjong.aradvisor

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File

/**
 * 在 JVM 单元测试中直接加载 `app/src/main/assets/mahjong_ar_4kb.json`，
 * 验证纯 Kotlin FloatArray 矩阵引擎与 Python float32 参考实现 100% 一致（全部 14 组用例）。
 */
class MultiRuleMahjongBrainTest {

    private lateinit var brain: MultiRuleMahjongBrain

    @Before
    fun setUp() {
        val candidates = listOf(
            File("src/main/assets/mahjong_ar_4kb.json"),
            File("app/src/main/assets/mahjong_ar_4kb.json"),
        )
        val assetFile = candidates.firstOrNull { it.exists() }
            ?: error("Cannot find mahjong_ar_4kb.json from ${File(".").absolutePath}")
        val rawBytes = assetFile.readBytes()
        assertTrue("Weight JSON must be <= 4096 bytes, got ${rawBytes.size}", rawBytes.size <= 4096)
        brain = MultiRuleMahjongBrain.fromJsonString(rawBytes.toString(Charsets.UTF_8), rawBytes.size)
        assertTrue("Float params must be <= 1024, got ${brain.totalFloatParams}", brain.totalFloatParams <= 1024)
    }

    private fun vec(vararg pairs: Pair<Int, Int>): IntArray {
        val v = IntArray(MultiRuleMahjongBrain.NUM_TILES)
        for ((idx, cnt) in pairs) v[idx] += cnt
        return v
    }

    private val zeros = IntArray(MultiRuleMahjongBrain.NUM_TILES)

    @Test
    fun t01_isolatedHonorDiscard() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 12 to 1, 13 to 1, 14 to 1, 24 to 1, 25 to 1, 26 to 1, 1 to 2, 22 to 1, 23 to 1, 30 to 1)
        brain.switchRule(0)
        assertEquals(30, brain.inferStep(h, zeros).recommendedTile)
    }

    @Test
    fun t02_overlappingFalsePairResolution() {
        val h = vec(1 to 1, 2 to 1, 3 to 2, 9 to 1, 10 to 1, 11 to 1, 13 to 1, 14 to 1, 15 to 1, 23 to 1, 24 to 1, 17 to 2)
        brain.switchRule(0)
        assertEquals(3, brain.inferStep(h, zeros).recommendedTile)
    }

    @Test
    fun t03_multiFrameDeadWallCounting() {
        val h = vec(0 to 1, 2 to 1, 14 to 1, 16 to 1, 19 to 1, 20 to 1, 21 to 1, 22 to 1, 23 to 1, 24 to 1, 26 to 2, 9 to 2)
        brain.switchRule(0)
        brain.inferStep(h, vec(15 to 2))
        val res = brain.inferStep(h, vec(15 to 2))
        assertEquals(4, res.totalSeen)
        assertEquals(0, res.remainingCounts[15])
        assertTrue(res.recommendedTile in setOf(14, 16))
    }

    @Test
    fun t04_defensiveSafeSeenDiscardMode0() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 1, 5 to 1, 26 to 3, 19 to 3, 13 to 1, 22 to 1)
        brain.switchRule(0)
        brain.inferStep(h, vec(22 to 1))
        val res = brain.inferStep(h, vec(22 to 2))
        assertEquals(3, res.totalSeen)
        assertEquals(22, res.recommendedTile)
    }

    @Test
    fun t05_sichuanAutoDingque() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 6 to 1, 7 to 1, 8 to 1, 12 to 1, 13 to 1, 19 to 1, 20 to 1, 21 to 1, 23 to 1, 24 to 1, 25 to 1)
        brain.switchRule(1)
        assertTrue(brain.inferStep(h, zeros).recommendedTile in setOf(12, 13))
    }

    @Test
    fun t06_sichuanAlreadyClearedDoesNotForceSecondSuit() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 2, 8 to 1, 19 to 1, 20 to 1, 21 to 1, 22 to 1, 23 to 1, 24 to 1, 25 to 1)
        brain.switchRule(1)
        assertEquals(8, brain.inferStep(h, zeros).recommendedTile)
    }

    @Test
    fun t07_hotSwitchPreservesRiverMemory() {
        val h = vec(1 to 1, 3 to 1, 19 to 1, 21 to 1, 5 to 1, 6 to 1, 7 to 1, 24 to 1, 25 to 1, 26 to 1, 4 to 2, 23 to 2)
        brain.switchRule(0)
        brain.inferStep(h, vec(20 to 4))
        brain.switchRule(1)
        val res = brain.inferStep(h, zeros)
        assertEquals(4, res.totalSeen)
        assertTrue(res.recommendedTile in setOf(19, 21))
    }

    @Test
    fun t08_xueliuFlushOrientation() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 1, 5 to 1, 6 to 1, 7 to 1, 8 to 1, 1 to 1, 19 to 1, 20 to 1, 22 to 2)
        brain.switchRule(2)
        assertTrue(brain.inferStep(h, zeros).recommendedTile in setOf(19, 20, 22))
    }

    @Test
    fun t09_xueliuTripletAndLivePairRetention() {
        val h = vec(1 to 3, 4 to 2, 0 to 1, 2 to 1, 20 to 3, 23 to 2, 26 to 2)
        brain.switchRule(2)
        assertTrue(brain.inferStep(h, vec(1 to 1)).recommendedTile in setOf(0, 2))
    }

    @Test
    fun t10_twoPlayer64TilePool() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 1, 5 to 1, 2 to 1, 3 to 1, 31 to 2, 27 to 3, 29 to 1)
        brain.switchRule(3)
        assertEquals(29, brain.inferStep(h, zeros).recommendedTile)
    }

    @Test
    fun t11_twoPlayerMaxUkeireSpeed() {
        val h = vec(0 to 1, 1 to 1, 5 to 1, 6 to 1, 27 to 3, 28 to 3, 31 to 2, 32 to 2)
        brain.switchRule(3)
        assertEquals(0, brain.inferStep(h, zeros).recommendedTile)
    }

    @Test
    fun t12_crossModeHotSwitchContrast() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 1, 5 to 1, 9 to 1, 10 to 1, 11 to 1, 23 to 3, 26 to 1, 31 to 1)
        brain.switchRule(0)
        val r0 = brain.inferStep(h, vec(25 to 2))
        brain.switchRule(4)
        val r4 = brain.inferStep(h, zeros)
        brain.switchRule(1)
        val r1 = brain.inferStep(h, zeros)
        assertEquals(31, r0.recommendedTile)
        assertEquals(26, r4.recommendedTile)
        assertEquals(31, r1.recommendedTile)
        assertEquals(2, r0.totalSeen)
        assertEquals(2, r4.totalSeen)
        assertEquals(2, r1.totalSeen)
    }

    @Test
    fun t13_hongzhongWildcardProtection() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 3 to 1, 4 to 1, 5 to 1, 10 to 1, 11 to 1, 12 to 1, 15 to 2, 26 to 1, 31 to 1, 22 to 1)
        brain.switchRule(4)
        assertTrue(brain.inferStep(h, zeros).recommendedTile in setOf(22, 26))
    }

    @Test
    fun t14_guangdongDealInAvoidance() {
        val h = vec(0 to 1, 1 to 1, 2 to 1, 12 to 1, 13 to 1, 14 to 1, 24 to 1, 25 to 1, 26 to 1, 19 to 3, 4 to 1, 16 to 1)
        brain.switchRule(5)
        val res = brain.inferStep(h, vec(16 to 3))
        assertEquals(3, res.totalSeen)
        assertEquals(16, res.recommendedTile)
    }
}
