package com.mahjong.aradvisor

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.InputStream
import kotlin.math.roundToInt

/**
 * 纯 FloatArray 矩阵乘加 + ReLU 的 4KB 有状态循环麻将推理引擎（Weight-Space Programming）。
 *
 * 严格约束：
 *  - 全部 6 套腾讯欢乐麻将规则路由（大众/国标、血战到底自动定缺、血流成河清一色/大对子、
 *    二人雀神 64 张极速池、红中赖子保护、广东推倒胡熟张防守）100% 编码在
 *    `mahjong_ar_4kb.json`（<= 1,024 浮点参数、<= 4,096 字节）权重矩阵中。
 *  - 推理核心 `inferStep()` 严禁出现任何硬编码 `if-else` 拆牌或规则分支逻辑，
 *    仅包含：Global Pooling -> Global ReLU MLP -> 1D 同花色位移拼接 ->
 *    Local ReLU MLP (T=10 循环更新持久化隐藏状态 H_state[34, 10]) -> 线性读出 Argmax。
 */
class MultiRuleMahjongBrain private constructor(
    private val T: Int,
    private val dS: Int,
    private val dL: Int,
    private val hL: Int,
    private val dG: Int,
    private val hG: Int,
    private val oG: Int,
    private val E: FloatArray,      // [34 * 6]
    private val L1: FloatArray,     // [34]
    private val L2: FloatArray,     // [34]
    private val P: FloatArray,      // [T * 4]
    private val Wg1: FloatArray,    // [dG * hG]
    private val bg1: FloatArray,    // [hG]
    private val Wg2: FloatArray,    // [hG * oG]
    private val bg2: FloatArray,    // [oG]
    private val W1: FloatArray,     // [dL * hL]
    private val b1: FloatArray,     // [hL]
    private val W2: FloatArray,     // [hL * dS]
    private val wr: FloatArray,     // [dS]
    val modeNames: List<String>,
    val modelSizeBytes: Int,
    val totalFloatParams: Int,
) {
    /** 持久化跨帧隐藏记忆矩阵 H_state[34, 10]（热切换规则时不清空） */
    private val hState = FloatArray(NUM_TILES * dS)
    private val hWork = FloatArray(NUM_TILES * dS)
    private val hNext = FloatArray(NUM_TILES * dS)

    // 预分配推理工作缓冲区，避免实时帧分析产生 GC 抖动
    private val sGlob = FloatArray(dG)
    private val zG = FloatArray(hG)
    private val gOut = FloatArray(oG)
    private val fMat = FloatArray(NUM_TILES * dL)
    private val zL = FloatArray(hL)
    private val modeOneHot = FloatArray(NUM_MODES)
    private val handIn = FloatArray(NUM_TILES)
    private val deltaIn = FloatArray(NUM_TILES)
    private val logitsOut = FloatArray(NUM_TILES)

    @Volatile
    var currentMode: Int = 0
        private set

    data class CandidateItem(
        val tileIdx: Int,
        val tileName: String,
        val tileShort: String,
        val discardLogit: Float,
        val keepScore: Float,
        val remaining: Int,
        val seen: Int,
    )

    data class AdviceResult(
        val recommendedTile: Int,
        val tileName: String,
        val logits: FloatArray,
        val remainingCounts: IntArray,
        val totalSeen: Int,
        val modeIndex: Int,
        val modeName: String,
        val keepScores: FloatArray,
        val topCandidates: List<CandidateItem>,
        val inferenceMicros: Long,
    )

    /** 规则热切换：仅修改 mode 条件门控向量，完整保留 H_state 记牌记忆。 */
    @Synchronized
    fun switchRule(mode: Int) {
        currentMode = mode.coerceIn(0, NUM_MODES - 1)
    }

    /** 开新局时重置 34x10 持久化记牌状态。 */
    @Synchronized
    fun resetGame() {
        hState.fill(0f)
    }

    /** 当前累计已记四家出牌/碰杠总数（来自 H_state[:, 0]）。 */
    @Synchronized
    fun totalSeenCount(): Int {
        var sum = 0f
        for (i in 0 until NUM_TILES) {
            sum += hState[i * dS + CH_SEEN]
        }
        return sum.roundToInt()
    }

    /** 当前 34 张牌剩余可见张数（来自 H_state[:, 1]）。 */
    @Synchronized
    fun remainingCounts(): IntArray {
        val rem = IntArray(NUM_TILES)
        for (i in 0 until NUM_TILES) {
            rem[i] = hState[i * dS + CH_REM].roundToInt().coerceIn(0, 4)
        }
        return rem
    }

    /**
     * 核心 T=10 循环矩阵推演：
     *   - zero if-else 拆牌或规则分支
     *   - 仅使用 FloatArray 乘加、1D 邻接掩码、ReLU、持久化状态回写与 Argmax。
     */
    @Synchronized
    fun inferStep(handCounts: IntArray, riverDelta: IntArray): AdviceResult {
        val t0 = System.nanoTime()

        for (m in 0 until NUM_MODES) {
            modeOneHot[m] = if (m == currentMode) 1f else 0f
        }
        for (i in 0 until NUM_TILES) {
            handIn[i] = handCounts[i].toFloat()
            deltaIn[i] = riverDelta[i].toFloat()
        }

        System.arraycopy(hState, 0, hWork, 0, hState.size)
        var curH = hWork
        var nxtH = hNext

        for (t in 0 until T) {
            // 1. Global Pooling matmul over 34 tiles -> [c_wan, c_tong, c_tiao, n_true_pair, c_hz]
            var cW = 0f
            var cP = 0f
            var cS = 0f
            var nTp = 0f
            var cHz = 0f
            for (i in 0 until NUM_TILES) {
                val eb = i * EMB_DIM
                val hb = i * dS
                val hi = handIn[i]
                cW += E[eb + 0] * hi
                cP += E[eb + 1] * hi
                cS += E[eb + 2] * hi
                cHz += E[eb + 4] * hi
                val tp = relu((curH[hb + CH_U2] - curH[hb + CH_U3]) - curH[hb + CH_WSEQ])
                nTp += tp
            }
            sGlob[0] = cW
            sGlob[1] = cP
            sGlob[2] = cS
            sGlob[3] = nTp
            sGlob[4] = cHz

            // 2. Global ReLU MLP: G_out = ReLU(ReLU(S_glob @ Wg1 + bg1) @ Wg2 + bg2)
            for (j in 0 until hG) {
                var acc = bg1[j]
                for (r in 0 until dG) {
                    acc += sGlob[r] * Wg1[r * hG + j]
                }
                zG[j] = relu(acc)
            }
            for (c in 0 until oG) {
                var acc = bg2[c]
                for (j in 0 until hG) {
                    acc += zG[j] * Wg2[j * oG + c]
                }
                gOut[c] = relu(acc)
            }

            // 3. 1D 同花色位移拼接构造局部特征矩阵 F[34, dL]
            val pb = t * NUM_PHASES
            for (i in 0 until NUM_TILES) {
                val fb = i * dL
                val hb = i * dS
                for (k in 0 until dS) {
                    fMat[fb + k] = curH[hb + k]
                }

                // i - 1
                val lm1 = if (i >= 1) L1[i - 1] else 0f
                val bm1 = if (i >= 1) (i - 1) * dS else 0
                fMat[fb + F_M1_REM] = curH[bm1 + CH_REM] * lm1
                fMat[fb + F_M1_U1] = curH[bm1 + CH_U1] * lm1
                fMat[fb + F_M1_S1] = curH[bm1 + CH_S1] * lm1

                // i + 1
                val lp1 = L1[i]
                val bp1 = if (i + 1 < NUM_TILES) (i + 1) * dS else 0
                fMat[fb + F_P1_REM] = curH[bp1 + CH_REM] * lp1
                fMat[fb + F_P1_U1] = curH[bp1 + CH_U1] * lp1
                fMat[fb + F_P1_S1] = curH[bp1 + CH_S1] * lp1

                // i - 2
                val lm2 = if (i >= 2) L2[i - 2] else 0f
                val bm2 = if (i >= 2) (i - 2) * dS else 0
                fMat[fb + F_M2_REM] = curH[bm2 + CH_REM] * lm2
                fMat[fb + F_M2_U1] = curH[bm2 + CH_U1] * lm2
                fMat[fb + F_M2_S1] = curH[bm2 + CH_S1] * lm2

                // i + 2
                val lp2 = L2[i]
                val bp2 = if (i + 2 < NUM_TILES) (i + 2) * dS else 0
                fMat[fb + F_P2_REM] = curH[bp2 + CH_REM] * lp2
                fMat[fb + F_P2_U1] = curH[bp2 + CH_U1] * lp2
                fMat[fb + F_P2_S1] = curH[bp2 + CH_S1] * lp2

                fMat[fb + F_HAND] = handIn[i]
                fMat[fb + F_DELTA] = deltaIn[i]

                val eb = i * EMB_DIM
                for (k in 0 until EMB_DIM) {
                    fMat[fb + F_WAN + k] = E[eb + k]
                }
                for (k in 0 until NUM_MODES) {
                    fMat[fb + F_M0 + k] = modeOneHot[k]
                }
                for (k in 0 until NUM_PHASES) {
                    fMat[fb + F_PH0 + k] = P[pb + k]
                }
                for (k in 0 until oG) {
                    fMat[fb + F_DQ0 + k] = gOut[k]
                }
            }

            // 4. Local ReLU MLP -> H_next = ReLU(H + ReLU(F @ W1 + b1) @ W2)
            for (i in 0 until NUM_TILES) {
                val fb = i * dL
                val hb = i * dS
                for (j in 0 until hL) {
                    var acc = b1[j]
                    for (r in 0 until dL) {
                        acc += fMat[fb + r] * W1[r * hL + j]
                    }
                    zL[j] = relu(acc)
                }
                for (c in 0 until dS) {
                    var acc = curH[hb + c]
                    for (j in 0 until hL) {
                        acc += zL[j] * W2[j * dS + c]
                    }
                    nxtH[hb + c] = relu(acc)
                }
            }

            val tmp = curH
            curH = nxtH
            nxtH = tmp
        }

        // 回写持久化隐藏状态
        System.arraycopy(curH, 0, hState, 0, hState.size)

        // 5. 线性读出 logits = H @ wr 与 argmax
        var bestIdx = 0
        var bestVal = Float.NEGATIVE_INFINITY
        val keepScores = FloatArray(NUM_TILES)
        val remCounts = IntArray(NUM_TILES)
        var totalSeen = 0f

        for (i in 0 until NUM_TILES) {
            val hb = i * dS
            var acc = 0f
            for (c in 0 until dS) {
                acc += hState[hb + c] * wr[c]
            }
            logitsOut[i] = acc
            keepScores[i] = hState[hb + CH_KEEP]
            remCounts[i] = hState[hb + CH_REM].roundToInt().coerceIn(0, 4)
            totalSeen += hState[hb + CH_SEEN]
            if (acc > bestVal) {
                bestVal = acc
                bestIdx = i
            }
        }

        val elapsedMicros = (System.nanoTime() - t0) / 1000L

        // UI 展示用：提取持牌 logits 前 3 名作为战术对比卡片（不参与决策或覆盖 argmax 结果）
        val top3 = buildTopCandidates(keepScores, remCounts)

        return AdviceResult(
            recommendedTile = bestIdx,
            tileName = TILE_NAMES[bestIdx],
            logits = logitsOut.copyOf(),
            remainingCounts = remCounts,
            totalSeen = totalSeen.roundToInt(),
            modeIndex = currentMode,
            modeName = modeNames.getOrElse(currentMode) { "模式$currentMode" },
            keepScores = keepScores,
            topCandidates = top3,
            inferenceMicros = elapsedMicros,
        )
    }

    private fun buildTopCandidates(keepScores: FloatArray, remCounts: IntArray): List<CandidateItem> {
        var i1 = -1; var v1 = Float.NEGATIVE_INFINITY
        var i2 = -1; var v2 = Float.NEGATIVE_INFINITY
        var i3 = -1; var v3 = Float.NEGATIVE_INFINITY
        for (i in 0 until NUM_TILES) {
            if (hState[i * dS + CH_U1] <= 0.5f) continue
            val v = logitsOut[i]
            when {
                v > v1 -> { i3 = i2; v3 = v2; i2 = i1; v2 = v1; i1 = i; v1 = v }
                v > v2 -> { i3 = i2; v3 = v2; i2 = i; v2 = v }
                v > v3 -> { i3 = i; v3 = v }
            }
        }
        val list = ArrayList<CandidateItem>(3)
        if (i1 >= 0) list.add(toCandidate(i1, v1, keepScores, remCounts))
        if (i2 >= 0) list.add(toCandidate(i2, v2, keepScores, remCounts))
        if (i3 >= 0) list.add(toCandidate(i3, v3, keepScores, remCounts))
        return list
    }

    private fun toCandidate(idx: Int, logit: Float, keepScores: FloatArray, remCounts: IntArray): CandidateItem =
        CandidateItem(
            tileIdx = idx,
            tileName = TILE_NAMES[idx],
            tileShort = TILE_SHORT[idx],
            discardLogit = logit,
            keepScore = keepScores[idx],
            remaining = remCounts[idx],
            seen = hState[idx * dS + CH_SEEN].roundToInt().coerceIn(0, 4),
        )

    companion object {
        const val ASSET_NAME = "mahjong_ar_4kb.json"
        const val NUM_TILES = 34
        const val NUM_MODES = 6
        const val NUM_PHASES = 4
        const val EMB_DIM = 6

        const val CH_SEEN = 0
        const val CH_REM = 1
        const val CH_DEAD = 2
        const val CH_U1 = 3
        const val CH_U2 = 4
        const val CH_U3 = 5
        const val CH_S1 = 6
        const val CH_WSEQ = 7
        const val CH_UKE = 8
        const val CH_KEEP = 9

        private const val F_M1_REM = 10
        private const val F_M1_U1 = 11
        private const val F_M1_S1 = 12
        private const val F_P1_REM = 13
        private const val F_P1_U1 = 14
        private const val F_P1_S1 = 15
        private const val F_M2_REM = 16
        private const val F_M2_U1 = 17
        private const val F_M2_S1 = 18
        private const val F_P2_REM = 19
        private const val F_P2_U1 = 20
        private const val F_P2_S1 = 21
        private const val F_HAND = 22
        private const val F_DELTA = 23
        private const val F_WAN = 24
        private const val F_M0 = 30
        private const val F_PH0 = 36
        private const val F_DQ0 = 40

        val TILE_NAMES: Array<String> = arrayOf(
            "一万", "二万", "三万", "四万", "五万", "六万", "七万", "八万", "九万",
            "一筒", "二筒", "三筒", "四筒", "五筒", "六筒", "七筒", "八筒", "九筒",
            "一条", "二条", "三条", "四条", "五条", "六条", "七条", "八条", "九条",
            "东风", "南风", "西风", "北风", "红中", "发财", "白板",
        )

        val TILE_SHORT: Array<String> = arrayOf(
            "1万", "2万", "3万", "4万", "5万", "6万", "7万", "8万", "9万",
            "1筒", "2筒", "3筒", "4筒", "5筒", "6筒", "7筒", "8筒", "9筒",
            "1条", "2条", "3条", "4条", "5条", "6条", "7条", "8条", "9条",
            "东", "南", "西", "北", "中", "发", "白",
        )

        private fun relu(x: Float): Float = if (x > 0f) x else 0f

        fun loadFromAssets(context: Context, assetName: String = ASSET_NAME): MultiRuleMahjongBrain {
            val bytes = context.assets.open(assetName).use(InputStream::readBytes)
            val jsonStr = bytes.toString(Charsets.UTF_8)
            return fromJsonString(jsonStr, bytes.size)
        }

        fun fromJsonString(jsonStr: String, rawByteSize: Int = jsonStr.toByteArray(Charsets.UTF_8).size): MultiRuleMahjongBrain {
            val obj = JSONObject(jsonStr)
            val T = obj.getInt("T")
            val dS = obj.getInt("d_s")
            val dL = obj.getInt("d_l")
            val hL = obj.getInt("h_l")
            val dG = obj.getInt("d_g")
            val hG = obj.getInt("h_g")
            val oG = obj.getInt("o_g")

            val eArr = toFloatArray(obj.getJSONArray("E"))
            val l1Arr = toFloatArray(obj.getJSONArray("L"))
            val l2Arr = FloatArray(NUM_TILES) { i ->
                if (i + 1 < NUM_TILES) l1Arr[i] * l1Arr[i + 1] else 0f
            }
            val pArr = toFloatArray(obj.getJSONArray("P"))

            val wg1Json = obj.getJSONArray("Wg1")
            val wg2Json = obj.getJSONArray("Wg2")
            val w1Json = obj.getJSONArray("W1")
            val w2Json = obj.getJSONArray("W2")

            val bg1Arr = toFloatArray(obj.getJSONArray("bg1"))
            val bg2Arr = toFloatArray(obj.getJSONArray("bg2"))
            val b1Arr = toFloatArray(obj.getJSONArray("b1"))
            val wrArr = toFloatArray(obj.getJSONArray("wr"))

            val modesJson = obj.getJSONArray("modes")
            val modes = List(modesJson.length()) { modesJson.getString(it) }

            val totalFloats =
                eArr.size + l1Arr.size + pArr.size +
                    (wg1Json.length() / 3) + bg1Arr.size +
                    (wg2Json.length() / 3) + bg2Arr.size +
                    (w1Json.length() / 3) + b1Arr.size +
                    (w2Json.length() / 3) + wrArr.size

            return MultiRuleMahjongBrain(
                T = T,
                dS = dS,
                dL = dL,
                hL = hL,
                dG = dG,
                hG = hG,
                oG = oG,
                E = eArr,
                L1 = l1Arr,
                L2 = l2Arr,
                P = pArr,
                Wg1 = unpackDense(dG, hG, wg1Json),
                bg1 = bg1Arr,
                Wg2 = unpackDense(hG, oG, wg2Json),
                bg2 = bg2Arr,
                W1 = unpackDense(dL, hL, w1Json),
                b1 = b1Arr,
                W2 = unpackDense(hL, dS, w2Json),
                wr = wrArr,
                modeNames = modes,
                modelSizeBytes = rawByteSize,
                totalFloatParams = totalFloats,
            )
        }

        private fun toFloatArray(arr: JSONArray): FloatArray =
            FloatArray(arr.length()) { idx -> arr.getDouble(idx).toFloat() }

        private fun unpackDense(rows: Int, cols: Int, flatTriplets: JSONArray): FloatArray {
            val mat = FloatArray(rows * cols)
            var idx = 0
            while (idx + 2 < flatTriplets.length()) {
                val r = flatTriplets.getInt(idx)
                val c = flatTriplets.getInt(idx + 1)
                val v = flatTriplets.getDouble(idx + 2).toFloat()
                mat[r * cols + c] += v
                idx += 3
            }
            return mat
        }
    }
}
