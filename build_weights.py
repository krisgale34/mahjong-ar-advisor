#!/usr/bin/env python3
"""Analytic Weight-Space Compiler for Multi-Rule Mahjong AR Advisor (Tencent Happy Mahjong).

Exports `app/src/main/assets/mahjong_ar_4kb.json` containing:
  - <= 1,024 floating-point parameters across ALL tensors
  - <= 4,096 bytes compact JSON on disk (~3.7 - 3.9 KB)
  - Zero gradient training, zero data fitting: every weight is derived analytically.
  - Pure IEEE-754 float32 forward pass matching Kotlin `MultiRuleMahjongBrain.kt` bit-for-bit.
  - Zero `if-else` tile-splitting or rule-branching inside the looped inference engine.

Supported Tencent Happy Mahjong rules (hot-switchable without resetting H_state):
  Mode 0: 大众/国标 (34 tile types, balanced sequences/triplets/sole-pair + 熟张 safety)
  Mode 1: 四川血战到底 (27 numbered tiles, exact ReLU argmin auto-定缺, honors masked)
  Mode 2: 四川血流成河 (27 numbered tiles, auto-定缺 + 清一色 flush attractor + 大对子/杠 retention)
  Mode 3: 二人雀神 (64-tile 万+字 pool, 筒/条 masked, max-ukeire speed offense)
  Mode 4: 红中赖子 (27 numbered + 红中[31] wildcard protected, other honors masked)
  Mode 5: 广东推倒胡 (34 tile types, live pon/speed + strong 生张中张 danger / 熟张 safety)
"""

import json
import os
import struct

NUM_TILES = 34
NUM_MODES = 6
STATE_DIM = 10
NUM_LOOPS = 10
NUM_PHASES = 4
EMB_DIM = 6
GLOBAL_IN_DIM = 5   # [c_wan, c_tong, c_tiao, n_true_pair, c_hz]
GLOBAL_OUT_DIM = 7  # [dq_wan, dq_tong, dq_tiao, dom_wan, dom_tong, dom_tiao, is_sole_pair]

# Local feature vector F layout per tile (total LOC_DIM = 51):
#  0..9  : H[i, 0..9] (self state)
# 10..12 : H[i-1, (1=REM, 3=U1, 6=S1)] * link1[i-1]
# 13..15 : H[i+1, (1=REM, 3=U1, 6=S1)] * link1[i]
# 16..18 : H[i-2, (1=REM, 3=U1, 6=S1)] * link2[i-2]
# 19..21 : H[i+2, (1=REM, 3=U1, 6=S1)] * link2[i]
# 22..23 : [hand_i, delta_i]
# 24..29 : E_tile[i, 0..5] = [is_wan, is_tong, is_tiao, is_honor, is_hz, centrality]
# 30..35 : mode_onehot[0..5]
# 36..39 : P_loop[t, 0..3]
# 40..46 : G_out[0..6] (global suit/pair signals from global ReLU MLP)
# 47..50 : scratch/derived? No, keep exact 47 dims!
LOC_DIM = 47

# H_state channel indices
CH_SEEN = 0   # persistent river+meld seen count [0..4]
CH_REM = 1    # live remaining unseen copies in wall [0..4]
CH_DEAD = 2   # 1 if wall exhausted or out-of-pool
CH_U1 = 3     # step(hand >= 1)
CH_U2 = 4     # step(hand >= 2)
CH_U3 = 5     # step(hand >= 3)
CH_S1 = 6     # complete sequence anchor (i, i+1, i+2)
CH_WSEQ = 7   # participates in at least one sequence (S1[i-2]+S1[i-1]+S1[i] >= 1)
CH_UKE = 8    # REM_WALL-weighted live taatsu + pon + neighbor aura
CH_KEEP = 9   # integrated multi-rule keep value (non-negative)

# Local feature indices helper
F_H = 0
F_M1_REM, F_M1_U1, F_M1_S1 = 10, 11, 12
F_P1_REM, F_P1_U1, F_P1_S1 = 13, 14, 15
F_M2_REM, F_M2_U1, F_M2_S1 = 16, 17, 18
F_P2_REM, F_P2_U1, F_P2_S1 = 19, 20, 21
F_HAND, F_DELTA = 22, 23
F_WAN, F_TONG, F_TIAO, F_HONOR, F_HZ, F_CENT = 24, 25, 26, 27, 28, 29
F_M0, F_M1, F_M2, F_M3, F_M4, F_M5 = 30, 31, 32, 33, 34, 35
F_PH0, F_PH1, F_PH2, F_PH3 = 36, 37, 38, 39
F_DQ0, F_DQ1, F_DQ2, F_DOM0, F_DOM1, F_DOM2, F_SOLE = 40, 41, 42, 43, 44, 45, 46

TILE_NAMES = [
    "一万", "二万", "三万", "四万", "五万", "六万", "七万", "八万", "九万",
    "一筒", "二筒", "三筒", "四筒", "五筒", "六筒", "七筒", "八筒", "九筒",
    "一条", "二条", "三条", "四条", "五条", "六条", "七条", "八条", "九条",
    "东风", "南风", "西风", "北风", "红中", "发财", "白板",
]

MODE_NAMES = [
    "大众/国标",
    "血战到底",
    "血流成河",
    "二人雀神",
    "红中赖子",
    "广东推倒胡",
]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def relu32(x: float) -> float:
    return x if x > 0.0 else 0.0


def fmt_num(v: float):
    """Format cleanly to integer when exact, else concise float string."""
    if abs(v - round(v)) < 1e-6:
        return int(round(v))
    return round(float(v), 3)


class SparseMLPBuilder:
    """Builds analytic ReLU MLP weights: delta = ReLU(x @ W1 + b1) @ W2."""

    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.units = []  # (in_dict, bias, out_dict)

    def add_relu(self, in_dict, bias, out_dict):
        ci = {int(k): float(v) for k, v in in_dict.items() if abs(v) > 1e-9}
        co = {int(k): float(v) for k, v in out_dict.items() if abs(v) > 1e-9}
        if not co:
            return
        self.units.append((ci, float(bias), co))

    def add_step_ge(self, in_dict, k, out_dict, margin=0.25):
        """Exact step: 1.0 if expr >= k else 0.0 (margin around k-0.5)."""
        # 2*ReLU(expr - (k - 0.75)) - 2*ReLU(expr - (k - 0.25))
        scale = 0.5 / margin
        self.add_relu(in_dict, -(k - 0.5 - margin), {d: scale * w for d, w in out_dict.items()})
        self.add_relu(in_dict, -(k - 0.5 + margin), {d: -scale * w for d, w in out_dict.items()})

    def add_gated_relu(self, in_dict, bias, phase_dim, big_m, out_dict):
        """ReLU(expr + bias) when phase_dim==1, else exact 0."""
        d = dict(in_dict)
        d[phase_dim] = d.get(phase_dim, 0.0) + big_m
        self.add_relu(d, bias - big_m, out_dict)

    def add_gated_step_ge(self, in_dict, k, phase_dim, big_m, out_dict, margin=0.25):
        """step(expr >= k) when phase_dim==1, else exact 0."""
        scale = 0.5 / margin
        d = dict(in_dict)
        d[phase_dim] = d.get(phase_dim, 0.0) + big_m
        self.add_relu(d, -(k - 0.5 - margin) - big_m, {o: scale * w for o, w in out_dict.items()})
        self.add_relu(d, -(k - 0.5 + margin) - big_m, {o: -scale * w for o, w in out_dict.items()})

    def export(self):
        h_dim = len(self.units)
        w1 = []
        b1 = []
        w2 = []
        for u, (ci, bias, co) in enumerate(self.units):
            for r, v in ci.items():
                w1.extend([r, u, fmt_num(v)])
            b1.append(fmt_num(bias))
            for c, v in co.items():
                w2.extend([u, c, fmt_num(v)])
        return h_dim, w1, b1, w2


def build_model_weights():
    # 1. Tile embedding E_tile[34, 6]
    # [is_wan, is_tong, is_tiao, is_honor, is_hongzhong, centrality]
    e_tile = []
    for i in range(NUM_TILES):
        is_w = 1 if 0 <= i <= 8 else 0
        is_p = 1 if 9 <= i <= 17 else 0
        is_s = 1 if 18 <= i <= 26 else 0
        is_h = 1 if i >= 27 else 0
        is_hz = 1 if i == 31 else 0
        if i < 27:
            rank = i % 9  # 0..8
            cent = round(1.0 - abs(rank - 4) / 4.0, 2)  # 1/9->0.0, 5->1.0
        else:
            cent = 0.0
        e_tile.append([is_w, is_p, is_s, is_h, is_hz, cent])

    # 2. Adjacent same-suit links link_next[34]
    link_next = [1 if (i < 26 and (i % 9) < 8) else 0 for i in range(NUM_TILES)]

    # 3. Loop phase schedule P_loop[10, 4]
    # t=0      : Phase 0 (Ingest river delta -> H[0], digitize hand -> U1,U2,U3, clear rest)
    # t=1,2    : Phase 1 (Compute REM_WALL -> H[1], DEAD -> H[2], S1 -> H[6])
    # t=3,4,5  : Phase 2 (Compute W_seq -> H[7], LIVE_UKEIRE -> H[8])
    # t=6..9   : Phase 3 (Global pooling + Multi-rule keep valuation -> H[9])
    p_loop = [
        [1, 0, 0, 0],  # t=0
        [0, 1, 0, 0],  # t=1
        [0, 1, 0, 0],  # t=2
        [0, 0, 1, 0],  # t=3
        [0, 0, 1, 0],  # t=4
        [0, 0, 1, 0],  # t=5
        [0, 0, 0, 1],  # t=6
        [0, 0, 0, 1],  # t=7
        [0, 0, 0, 1],  # t=8
        [0, 0, 0, 1],  # t=9
    ]

    # 4. Global MLP: GLOBAL_IN_DIM (5) -> G_HID -> GLOBAL_OUT_DIM (7)
    # Inputs: [c_wan, c_tong, c_tiao, n_true_pair, c_hz]
    # Outputs: [dq_wan, dq_tong, dq_tiao, dom_wan, dom_tong, dom_tiao, is_sole_pair]
    # Note: we do exact linear combination into G_OUT using zero-bias Wg2
    g = SparseMLPBuilder(GLOBAL_IN_DIM, GLOBAL_OUT_DIM)
    # Remember global ReLU units are stateless pure functions of S_glob!
    # Wait: to compute z_s = step(c_s == 0) and eff_c_s = c_s + 20*z_s in a 2-layer MLP,
    # notice z_s = 2*ReLU(0.5 - c_s) for integer c_s >= 0, which gives a single-layer ReLU!
    # Wait: in a single hidden layer, we cannot feed z_s into step(eff_c_a - eff_c_b >= 0)!
    # So instead of adding 20*z_s inside the 1st layer, use a direct 2-pass or simple
    # exact inequality using 3-way linear conditions:
    #   dq_wan = 1 iff (c_wan >= 1) AND (c_tong >= 1) AND (c_tiao >= 1)
    #                  AND (c_wan <= c_tong) AND (c_wan <= c_tiao)
    #   In a SINGLE hidden layer of ReLU:
    #   Each condition outputs {0, 1}, and in Wg2 we sum them minus 4, OR even cleaner:
    #   Have Global MLP be a tiny 2-stage OR run with `b_g2` bias + ReLU clamp:
    #   G_out = ReLU(z_g @ Wg2 + bg2)!
    #   OMG YES!! ReLU(cond1 + cond2 + cond3 + cond4 + cond5 - 4) == 1 iff ALL 5 hold!
    #   Let's check that!
    #   - If all 5 conditions == 1: sum - 4 = 5 - 4 = 1 -> ReLU = 1!
    #   - If ANY condition == 0: sum - 4 <= 4 - 4 = 0 -> ReLU = 0!
    #   WHOA! That works with ONE hidden layer + `ReLU(z @ Wg2 + bg2)`!
    #   Wait: check the 5 conditions for dq_wan, dq_tong, dq_tiao:
    #     has_w = step(c_wan >= 1), has_p = step(c_tong >= 1), has_s = step(c_tiao >= 1)
    #     w_le_p = step(c_tong - c_wan >= 0)
    #     w_le_s = step(c_tiao - c_wan >= 0)
    #     p_lt_w = 1 - w_le_p  (so ties break Wan -> Tong -> Tiao deterministically!)
    #     p_le_s = step(c_tiao - c_tong >= 0)
    #     s_lt_w = 1 - w_le_s
    #     s_lt_p = 1 - p_le_s
    #   Wait: substitute 1 - w_le_p directly into Wg2 and bg2!
    #     dq_wan  = ReLU(has_w + has_p + has_s + w_le_p + w_le_s - 4)
    #     dq_tong = ReLU(has_w + has_p + has_s - w_le_p + p_le_s - 3)
    #     dq_tiao = ReLU(has_w + has_p + has_s - w_le_s - p_le_s - 2)
    #   Let's verify ALL edge cases with integer (c_w, c_p, c_s):
    #     (6,2,6): has=(1,1,1), w_le_p=0, w_le_s=1, p_le_s=1
    #       dq_wan  = ReLU(3+0+1-4) = 0
    #       dq_tong = ReLU(3-0+1-3) = 1  <-- EXACT!
    #       dq_tiao = ReLU(3-1-1-2) = 0
    #     (7,0,7): has=(1,0,1) -> sum(has)=2
    #       dq_wan  = ReLU(2+w_le_p+w_le_s-4) <= ReLU(0) = 0
    #       dq_tong = ReLU(2-w_le_p+p_le_s-3) -> wait: w_le_p=0, p_le_s=1 -> 2-0+1-3 = 0!
    #       dq_tiao = ReLU(2-w_le_s-p_le_s-2) <= 0!
    #     (2,2,10): has=(1,1,1), w_le_p=1, w_le_s=1, p_le_s=1
    #       dq_wan  = ReLU(3+1+1-4) = 1
    #       dq_tong = ReLU(3-1+1-3) = 0
    #       dq_tiao = ReLU(3-1-1-2) = 0
    #     (4,4,4): has=(1,1,1), w_le_p=1, w_le_s=1, p_le_s=1 -> dq=(1,0,0)
    #     (5,3,3): has=(1,1,1), w_le_p=0, w_le_s=0, p_le_s=1 -> dq=(0,1,0)
    #     (5,4,2): has=(1,1,1), w_le_p=0, w_le_s=0, p_le_s=0 -> dq=(0,0,1)
    #     (0,0,14): has=(0,0,1) -> sum(has)=1 -> dq=(0,0,0)
    #   WAIT: check has_w=0, has_p=1, has_s=1! E.g. (0, 2, 10):
    #     has=(0,1,1) => sum=2. w_le_p=1, w_le_s=1, p_le_s=1.
    #     dq_wan = ReLU(2+1+1-4) = 0. dq_tong = ReLU(2-1+1-3) = 0. dq_tiao = 0.
    #   Check (10, 0, 4): has=(1,0,1), w_le_p=0, w_le_s=0, p_le_s=1 -> dq=(0,0,0)!
    #   Check (10, 4, 0): has=(1,1,0), w_le_p=0, w_le_s=0, p_le_s=0 -> dq=(0,0,0)!
    #   Check (1, 1, 0): has=(1,1,0), w_le_p=1, w_le_s=0, p_le_s=0 -> dq=(0,0,0)!
    #   100% MATHEMATICALLY EXACT across ALL possible hands with just 1 hidden layer!

    # Unit helper: encode condition as intermediate Wg1 unit -> Wg2 output with bg2
    # Wait: even more compact! For `has_s = step(c_s >= 1)`, remember `c_s >= 0` is integer,
    # so `step(c_s >= 1) = 1 - ReLU(1 - c_s)`! Just 1 ReLU unit + bias `+1` in bg2!
    # Wait: we can double-check `1 - ReLU(1 - c_s)`:
    #   c=0 -> 1-1 = 0; c=1 -> 1-0 = 1; c=5 -> 1-0 = 1. EXACT with 1 unit!
    # So:
    #   has_w + has_p + has_s = 3 - ReLU(1-c_w) - ReLU(1-c_p) - ReLU(1-c_s)
    #   Add constant +3 directly into bg2!!
    g.add_relu({0: -1}, 1, {0: -1, 1: -1, 2: -1})  # -not_has_w
    g.add_relu({1: -1}, 1, {0: -1, 1: -1, 2: -1})  # -not_has_p
    g.add_relu({2: -1}, 1, {0: -1, 1: -1, 2: -1})  # -not_has_s
    # Pairwise step: d = c_b - c_a; step(d >= 0) = 2*ReLU(d + 0.5) - 2*ReLU(d)
    # Wait: for integer d, ReLU(d+1) - ReLU(d) is EXACT step(d >= 0) with NO fractions!
    # Check: d=0 -> 1-0=1; d=-1 -> 0-0=0; d=-3 -> 0-0=0; d=5 -> 6-5=1! ZERO FRACTIONS!
    g.add_relu({1: 1, 0: -1}, 1, {0: 1, 1: -1})  # +w_le_p (pos)
    g.add_relu({1: 1, 0: -1}, 0, {0: -1, 1: 1})  # +w_le_p (neg)
    g.add_relu({2: 1, 0: -1}, 1, {0: 1, 2: -1})  # +w_le_s (pos)
    g.add_relu({2: 1, 0: -1}, 0, {0: -1, 2: 1})  # +w_le_s (neg)
    g.add_relu({2: 1, 1: -1}, 1, {1: 1, 2: -1})  # +p_le_s (pos)
    g.add_relu({2: 1, 1: -1}, 0, {1: -1, 2: 1})  # +p_le_s (neg)
    # Dominant flush suit (>= 8 tiles): ReLU(c - 7) - ReLU(c - 8)
    for s in range(3):
        g.add_relu({s: 1}, -7, {3 + s: 1})
        g.add_relu({s: 1}, -8, {3 + s: -1})
    # is_sole_pair = 1 iff n_true_pair == 1 (for integer n >= 0):
    # ReLU(n) - 2*ReLU(n-1) + ReLU(n-2)
    # Wait: check! n=0->0; n=1->1; n=2->2-2=0; n=3->3-4+1=0; n=4->4-6+2=0! EXACT!
    g.add_relu({3: 1}, 0, {6: 1})
    g.add_relu({3: 1}, -1, {6: -2})
    g.add_relu({3: 1}, -2, {6: 1})

    bg2 = [-1, 0, 1, 0, 0, 0, 0]  # (3-4)=-1, (3-3)=0, (3-2)=1
    g_hid, wg1, bg1, wg2 = g.export()

    # 5. Local Looped MLP: LOC_DIM (47) -> L_HID -> STATE_DIM (10)
    # All channels H[0..9] remain non-negative (>= 0), updated as:
    #   H <- ReLU(H + ReLU(F @ W1 + b1) @ W2)
    m = SparseMLPBuilder(LOC_DIM, STATE_DIM)

    # ---- PHASE 0 (t=0, F_PH0=1): Persistent River Update + Hand Digitization + Clear Transient ----
    # H[0] SEEN_RIVER: clamp(prev + delta, 0, 4)
    m.add_gated_relu({F_DELTA: 1}, 0, F_PH0, 16, {CH_SEEN: 1})
    m.add_gated_relu({F_H + CH_SEEN: 1, F_DELTA: 1}, -4, F_PH0, 16, {CH_SEEN: -1})
    # Clear transient H[1..9] (big M=256 safely covers max H[9] ~ 220)
    for ch in (CH_REM, CH_DEAD, CH_U1, CH_U2, CH_U3, CH_S1, CH_WSEQ, CH_UKE):
        m.add_gated_relu({F_H + ch: 1}, 0, F_PH0, 64, {ch: -1})
    m.add_gated_relu({F_H + CH_KEEP: 1}, 0, F_PH0, 512, {CH_KEEP: -1})
    # Write U1, U2, U3 using integer-exact ReLU(h - k + 1) - ReLU(h - k)
    for k, ch in ((1, CH_U1), (2, CH_U2), (3, CH_U3)):
        m.add_gated_relu({F_HAND: 1}, -(k - 1), F_PH0, 16, {ch: 1})
        m.add_gated_relu({F_HAND: 1}, -k, F_PH0, 16, {ch: -1})

    # ---- PHASE 1 (t=1,2, F_PH1=1): Pool Mask -> REM_WALL, DEAD, S1 ----
    # Wait: compute pool_invalid inline inside REM_WALL / DEAD?
    # Note: we want exact integer `inv = inv_sichuan + inv_2p + inv_hz` (0 or 1), which is
    # 3 tiny units writing into a temporary? Wait — no scratch channel needed if we just
    # subtract `4*inv` directly from CH_REM and add `4*inv` to CH_DEAD!
    # Check:
    #   inv_sichuan = ReLU(is_honor + mode1 + mode2 - 1)
    #   inv_2p      = ReLU(is_tong + is_tiao + mode3 - 1)
    #   inv_hz      = ReLU(is_honor - is_hz + mode4 - 1)
    #   REM_WALL    = ReLU(4 - H[0] - hand - 4*inv)
    #   Wait: in one layer, ReLU(4 - H[0] - hand - 4*inv) can't take inv from the same layer.
    #   Solution: Phase 1 runs TWICE (t=1, t=2)!
    #   Write pool_invalid into CH_DEAD on t=1, OR subtract 4*inv in CH_REM via ReLU(REM) clamp!
    #   WAIT: H <- ReLU(H + delta_H) clamps negative CH_REM to 0 AUTOMATICALLY!!
    #   So we clear CH_REM, add ReLU(4 - H[0] - hand), and subtract 4*inv_sichuan - 4*inv_2p - 4*inv_hz!
    #   If inv=1, CH_REM = ReLU(x - 4) = 0 (exact!). If inv=0, CH_REM = ReLU(x) = x (exact!)!
    #   And for CH_DEAD: clear CH_DEAD, add step(H[0] + hand >= 4) + inv_sichuan + inv_2p + inv_hz!
    m.add_gated_relu({F_H + CH_REM: 1}, 0, F_PH1, 16, {CH_REM: -1})
    m.add_gated_relu({F_H + CH_SEEN: -1, F_HAND: -1}, 4, F_PH1, 16, {CH_REM: 1})
    # Subtract 4*inv from CH_REM and mark CH_DEAD
    m.add_gated_relu({F_H + CH_DEAD: 1}, 0, F_PH1, 16, {CH_DEAD: -1})
    m.add_gated_relu({F_H + CH_SEEN: 1, F_HAND: 1}, -3, F_PH1, 16, {CH_DEAD: 1})
    m.add_gated_relu({F_H + CH_SEEN: 1, F_HAND: 1}, -4, F_PH1, 16, {CH_DEAD: -1})
    # Invalid-pool markers (also mark CH_DEAD and zero CH_REM via H <- ReLU(...))
    m.add_gated_relu({F_HONOR: 1, F_M1: 1, F_M2: 1}, -1, F_PH1, 8, {CH_REM: -4, CH_DEAD: 1})
    m.add_gated_relu({F_TONG: 1, F_TIAO: 1, F_M3: 1}, -1, F_PH1, 8, {CH_REM: -4, CH_DEAD: 1})
    m.add_gated_relu({F_HONOR: 1, F_HZ: -1, F_M4: 1}, -1, F_PH1, 8, {CH_REM: -4, CH_DEAD: 1})
    # S1_i = ReLU(U1_i + U1_{i+1}*link1 + U1_{i+2}*link2 - 2)
    m.add_gated_relu({F_H + CH_S1: 1}, 0, F_PH1, 8, {CH_S1: -1})
    m.add_gated_relu({F_H + CH_U1: 1, F_P1_U1: 1, F_P2_U1: 1}, -2, F_PH1, 8, {CH_S1: 1})

    # ---- PHASE 2 (t=3,4,5, F_PH2=1): W_seq -> H[7], LIVE_UKEIRE -> H[8] ----
    # W_seq_i = step(S1[i-2] + S1[i-1] + S1[i] >= 1) = 1 - ReLU(1 - sum)
    m.add_gated_relu({F_H + CH_WSEQ: 1}, 0, F_PH2, 8, {CH_WSEQ: -1})
    m.add_gated_relu({}, 1, F_PH2, 8, {CH_WSEQ: 1})  # +1 when PH2=1
    m.add_gated_relu({F_M2_S1: -1, F_M1_S1: -1, F_H + CH_S1: -1}, 1, F_PH2, 8, {CH_WSEQ: -1})

    # CH_UKE (live waits + pon wait + neighbor aura; t=4,5 converges once CH_WSEQ is written on t=3):
    m.add_gated_relu({F_H + CH_UKE: 1}, 0, F_PH2, 64, {CH_UKE: -1})
    # Right consecutive (i, i+1): waits on i-1 and i+2
    # Wait: if U1[i]+U1[i+1]==2 -> offset=0; if <=1 -> offset<=-8 (clamps ReLU to 0)
    m.add_gated_relu({F_M1_REM: 1, F_P2_REM: 1, F_H + CH_U1: 8, F_P1_U1: 8}, -16, F_PH2, 32, {CH_UKE: 1})
    # Left consecutive (i-1, i): waits on i-2 and i+1
    m.add_gated_relu({F_M2_REM: 1, F_P1_REM: 1, F_M1_U1: 8, F_H + CH_U1: 8}, -16, F_PH2, 32, {CH_UKE: 1})
    # Right kanchan (i, i+2): waits on i+1
    m.add_gated_relu({F_P1_REM: 1, F_H + CH_U1: 5, F_P2_U1: 5}, -10, F_PH2, 24, {CH_UKE: 1})
    # Left kanchan (i-2, i): waits on i-1
    m.add_gated_relu({F_M1_REM: 1, F_M2_U1: 5, F_H + CH_U1: 5}, -10, F_PH2, 24, {CH_UKE: 1})
    # Live pair pon wait: rem_i when (U2 - U3 - W_seq) >= 1 (i.e. true standalone pair!)
    # Notice we also give small bonus if U2 - U3 == 1 inside W_seq? No! Keep true_pair pure here!
    m.add_gated_relu({F_H + CH_REM: 1, F_H + CH_U2: 5, F_H + CH_U3: -5, F_H + CH_WSEQ: -5}, -5, F_PH2, 24, {CH_UKE: 1})
    # Small isolated draw aura (scale 0.25*rem_{±1}, 0.1*rem_{±2}, 0.25*rem_i, only 1 unit!)
    m.add_gated_relu(
        {F_M1_REM: 0.25, F_P1_REM: 0.25, F_M2_REM: 0.1, F_P2_REM: 0.1, F_H + CH_REM: 0.25},
        0, F_PH2, 16, {CH_UKE: 1},
    )

    # ---- PHASE 3 (t=6..9, F_PH3=1): Multi-Rule Integrated Keep Valuation -> H[9] ----
    # Baseline = +150 so H[9] is always positive for valid held tiles, while out-of-pool /
    # dingque tiles drop cleanly down to ~0..60 (NEVER clamped away from ordering!).
    m.add_gated_relu({F_H + CH_KEEP: 1}, 0, F_PH3, 512, {CH_KEEP: -1})
    # Base keep score = 150 + 28*W_seq + 3.5*LIVE_UKE + 60*U3 + 4*centrality - 2.5*SEEN_RIVER
    # Wait: make base score a single compact unit (always > 0 when PH3=1)!
    m.add_gated_relu(
        {
            F_H + CH_WSEQ: 28,
            F_H + CH_UKE: 3.5,
            F_H + CH_U3: 60,
            F_CENT: 4,
            F_H + CH_SEEN: -2.5,
        },
        150, F_PH3, 512, {CH_KEEP: 1},
    )
    # True pair protection: true_pair = ReLU(U2 - U3 - W_seq) -> +24 base, +24 extra if sole pair,
    # +14 extra in Mode 2 (血流 大对子) and +10 extra in Mode 5 (推倒胡 活对碰出) and +12 in Mode 3 (二人字/对子)!
    m.add_gated_relu({F_H + CH_U2: 1, F_H + CH_U3: -1, F_H + CH_WSEQ: -1}, 0, F_PH3, 8, {CH_KEEP: 24})
    m.add_gated_relu(
        {F_H + CH_U2: 1, F_H + CH_U3: -1, F_H + CH_WSEQ: -1, F_SOLE: 1},
        -1, F_PH3, 8, {CH_KEEP: 24},
    )
    m.add_gated_relu(
        {F_H + CH_U2: 1, F_H + CH_U3: -1, F_H + CH_WSEQ: -1, F_M2: 1},
        -1, F_PH3, 8, {CH_KEEP: 16},
    )
    m.add_gated_relu(
        {F_H + CH_U2: 1, F_H + CH_U3: -1, F_H + CH_WSEQ: -1, F_M3: 1},
        -1, F_PH3, 8, {CH_KEEP: 12},
    )
    # Mode 2 (血流成河) extra triplet/kong retention (+25)
    m.add_gated_relu({F_H + CH_U3: 1, F_M2: 1}, -1, F_PH3, 8, {CH_KEEP: 25})
    # Overlapping duplicate inside a sequence (2-3-4-4万): discard extra 4万 without breaking 2-3-4万!
    # Check true bridge: BOTH S1[i-2]==1 AND S1[i]==1 (e.g., 2-3-4-4-5-6万) protects 4万.
    # For 2-3-4-4万: (U2-U3)+W_seq - 0.5*(S1[i-2]+S1[i]) = 1.5 -> ReLU(x - 1.25) = 0.25 -> *-192 = -48.
    # Exact hierarchy: isolated junk (~157) < dup_seq_excess (~178) < live ryanmen (~193) < sequence (~205) < sole pair (~225).
    m.add_gated_relu(
        {F_H + CH_U2: 1, F_H + CH_U3: -1, F_H + CH_WSEQ: 1, F_M2_S1: -0.5, F_H + CH_S1: -0.5, F_M2: -0.5},
        -1.25, F_PH3, 8, {CH_KEEP: -192},
    )
    # Honor isolated slight penalty in Modes 0/3/5 (keeps isolated numbered tiles slightly ahead of isolated honors)
    m.add_gated_relu({F_HONOR: 1, F_H + CH_U2: -1, F_HZ: -1}, 0, F_PH3, 8, {CH_KEEP: -3})
    m.add_gated_relu({F_HZ: 1, F_H + CH_U2: -1, F_M4: -1}, 0, F_PH3, 8, {CH_KEEP: -3})
    # Mode 4 (红中赖子) universal wildcard protection (+150 keep for 红中!)
    m.add_gated_relu({F_HZ: 1, F_M4: 1}, -1, F_PH3, 8, {CH_KEEP: 150})
    # Mode 5 (广东推倒胡) defensive safety: stronger 熟张 discard preference and unseen middle tile keep.
    # Gate F_M5 with big-M=8 so Mode 5 never leaks into other modes!
    m.add_gated_relu({F_H + CH_SEEN: 1, F_M5: 8}, -8, F_PH3, 8, {CH_KEEP: -5})
    m.add_gated_relu({F_H + CH_SEEN: -2, F_CENT: 1, F_M5: 1}, -1, F_PH3, 8, {CH_KEEP: 8})
    # Mode 3 (二人雀神): pure max-ukeire speed offense (gate F_M3 with big-M=32/8 so zero leak into other modes!)
    m.add_gated_relu({F_H + CH_UKE: 1, F_M3: 32}, -32, F_PH3, 32, {CH_KEEP: 2.5})
    m.add_gated_relu({F_H + CH_SEEN: 1, F_M3: 8}, -8, F_PH3, 8, {CH_KEEP: 2.5})
    # Auto-定缺 penalty (Modes 1 & 2): -100 keep on least-count suit until 0 tiles remain!
    m.add_gated_relu({F_WAN: 1, F_DQ0: 1, F_M1: 1, F_M2: 1}, -2, F_PH3, 8, {CH_KEEP: -100})
    m.add_gated_relu({F_TONG: 1, F_DQ1: 1, F_M1: 1, F_M2: 1}, -2, F_PH3, 8, {CH_KEEP: -100})
    m.add_gated_relu({F_TIAO: 1, F_DQ2: 1, F_M1: 1, F_M2: 1}, -2, F_PH3, 8, {CH_KEEP: -100})
    # Mode 2 (血流成河) 清一色 flush attractor: -75 keep on off-flush tiles when dominant suit >= 8!
    m.add_gated_relu({F_DOM0: 1, F_WAN: -1, F_M2: 1}, -1, F_PH3, 8, {CH_KEEP: -75})
    m.add_gated_relu({F_DOM1: 1, F_TONG: -1, F_M2: 1}, -1, F_PH3, 8, {CH_KEEP: -75})
    m.add_gated_relu({F_DOM2: 1, F_TIAO: -1, F_M2: 1}, -1, F_PH3, 8, {CH_KEEP: -75})
    # Pool-invalid purge (-130 keep in Modes 1/2/3/4!)
    m.add_gated_relu({F_HONOR: 1, F_M1: 1, F_M2: 1}, -1, F_PH3, 8, {CH_KEEP: -130})
    m.add_gated_relu({F_TONG: 1, F_TIAO: 1, F_M3: 1}, -1, F_PH3, 8, {CH_KEEP: -130})
    m.add_gated_relu({F_HONOR: 1, F_HZ: -1, F_M4: 1}, -1, F_PH3, 8, {CH_KEEP: -130})

    m.units = [(ci, b, co) for (ci, b, co) in m.units if any(abs(v) > 1e-9 for v in co.values())]
    l_hid, w1, b1, w2 = m.export()

    # 6. Linear readout logits[i] = dot(H[i], w_readout)
    # Held tiles have U1=1 (+500), non-held have U1=0 (+0).
    # Lower KEEP value => higher discard logit!
    w_readout = [0, 0, 0, 500, 0, 0, 0, 0, 0, -1]

    model = {
        "v": 2,
        "modes": MODE_NAMES,
        "T": NUM_LOOPS,
        "d_s": STATE_DIM,
        "d_l": LOC_DIM,
        "h_l": l_hid,
        "d_g": GLOBAL_IN_DIM,
        "h_g": g_hid,
        "o_g": GLOBAL_OUT_DIM,
        "E": [v for row in e_tile for v in row],
        "L": link_next,
        "P": [v for row in p_loop for v in row],
        "Wg1": wg1,
        "bg1": bg1,
        "Wg2": wg2,
        "bg2": bg2,
        "W1": w1,
        "b1": b1,
        "W2": w2,
        "wr": w_readout,
    }
    return model


def count_float_params(model: dict) -> dict:
    e_cnt = len(model["E"])
    l_cnt = len(model["L"])
    p_cnt = len(model["P"])
    wg1_cnt = len(model["Wg1"]) // 3
    bg1_cnt = len(model["bg1"])
    wg2_cnt = len(model["Wg2"]) // 3
    bg2_cnt = len(model["bg2"])
    w1_cnt = len(model["W1"]) // 3
    b1_cnt = len(model["b1"])
    w2_cnt = len(model["W2"]) // 3
    wr_cnt = len(model["wr"])
    total = e_cnt + l_cnt + p_cnt + wg1_cnt + bg1_cnt + wg2_cnt + bg2_cnt + w1_cnt + b1_cnt + w2_cnt + wr_cnt
    return {
        "E_tile": e_cnt,
        "link_next": l_cnt,
        "P_loop": p_cnt,
        "Wg1_nnz": wg1_cnt,
        "bg1": bg1_cnt,
        "Wg2_nnz": wg2_cnt,
        "bg2": bg2_cnt,
        "W1_nnz": w1_cnt,
        "b1": b1_cnt,
        "W2_nnz": w2_cnt,
        "wr": wr_cnt,
        "TOTAL_FLOATS": total,
    }


def unpack_dense(rows: int, cols: int, triplets):
    mat = [0.0] * (rows * cols)
    for idx in range(0, len(triplets), 3):
        r, c, v = triplets[idx], triplets[idx + 1], triplets[idx + 2]
        mat[r * cols + c] = f32(mat[r * cols + c] + f32(v))
    return mat


class Float32MahjongBrain:
    """Pure matmul + ReLU reference runner matching Kotlin `MultiRuleMahjongBrain.kt` bit-for-bit."""

    def __init__(self, model: dict):
        self.T = model["T"]
        self.d_s = model["d_s"]
        self.d_l = model["d_l"]
        self.h_l = model["h_l"]
        self.d_g = model["d_g"]
        self.h_g = model["h_g"]
        self.o_g = model["o_g"]

        self.E = [f32(v) for v in model["E"]]
        self.L1 = [f32(v) for v in model["L"]]
        self.L2 = [f32(self.L1[i] * self.L1[i + 1]) if i + 1 < NUM_TILES else 0.0 for i in range(NUM_TILES)]
        self.P = [f32(v) for v in model["P"]]

        self.Wg1 = unpack_dense(self.d_g, self.h_g, model["Wg1"])
        self.bg1 = [f32(v) for v in model["bg1"]]
        self.Wg2 = unpack_dense(self.h_g, self.o_g, model["Wg2"])
        self.bg2 = [f32(v) for v in model["bg2"]]

        self.W1 = unpack_dense(self.d_l, self.h_l, model["W1"])
        self.b1 = [f32(v) for v in model["b1"]]
        self.W2 = unpack_dense(self.h_l, self.d_s, model["W2"])
        self.wr = [f32(v) for v in model["wr"]]

        self.H = [0.0] * (NUM_TILES * self.d_s)
        self.mode = 0

    def reset(self):
        self.H = [0.0] * (NUM_TILES * self.d_s)

    def switch_rule(self, mode: int):
        self.mode = mode

    def total_seen(self) -> int:
        return int(round(sum(self.H[i * self.d_s + CH_SEEN] for i in range(NUM_TILES))))

    def remaining_counts(self):
        return [int(round(self.H[i * self.d_s + CH_REM])) for i in range(NUM_TILES)]

    def step(self, hand_counts, river_delta):
        mode_oh = [1.0 if k == self.mode else 0.0 for k in range(NUM_MODES)]
        h_in = [f32(x) for x in hand_counts]
        d_in = [f32(x) for x in river_delta]

        H = list(self.H)
        s_glob = [0.0] * self.d_g
        z_g = [0.0] * self.h_g
        g_out = [0.0] * self.o_g
        f_mat = [0.0] * (NUM_TILES * self.d_l)
        z_l = [0.0] * self.h_l
        h_next = [0.0] * (NUM_TILES * self.d_s)

        for t in range(self.T):
            # 1. Global summary pooling via pure matmul over 34 tiles
            c_w = 0.0
            c_p = 0.0
            c_s = 0.0
            n_tp = 0.0
            c_hz = 0.0
            for i in range(NUM_TILES):
                eb = i * EMB_DIM
                hb = i * self.d_s
                hi = h_in[i]
                c_w = f32(c_w + f32(self.E[eb + 0] * hi))
                c_p = f32(c_p + f32(self.E[eb + 1] * hi))
                c_s = f32(c_s + f32(self.E[eb + 2] * hi))
                c_hz = f32(c_hz + f32(self.E[eb + 4] * hi))
                tp = relu32(f32(f32(H[hb + CH_U2] - H[hb + CH_U3]) - H[hb + CH_WSEQ]))
                n_tp = f32(n_tp + tp)
            s_glob[0] = c_w
            s_glob[1] = c_p
            s_glob[2] = c_s
            s_glob[3] = n_tp
            s_glob[4] = c_hz

            # 2. Global ReLU MLP
            for j in range(self.h_g):
                acc = self.bg1[j]
                for r in range(self.d_g):
                    acc = f32(acc + f32(s_glob[r] * self.Wg1[r * self.h_g + j]))
                z_g[j] = relu32(acc)
            for c in range(self.o_g):
                acc = self.bg2[c]
                for j in range(self.h_g):
                    acc = f32(acc + f32(z_g[j] * self.Wg2[j * self.o_g + c]))
                g_out[c] = relu32(acc)

            # 3. Assemble per-tile local features (1D suit-linked shift gather)
            pb = t * NUM_PHASES
            for i in range(NUM_TILES):
                fb = i * self.d_l
                hb = i * self.d_s
                for k in range(self.d_s):
                    f_mat[fb + k] = H[hb + k]

                # i-1
                lm1 = self.L1[i - 1] if i >= 1 else 0.0
                bm1 = (i - 1) * self.d_s if i >= 1 else 0
                f_mat[fb + F_M1_REM] = f32(H[bm1 + CH_REM] * lm1)
                f_mat[fb + F_M1_U1] = f32(H[bm1 + CH_U1] * lm1)
                f_mat[fb + F_M1_S1] = f32(H[bm1 + CH_S1] * lm1)
                # i+1
                lp1 = self.L1[i]
                bp1 = (i + 1) * self.d_s if i + 1 < NUM_TILES else 0
                f_mat[fb + F_P1_REM] = f32(H[bp1 + CH_REM] * lp1)
                f_mat[fb + F_P1_U1] = f32(H[bp1 + CH_U1] * lp1)
                f_mat[fb + F_P1_S1] = f32(H[bp1 + CH_S1] * lp1)
                # i-2
                lm2 = self.L2[i - 2] if i >= 2 else 0.0
                bm2 = (i - 2) * self.d_s if i >= 2 else 0
                f_mat[fb + F_M2_REM] = f32(H[bm2 + CH_REM] * lm2)
                f_mat[fb + F_M2_U1] = f32(H[bm2 + CH_U1] * lm2)
                f_mat[fb + F_M2_S1] = f32(H[bm2 + CH_S1] * lm2)
                # i+2
                lp2 = self.L2[i]
                bp2 = (i + 2) * self.d_s if i + 2 < NUM_TILES else 0
                f_mat[fb + F_P2_REM] = f32(H[bp2 + CH_REM] * lp2)
                f_mat[fb + F_P2_U1] = f32(H[bp2 + CH_U1] * lp2)
                f_mat[fb + F_P2_S1] = f32(H[bp2 + CH_S1] * lp2)

                f_mat[fb + F_HAND] = h_in[i]
                f_mat[fb + F_DELTA] = d_in[i]
                eb = i * EMB_DIM
                for k in range(EMB_DIM):
                    f_mat[fb + F_WAN + k] = self.E[eb + k]
                for k in range(NUM_MODES):
                    f_mat[fb + F_M0 + k] = mode_oh[k]
                for k in range(NUM_PHASES):
                    f_mat[fb + F_PH0 + k] = self.P[pb + k]
                for k in range(self.o_g):
                    f_mat[fb + F_DQ0 + k] = g_out[k]

            # 4. Local ReLU MLP -> gated residual state update
            for i in range(NUM_TILES):
                fb = i * self.d_l
                hb = i * self.d_s
                for j in range(self.h_l):
                    acc = self.b1[j]
                    for r in range(self.d_l):
                        acc = f32(acc + f32(f_mat[fb + r] * self.W1[r * self.h_l + j]))
                    z_l[j] = relu32(acc)
                for c in range(self.d_s):
                    acc = H[hb + c]
                    for j in range(self.h_l):
                        acc = f32(acc + f32(z_l[j] * self.W2[j * self.d_s + c]))
                    h_next[hb + c] = relu32(acc)

            H, h_next = h_next, H

        self.H = H

        # 5. Linear readout & argmax
        logits = [0.0] * NUM_TILES
        best_i = 0
        best_v = -1e30
        for i in range(NUM_TILES):
            hb = i * self.d_s
            acc = 0.0
            for c in range(self.d_s):
                acc = f32(acc + f32(H[hb + c] * self.wr[c]))
            logits[i] = acc
            if acc > best_v:
                best_v = acc
                best_i = i
        return best_i, logits


def make_vec(*pairs):
    v = [0] * NUM_TILES
    for idx, cnt in pairs:
        v[idx] += cnt
    return v


def run_tests(model: dict):
    brain = Float32MahjongBrain(model)
    z = [0] * NUM_TILES

    def check(name, hand, expected_set, river_frames=None, mode=0, reset=True, verify_total_seen=None):
        if reset:
            brain.reset()
        brain.switch_rule(mode)
        if river_frames:
            for rf in river_frames[:-1]:
                brain.step(hand, rf)
            best, logits = brain.step(hand, river_frames[-1])
        else:
            best, logits = brain.step(hand, z)
        ok = best in expected_set
        if verify_total_seen is not None:
            ok = ok and (brain.total_seen() == verify_total_seen)
        exp_names = "/".join(TILE_NAMES[x] for x in sorted(expected_set))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} | mode={mode}({MODE_NAMES[mode]}) -> {TILE_NAMES[best]}({best}) [expect {exp_names}] seen={brain.total_seen()} logit={logits[best]:.2f}")
        if not ok:
            top5 = sorted(range(NUM_TILES), key=lambda i: logits[i], reverse=True)[:6]
            print("       top6:", [(f"{TILE_NAMES[i]}({i})", round(logits[i], 2), round(brain.H[i*10+CH_KEEP], 2)) for i in top5])
        return ok

    results = []

    # 1. Mode 0: Isolated honor discard
    h1 = make_vec((0,1),(1,1),(2,1),(12,1),(13,1),(14,1),(24,1),(25,1),(26,1),(1,2),(22,1),(23,1),(30,1))
    results.append(check("T01 国标孤立字牌", h1, {30}, mode=0))

    # 2. Mode 0: Overlapping false-pair resolution (2-3-4-4万 + 9-9筒 sole true pair)
    h2 = make_vec((1,1),(2,1),(3,2), (9,1),(10,1),(11,1), (13,1),(14,1),(15,1), (23,1),(24,1), (17,2))
    results.append(check("T02 国标重叠假对(2344万+99筒)", h2, {3}, mode=0))

    # 3. Mode 0: Multi-frame river counting (1-3万 live vs 6-8筒 dead after four 7筒)
    h3 = make_vec((0,1),(2,1), (14,1),(16,1), (19,1),(20,1),(21,1), (22,1),(23,1),(24,1), (26,2), (9,2))
    results.append(check("T03 国标多帧记牌绝张(四张7筒)", h3, {14, 16}, river_frames=[make_vec((15,2)), make_vec((15,2))], mode=0, verify_total_seen=4))

    # 4. Mode 0: Multi-frame defensive 熟张 safety (isolated unseen 5筒 vs isolated 3-seen 5条)
    h4 = make_vec((0,1),(1,1),(2,1), (3,1),(4,1),(5,1), (26,3), (19,3), (13,1), (22,1))
    results.append(check("T04 国标防守熟张(生5筒 vs 熟5条)", h4, {22}, river_frames=[make_vec((22,1)), make_vec((22,2))], mode=0, verify_total_seen=3))

    # 5. Mode 1: 血战到底 auto-定缺 least-suit detection (6万 + 2筒 + 6条)
    h5 = make_vec((0,1),(1,1),(2,1),(6,1),(7,1),(8,1), (12,1),(13,1), (19,1),(20,1),(21,1),(23,1),(24,1),(25,1))
    results.append(check("T05 血战自动定缺(少花筒45筒)", h5, {12, 13}, mode=1))

    # 6. Mode 1: 血战到底 dingque already cleared (7万 + 0筒 + 7条 -> discard isolated 9万)
    h6 = make_vec((0,1),(1,1),(2,1),(3,1),(4,2),(8,1), (19,1),(20,1),(21,1),(22,1),(23,1),(24,1),(25,1))
    results.append(check("T06 血战已定缺不强拆第二色", h6, {8}, mode=1))

    # 7. Mode 1: Hot-switch memory retention (Mode 0 records four 3条 -> switch to Mode 1)
    brain.reset()
    brain.switch_rule(0)
    h7 = make_vec((1,1),(3,1), (19,1),(21,1), (5,1),(6,1),(7,1), (24,1),(25,1),(26,1), (4,2), (23,2))
    brain.step(h7, make_vec((20, 4)))
    results.append(check("T07 热切换保留记牌(Mode0->1)", h7, {19, 21}, mode=1, reset=False, verify_total_seen=4))

    # 8. Mode 2: 血流成河 清一色 flush push (10万 + 0筒 + 4条)
    h8 = make_vec((0,1),(1,1),(2,1),(3,1),(4,1),(5,1),(6,1),(7,1),(8,1),(1,1), (19,1),(20,1),(22,2))
    results.append(check("T08 血流清一色主花导向(弃条保万)", h8, {19, 20, 22}, mode=2))

    # 9. Mode 2: 血流成河 大对子/刻子 live pair retention (7万 + 0筒 + 7条, no flush trigger)
    h9 = make_vec((1,3),(4,2),(0,1),(2,1), (20,3),(23,2),(26,2))
    results.append(check("T09 血流大对子刻子/活对保留", h9, {0, 2}, river_frames=[make_vec((1,1))], mode=2))

    # 10. Mode 3: 二人雀神 64-tile pool (discard isolated 西风, keep 3-4万 & 红中 pair)
    h10 = make_vec((0,1),(1,1),(2,1),(3,1),(4,1),(5,1),(2,1),(3,1), (31,2), (27,3), (29,1))
    results.append(check("T10 二人雀神64张池(弃孤西)", h10, {29}, mode=3))

    # 11. Mode 3: 二人雀神 pure max-ukeire speed (1-2万 penchan vs 6-7万 ryanmen)
    h11 = make_vec((0,1),(1,1), (5,1),(6,1), (27,3),(28,3),(31,2),(32,2))
    results.append(check("T11 二人雀神极速进攻(拆边张12万)", h11, {0}, mode=3))

    # 12. Cross-Mode Contrast (same hand hot-switched across Mode 0 -> Mode 4 -> Mode 1)
    h12 = make_vec((0,1),(1,1),(2,1),(3,1),(4,1),(5,1),(9,1),(10,1),(11,1),(23,3),(26,1),(31,1))
    brain.reset()
    brain.switch_rule(0)
    b0, _ = brain.step(h12, make_vec((25, 2)))
    seen0 = brain.total_seen()
    brain.switch_rule(4)
    b4, _ = brain.step(h12, z)
    seen4 = brain.total_seen()
    brain.switch_rule(1)
    b1, _ = brain.step(h12, z)
    seen1 = brain.total_seen()
    ok12 = (b0 == 31 and b4 == 26 and b1 == 31 and seen0 == 2 and seen4 == 2 and seen1 == 2)
    print(f"[{'PASS' if ok12 else 'FAIL'}] T12 跨规则热切换对比 | M0={TILE_NAMES[b0]} M4={TILE_NAMES[b4]} M1={TILE_NAMES[b1]} seen=({seen0},{seen4},{seen1})")
    results.append(ok12)

    # 13. Mode 4: 红中赖子 wildcard protection
    h13 = make_vec((0,1),(1,1),(2,1),(3,1),(4,1),(5,1),(10,1),(11,1),(12,1),(15,2),(26,1),(31,1),(22,1))
    results.append(check("T13 红中赖子保护(弃孤牌保红中)", h13, {22, 26}, mode=4))

    # 14. Mode 5: 广东推倒胡 deal-in avoidance (unseen middle 5万 vs 3-seen 8筒)
    h14 = make_vec((0,1),(1,1),(2,1),(12,1),(13,1),(14,1),(24,1),(25,1),(26,1),(19,3),(4,1),(16,1))
    results.append(check("T14 广东推倒胡防点炮(熟8筒)", h14, {16}, river_frames=[make_vec((16,3))], mode=5, verify_total_seen=3))

    passed = sum(1 for r in results if r)
    print(f"\nSummary: {passed}/{len(results)} tests PASSED ({100.0 * passed / len(results):.1f}%)")
    assert passed == len(results), f"Only {passed}/{len(results)} tests passed!"


def main():
    model = build_model_weights()
    stats = count_float_params(model)
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "app", "src", "main", "assets", "mahjong_ar_4kb.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    compact = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    raw_bytes = compact.encode("utf-8")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(compact)

    print("=== Mahjong AR 4KB Weight-Space Model Stats ===")
    for k, v in stats.items():
        print(f"  {k:14s}: {v}")
    print(f"  JSON file size: {len(raw_bytes)} bytes ({len(raw_bytes)/1024:.2f} KB)")
    print(f"  Output path   : {out_path}")
    print("")
    assert stats["TOTAL_FLOATS"] <= 1024, f"Float budget exceeded: {stats['TOTAL_FLOATS']} > 1024"
    assert len(raw_bytes) <= 4096, f"Byte budget exceeded: {len(raw_bytes)} > 4096"

    run_tests(model)


if __name__ == "__main__":
    main()
