# 麻将军师 · 同机无损识屏与手势控制（v2.0.0）

基于**权重空间编程（Weight-Space Programming / LoopedWSP）**的 **Android 原生同机悬浮控制 App（Kotlin）**。自 `v2.0.0` 起已彻底放弃双机摄像头拍摄方案（受反光、偏色、畸变影响），改为**直接安装于游戏同一台安卓设备**：无损抓屏 + 零遮挡悬浮空心外框 + 一键/自动上滑或双击出牌。

核心策略与记牌状态机仍 100% 编码在仅 **696 个浮点参数 / 3,709 字节（3.62 KB）** 的 `mahjong_ar_4kb.json` 有状态循环网络权重矩阵中，且 `AndroidManifest.xml` **未声明 `INTERNET` 权限**，操作系统级保证 **0 联网**。

---

## 一、 v2.0.0 同机无损架构

- **彻底移除 CameraX 与 OpenCV（~40 MB 冗余库）**：安装包从 `42 MB` 精简至 **`~4.5 MB`** 全架构通用包（兼容 `arm64-v8a` / `armeabi-v7a` / `x86` / `x86_64` 真机、平板与电脑模拟器）。
- **双无损截屏引擎**：
  1. **引擎 A（推荐，Android 11+ / API 30+ 免录屏弹窗）**：`MahjongAccessibilityService` 调用 `takeScreenshot()` 抓取无损 `HardwareBuffer`（自适应 `~2 FPS` 轮询退避）。
  2. **引擎 B（通用，Android 8.0–15 高速流）**：`ScreenCaptureService`（`MediaProjection` + `ImageReader RGBA_8888` `5 FPS`，符合 Android 14/15 `FOREGROUND_SERVICE_MEDIA_PROJECTION` 规范）。
- **物理触控代打（`dispatchGesture`）**：
  - 支持 **`SWIPE_UP`（上滑出牌，默认）** 与 **`DOUBLE_TAP`（双击出牌，补偿抬起偏移）**。
  - 支持 **`⚡代打`（单次手动触发）** 与 **`自动:开`（安全自动代打）**：仅在轮到自己出牌（`count % 3 == 2` 或右侧摸牌间隙）、连续 2 帧一致、满足 `0.8s / 1.2s / 2.0s` 思考延迟且距上次出牌 `>= 1800ms` 时触发。
- **双窗口零画面污染悬浮层（`TYPE_APPLICATION_OVERLAY`）**：
  - **Window 1（`FloatingTargetOverlayView`）**：全屏穿透，仅在牌面外扩 `3dp` 画空心细框（**内部 0 填充**），牌名与「打XX」指示箭头严格置于牌顶上方，绝不污染截屏识别。
  - **Window 2（`FloatingControlPod`）**：可拖动紧凑控制胶囊，含 `⚡代打`、`自动:关/开`、`规则`（6 规则热切换保留记牌）、`校准`（点牌 1 秒绑定自定义皮肤）、`新局`、`雷达`（可折叠 34 牌剩余条）、`音`（离线 TTS）与 `✕`。
- **控制中心与横屏仿真沙盒（`MainActivity.kt`）**：三项权限实时状态卡片 + 内置 14 张仿真《欢乐麻将》横屏牌桌（支持手动/自动上滑消牌并补摸），无需进游戏即可端到端自测。

---

## 二、 4KB 多规则循环权重模型（`mahjong_ar_4kb.json`）

| 指标 | 实测值 | 约束 |
| --- | ---: | ---: |
| 总浮点参数量 | **696** floats | `<= 1,024` floats |
| 紧凑 JSON 体积 | **3,709 bytes (3.62 KB)** | `<= 4,096` bytes |
| 循环步数 `T` | **10**（4 相位门控 `P_loop[10, 4]`） | `T = 10` |
| 持久化隐藏状态 | `H_state[34, 10]` | 热切换不清空 |
| 推理硬编码 `if-else` 拆牌 | **0** | 严禁硬编码 |
| 单元测试通过率 | **14 / 14 (100%)** | 100% |

### 支持的 6 套腾讯欢乐麻将规则

| 模式 | 规则名称 | 权重编码机制 |
| :---: | --- | --- |
| `Mode 0` | 大众 / 国标（34 张全牌） | 均衡顺子/刻子/唯一雀头保护 + 重叠假对拆解 + 熟张安全度 |
| `Mode 1` | 四川血战到底（27 张 + 自动定缺） | 屏蔽字牌；Global ReLU MLP 精确侧抑制自动定缺最少花色 |
| `Mode 2` | 四川血流成河（清一色 / 大对子） | 自动定缺 + 主花色 `>= 8` 张激活清一色吸附 + 强化刻子/杠牌保留 |
| `Mode 3` | 二人雀神（64 张精简牌池） | 仅保留万字（0–8）与字牌（27–33），屏蔽筒/条 |
| `Mode 4` | 红中赖子（腾讯欢乐麻将主力玩法） | 万/筒/条 + `红中(31)` 赖子全局高权保护 |
| `Mode 5` | 广东推倒胡 / 卡五星 | 强化熟张避炮安全度与生张中张防守权重 |

---

## 三、 工程目录结构

```text
mahjong-ar-advisor/
├── build_weights.py                              # 纯 Python 解析权重编译器 + float32 14 组单元测试
├── .github/workflows/release.yml                 # 自动单测 + zipalign + apksigner v1+v2+v3 + Release 发布
└── app/
    ├── build.gradle.kts                          # 纯 Kotlin 精简依赖 + 固定 PKCS12 v1+v2+v3 签名
    ├── keystore/mahjong-release.p12              # 固定发布签名证书（SHA256withRSA）
    └── src/
        ├── main/
        │   ├── AndroidManifest.xml               # 悬浮窗/无障碍/录屏流权限，无 INTERNET
        │   ├── assets/mahjong_ar_4kb.json        # 696 floats / 3,709 bytes 紧凑权重包
        │   ├── java/com/mahjong/aradvisor/
        │   │   ├── MultiRuleMahjongBrain.kt      # 纯 FloatArray 矩阵乘加 + ReLU 循环引擎
        │   │   ├── MahjongTileClassifier.kt      # 34 牌白平衡分类 + 倒角切缝 + 纯 Kotlin 牌河检测
        │   │   ├── ScreenFrameAnalyzer.kt        # 无损 Bitmap 手牌/牌河分析与出牌回合判定
        │   │   ├── MahjongAccessibilityService.kt# API 30+ 免弹窗截屏与上滑/双击手势注入
        │   │   ├── ScreenCaptureService.kt       # Android 8–15 MediaProjection 5 FPS 录屏流
        │   │   ├── FloatingTargetOverlayView.kt  # 零污染空心外框穿透标记层
        │   │   ├── FloatingOverlayManager.kt     # 拖动胶囊 + 34 牌雷达 + 悬浮校准弹窗
        │   │   ├── OnDeviceAdvisorController.kt  # 双引擎调度 + 自动代打状态机 + 离线 TTS
        │   │   └── MainActivity.kt               # 权限控制中心 + 横屏 14 张仿真沙盒
        │   └── res/
        │       ├── drawable/ic_launcher.xml
        │       ├── xml/accessibility_service_config.xml
        │       └── values/{strings,themes}.xml
        └── test/java/com/mahjong/aradvisor/
            ├── MultiRuleMahjongBrainTest.kt
            └── MahjongVisionClassifierTest.kt
```

---

## 四、 构建与发布

```bash
# 1. 验证 4KB 权重及 14 组多规则单元测试
python3 build_weights.py

# 2. 运行 JVM 单元测试并构建签名 Release APK
./gradlew testDebugUnitTest assembleRelease --no-daemon
```

### 安装说明
- 从 GitHub **Releases → Assets** 直接下载 `mahjong-ar-advisor-v2.0.0-release.apk`（仅 `~4.5 MB`，官方 `apksigner` **v1 + v2 + v3** 全方案签名校验）。
- 固定签名证书与 `v1.2.1` 一致，**`v1.2.1` 用户可直接覆盖升级**；若装有 `<= v1.2.0`，请先卸载旧版本一次。
- 若使用 `Settings → Secrets and variables → Actions` 自定义证书，可配置 `ANDROID_KEYSTORE_BASE64`、`ANDROID_KEYSTORE_PASSWORD`、`ANDROID_KEY_ALIAS`、`ANDROID_KEY_PASSWORD`。
