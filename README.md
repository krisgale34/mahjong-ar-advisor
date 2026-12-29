# 麻将 AR 军师 · 双机物理隔离 & 4KB 多规则循环权重模型

基于**权重空间编程（Weight-Space Programming / LoopedWSP）**与 **CameraX + OpenCV 4.10** 构建的 **Android 原生双机空气隔离（`0 联网`）麻将 AR 辅助 App（Kotlin）**，核心策略与记牌状态机 100% 编码在仅 **696 个浮点参数 / 3,709 字节（3.62 KB）** 的 `mahjong_ar_4kb.json` 有状态循环网络权重矩阵中。

---

## 一、 物理隔离双机架构

- **手机 A**：正常游玩腾讯欢乐麻将（无需任何修改或root）。
- **手机 B**：架设于桌面支架，运行本 App（`AndroidManifest.xml` **未声明 `INTERNET` 权限**，操作系统级保证 0 联网）：
  1. CameraX `ImageAnalysis` 10 FPS 实时捕获手机 A 画面；
  2. OpenCV 4.10 自动检测发光屏幕四角轮廓（支持手动拖拽 `TL/TR/BR/BL` 锚点微调）并透视拉平为 `1280×720` 标准视图；
  3. 高斯去摩尔纹 + LAB 空间 `CLAHE` 抗反光/高光裁剪；
  4. 裁剪腾讯欢乐麻将 14 张手牌槽位（13 张 standing + 右侧偏移摸牌槽）与四家牌河网格；
  5. `YCrCb` 肤色手指遮挡检测 + 帧间亮度突变冻结 + **连续 2 帧手牌一致防抖**；
  6. `8×8 DCT` 感知哈希（`pHash`）+ 6 维 HSV 颜色特征识别（支持一键**“快速录入牌面皮肤”**本地持久化缓存）；
  7. 将手牌与牌河增量送入纯 Kotlin `FloatArray` 矩阵乘加 + `ReLU` 循环推理核心（`T = 10`）；
  8. 通过逆透视变换矩阵 `H_std_to_cam`（`3×3`）在手机 B 取景框上渲染**赛博朋克发光 AR 瞄准框**精准套住手机 A 屏幕推荐弃牌，同步触发离线 `TextToSpeech` 语音播报（“打七万”）。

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

### 支持的 6 套腾讯欢乐麻将规则（一键热切换，保留记牌记忆）

| 模式 | 规则名称 | 权重编码机制 |
| :---: | --- | --- |
| `Mode 0` | 大众 / 国标（34 张全牌） | 均衡顺子/刻子/唯一雀头保护 + 重叠假对拆解 + 熟张安全度 |
| `Mode 1` | 四川血战到底（27 张 + 自动定缺） | 屏蔽字牌；Global ReLU MLP 精确侧抑制 `argmin` 自动定缺最少花色（缺一门后不再强拆第二色） |
| `Mode 2` | 四川血流成河（清一色 / 大对子） | 自动定缺 + 主花色 `>= 8` 张激活 `清一色` 吸附 + 强化刻子/杠牌与活对保留 |
| `Mode 3` | 二人雀神（64 张精简牌池） | 仅保留万字（0–8）与字牌（27–33），屏蔽筒/条，极速最大化进张 |
| `Mode 4` | 红中赖子（腾讯欢乐麻将主力玩法） | 万/筒/条 + `红中(31)` 赖子全局高权保护，屏蔽其余字牌 |
| `Mode 5` | 广东推倒胡 / 卡五星 | 强化熟张避炮安全度与生张中张防守权重 |

---

## 三、 工程目录结构

```text
mahjong-ar-advisor/
├── build_weights.py                              # 纯 Python 解析权重编译器 + float32 14 组单元测试
├── settings.gradle.kts / build.gradle.kts        # Gradle 8.8 / AGP 8.5.2 / Kotlin 1.9.24
├── gradlew / gradlew.bat / gradle/wrapper/       # Gradle Wrapper
└── app/
    ├── build.gradle.kts                          # CameraX 1.3.4 + OpenCV 4.10.0 + JUnit 4
    └── src/
        ├── main/
        │   ├── AndroidManifest.xml               # 仅 CAMERA + TTS_SERVICE，无 INTERNET 权限
        │   ├── assets/mahjong_ar_4kb.json        # 696 floats / 3,709 bytes 紧凑权重包
        │   ├── java/com/mahjong/aradvisor/
        │   │   ├── MultiRuleMahjongBrain.kt      # 纯 FloatArray 矩阵乘加 + ReLU 循环引擎
        │   │   ├── ScreenARVisionPipeline.kt     # 10FPS 透视矫正 / 去摩尔纹 / 遮挡防抖 / pHash+HSV
        │   │   ├── AROverlayView.kt              # 逆透视赛博朋克高亮框 + 四角拖拽 + 34牌雷达
        │   │   └── MainActivity.kt               # 半透明 HUD + 6规则热切换 + 离线 TTS 播报
        │   └── res/values/{strings,themes}.xml
        └── test/java/com/mahjong/aradvisor/
            └── MultiRuleMahjongBrainTest.kt      # JVM 端 14/14 逐位一致性单元测试
```

---

## 四、 复现与构建

```bash
# 1. 重新构造 4KB 权重并运行 Python float32 14 组规则单元测试
python3 build_weights.py

# 2. 运行 Kotlin 端 14 组单元测试并编译签名 Release APK
./gradlew testDebugUnitTest assembleRelease --no-daemon
```

> 说明：`app/build/outputs/apk/release/app-release.apk` 可直接安装至手机 B 离线使用。首次对局可点击左下角 **「快速录入牌面皮肤」** 缓存腾讯麻将牌面模板以获得最高识别准确率。

---

## 五、 GitHub Actions 自动 Release 打包

仓库已内置 [`.github/workflows/release.yml`](.github/workflows/release.yml)，支持：

1. **推送 `main` 分支**：自动校验 `build_weights.py`（`<= 4KB`、`14/14`）、运行 Kotlin JVM 单元测试并生成签名 `release` APK 上传至 Actions Artifacts。
2. **推送版本标签自动发版**：
   ```bash
   git tag v1.0.1
   git push origin v1.0.1
   ```
   自动创建 GitHub Release 并附带：
   - `mahjong-ar-advisor-vX.Y.Z-release.apk`（仅含 `arm64-v8a` / `armeabi-v7a` 真机库，约 42MB，官方 `apksigner` **v1 + v2 + v3** 全方案签名校验，可直接安装）
   - `mahjong-ar-advisor-vX.Y.Z-release.apk.sha256`
   - `mahjong_ar_4kb.json`
3. **手动触发**：在 GitHub Actions 页面运行 `Build & Release APK`（`workflow_dispatch`），可选填 `release_tag`（如 `v1.0.1`）发布正式版本。
4. **固定签名证书与自定义覆盖**：仓库内置固定签名证书 `app/keystore/mahjong-release.p12`（`SHA256withRSA`），从 `v1.2.1` 起所有版本支持直接覆盖升级（若手机装有旧版 `<= v1.2.0` 请先卸载一次）。如需使用私有证书，可在 **Settings → Secrets and variables → Actions** 配置：
   - `ANDROID_KEYSTORE_BASE64`
   - `ANDROID_KEYSTORE_PASSWORD`
   - `ANDROID_KEY_ALIAS`
   - `ANDROID_KEY_PASSWORD`

---

## 六、 v1.1.0 生产级性能与 UI/UX 深度优化

- **零分配池化视觉管线**：全链路复用 OpenCV `Mat` / 字节缓冲 / DCT 块并显式 `release()`；`U/V` 平面整块拷贝 + `8×8 DCT` 单次 bulk `get(float[])` 替代 46 万次逐像素 JNI 调用。
- **0.25× 降采样与牌河隔帧降频**：手机 A 四角检测在 `320×180` 分辨率执行（提速约 `18×`）；稳定帧每 3 帧扫描一次牌河，大幅降低手机 B 发热与功耗。
- **60/120 FPS 临界阻尼 AR 插值**：推荐弃牌框与屏幕边框帧率无关平滑追踪；`onDraw()` 零堆分配 + `LinearGradient` 缓存；拖拽锚点 `0ms` 即时响应并附带十字放大标尺与 14 槽手牌透视引导线框。
- **玻璃态指挥栏 & 拟真麻将 Hero 决策卡**：GPU `PERFORMANCE` 预览模式、Top-3 弃牌候选对比、可折叠 34 牌剩余雷达、非侵入式提示胶囊、触觉反馈、长按重置皮肤模板、`16:9 / 20:9` 全面屏手牌槽预设与内置 4 组腾讯麻将演示残局（无第二台手机亦可即刻体验）。

---

## 七、 v1.2.0 实拍识别彻底重构（根除误报遮挡与假模板）

- **彻底移除静态 `YCrCb` 肤色遮挡误报**：改为轻量 `140×36` 帧间运动瞬态防抖（静止 `100ms` 自动恢复），移除挡屏幕的中央红色警告弹窗，不再将暖色麻将牌/木桌/金色罗盘误判为手指遮挡。
- **圆角 OLED 屏幕追踪 + 近景全画幅自动回退**：改用亮屏掩码凸包极值投影提取四角，近景无外边框时自动全画幅扫描避免裁切边牌。
- **动态象牙白手牌行 & 牌河自动分割**：在 HSV 象牙白掩码上聚类主手牌行并按宽高比自动切分黏连牌块，适配微信欢乐麻将小程序与不同拍摄距离。
- **真实 34 牌白平衡抗偏色分类器（`MahjongTileClassifier.kt`）**：启动实时渲染繁/简体汉字与几何彩筒/绿条模板，采用局部 75 分位白平衡归一化 + 空间自适应 `8×10` ZNCC + 分区色度/各向异性混合匹配，支持**点击屏幕任意已识别牌面小框 1 秒绑定自定义皮肤**。



