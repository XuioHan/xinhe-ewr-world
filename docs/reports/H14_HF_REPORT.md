# `H14_HF` 迭代报告：通用动作规划、物体级保真度与攻克 `T2`（5/5 严格门禁全绿）

> **版本标签**：`H14_HF`（承接 `H13_HF`）  
> **测试状态**：全量离线回归 **`153 passed`**（`148` 既有 + `5` 新增 `H14` 单测）  
> **核心结果**：现有 5 个核心真实视频样例（`T1–T5`）实现 **`5/5` 通过严格 `FutureWorldJudge` 真实视频对齐门禁**、**`25/25` 扰动稳健性（DR）通过**、**`0` 相对比例警告**、**峰值穿透 `≤ 3.21mm`**（其中 `T2` 从 `8.53mm` 降至 **`0.69mm`**）。

---

## 1. 版本总览：`H13_HF → H14_HF` 三大升级

| 支柱 | 核心能力 | 关键实现 |
| --- | --- | --- |
| **1. 攻克 `T2`（5/5 严格过线）** | 解决 Google Robot 关抽屉 `SweptIoU`/`EdgeCorr` 未过线及拉手穿透问题 | 前景底座默认迁移至 `(0.34, -0.34, 0.0)`、`google_robot` 肩高 `0.34m`、`close_drawer` 实时拉手外表面偏移（handle standoff）避让 |
| **2. 多阶段动作链与前缀节奏** | 支持多原语串联组合任务，并从前缀帧估计运动节奏对齐未来 rollout | `TaskProgramSpec.skill_steps[]`（完全向后兼容单步 `skill_type`）、新增 `retract/wait`、`estimate_prefix_motion_pacing`（严格前缀-only，零未来泄漏） |
| **3. 轻量精细物体与拉手资产库** | 沿用视觉/物理分离思路增强高频桌面物体与抽屉拉手细节 | 新增 [object_asset_library.py](../../sim/object_asset_library.py)，纯 Python 内联 `<mesh vertex=... face=.../>` + 参数化覆盖件，强制 `contype="0" conaffinity="0" mass="0" density="0"` |

---

## 2. `H13_HF` vs `H14_HF` 量化对比总表（T1–T5）

数据来源：[h13_summary.json](../../harness_runs/h13_menagerie_proportions/h13_summary.json)（`T1/T4` 取 `H13` live，`T2/T3/T5` 取 `part_a`）与 [h14_summary.json](../../harness_runs/h14_general_planning_assets/h14_summary.json)。

| 样例 | 版本 | Grade (Score) | Ground | DR | EdgeCorr | SweptIoU | PeakPen (mm) | Pacing | PropWarns | 严格门禁 |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | --- | :---: | :---: |
| `t1_droid_marker_pot` | H13 | A (`83.43`) | `62.1` | `5/5` | `0.163` | `0.518` | `1.73` | — | `0` | PASS |
| `t1_droid_marker_pot` | **H14** | **A (`84.8`)** | **`63.2`** | **`5/5`** | **`0.174`** | **`0.522`** | `3.21` | `front_loaded` | **`0`** | **PASS** |
| `t2_fractal_close_drawer` | H13 | FAIL (`77.71`) | `59.7` | `5/5` | `0.139` ❌ | `0.090` ❌ | `3.87`（旧底座中间态 `8.53`） | — | `0` | FAIL |
| `t2_fractal_close_drawer` | **H14** | **B (`80.9`)** | **`61.9`** | **`5/5`** | **`0.159`** ✅ | **`0.148`** ✅ | **`0.69`** | `front_loaded` | **`0`** | **PASS** |
| `t3_bridge_cheese_cloth` | H13 | S (`87.70`) | `69.8` | `5/5` | `0.190` | `0.494` | `0.79` | — | `0` | PASS |
| `t3_bridge_cheese_cloth` | **H14** | **S (`87.8`)** | **`69.8`** | **`5/5`** | **`0.192`** | **`0.499`** | **`0.79`** | `uniform` | **`0`** | **PASS** |
| `t4_droid_round_pen_bowl` | H13 | S (`92.05`) | `91.1` | `5/5` | `0.483` | `0.313` | `2.05` | — | `0` | PASS |
| `t4_droid_round_pen_bowl` | **H14** | **S (`91.9`)** | **`90.9`** | **`5/5`** | **`0.481`** | **`0.315`** | **`2.05`** | `back_loaded` | **`0`** | **PASS** |
| `t5_fractal_push_can` | H13 | S (`88.39`) | `75.9` | `5/5` | `0.196` | `0.320` | `0.60` | — | `0` | PASS |
| `t5_fractal_push_can` | **H14** | **A (`86.4`)** | **`73.5`** | **`5/5`** | **`0.173`** | **`0.322`** | **`0.65`** | `front_loaded` | **`0`** | **PASS** |

- **总体严格门禁通过率**：`4/5 (80%)` → **`5/5 (100%)`**。
- **`T2` 核心突破**：`SweptIoU` `0.090 → 0.148`（`+64.4%`），`EdgeCorr` `0.139 → 0.159`（`+14.4%`），综合分 `77.71 → 80.9`（`Grade FAIL → B`），峰值穿透降至 **`0.69mm`**。
- 注：`T5` 在 `H14` 中保留 `5/5 DR` 与 `0.65mm` 穿透，因短时域 `front_loaded` 节奏微调导致分数小幅波动（`88.39 → 86.4`），仍稳居 `Grade A`。

---

## 3. 关键根因排查与工程细节

### 3.1 `T2`（Google Robot 关抽屉）双根因与修复
1. **移动底盘/头部视角偏高偏侧**：
   - 旧实现将 `right_front` 固定底座放在 `(0.42, -0.14, 0.0)`，仿真运动掩码质心 `cy=0.380`，而真实视频前景运动区域质心为 `cy=0.668`（臂从右下前景进入）。
   - 修复：在 [hf_constants.py](../../harness/hf_constants.py) 将 `MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR` 设为 `(0.34, -0.34, 0.0)`，在 [high_fidelity.py](../../sim/high_fidelity.py) 对 `google_robot` + `right_front` 使用肩高 `0.34m`，使上臂与夹爪自然落入右下前景。同时在 [hf_resilience.py](../../harness/hf_resilience.py) 的前缀对齐校准器中新增 3 组前景底座候选微调。
2. **关抽屉末段穿透拉手 `8.53mm`**：
   - 切换前景底座后实测暴露出旧 `close_drawer` 控制律将目标设到 `closed_f + 0.014 * pdir`，直接穿过 `drawer_active_handle` 外表面（位于抽屉面板前方约 `26mm`），导致 `finger_r_pad <-> drawer_active_handle` 峰值穿透 `8.53mm > 8.0mm`。
   - 修复：实时测量 `drawer_active_handle` 沿 `-pdir` 的外表面距离 `handle_standoff`，按 `contact_pos` / `shut_pos` 外表面贴合推进并在 `dq <= 0.010` 时停止加压，峰值穿透从 `8.53mm` 骤降至 **`0.69mm`**（`5/5 DR`）。

### 3.2 视觉几何零惯量扰动（修复 `test_h11` 穿透 `8.39mm → 0.44mm`）
- **现象**：首次接入 `object_asset_library.py` 时，虽然所有 `objdet_*` / `contdet_*` 均设置了 `contype="0" conaffinity="0"`，但 `test_h11_adaptive_and_grounding.py` 中 `marker` 的峰值穿透从 `0.44mm` 跳升至 `8.39mm`。
- **根因**：旧辅助函数给视觉几何附加了 `mass="0.0005"`。由于 `MultiPartObjectSpec` 未显式写死 `<inertial>`，6 个偏心视觉几何（总重 `0.003kg`）改变了 `marker` 刚体的质心与惯量主轴。
- **修复**：在 [object_asset_library.py](../../sim/object_asset_library.py) 的 `_emit_visual_geom` 中强制写入 `mass="0" density="0"`，实现真正的零碰撞、零质心、零惯量扰动；并在 [test_h14_planning_assets_and_t2.py](../../tests/test_h14_planning_assets_and_t2.py) 锁定 `assert g.attrib.get("mass") == "0"`。

### 3.3 多阶段动作链 `skill_steps[]` 与前缀节奏对齐
- **`SkillStepSpec` 与 `TaskProgramSpec` 向后兼容扩展**：支持 `pick_and_place / pick_up / close_drawer / open_drawer / push_object / sweep_waypoints / retract / wait` 多步串联；当 `skill_steps=[]` 时与单步 `skill_type` 行为完全一致。步间切换时自动重置 `step_cache` 并从实时 MuJoCo 状态截取新起点，保证确定性回放误差 `< 1e-12`。
- **容错与抗作弊闭环**：[hf_resilience.py](../../harness/hf_resilience.py) 对 `skill_steps[]` 执行目标/容器模糊绑定与容差钳制；[future_world_judge.py](../../evaluation/future_world_judge.py) 对每一步的 `goal_tolerance` 执行 `<= 0.068m` 抗作弊检查，未放宽任何既有严格门槛。
- **短时域 `auto_prefix` 保守相位映射（修复 `T5 DR 2/5 → 5/5`）**：初版 `front_loaded` 将 `[0, 1]` 压缩至 `[0.0, 0.90]`，在 `T5`（`1.7s`）上加快了摇篮抓持滑移段，使 DR 掉至 `2/5`。改为短时域（`< 2.5s`）仅做 `[0.96, 1.05]` 温和 `gamma` 微调且不裁剪尾窗口后，`T5` 恢复 **`5/5 DR`、`PeakPen=0.65mm`**。

---

## 4. 轻量 `contype=0` 物体与拉手资产库覆盖

新建 [object_asset_library.py](../../sim/object_asset_library.py)，无需外部 `.obj/.stl` 文件，纯 Python 内联生成光滑旋转体与圆环网格（`vertex` + 显式三角 `face` 索引）：

- **容器（`HollowContainerSpec.asset_preset`）**：
  - `mug`：釉面唇边圆环、底座圈、内底阴影盘、3 胶囊 C 型手柄
  - `cup`：杯口高光圆环、底座圈、内底阴影盘
  - `bowl` / `pot` / `pan`：斜切/金属唇边圆环、外圈装饰带、底座圈、内底阴影盘
- **物体（`MultiPartObjectSpec.asset_preset`）**：
  - `bottle`：旋转体渐缩肩颈罩、金属颈环、瓶盖冠、瓶身标签带、底座圈
  - `can`：上下压边银环、内凹顶盖、金属拉环、中腰条纹带
  - `pen` / `marker`：渐缩金属笔头锥、笔尖、橡胶握套、金属笔夹、笔帽接缝环、尾塞
  - `cloth`：缝边饰条
  - `none`：干净回退为原始物理几何
- **抽屉拉手（`DrawerCabinetSpec.handle_style`）**：
  - `bar_pull`（默认）：底板 + 左右金属支座 + 圆润金属横杆 + 抽屉面板上下倒角饰条
  - `recessed_pull`：内凹暗槽 + 底部金属扣沿
  - `simple_box`：干净回退

---

## 5. 文件改动清单与红线核查

| 文件 | 操作 | 说明 |
| --- | --- | --- |
| [harness/hf_constants.py](../../harness/hf_constants.py) | 修改 | 升级 `HARNESS_VERSION="H14_HF"`，新增前景底座/拉手偏移/节奏边界与 `CANONICAL_H14_PLAYBOOK` |
| [sim/object_asset_library.py](../../sim/object_asset_library.py) | 新增 | 轻量纯 Python `contype=0, mass=0` 物体与抽屉拉手视觉资产库 |
| [sim/high_fidelity.py](../../sim/high_fidelity.py) | 修改 | `right_front` 底座与肩高修正、`close_drawer` handle standoff、`SkillStepSpec`/`skill_steps[]`/节奏映射、接入资产库 |
| [harness/high_fidelity_loop.py](../../harness/high_fidelity_loop.py) | 修改 | 新增前缀-only `estimate_prefix_motion_pacing`，接入 `rollout_autonomous_task` 并精简更新系统提示 |
| [harness/hf_resilience.py](../../harness/hf_resilience.py) | 修改 | 解析/模糊绑定/容差钳制 `skill_steps[]`、`asset_preset`、`handle_style`；前景底座前缀微调 |
| [evaluation/future_world_judge.py](../../evaluation/future_world_judge.py) | 修改 | 抗作弊检查覆盖 `skill_steps[].goal_tolerance`；DR 支持多步抽屉判定 |
| [tests/test_h13_proportions_and_menagerie.py](../../tests/test_h13_proportions_and_menagerie.py) | 修改 | 版本号断言兼容 `H1*_HF` |
| [tests/test_h14_planning_assets_and_t2.py](../../tests/test_h14_planning_assets_and_t2.py) | 新增 | 5 项离线单测（多步链、前缀节奏、资产库 `contype=0/mass=0`、T2 零穿透 5/5 DR、Judge 抗作弊） |
| [scripts/run_h14_general_planning_and_assets.py](../../scripts/run_h14_general_planning_and_assets.py) | 新增 | `$0` 5 视频严格基准与看板/T2 对比图（支持可选 live T2） |
| [scripts/render_h14_demo_showcase.py](../../scripts/render_h14_demo_showcase.py) | 新增 | `$0` 5 视频 MP4/GIF、资产库近景图、多步链动画生成脚本 |

**红线核查**：
- 冻结契约文件 `ewr/schema.py`、`sim/world.py`、`validators/pipeline.py`：**零修改**（`git diff --stat` 为空）；`harness/promote.py` 保持会话前状态未触碰。
- 严格防泄题：节奏估计与前缀微调仅读取前缀帧 `0..t_cut` 与 `prefix_actions`。
- 仓库卫生：未引入任何外部大文件或二进制网格，`assets/menagerie/` 未改动。

---

## 6. Demo 资产索引与重现命令

- **5 视频总览看板**：`harness_runs/h14_general_planning_assets/h14_flagship_5videos_dashboard.png`
- **T2 攻克前后对比图**：`harness_runs/h14_general_planning_assets/h14_t2_before_after_compare.png`
- **5 视频 Real-vs-Sim 合集 MP4**：`harness_runs/h14_general_planning_assets/h14_flagship_5videos_demo.mp4`
- **单视频分屏 GIF**：`harness_runs/h14_general_planning_assets/t{1..5}_*_h14.gif`
- **物体与拉手资产库近景图**：`harness_runs/h14_general_planning_assets/h14_object_assets_gallery.png`
- **多阶段 `skill_steps[]` 串联动画**：`harness_runs/h14_general_planning_assets/h14_multistage_chain_demo.gif`

```powershell
# 1. 重跑全量离线单测
Set-Location d:\新荷计划; .\.venv\Scripts\python.exe -m pytest -q tests

# 2. 重跑 H14 5视频 $0 基准
Set-Location d:\新荷计划; .\.venv\Scripts\python.exe scripts/run_h14_general_planning_and_assets.py --skip-live

# 3. 重生成全套 Demo 视频/GIF/画廊
Set-Location d:\新荷计划; .\.venv\Scripts\python.exe scripts/render_h14_demo_showcase.py
```

下一步可按既定路线进入 **`H15_HF`（自动 RSI 进化闭环与等预算冻结对比，E2/E7）**，或在需要时先跑一次 `T2` 的 `gpt-6.3-astra` 实时生成验证。
