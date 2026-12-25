# 新荷计划（`xinhe-ewr-world`）— 真实视频前缀驱动的可交互 MuJoCo 物理世界与自动 RSI

> **当前主线基线：`H15_HF`** ｜ 真实视频前缀（严格截断在切点前，绝不泄露未来帧）+ 选择性语言意图 → 多模态 Coding Agent → 可交互 5-DOF MuJoCo 世界 → 全轨迹穿模 & 语义终态双硬门禁 → 自动 RSI 闭环与等预算晋级。

| 核心指标（`H15_HF`） | 当前结果 | 说明 |
| --- | :---: | --- |
| 5 条旗舰真实视频严格门禁 | **`5/5 PASS`** | DROID / OXE Bridge / OXE Fractal 全过线（`fixed 3/5 → evolved 5/5`） |
| 扰动鲁棒性（DR 5 次/任务） | **`25/25`** | 全部样例 `5/5 DR` 通过 |
| 全轨迹视觉穿模（`PeakClip`） | **`0.0mm`（T1/T2/T4）** | 全轨迹 `t=0..T_end` OBB 审计覆盖机械臂/墙板/背景结构 |
| 离线自动化回归测试 | **`158/158`** | 主仓 + `trajectory_harness` + 视频融合 + `H10–H15_HF` |
| 审测分离防篡改锁 | **SHA-256 锁定** | `validators/pipeline.py` 与 `evaluation/future_world_judge.py` 只读冻结 |

---

## 一、当前阶段 Demo 展示（`H15_HF` / `H14_HF`）

> 更多动态图、视频合集与早期 EWR 离线 Demo 见 [`demos/README.md`](demos/README.md)。

### 1. `T1`：全轨迹穿模审计与修复（虚假棕色板 `wall_back` + 底座干涉）
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，`PeakClip=59.0mm`）｜ 右：`evolved_harness`（**PASS — Grade A `82.5`**，`PeakClip=0.0mm`，`Edge=0.181`，`MAE=0.229`，`DR=5/5`）

![T1 穿模修复前后对比](demos/highfidelity/h15_t1_before_after_fix.gif)

### 2. `T5`：语义终态审计与修复（消除瓶顶叠罐与臂罐碰撞）
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，叠罐 `z=0.270m`，`PeakClip=26.4mm`）｜ 右：`evolved_harness`（**PASS — Grade A `86.3`**，桌面水瓶旁 `z=0.042m`，`PeakClip=5.0mm`，`DR=5/5`）

![T5 瓶顶叠罐修复前后对比](demos/highfidelity/h15_t5_before_after_fix.gif)

### 3. `H15_HF` 5/5 严格门禁总看板与 `H14_HF` 资产 / 多阶段演示
- 5 视频合集视频：[`demos/highfidelity/h15_flagship_5videos_demo.mp4`](demos/highfidelity/h15_flagship_5videos_demo.mp4)

![H15 5 视频严格门禁看板](demos/highfidelity/h15_flagship_5videos_dashboard.png)

| 多阶段动作链 `skill_steps[]`（`H14_HF`） | 轻量物体与拉手资产库（`contype=0, mass=0`） |
| :---: | :---: |
| ![H14 多阶段动作链](demos/highfidelity/h14_multistage_chain_demo.gif) | ![H14 物体与拉手资产](demos/highfidelity/h14_object_assets_gallery.png) |

---

## 二、核心架构与选择性语言提示路由（`H15_HF`）

| 模块 | 核心职责 |
| --- | --- |
| [`sim/high_fidelity.py`](sim/high_fidelity.py) | `HighFidelitySceneSpec` Schema、MJCF 编译器、固定底座 5-DOF 解析 IK、多阶段 `skill_steps[]` 与全轨迹 `audit_visual_interpenetration()` |
| [`sim/embodiment_library.py`](sim/embodiment_library.py) / [`sim/object_asset_library.py`](sim/object_asset_library.py) | Franka / Google Robot / WidowX / Sawyer 外观（支持可选 `assets/menagerie/` CAD）与杯/瓶/罐/碗/笔/抽屉拉手视觉资产（`contype=0, mass=0`） |
| [`evaluation/future_world_judge.py`](evaluation/future_world_judge.py) | 冻结严格门禁：真实视频对齐（Edge / Color / MAE / SweptIoU）+ 物理 DR + **`visual_interpenetration`** + **`unstable_landmark_stacking / end_state_height_mismatch`** |
| [`harness/high_fidelity_loop.py`](harness/high_fidelity_loop.py) / [`harness/hf_resilience.py`](harness/hf_resilience.py) | 仅用前缀帧的多轮生成→自检→修复闭环、零 token 穿模/物理修复器、前缀校准与结构化批评 |
| [`harness/adaptive_prompt.py`](harness/adaptive_prompt.py) | 选择性语言提示路由器 `AdaptivePromptRouter`（见下表） |
| [`harness/rsi_evolution.py`](harness/rsi_evolution.py) | 失败日志挖掘 → SHA-256 封签补丁 → 等预算冻结 A/B → 只读 `harness/promote.py` 晋级门禁 |
| [`adapters/`](adapters/) | 统一多模态模型适配层（OpenAI 兼容、原子落盘 `ResponseCache`、`PrefixReuseAdapter`、`ManualBridge`、`FixtureMock`） |
| [`ewr/`](ewr/) / [`validators/`](validators/) / [`rl/`](rl/) | 固定 6 字段 EWR 契约、7 层自动验证流水线（冻结）、Stage 2 非视觉策略训练骨架 |

### 选择性语言提示路由器（`AdaptivePromptRouter`）
提示分为三档：`zero_language`（0 词）→ `raw_minimal` → `structured_goal_cue`，仅依据**模型档位 × 前缀像素/动作歧义度**决定（零未来帧访问）：

| 模型档位 | 前缀 `easy` | 前缀 `moderate` | 前缀 `hard` |
| --- | --- | --- | --- |
| `frontier`（`gpt-6.3-astra`、`gpt-6.2-astra`） | **0 词** | `raw_minimal` | `structured_goal_cue` |
| `mid_tier`（`gpt-6.2-sol` 等） | `raw_minimal` | `structured_goal_cue` | `structured_goal_cue` |
| `lightweight` | `structured_goal_cue` | `structured_goal_cue` | `structured_goal_cue` |

> 若第 1 轮出现任务失败、DR 不足或前缀 `EdgeCorr < 0.14`，第 2 轮自动升一档。

---

## 三、仓库目录结构

```text
D:\新荷计划\
├── README.md / GEMINI.md / pyproject.toml   # 首页总览、项目记忆、依赖配置
├── adapters\            # 统一多模态适配层与原子磁盘缓存 ResponseCache
├── sim\                 # world.py（冻结）；high_fidelity.py、embodiment/object 资产库
├── evaluation\          # future_world_judge.py（冻结严格门禁）、Stage 1 评测
├── harness\             # high_fidelity_loop / hf_resilience / adaptive_prompt / rsi_evolution / promote.py（冻结）
├── ewr\                 # schema.py（冻结，6 字段 EWR）、video_bridge.py
├── validators\          # pipeline.py（冻结，7 层验证 + 100-seed 回放）
├── rl\                  # Stage 2 非视觉具身策略训练与评测骨架
├── trajectory_harness\  # 合流的 Sol v1.4 视频前缀轨迹与 3D 代理重建（28 模块）
├── benchmarks\          # 任务集、预注册、video_manifests\
├── scripts\             # 活跃脚本索引见 scripts/README.md；早期脚本已归档至 scripts/archive/
├── tests\               # 全量测试套件（158 项，须在仓库根目录运行）
├── docs\                # 规划文档与报告（索引见 docs/README.md，阶段报告在 docs/reports/）
├── demos\               # highfidelity/（H14–H15 精选 Demo）；outputs/（早期 EWR 基线），见 demos/README.md
├── world_bank*\ playbook.json   # 早期 EWR 回归夹具（被测试默认引用，保留在根目录）
└── （本地不入库）.env、data_raw\、data_prepared\、harness_runs\、assets\menagerie\
```

---

## 四、快速上手（PowerShell）

```powershell
# 1. 运行全量离线回归测试（须在仓库根目录执行，158 项）
Set-Location D:\新荷计划
.\.venv\Scripts\python.exe -m pytest -q tests

# 2. 复现 H15_HF 3 阶段自动 RSI 闭环（$0 离线，锁定 validator / judge SHA-256）
.\.venv\Scripts\python.exe scripts\run_h15_rsi_closed_loop.py

# 3. 重新渲染 H15_HF 视频 Demo 与 T1/T5 修复前后对比 GIF
.\.venv\Scripts\python.exe scripts\render_h15_video_demo.py
```

---

## 五、文档与报告索引

- **最新阶段报告**：[H15_HF_RSI_REPORT.md](docs/reports/H15_HF_RSI_REPORT.md)（全轨迹穿模审计 + 语义终态硬门禁 + 自动 RSI 闭环）
- **上一阶段报告**：[H14_HF_REPORT.md](docs/reports/H14_HF_REPORT.md)（多阶段动作链 + 物体资产库 + 攻克 T2）
- **完整索引**：[docs/README.md](docs/README.md) ｜ [demos/README.md](demos/README.md) ｜ [scripts/README.md](scripts/README.md)

---

## 六、科研红线与冻结契约

1. **严禁后缀帧泄题**：真实视频前缀通过 FFmpeg `trim=end_frame=<prefix_frames>` 严格截断解码。
2. **审测分离**：以下冻结文件在 RSI 进化期间严格只读、禁止修改或放宽阈值：`ewr/schema.py`、`sim/world.py`、`validators/pipeline.py`、`harness/promote.py`、`evaluation/future_world_judge.py`。
3. **零观察状态泄漏**：`FORBIDDEN_OBS_FIELDS` 封禁 `object_id`、`world_template_id`、`is_success`、`source_video`、`video_id`、`intent_prompt`。
4. **费用硬熔断与缓存**：所有 LLM 调用经 `ModelProviderAdapter` + 原子 `ResponseCache` + `--max-cost-usd`。

<details>
<summary>展开查看：早期 v1.4 EWR / Sol / Stage 1–2 常用命令归档</summary>

```powershell
# EWR 视频前缀路线（Mock / OpenAI）
.\.venv\Scripts\python.exe -m harness.run --input-mode video-intent --adapter mock --limit 5
.\.venv\Scripts\python.exe -m harness.run --input-mode text --adapter mock

# Sol v1.4 Intent20 轨迹批跑与数据校验
.\.venv\Scripts\python.exe scripts\run_sol_video.py --plan --data-dir ..\robonet_sampler_split
.\.venv\Scripts\python.exe scripts\validate_dataset_splits.py --manifests benchmarks\video_manifests\offline_stage1_dev.json benchmarks\video_manifests\offline_stage1_val.json benchmarks\video_manifests\offline_stage1_test.json
.\.venv\Scripts\python.exe scripts\run_pre_api_readiness.py --dataset-prefix real_all24
.\.venv\Scripts\python.exe scripts\verify_replay_100_seeds.py --num-seeds 100
.\.venv\Scripts\python.exe scripts\analyze_world_diversity.py
```

</details>
