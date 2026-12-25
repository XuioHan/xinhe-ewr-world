# 新荷计划（`xinhe-ewr-world`）— `H15_HF`

> **真实视频前缀（严格截断在切点前）+ 选择性语言意图 → 多模态 Coding Agent → 可交互 5-DOF MuJoCo 世界 → 全轨迹穿模 & 语义终态双硬门禁 → 自动 RSI 闭环**
>
> 仓库已精简，仅保留当下 **`H15_HF`** 活跃 Harness 结构、冻结契约与精选 Demo。清理前完整历史版本已保存在 Git 标签 `archive-pre-h15-cleanup`。

| 核心指标（`H15_HF`） | 当前结果 | 说明 |
| --- | :---: | --- |
| 5 条旗舰真实视频严格门禁 | **`5/5 PASS`** | DROID / OXE Bridge / OXE Fractal 全过线（`fixed 3/5 → evolved 5/5`） |
| 扰动鲁棒性（DR 5 次/任务） | **`25/25`** | 全部样例 `5/5 DR` 通过 |
| 全轨迹视觉穿模（`PeakClip`） | **`0.0mm`（T1/T2/T4）** | 全轨迹 `t=0..T_end` OBB 审计覆盖机械臂/墙板/背景结构 |
| 离线回归测试 | **`49/49`** | 覆盖冻结契约、适配器、RSI 门禁与 `H10–H15_HF` 全部核心能力 |
| 审测分离防篡改锁 | **SHA-256 锁定** | `validators/pipeline.py` 与 `evaluation/future_world_judge.py` 只读冻结 |

---

## 一、当下阶段 Demo 展示（`H15_HF` / `H14_HF`）

> 全部展示文件位于 [`demos/highfidelity/`](demos/highfidelity/)，完整说明见 [`demos/README.md`](demos/README.md)。

### 1. `T1`：全轨迹穿模审计与修复（消除虚假棕色板 `wall_back` 与底座干涉）
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，`PeakClip=59.0mm`）｜ 右：`evolved_harness`（**PASS — Grade A `82.5`**，`PeakClip=0.0mm`，`Edge=0.181`，`MAE=0.229`，`DR=5/5`）

![T1 穿模修复前后对比](demos/highfidelity/h15_t1_before_after_fix.gif)

### 2. `T5`：语义终态审计与修复（消除瓶顶叠罐与臂罐碰撞）
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，叠罐 `z=0.270m`，`PeakClip=26.4mm`）｜ 右：`evolved_harness`（**PASS — Grade A `86.3`**，桌面水瓶旁 `z=0.042m`，`PeakClip=5.0mm`，`DR=5/5`）

![T5 瓶顶叠罐修复前后对比](demos/highfidelity/h15_t5_before_after_fix.gif)

### 3. 5/5 严格门禁总看板与 `H14_HF` 资产 / 多阶段演示
- 完整 5 视频合集：[`demos/highfidelity/h15_flagship_5videos_demo.mp4`](demos/highfidelity/h15_flagship_5videos_demo.mp4)

![H15 5 视频严格门禁看板](demos/highfidelity/h15_flagship_5videos_dashboard.png)

| 多阶段动作链 `skill_steps[]`（`H14_HF`） | 轻量物体与拉手资产库（`contype=0, mass=0`） |
| :---: | :---: |
| ![H14 多阶段动作链](demos/highfidelity/h14_multistage_chain_demo.gif) | ![H14 物体与拉手资产](demos/highfidelity/h14_object_assets_gallery.png) |

---

## 二、当下 Harness 结构（`H15_HF`）

```text
D:\新荷计划\
├── README.md / GEMINI.md / pyproject.toml
├── harness\             # 闭环调度：high_fidelity_loop / hf_resilience / hf_constants / adaptive_prompt / rsi_evolution / promote（冻结）
├── sim\                 # high_fidelity（5-DOF IK + 多阶段 + 全轨迹穿模审计）、embodiment/object 资产库、world（冻结）
├── evaluation\          # future_world_judge（冻结严格门禁）、video_fidelity_eval、stage1_eval
├── adapters\            # 统一多模态适配层与原子磁盘缓存 ResponseCache
├── ewr\                 # schema（冻结，6 字段 EWR）、serialization、video_bridge
├── validators\          # pipeline（冻结，7 层验证）、diagnoser、types
├── trajectory_harness\  # 视频前缀读写/编码与桥接所需的 19 个核心模块
├── benchmarks\          # 预注册配置、schema、real_all24 清单（及测试夹具 tasks/selection/hidden/dev20/intent20）
├── scripts\             # H14/H15 活跃入口与 data/ 预处理（见 scripts/README.md）
├── demos\               # highfidelity/（8 个精选 H14/H15 Demo，见 demos/README.md）
├── docs\                # H15_HF_RSI_REPORT.md、H14_HF_REPORT.md、项目实施Pipeline.md
└── tests\               # 11 个核心与 H10–H15_HF 回归测试文件（49 项）
```

### 选择性语言提示路由器（`AdaptivePromptRouter`）
提示分三档：`zero_language`（0 词）→ `raw_minimal` → `structured_goal_cue`，仅依据**模型档位 × 前缀像素/动作歧义度**选择（零未来帧访问）：

| 模型档位 | 前缀 `easy` | 前缀 `moderate` | 前缀 `hard` |
| --- | --- | --- | --- |
| `frontier`（`gpt-6.3-astra`、`gpt-6.2-astra`） | **0 词** | `raw_minimal` | `structured_goal_cue` |
| `mid_tier`（`gpt-6.2-sol` 等） | `raw_minimal` | `structured_goal_cue` | `structured_goal_cue` |
| `lightweight` | `structured_goal_cue` | `structured_goal_cue` | `structured_goal_cue` |

> 若第 1 轮出现任务失败、DR 不足或前缀 `EdgeCorr < 0.14`，第 2 轮自动升一档。

---

## 三、快速复现命令（PowerShell）

```powershell
# 1. 运行核心与 H10–H15_HF 离线回归测试（须在仓库根目录执行）
Set-Location D:\新荷计划
.\.venv\Scripts\python.exe -m pytest -q tests

# 2. 复现 H15_HF 3 阶段自动 RSI 闭环（$0 离线，锁定 validator / judge SHA-256）
.\.venv\Scripts\python.exe scripts\run_h15_rsi_closed_loop.py

# 3. 重新渲染 H15_HF 视频 Demo 与 T1/T5 修复前后对比 GIF
.\.venv\Scripts\python.exe scripts\render_h15_video_demo.py
```

---

## 四、报告与冻结红线

- **最新报告**：[docs/H15_HF_RSI_REPORT.md](docs/H15_HF_RSI_REPORT.md) ｜ **上一阶段**：[docs/H14_HF_REPORT.md](docs/H14_HF_REPORT.md) ｜ **总方案**：[docs/项目实施Pipeline.md](docs/项目实施Pipeline.md)
- **冻结红线（只读，严禁修改或放宽阈值）**：`ewr/schema.py`、`sim/world.py`、`validators/pipeline.py`、`harness/promote.py`、`evaluation/future_world_judge.py`。
- **防泄题**：真实视频前缀通过 FFmpeg `trim=end_frame=<prefix_frames>` 严格截断；`FORBIDDEN_OBS_FIELDS` 封禁泄漏字段。
- **不入库本地目录**：`.env`、`data_raw/`、`data_prepared/`、`harness_runs/`、`assets/menagerie/`。
