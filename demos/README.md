# Demo 展示（`H15_HF` / `H14_HF`）

本目录仅保留当下高保真阶段的精选展示 Demo（早期 P0–P3 离线基线已随清理前标签 `archive-pre-h15-cleanup` 归档）。

## 一、`H15_HF` — 全轨迹穿模修复与语义终态硬门禁

### T1（DROID Franka：记号笔入金属罐）— 消除虚假背景板 `wall_back` 与底座干涉
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，`PeakClip=59.0mm`）｜ 右：`evolved_harness`（**PASS — Grade A `82.5`**，`PeakClip=0.0mm`，`DR=5/5`）

![T1 穿模修复前后动态对比](highfidelity/h15_t1_before_after_fix.gif)

### T5（OXE Fractal Google Robot：红罐移至水瓶旁）— 消除瓶顶叠罐与臂罐碰撞
左：真实视频 ｜ 中：`fixed_harness`（**FAIL**，叠罐 `z=0.270m`，`PeakClip=26.4mm`）｜ 右：`evolved_harness`（**PASS — Grade A `86.3`**，桌面 `z=0.042m`，`PeakClip=5.0mm`，`DR=5/5`）

![T5 瓶顶叠罐修复前后动态对比](highfidelity/h15_t5_before_after_fix.gif)

### 5/5 严格门禁总看板与静态对比
- 完整 5 视频合集：[h15_flagship_5videos_demo.mp4](highfidelity/h15_flagship_5videos_demo.mp4)

![H15 5 视频严格门禁看板](highfidelity/h15_flagship_5videos_dashboard.png)

![H15 T1/T5 静态前后对比](highfidelity/h15_t1_t5_verifier_and_rsi_fix_compare.png)

## 二、`H14_HF` — 攻克 T2、多阶段动作链与物体资产库

- **T2 攻克对比**（Google Robot 关抽屉前景挂载 `right_front`）：

![H14 T2 前后对比](highfidelity/h14_t2_before_after_compare.png)

- **多阶段动作链 `skill_steps[]`**：

![H14 多阶段动作链演示](highfidelity/h14_multistage_chain_demo.gif)

- **轻量精细物体与抽屉拉手视觉资产库**（`contype=0, mass=0, density=0`）：

![H14 物体与拉手资产库](highfidelity/h14_object_assets_gallery.png)

> 重现渲染脚本：`scripts/render_h15_video_demo.py`（H15）、`scripts/render_h14_demo_showcase.py`（H14）。
