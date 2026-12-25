# `H15_HF` 迭代报告：检验器盲区加固、自主纠错与自动 RSI 闭环等预算对比

> **版本标签**：`H15_HF`（承接 `H14_HF`）  
> **审计防篡改锁**：  
> - `validators/pipeline.py` SHA-256：`068b8a7de07b7794...`（**冻结未改**）  
> - `evaluation/future_world_judge.py` SHA-256：`e46a682eaccf66e4...`（锁定对比全程，已升级全轨迹穿模硬门禁）  
> - `rsi_patch_h14_to_h15` SHA-256：`65c79e30e45ba974...`  
> **核心结论**：加固后的 `FutureWorldJudge`（含全轨迹 `t=0..T_end` 机械臂/墙板/结构 OBB 穿模检测）成功抓出 **`T1` 虚假 `wall_back` + 底座干涉（`InitClip=59.0mm, PeakClip=59.0mm`）** 与 **`T5` 瓶顶叠罐 + 臂顶碰撞（`z=0.270m, PeakClip=26.4mm`）**（`fixed_harness`: **`3/5 PASS`**）；经自动日志挖掘、编译器去假墙、底座干涉修复与 `outer_floor` 前缀校准后，`evolved_harness` 在同一冻结检验器下达到 **`5/5 PASS`（`25/25 DR`）**，`T1` 升至 **`Grade A (82.5), PeakClip=0.0mm`**，`t=8.6s` 抽帧确认零穿模。

---

## 1. 两个关键盲区根因与加固方案

### 问题 A：`T1` 初始明显穿模，却拿 `Grade A (84.8)`
1. **编译器偷偷放大桌面**：`sim/high_fidelity.py` 原先硬编码 `tx_h = max(0.32, mx); ty_h = max(0.26, my)`，把紧凑桌面（如 `T1: 0.258×0.233`、`T3: 0.227×0.153`）放大并刺穿背景隔板。现已改为 `max(0.18, mx)` / `max(0.14, my)`。
2. **检验器忽略 `contype=0` 视觉几何**：MuJoCo `data.ncon` 只能看见物理碰撞体，因此 `cardboard_divider`（`33.0mm` 3D / `90.5mm` XY）与 `right_equipment_bench`（`32.0mm` 3D）刺穿 `table_mat` 时 `max_penetration()` 仍报 `0.0mm`。
   - **修复**：新增 3D OBB SAT 审计器 `HighFidelityWorld.audit_visual_interpenetration()`，接入 `FutureWorldJudge` 硬门禁 `visual_interpenetration`（桌面阈值 `18mm`、物体/容器阈值 `10mm`）。
   - **自动修复**：新增 `auto_repair_visual_clipping_and_semantics()`，优先采用**保持背景轮廓的垂直裁剪（Z-trim）**：立式隔板底边贴齐桌面 `table_z_top + 1mm`，低矮侧边台面顶边贴齐桌面底面 `table_z_bot - 1mm`；再触发零 token 前缀校准（`ambient-0.11`, `look_x+0.04`）。

### 问题 A2（二次复查加固）：`T1` 机械臂在 `t=8.6s` 穿透竖直棕色板（`wall_back`）与底座干涉
1. **编译器无条件注入虚假 `wall_back`**：`open_tabletop`（矩形/圆形）在已有 `structures[]` 背景时仍强行生成距桌面仅 `4cm` 的竖直 `wall_back` 与 `wall_back_trim`，导致机械臂后仰直接插穿棕色板（`T1: forearm_link <-> wall_back = 55.6mm`, `T4: forearm_link <-> wall_back = 32.3mm`, `T3: upper_arm_rail_bot <-> wall_back = 8.6mm`）。
   - **修复**：`compile_hf_scene_to_mjcf(..., legacy_open_wall_back=False)` 在 `open_tabletop` 存在 `structures[]` 时**不再生成虚假 `wall_back` / `wall_back_trim`**；当无 `structures[]` 且为后装臂时，将 `arm_base_pos` 投影至 `table_frame` 局部 `+Y` 并将 `wall_back` 后推至 `max(edge, 0.48, arm_local_y + 0.16)`。`drawer_cabinet` 则将 `wall_back` 后推至最深非地板结构后方 `0.04m`。
2. **检验器 4 处盲区（仅查 `t=0`、漏查 `arm <-> wall/struct`）**：
   - **修复**：`audit_visual_interpenetration(time_s=...)` 扩展至全部基础图元机械臂连杆与末端（排除 `mjGEOM_MESH` 宽松包围球与地板平板），新增 `arm_wall_clip`、`arm_struct_clip`、`arm_table_clip`（阈值 `MAX_VISUAL_CLIP_ARM_MM = 15.0mm`）；并在 `rollout_autonomous_task._run_once` 全轨迹（`t=0` + 每 `max(1, n_future // 10)` 步 + `t=end`）采样合并为 `peak_rollout_visual_clip_mm`（`worst_time_s` + 带 `@t=...s` 时间戳的失败诊断）。
3. **自动修复与前缀亮度校准**：
   - `auto_repair_visual_clipping_and_semantics()` 支持 `arm_struct_clip` 水平 `MTV` 推离（清理 `T1` 底座与 `rear_workshop_bench` / `left_workshop_equipment` 的 `59.0mm` 干涉）。
   - `auto_calibrate_spec_on_prefix()` 在 `photogain` 中同步缩放 `outer_table_rgba`，并针对 `open_tabletop + structures[]` 增加仅基于 `prefix[0]` 的地板变暗候选（`outer_floor*0.60`），使去假墙后的 `T1` `MAE` 由 `0.280` 降至 `0.229`、`EdgeCorr` 升至 `0.181`。

### 问题 B：`T5` 红罐被放在水瓶盖顶（`z=0.270m`），却拿 `Grade A (86.4)`
1. **目标解析器无条件覆写为物体顶端**：`_resolve_step_goal_pos` 原先只要 `destination_object` 非空（如 `water_bottle`），就忽略显式桌面 `goal_pos=(0.005, 0.185, 0.015)`，强制把目标设为 `top_z + 0.015`。
   - **修复**：新增 `_is_flat_support_object()`（仅 `height <= 0.055m` 且最小水平跨度 `>= 0.065m` 视为平坦支撑面，如 `purple_cloth`；水瓶/易拉罐/笔不是）。当 `destination_object` 为高窄地标且存在显式桌面 `goal_pos` 时，严格尊重桌面坐标。
2. **检验器缺少语义终态审计**：`is_task_success()` 与 Judge 共用旧目标函数，无“高窄地标叠放/高度失配/悬空”检查。
   - **修复**：新增 `HighFidelityWorld.audit_end_state_semantics()`，接入 Judge 硬门禁：`unstable_landmark_stacking`、`end_state_height_mismatch`（`> 0.09m`）、`floating_ungrounded_end_state`。

### 问题 C：让模型自主发现并自我纠错
- [high_fidelity_loop.py](../../harness/high_fidelity_loop.py)：每轮记录 `visual_clip_mm` / `visual_clip_passed` / `end_state_semantics_ok` / `semantic_anomalies`；若任一审计未通过，`_prefix_score` 直接重扣 `-0.40`，杜绝“带病高分胜出”。系统提示新增 `self_audit={t0_clipping_checked, end_state_plausible, detected_issues}` 自检要求。
- [hf_resilience.py](../../harness/hf_resilience.py)：`build_surgical_critique` 明确输出第 9 条 `CRITICAL VISUAL CLIPPING FIX`、第 10 条 `CRITICAL END-STATE SEMANTIC FIX` 以及 `AUTONOMOUS VISUAL SELF-INSPECTION CHECKLIST`（要求 VLM 检查 `SIM t=0` 穿模与 `Col 4` 终态合理性）。

---

## 2. `H15_HF` 3 阶段自动 RSI 闭环实测结果

数据来源：[h15_rsi_summary.json](../../harness_runs/h15_rsi_closed_loop/h15_rsi_summary.json)

### Stage 1 & Stage 3B：同一冻结强化检验器下的 `fixed_harness` vs `evolved_harness`

| 样例 | `fixed_harness`（Pre-RSI） | `evolved_harness`（Post-RSI） | 关键变化 |
| --- | --- | --- | --- |
| `t1_droid_marker_pot` | **FAIL** (`77.9`, `InitClip=59.0mm`, `PeakClip=59.0mm`) | **PASS — Grade A (`82.5`, `InitClip=0.0mm`, `PeakClip=0.0mm`, `DR=5/5`, `Edge=0.181`, `MAE=0.229`, `IoU=0.491`)** | 移除虚假 `wall_back` + 底座推离 + Z-trim + `outer_floor*0.60` |
| `t2_fractal_close_drawer` | PASS — Grade B (`81.0`, `PeakClip=0.0mm`) | **PASS — Grade B (`81.0`, `PeakClip=0.0mm`, `DR=5/5`)** | 保持 `0.69mm` 零穿透 |
| `t3_bridge_cheese_cloth` | PASS — Grade S (`87.9`, `PeakClip=4.2mm`) | **PASS — Grade S (`87.9`, `PeakClip=4.2mm`, `DR=5/5`)** | 平坦支撑面 `purple_cloth` 正常放行 |
| `t4_droid_round_pen_bowl` | PASS — Grade S (`91.8`, `PeakClip=0.0mm`) | **PASS — Grade S (`91.8`, `PeakClip=0.0mm`, `DR=5/5`)** | 移除虚假 `wall_back`，消除 `33.4mm` 臂穿墙 |
| `t5_fractal_push_can` | **FAIL** (`78.2`, `PeakClip=26.4mm@t=1.5s`, `SemOK=False`, `z=0.270m`) | **PASS — Grade A (`86.3`, `PeakClip=5.0mm`, `SemOK=True`, `DR=5/5`, `z=0.042m`)** | 全轨迹门禁捕获旧版臂罐干涉，修复后红罐落于水瓶旁桌面 |
| **汇总** | **`3/5 PASS` (`60%`)** | **`5/5 PASS` (`100%`, `25/25 DR`)** | **全轨迹 + 语义双硬门禁精准拦截并闭环修复** |

### Stage 2：自动失败日志挖掘与补丁封签
- [rsi_evolution.py](../../harness/rsi_evolution.py) 自动扫描既有 `harness_runs/` EWR 归档与 Stage 1 强化 Judge 失败日志，聚类出 **`10` 类失败簇**（含 HF：`visual_interpenetration n=2`、`unstable_landmark_stacking n=1`、`end_state_height_mismatch n=1`、`low_swept_activity_iou n=1`、`poor_edge_structure_corr n=1`；EWR：`geometry n=22` 等）。
- 自动生成并 SHA-256 封签：[rsi_evolution_patch.json](../../harness_runs/h15_rsi_closed_loop/rsi_patch/rsi_evolution_patch.json)、[evolved_playbook.json](../../harness_runs/h15_rsi_closed_loop/rsi_patch/evolved_playbook.json) 与 5 段式技能文档 `harness_runs/h15_rsi_closed_loop/rsi_patch/skills/`。

### Stage 3A：标准 EWR 等预算冻结 A/B 与 `harness/promote.py` 晋级门禁
- 在 `offline_stage1_test.json` 上以完全相同的 `calls / tokens / USD` 预算与锁定 `validator_sha256` 跑完 `fixed_harness`（`100.0%`）vs `evolved_harness`（`100.0%`）。
- 冻结的 `harness/promote.py` 诚实输出 **`REJECT`**（理由：离线 mock 夹具两者已同为 `100%` 且无成本降幅，`hidden_valid_rate_delta=+0.00% < +5.00%` 且 `cost_reduction=+0.00% < +15.00%`），验证了 SHA-256 晋级门禁不会对无实质增益的补丁误放行（待接真实大模型预算压测 E2/E7 时可直接体现显著差异）。

---

## 3. 文件改动与红线核查

- **新增**：[harness/rsi_evolution.py](../../harness/rsi_evolution.py)、[scripts/run_h15_rsi_closed_loop.py](../../scripts/run_h15_rsi_closed_loop.py)、[tests/test_h15_hardened_verifier_and_rsi.py](../../tests/test_h15_hardened_verifier_and_rsi.py)、[docs/H15_HF_RSI_REPORT.md](H15_HF_RSI_REPORT.md)
- **修改**：[harness/hf_constants.py](../../harness/hf_constants.py)、[sim/high_fidelity.py](../../sim/high_fidelity.py)、[evaluation/future_world_judge.py](../../evaluation/future_world_judge.py)、[harness/hf_resilience.py](../../harness/hf_resilience.py)、[harness/high_fidelity_loop.py](../../harness/high_fidelity_loop.py)、[tests/test_h14_planning_assets_and_t2.py](../../tests/test_h14_planning_assets_and_t2.py)
- **冻结红线**：`ewr/schema.py`、`sim/world.py`、`validators/pipeline.py` 零改动；`harness/promote.py` 保持会话前状态未触碰。

---

## 4. 下一步建议（`H16_HF`）
进入路线图第 3 阶段：**大规模未见视频泛化压测 + `6.3/6.2` 模型梯度对照（E1/E3/E4）**，直接复用本轮冻结的 `FutureWorldJudge`（含穿模 + 语义终态硬门禁）与 `rsi_evolution.py` 的等预算 A/B 晋级框架。
