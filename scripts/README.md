# `scripts/` 目录索引

> 活跃脚本按职责分为**当前主线（`H14–H15_HF`）**与**数据管线及基础评测工具**；不再被主流程或测试引用的早期脚本已统一归档至 [`archive/`](archive/)。

## 一、当前主线（`H14_HF` / `H15_HF`）
| 脚本 | 作用 |
| --- | --- |
| `run_h15_rsi_closed_loop.py` | **H15_HF 主入口**：3 阶段自动 RSI 闭环（`fixed 3/5 → evolved 5/5`）+ 冻结等预算 A/B |
| `render_h15_video_demo.py` | 渲染 H15 5 视频合集 MP4 与 T1/T5 修复前后对比 GIF |
| `run_h14_general_planning_and_assets.py` | H14_HF：多阶段 `skill_steps[]`、前缀 pacing 与物体资产验证 |
| `render_h14_demo_showcase.py` | 渲染 H14 物体资产图鉴与多阶段动作链 Demo |
| `run_h11_flagship_and_6series_benchmark.py` | 公共评测/渲染工具模块（被 H12/H14/H15 复用，**勿移动**） |
| `run_h12_grounded_polish_benchmark.py` | 公共任务清单 `H12_TASKS` 定义模块（被 H14/H15 复用，**勿移动**） |
| `fetch_menagerie_assets.py` | 按需下载官方 `mujoco_menagerie` 机械臂 CAD 视觉网格到 `assets/menagerie/`（不入库） |

## 二、数据管线、Stage 1–2 与 EWR 回归工具
| 脚本 | 作用 |
| --- | --- |
| `data/` | 数据准备：`fetch_real_samples`、`prepare_droid/oxe/robonet/robomimic_stage2`、`build_splits`、`generate_offline_fixtures`、`video_slicer` |
| `validate_dataset_splits.py` | 5 项防泄题硬红线校验 |
| `summarize_datasets.py` | 生成 `docs/reports/DATASET_REPORT.md` |
| `eval_stage1.py` / `eval_frozen_harness_ab.py` | Stage 1 评测与等预算冻结 A/B |
| `run_pre_api_readiness.py` | API 前全套就绪自检（生成 `docs/reports/PRE_API_READINESS_REPORT.md`） |
| `run_sol_video.py` | 原 Sol v1.4 Intent20 视频轨迹入口（被 `tests/trajectory/` 引用，**勿移动**） |
| `verify_replay_100_seeds.py` | 100-seed 确定性回放压测 |
| `analyze_world_diversity.py` | 世界库结构多样性统计 |

## 三、历史迭代归档（[`archive/`](archive/)）
早期阶段实验脚本已归档备查（不再作为主线入口）：
- 高保真早期迭代：`render_h5_demo.py`、`run_video4_hf_harness.py`、`run_all4_hf_harness.py`、`run_all4_h8_fullhorizon.py`、`run_h9_generalization_and_ablation.py`、`run_h10_resilience_and_judge_benchmark.py`、`render_h12_embodiment_and_showcase.py`、`run_h13_proportions_and_menagerie_demo.py`
- EWR / Sol 早期对照：`compare_intent.py`、`iterate_harness.py`、`run_real_api_pipeline.py`
