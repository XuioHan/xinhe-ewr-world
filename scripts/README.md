# `scripts/` 目录索引（`H15_HF`）

仅保留当下阶段 `H14_HF / H15_HF` 活跃入口与共用数据管线；清理前全部历史脚本见 Git 标签 `archive-pre-h15-cleanup`。

| 脚本 | 作用 |
| --- | --- |
| `run_h15_rsi_closed_loop.py` | **H15_HF 主入口**：3 阶段自动 RSI 闭环（`fixed 3/5 → evolved 5/5`）+ 冻结等预算 A/B |
| `render_h15_video_demo.py` | 渲染 H15 5 视频合集 MP4 与 T1/T5 修复前后对比 GIF |
| `run_h14_general_planning_and_assets.py` | H14_HF：多阶段 `skill_steps[]`、前缀 pacing 与物体资产验证 |
| `render_h14_demo_showcase.py` | 渲染 H14 物体资产图鉴与多阶段动作链 Demo |
| `run_h11_flagship_and_6series_benchmark.py` | 公共评测/渲染工具模块（被 H12/H14/H15 复用，**勿移动**） |
| `run_h12_grounded_polish_benchmark.py` | 公共任务清单 `H12_TASKS` 定义模块（被 H14/H15 复用，**勿移动**） |
| `fetch_menagerie_assets.py` | 按需下载官方 `mujoco_menagerie` 机械臂 CAD 视觉网格到 `assets/menagerie/`（不入库） |
| `data/` | 数据预处理与离线夹具生成器（被 H15 RSI 闭环复用） |
