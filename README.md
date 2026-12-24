# 新荷计划：真实视频前缀 + 少量语言提示驱动的可执行物理世界与非视觉具身智能（Unified Harness v1.4）

本项目已全面切换并合流至 **“真实视频前缀（锚定几何与初态）+ 少量语言意图（锚定任务目标）→ 可交互 6 字段可执行世界表示（EWR）→ 确定性 MuJoCo 物理编译 → 7 层自动验证与局部修复 → Playbook/RSI 版本晋级 → 非视觉具身策略训练”** 统一架构。

原独立实验仓 `harness_sol_base_v1_4_intent20` 已完整拆解并合流至本仓库统一结构，彻底消除了重复的 `adapter`/`cache` 代码，同时保留了：
- 面向真实视频前缀（如 RoboNet Dev20 + Intent20）的 **`direct-ewr`（多模态直出可交互 EWR）** 与 **`sol-bridge`（两阶段 Sol 3D 代理 → 可交互 EWR 升格）** 两条对接流水线；
- 原 Sol v1.4 视频轨迹预测与 `intent20` vs `blind20` 配对评测脚本（`scripts/run_sol_video.py`、`scripts/compare_intent.py`）；
- 原纯文字任务基准与 43 项回归测试（用于验证器回归与“纯文字 vs 视频前缀+意图”消融对比）。

---

## 一、大白话看懂新路线架构

- **为什么改走「真实视频前缀 + 少量语言提示」？**
  仅靠纯语言让大模型凭空编造 3D 物体尺寸、桌面布局、相机视角和物理参数非常困难；而只给真实视频前缀又存在未来意图不明确的问题。新路线用**真实视频前缀（严格截断在切点之前，绝不泄露未来帧）**锚定场景几何与初始状态，用**一句简短动作意图**（如 *“机械臂试着把玩偶往左推。”*）锚定任务目标，再编译成**可交互、可 `reset/step` 训练 RL 策略的 MuJoCo 物理世界**。

- **两条对接流水线（统一收敛到 6 字段 EWR + 7 层验证 + RSI）**：
  1. **`direct-ewr`（多模态直出路线）**：FFmpeg 严格只解码真实视频前缀帧 + 一句中文/英文意图 + Playbook 错题本 → 统一多模态适配器直接输出 6 字段 `EWR` → 子进程沙箱 7 层验证 → 失败诊断局部修复（最多 3 轮）→ JSON Diff 沉淀进 `playbook.json` → 落盘 `world_bank_video/`。
  2. **`sol-bridge`（两阶段 Sol → EWR 融合路线）**：阶段 1 调用合并后的 `trajectory_harness`（含留出 2 帧随堂回测、单字段修补锁和切点意图续写）从真实视频前缀重建 3D 代理 `model.json`（也可直接复用已有 Sol 运行目录，0 额外 API 费用）→ 阶段 2 由 `ewr/video_bridge.py` 确定性升格为可交互 6 字段 `EWR`（自动处理坐标系归一化、平放 `capsule`/`sphere` 滚动阻尼 `condim="6"`、防穿模落桌与非平凡目标计算）→ 走同一套 7 层自动验证 + 诊断修复 + Playbook/RSI 闭环。

---

## 二、统一工作目录结构

```text
D:\新荷计划\
├── pyproject.toml                   # 统一工程配置与依赖（MuJoCo 4.0.1 / Pydantic / OpenAI / Pillow / FFmpeg / Pytest）
├── GEMINI.md                        # 项目记忆、架构决策与科研防作弊红线
├── docs\                            # 项目总方案、环境记录与 24 周双人协作计划
├── adapters\                        # [统一多模态适配层，已消除重复实现]
│   ├── base.py                      # ModelProviderAdapter（支持图文混排 messages）+ extract_message_text + 费用熔断
│   ├── cache.py                     # 原子临时文件落盘的磁盘 ResponseCache（多模态消息哈希防重复计费）
│   ├── reuse.py                     # PrefixReuseAdapter（跨版本只读缓存复用）+ HttpJournal（HTTP 脱敏审计日志）
│   ├── openai_adapter.py            # 唯一 OpenAI 兼容适配器（支持 gpt-6.2-sol/gpt-6-luna 协议、参数降级重试、单价计费）
│   ├── manual_bridge_adapter.py     # 零费用网页人工桥接（自动将多模态 base64 帧导出为本地 .jpg 附件）
│   ├── mock_adapter.py              # FixtureMockAdapter（同时支持真实视频前缀任务与旧文字基准单测）
│   └── json_utils.py                # Markdown 代码块剥离清洗
├── ewr\                             # [共享可执行世界契约与视频桥接层]
│   ├── schema.py                    # 固定 6 字段 EWR（支持 box/sphere/cylinder/capsule 与非泄漏 source_video 元数据）
│   ├── serialization.py             # JSON 序列化、Schema 导出与内容哈希
│   └── video_bridge.py              # 真实视频前缀 FFmpeg 编码器 + Sol 3D 代理 -> 可交互 EWR 确定性升格器
├── trajectory_harness\              # [合流后的 Sol v1.4 视频前缀轨迹与 3D 代理重建包，共 28 模块]
│   ├── loop.py / plans.py / intent.py / dynamics.py / pushing.py / replay.py / media.py ...
├── sim\                             # MuJoCo 编译器（支持 condim=6 滚动阻尼）、7 标准世界接口、脚本专家与模板
├── validators\                      # 7 层自动验证流水线（含四元数朝向精确高度检测、零状态泄漏、100-seed 回放）
├── harness\                         # 统一闭环调度引擎
│   ├── video_pipeline.py            # 新路线主引擎：real video prefix + intent -> direct-ewr / sol-bridge -> RSI
│   ├── run.py                       # 统一 CLI（--input-mode video-intent / text）
│   ├── sandbox.py / free_code_baseline.py / playbook.py / promote.py / world_bank.py
├── benchmarks\
│   ├── video_manifests\             # 真实视频清单：dev20.json / intent20.json / dev20_palm.json / Sol_Dev20_instructions.csv
│   ├── video_tasks.py               # VideoTaskSpec + load_intent20_video_tasks + make_custom_video_task
│   ├── loader.py / splits.yaml      # 保留旧纯文字任务集（regression / ablation）
│   └── tasks\ / selection_tasks\ / hidden_tasks\ / hard_tasks\
├── scripts\
│   ├── run_sol_video.py             # 原 Sol v1.4 Intent20 真实视频批跑入口（已切换统一 adapters）
│   ├── compare_intent.py            # intent20 vs blind20 / v1.4 配对评测脚本
│   ├── verify_replay_100_seeds.py   # 100-seed 确定性回放压测
│   └── analyze_world_diversity.py   # 世界库结构多样性统计
└── tests\                           # 全量统一测试套件（含 43 项主仓测试 + 51 项 trajectory 测试 + 4 项视频融合测试）
    ├── test_video_prefix_pipeline.py
    └── trajectory\                  # 迁移自原 harness_sol_base_v1_4_intent20 的 6 组完整回归测试
```

---

## 三、常用命令速查（PowerShell）

### 1. 运行全量统一自动化测试

```powershell
# 运行全部 98 项单元测试与端到端测试（主仓 + trajectory_harness + 视频前缀融合闭环）
.\.venv\Scripts\python.exe -m pytest -v

# 仅快速验证新路线（真实视频前缀编码 + Sol->EWR 7层验证 + direct-ewr / sol-bridge 闭环）
.\.venv\Scripts\python.exe -m pytest tests/test_video_prefix_pipeline.py -v
```

### 2. 新路线主入口：`python -m harness.run --input-mode video-intent`

```powershell
# (A) 离线 Mock 快速演练 Intent20 真实视频任务清单（验证 EWR 生成 -> 7 层沙箱 -> Playbook -> WorldBank）
.\.venv\Scripts\python.exe -m harness.run `
  --input-mode video-intent `
  --adapter mock `
  --limit 5 `
  --summary-json logs\video_mock_summary.json

# (B) 接入真实 RoboNet 视频目录 + 真实多模态闭源模型（direct-ewr 模式）
$env:OPENAI_BASE_URL = "https://llm-api.net/v1"
$env:OPENAI_API_KEY  = "你的真实API_KEY"
$env:OPENAI_MODEL    = "gpt-6.2-sol"   # 或 gpt-4o / gemini-2.5-pro / claude-sonnet-4

.\.venv\Scripts\python.exe -m harness.run `
  --input-mode video-intent `
  --video-pipeline direct-ewr `
  --video-root ..\robonet_sampler_split `
  --require-video-file `
  --adapter openai `
  --playbook-mode cross_task `
  --max-rounds 3 `
  --max-cost-usd 1.0 `
  --summary-json logs\video_direct_ewr_summary.json

# (C) 两阶段 Sol->EWR 融合模式（可复用已跑完的 Sol runs\intent20 目录，零额外 LLM 费先做确定性升格 + 7 层验证）
.\.venv\Scripts\python.exe -m harness.run `
  --input-mode video-intent `
  --video-pipeline sol-bridge `
  --video-root ..\robonet_sampler_split `
  --sol-runs-dir runs\intent20 `
  --adapter openai `
  --max-rounds 3 `
  --summary-json logs\video_sol_bridge_summary.json

# (D) 任意单个本地真实 .mp4 视频前缀 + 一句中文意图快速建世界
.\.venv\Scripts\python.exe -m harness.run `
  --video-file "D:\path\to\real_robot_clip.mp4" `
  --intent "机械臂试着把玩偶往左推。" `
  --prefix-frames 6 `
  --adapter openai `
  --max-cost-usd 0.5
```

### 3. 运行 Sol v1.4 Intent20 视频轨迹推演与配对对照

```powershell
# 查看 20 条真实视频切点与中文意图计划
.\.venv\Scripts\python.exe scripts\run_sol_video.py --plan --data-dir ..\robonet_sampler_split

# 跑 intent20 有指令组 & blind20 无指令对照组
.\.venv\Scripts\python.exe scripts\run_sol_video.py --data-dir ..\robonet_sampler_split --retry-invalid --budget 1
.\.venv\Scripts\python.exe scripts\run_sol_video.py --data-dir ..\robonet_sampler_split --blind --retry-invalid --budget 1

# 生成配对对照指标（掌心 ADE / 六查询点 ADE / 回退数）
.\.venv\Scripts\python.exe scripts\compare_intent.py
```

### 4. 零费用网页人工桥接（支持多模态视频帧自动导出）

```powershell
# 自动把采样后的视频前缀帧导出为 .cache\manual_bridge\*_frame_01.jpg，并生成精简 Markdown Prompt
.\.venv\Scripts\python.exe -m harness.run `
  --input-mode video-intent `
  --video-root ..\robonet_sampler_split `
  --adapter manual `
  --limit 1
```

### 5. 阶段 1–5 离线端到端底座命令速查（无 API 可直接跑通）

```powershell
# 一键无 API 全流程冒烟（生成离线 fixture -> 5 项硬红线校验 -> 生成统计报告 -> Stage 1 双引擎/对比评测 -> 等预算冻结 A/B -> Stage 2 独立参考环境评测）
.\.venv\Scripts\python.exe scripts\data\generate_offline_fixtures.py; `
.\.venv\Scripts\python.exe scripts\validate_dataset_splits.py --manifests benchmarks\video_manifests\offline_stage1_dev.json benchmarks\video_manifests\offline_stage1_val.json benchmarks\video_manifests\offline_stage1_test.json --json-out harness_runs\stage1_validate.json; `
.\.venv\Scripts\python.exe scripts\summarize_datasets.py; `
.\.venv\Scripts\python.exe scripts\eval_stage1.py --manifest benchmarks\video_manifests\offline_stage1_test.json --comparison-mode both --json-out harness_runs\stage1_eval\report.json --md-out harness_runs\stage1_eval\report.md; `
.\.venv\Scripts\python.exe scripts\eval_frozen_harness_ab.py --test-manifest benchmarks\video_manifests\offline_stage1_test.json --adapter mock --run-id smoke_ab --json-out harness_runs\frozen_ab\report.json --md-out harness_runs\frozen_ab\report.md; `
.\.venv\Scripts\python.exe -m rl.benchmark_runner --task-yaml benchmarks\stage2_tasks\push.yaml --export-demos harness_runs\stage2_smoke\demos.hdf5 --json-out harness_runs\stage2_smoke\report.json --md-out harness_runs\stage2_smoke\report.md
```

接入真实本地数据集与真实大模型 API 时的切换命令：

```powershell
# (0) 按需流式拉取四大数据源真实小样本（DROID + RoboNet + OXE bridge/fractal + robomimic Lift/Can，先装可选依赖 `uv pip install -e ".[realdata]"`）
.\.venv\Scripts\python.exe scripts\data\fetch_real_samples.py --droid-count 8 --robonet-count 8 --oxe-bridge-count 4 --oxe-fractal-count 4 --robomimic-tasks lift can --robomimic-demos 10

# (1) 阶段 1 真实数据准备（支持 --limit / --dry-run / --download-sample，按需采样防 TB 级下载）
.\.venv\Scripts\python.exe scripts\data\prepare_droid.py --source-dir data_raw\droid --output-root data_prepared\stage1_real --manifest-out data_prepared\stage1_real\droid_all.json --limit 30
.\.venv\Scripts\python.exe scripts\data\prepare_robonet.py --source-dir data_raw\robonet --output-root data_prepared\stage1_real --manifest-out data_prepared\stage1_real\robonet_all.json --limit 30
.\.venv\Scripts\python.exe scripts\data\prepare_oxe.py --source-dir data_raw\oxe --subset bridge --output-root data_prepared\stage1_real --manifest-out data_prepared\stage1_real\oxe_bridge_all.json --limit 30
.\.venv\Scripts\python.exe scripts\data\prepare_robomimic_stage2.py --source-dir data_raw\robomimic --limit 30

# (2) 零费用 API 前全套就绪自检（校验 5 项防泄题、ManualBridge 多模态导图、双引擎/冻结 A/B、Meta-Harness 经验聚合、真实 HDF5 MLP-BC 训练与数据效率扫描）
.\.venv\Scripts\python.exe scripts\run_pre_api_readiness.py --dataset-prefix real_all24

# (2) 同源分组切分并锁定 preregistration.yaml SHA-256 + 5 项硬红线校验
.\.venv\Scripts\python.exe scripts\data\build_splits.py --input-manifests data_prepared\stage1\droid_all.json data_prepared\stage1\robonet_all.json data_prepared\stage1\oxe_all.json --dataset-name real_stage1 --update-preregistration
.\.venv\Scripts\python.exe scripts\validate_dataset_splits.py --manifests benchmarks\video_manifests\real_stage1_dev.json benchmarks\video_manifests\real_stage1_val.json benchmarks\video_manifests\real_stage1_test.json

# (3) 切换真实闭源模型执行冻结等预算 A/B 对比（可选提前安装 `uv pip install h5py` 以支持原生 HDF5）
$env:OPENAI_BASE_URL = "https://llm-api.net/v1"
$env:OPENAI_API_KEY  = "你的真实API_KEY"
$env:OPENAI_MODEL    = "gpt-6.2-sol"
.\.venv\Scripts\python.exe scripts\eval_frozen_harness_ab.py --test-manifest benchmarks\video_manifests\real_stage1_test.json --adapter openai --max-calls 60 --max-tokens 150000 --max-cost-usd 2.0
```

### 6. 保留的纯文字基线、100-seed 压测与 RSI 晋级门禁

```powershell
# 纯文字对照实验（用于 video-intent vs text-only 消融）
.\.venv\Scripts\python.exe -m harness.run --input-mode text --adapter mock --summary-json logs\text_summary.json

# H_t -> H_{t+1} 版本晋级考核（支持审测分离 SHA-256 校验与 20% 人工抽查清单）
.\.venv\Scripts\python.exe -m harness.promote --baseline logs\summary_a.json --candidate logs\summary_b.json --world-bank-dir world_bank_video --output-dir logs\promotion

# 100-seed 确定性回放压测与多样性统计
.\.venv\Scripts\python.exe scripts\verify_replay_100_seeds.py --num-seeds 100
.\.venv\Scripts\python.exe scripts\analyze_world_diversity.py
```

---

## 四、科研防作弊与安全红线（新路线升级版）

1. **严禁后缀帧泄题**：`ewr/video_bridge.py` 复用 `trajectory_harness/media.py` 的 FFmpeg `trim=end_frame=<prefix_frames>` 严格截断解码，切点之后的真实后缀帧绝不进入模型上下文。
2. **零观察状态泄漏**：`TaskConfig.source_video` 仅用于追溯视频来源与意图元数据，严禁进入 `get_policy_observation()`；`FORBIDDEN_OBS_FIELDS` 已新增封禁 `source_video`、`video_id`、`intent_prompt`。
3. **审测分离与费用硬熔断**：`harness/promote.py` 通过 `validators/pipeline.py` SHA-256 防止私改验证门槛；`ResponseCache` 使用原子落盘防并发/中断损坏，`--max-cost-usd` 触发即硬熔断。
