# 新荷计划项目记忆与工作区上下文（Project Memory & Handoff）

> 本文件由前序工作区会话迁移生成，供打开 `D:\新荷计划` 工作区的 Agent 在首轮对话直接继承完整项目背景、技术约束、本地环境与实施计划。完整文档见 `docs/` 目录。

## 1. 项目核心目标与研究边界

本项目聚焦一个 **6 个月（24 周）闭环**的「代码智能体驱动的可执行物理世界与非视觉具身智能」研究与工程系统（详见 [docs/项目实施Pipeline.md](docs/项目实施Pipeline.md)）：

- **核心流程（已升级合流至「真实视频前缀 + 少量语言提示 → 可交互 EWR」路线）**：真实视频前缀（严格截断在切点前，锚定几何与初态）+ 少量中文/英文意图提示（锚定任务目标）→ 多模态闭源 Coding Agent（支持 `direct-ewr` 直出或 `sol-bridge` 两阶段 Sol 3D 代理升格）生成/修改固定 6 字段可执行世界表示（EWR）→ 编译为确定性可交互 MuJoCo 物理环境（含 `capsule` 图元与 `condim="6"` 滚动阻尼）→ 7 层自动验证（程序/状态/几何/物理/回放/奖励/任务可解性）→ 结构化失败诊断与最多 3 轮局部修复 → 沉淀至世界库与 Playbook 技能库（RSI Harness 版本迭代）→ 训练并评测**纯低维结构化状态输入**（无视觉图像）的具身策略（PPO/SAC + 可选 World Expert 状态预测辅助头）。
- **代码合流现状**：原独立目录 `harness_sol_base_v1_4_intent20/` 已拆解合并入主仓统一包结构——重复的 `adapter`/`cache` 已消除并统一收口到 `adapters/`（原生支持多模态图文消息、原子磁盘缓存、`gpt-6.2-sol` 协议、`PrefixReuseAdapter` 和 `HttpJournal`），`trajectory_harness/`（28 模块）与 `benchmarks/video_manifests/`（`dev20.json` / `intent20.json` / `dev20_palm.json`）已纳入主仓，核心桥接器位于 `ewr/video_bridge.py` 与 `harness/video_pipeline.py`。
- **第一阶段聚焦 3 类刚体操作模板**：`Push`、`PickPlace`、`Drawer`（复杂任务由已验证的简单机制组合）。
- **7 个标准世界运行时接口**：`reset(seed)`、`step(action)`、`get_state()`、`get_policy_observation()`、`check_invariants()`、`is_success()` / `is_failure()`、`replay(trace)`。
- **核心实验矩阵（E1–E7）**：模型选型（E1，18 个任务 × 3 次，主指标 `Cost per Valid World`）、RSI 组件消融（E2）、生成方式对比（E3）、EWR 表示对比（E4）、训练环境对比（E5）、World Expert 状态预测消融（E6）、经验迁移（E7）。

## 2. 已确认的关键决策与红线约束

1. **物理引擎选型（已调整为 MuJoCo）**：
   - 原 Pipeline 文档第 4.3 节提及 ManiSkill 3，但实测本机为 **Windows x86_64 纯 CPU 环境（无 `nvidia-smi` / 独立 NVIDIA GPU）**。
   - 经确认已采用 **MuJoCo 4.0.1** 作为本机物理仿真后端，重点覆盖确定性刚体操作、状态回放与 Gymnasium + PPO/SAC 训练；世界接口仍保持后端解耦，便于未来需要时迁移或扩展。
2. **双人协作分工（2 人执行）**：
   - **成员 A（物理平台与具身策略 Lead）**：负责 MuJoCo 后端、`Push/PickPlace/Drawer` 模板、7 个标准世界接口、几何/物理/回放验证器、脚本专家与随机策略、PPO/SAC 与 World Expert 训练评测（主责 E5/E6）。
   - **成员 B（EWR 与 RSI Harness Lead）**：负责 EWR Pydantic Schema、18 选型任务与开发/回归/隐藏集、沙箱执行与程序/状态/奖励防泄漏验证器、7 类错误诊断、Playbook 与 RSI 版本晋级、模型接入与成本统计（主责 E1/E2/E3/E4/E7）。
   - 详细 24 周双人时间表与目录分工见 [docs/TEAM_PLAN_2P.md](docs/TEAM_PLAN_2P.md)。
3. **API 经费审批与调用方式未定时的抗阻塞策略**：
   - 闭源模型 API 需等学校经费审批通过后才能真实调用，且具体调用方式（官方 Key / 中转 / 校内网关）尚未确定。
   - **强制架构要求**：所有模型调用必须经过统一的 `ModelProviderAdapter` 抽象层，严禁上层 Harness 直接耦合特定厂商 SDK。
   - **审批前开发方式**：使用 `FixtureMockAdapter`（预设 7 类报错→修复夹具单测全闭环）、`ManualBridgeAdapter`（导出完整 Prompt 人工桥接小测）和 `ResponseCache`（落盘缓存防重复计费）；成员 A 提前启动人工 3 模板上的 PPO/SAC 基线（E5 对照组），保证审批期间**零停工**。
4. **不可违背的科研防作弊红线**：
   - **严禁后缀帧泄题**：真实视频前缀必须通过 FFmpeg `trim=end_frame=<prefix_frames>` 严格截断解码，切点之后的未来后缀帧严禁输入模型。
   - **审测分离**：禁止在同一晋级轮次内同时修改世界生成器并放宽验证器阈值；隐藏集与验证器阈值由成员 A 冻结审计。
   - **严禁观察状态泄漏**：`get_policy_observation()` 禁止暴露 `object_id`、`world_template_id`、`is_success`、`source_video`、`video_id`、`intent_prompt` 等泄漏字段。
   - **确定性回放**：同一版本、seed 与动作序列在 100 个 seed 上回放一致率不低于 `99%`（核心状态数值误差 `< 1e-12`）。

## 3. 本机环境与已验证资产

- **Python 与包管理**：必须使用 `uv 0.11.2` + `CPython 3.12.13`。**不要**使用系统默认 Python `3.14.5` 或失效的 `WindowsApps\python.exe` 占位符。
- **已验证虚拟环境**：`c:\Users\27367\Desktop\mujoco-world-platform\.venv\Scripts\python.exe`
  - 核心已装版本：`mujoco 4.0.1`、`mujoco-studio 4.0.1`、`mujoco-studio-wasm 4.0.1`、`gymnasium 1.4.0`、`gymnasium-robotics 1.4.2`、`torch 2.15.0`（CPU）、`stable-baselines3 2.9.2`、`tensorboard 2.21.0`、`pydantic 2.14.4`、`pyyaml 6.0.4`、`pytest 9.2.0`、`openai 3.59.0`、`httpx 0.28.1`、`numpy 2.5.5`、`scipy 1.18.1`、`imageio-ffmpeg 0.8.1`。
- **前期已完成代码与 Demo（位于桌面参考仓 `c:\Users\27367\Desktop\mujoco-world-platform\`）**：
  - `verify_mujoco_env.py`：环境自检（10/10 seed × 50 步确定性回放 + Gymnasium/PPO 冒烟均已通过）。
  - `demos/falling_ball_demo.py`：双小球下落弹跳离屏渲染 Demo（240 帧 640×480 @ 60 FPS）。
  - `ewr_video_demo/`：基于一段 2.8s 视频前缀（`媒体1.mp4`）完成了 **Video Prefix → EWR (`ewr_schema.py` / `video_prefix_ewr.json`) → MuJoCo 编译 (`compiled_world.xml` / `scene.xml`) → 2.0s 未来轨迹仿真渲染 (`future_rollout_2s.mp4`, 640×640 @ 60 FPS)**，包含精细化的 Sawyer 风格机械臂与 12–13 部件级物体，确定性回放 `max_abs_diff = 0.000e+00`。
  - **MuJoCo Studio Web Sidecar**：已验证可通过 `studiod.py` 启动实时 3D 热重载侧边栏交互（详见 [docs/ENVIRONMENT_AND_HISTORY.md](docs/ENVIRONMENT_AND_HISTORY.md)）。
- **原始会话完整记录**：`C:\Users\27367\.gemini\antigravity\brain\c3f4da65-e041-4b2d-9b92-9f385c257560\.system_generated\logs\transcript.jsonl`

## 4. 下一步建议动作（第 1 周起步）

当用户在本工作区（`D:\新荷计划`）继续推进时，优先衔接以下动作：
1. 若需要在本目录初始化独立工程，可从 `c:\Users\27367\Desktop\mujoco-world-platform\` 迁入或复用 `.venv` 与 `ewr_video_demo/ewr_schema.py`，并创建双人仓库骨架（`ewr/`、`sim/`、`rl/`、`validators/`、`adapters/`、`harness/`、`benchmarks/`、`docs/`）。
2. 与用户确认第 1 周优先落地：**EWR v1.0 正式 Schema（覆盖 Push/PickPlace/Drawer）**、**`ModelProviderAdapter` + `FixtureMockAdapter` + `ResponseCache`**，以及 **3 个手工 MuJoCo 模板与 100-seed 回放单测**。
