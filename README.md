# 新荷计划：代码智能体驱动的可执行物理世界与非视觉具身智能（Harness v0）

本项目围绕 **“自然语言任务描述 → 可执行世界表示（EWR）→ 确定性 MuJoCo 物理编译 → 7 层自动验证与局部修复 → 世界库与 Playbook 错题本沉淀”** 构建研究与工程闭环，目标是在 **纯低维结构化状态输入（无视觉图像）** 下训练与评测具身操作策略。

当前仓库已完成 **初级 Harness v0 最小可运行闭环**（支持零费用本地 Mock 跑通全流程，已预留 OpenAI 兼容中转站接口，拿到 API Key 后可直接启动 RSI 迭代）。

---

## 一、工作目录结构与模块职责

```text
xinhe-harness-v0\         # 本地工作目录为 D:\新荷计划\；分享压缩包已剔除 .venv 与缓存
├── pyproject.toml        # 工程配置与依赖声明（CPython 3.12 + MuJoCo 4.0.1 + Pydantic + Pytest）
├── .venv\                # [本地按需生成] 基于 uv 构建的 Python 3.12 独立虚拟环境（未打入分享包）
├── GEMINI.md             # 项目背景记忆与科研红线约束
├── docs\                 # 项目总方案、环境记录与 24 周双人协作分工文档
│   ├── 项目实施Pipeline.md
│   ├── TEAM_PLAN_2P.md
│   └── ENVIRONMENT_AND_HISTORY.md
├── ewr\                  # [共享契约] 固定 6 顶层字段 EWR Schema、校验与 JSON 序列化
├── benchmarks\           # 首批 5 个冒烟任务规范（YAML）及加载器
├── sim\                  # [成员 A 主责] EWR→MJCF 编译器、7 个标准世界接口、3 类模板与专家/随机策略
├── validators\           # [A/B 协同] 7 层自动验证流水线、7 类错误诊断器与沙箱 CLI
├── adapters\             # [成员 B 主责] ModelProviderAdapter 抽象层、Mock/OpenAI 适配、缓存与费用熔断
├── harness\              # [成员 B 主责] 子进程安全沙箱、最多 3 轮自动修复主循环、Playbook 与世界库落盘
├── demos\                # MuJoCo 离线渲染演示（MP4/GIF/关键帧对比）与实时 3D 交互查看脚本
├── tests\                # 单元测试与端到端闭环测试（20 项用例）
├── world_bank\           # Harness 验证通过并落盘的世界资产（ewr.json / model.xml / 验证报告）
└── playbook.json         # 自动沉淀的“失败症状 → 修复经验”错题本
```

### 各核心目录详细说明

1. **`ewr/`（固定世界契约）**
   - [ewr/schema.py](ewr/schema.py)：定义固定 6 顶层字段 `EWR` 模型（`entities`、`relations`、`dynamics`、`task`、`observation`、`randomization`），强制拦截非法物理参数（负质量、零尺寸、越界摩擦系数）以及观察泄漏字段（`object_id`、`world_template_id`、`is_success` 等）。
   - [ewr/serialization.py](ewr/serialization.py)：提供 `ewr_to_json`、`ewr_from_json`、`ewr_json_schema`、`ewr_hash` 规范化序列化与哈希计算。
2. **`benchmarks/`（首批任务规范）**
   - [benchmarks/loader.py](benchmarks/loader.py) 负责加载 `benchmarks/tasks/` 下的 5 个冒烟任务：
     - **3 个新建任务**：`push_01`（推木块到目标区）、`pick_place_01`（抓取方块并放置到目标区）、`drawer_01`（沿 `-Y` 轴拉开抽屉）。
     - **2 个故意埋错修复任务**：`push_fix_clipping`（初始物体 `z=0.005` 陷入桌面 20 mm）、`push_fix_unreachable`（目标点 `x=0.65` 超出 `[-0.30, 0.30]` 工作空间）。
3. **`sim/`（MuJoCo 仿真后端与策略）**
   - [sim/compiler.py](sim/compiler.py)：`compile_ewr_to_mjcf(ewr)` 将 EWR 动态编译为 MuJoCo MJCF XML，包含 `cartesian_pusher`（推杆）、`cartesian_gripper`（平行夹爪）以及带防穿模间隙和 T 型把手的 `drawer` 抽屉柜体。
   - [sim/world.py](sim/world.py)：`MuJoCoWorld` 严格实现 **7 个冻结世界接口**：
     `reset(seed)`、`step(action)`、`get_state()`、`get_policy_observation()`、`check_invariants()`、`is_success()` / `is_failure()`、`replay(trace)`。
   - [sim/templates.py](sim/templates.py) & [sim/policies.py](sim/policies.py)：提供 3 类刚体模板构建器、`RandomPolicy` 与闭环 `ScriptedExpertPolicy`。
4. **`validators/`（7 层自动验证与诊断）**
   - [validators/pipeline.py](validators/pipeline.py) & [validators/diagnoser.py](validators/diagnoser.py)：按顺序执行 7 层检查并归类为 7 类错误（`schema` / `compile` / `numerical` / `geometry` / `dynamics` / `reward` / `unsolvable`）：
     1. **程序层**：Schema 校验 + MJCF 编译与加载；
     2. **状态层**：状态字段完整且全有限（无 NaN/Inf）；
     3. **几何层**：初始接触穿模 `<= 2 mm` 且目标点/物体/把手位于工作空间内；
     4. **物理层**：50 步零动作与随机动作仿真满足物理不变量（无速度/接触爆炸）；
     5. **回放层**：同 seed 同动作序列多次回放，`qpos` / `qvel` 误差 `< 1e-12`；
     6. **奖励与防泄漏层**：静态 + 动态检查 `get_policy_observation()` 无禁用字段，奖励与成功判定一致；
     7. **任务可解性层**：随机策略成功率 `<= 0.4`，脚本专家成功率 `= 1.0`。
5. **`adapters/`（模型统一接入层与费用保护）**
   - [adapters/base.py](adapters/base.py)：定义统一抽象 `ModelProviderAdapter.generate(role, messages, json_schema, max_tokens, budget_cap)` 与 `BudgetExceededError` 硬熔断异常。
   - [adapters/mock_adapter.py](adapters/mock_adapter.py)：`FixtureMockAdapter`（零费用本地闭环：第 1 轮对埋错任务返回故障 EWR，收到诊断后第 2 轮返回修复后 EWR）。
   - [adapters/openai_adapter.py](adapters/openai_adapter.py) & [adapters/cache.py](adapters/cache.py)：`OpenAICompatibleAdapter` 支持任意 OpenAI 兼容中转站，并内置基于 `(model, prompt_hash, seed)` 的磁盘 `ResponseCache` 去重缓存。
6. **`harness/`（调度闭环、沙箱与经验库）**
   - [harness/sandbox.py](harness/sandbox.py)：在独立子进程与超时限制下运行 `validators.cli`。
   - [harness/run.py](harness/run.py)：Harness v0 主循环 CLI（检索 `playbook.json` → 调 Adapter 生成 → 沙箱 7 层验证 → 失败回传诊断最多修复 3 轮 → 成功写入 `world_bank/`，若经历修复则自动将经验写入 `playbook.json`）。
7. **`demos/`（MuJoCo 可视化演示）**
   - [demos/render_mujoco_demos.py](demos/render_mujoco_demos.py)：离屏渲染生成视频、动图与对比图，结果位于 `demos/outputs/`：
     - `push_01_demo.mp4` / `.gif`
     - `pick_place_01_demo.mp4` / `.gif`
     - `drawer_01_demo.mp4` / `.gif`
     - `all_demos_storyboard.png`（3 任务 × 4 关键帧总览故事板）
     - `repair_comparison.png`（`push_fix_clipping` 第 1 轮穿模 `-20 mm` vs 第 2 轮修复对比图）
   - [demos/view_interactive.py](demos/view_interactive.py)：打开本地 MuJoCo 实时 3D 交互窗口观看任务回放。

---

## 二、目前已完成的工作与验收情况

- **工程与环境**：基于 `uv 0.11.2` + `CPython 3.12.13` 完成环境初始化（严格隔离系统 Python 3.14），核心依赖 `mujoco==4.0.1`、`gymnasium==1.4.0`、`pydantic==2.14.4`、`openai==3.60.0`、`pytest==9.2.0` 等全部就绪。
- **Mock 全闭环跑通**：运行 `FixtureMockAdapter` 完成 5 个冒烟任务，**通过率 5/5（Pass@1 = 60.0%，Repair@3 = 100.0%）**：
  - `push_01`、`pick_place_01`、`drawer_01` 第 1 轮直接通过 7 层验证并存入 `world_bank/`；
  - `push_fix_clipping` 与 `push_fix_unreachable` 第 1 轮均被第 3 层（`geometry`）精准拦截并生成修复提示，第 2 轮自动修复通过，同时在 `playbook.json` 中自动沉淀 `pb_0001`、`pb_0002` 两条几何修复经验。
- **全量测试通过**：`pytest -v` 共 **20 项用例全部通过**（覆盖 3 类模板各自的 **10 个随机 seed × 50 步** 确定性回放 `< 1e-12`、静态+动态防泄漏检查、专家/随机策略可解性、7 层验证器诊断、磁盘缓存与费用硬熔断）。
- **MuJoCo 演示导出**：已完成 3 个操作任务的视频/GIF 渲染、故事板汇总以及穿模修复前后对比图。

---

## 三、快速复现与演示查看（PowerShell）

> ⚠️ **注意**：请务必使用 `uv` + **CPython 3.12** 创建项目本地 `.venv` 后通过 `.\.venv\Scripts\python.exe` 运行，不要使用系统默认 Python 3.14 或 WindowsApps 占位符。

### 1. 首次解压后的环境初始化

进入解压后的项目根目录（如 `xinhe-harness-v0\` 或本地 `D:\新荷计划\`）：

```powershell
# 若本机尚未安装 uv，可先执行：winget install astral-sh.uv
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .

# （可选）如需重新渲染 demos\outputs\ 中的 MP4/GIF 视频与对比图，再补装渲染依赖：
uv pip install --python .venv\Scripts\python.exe pillow imageio imageio-ffmpeg
```

### 2. 运行测试、闭环与 3D 演示

```powershell
# 1. 运行全量 20 项单测与端到端测试
.\.venv\Scripts\python.exe -m pytest -v

# 2. 运行 Harness v0 Mock 闭环（最多 3 轮修复，落盘到 world_bank/ 与 playbook.json）
.\.venv\Scripts\python.exe -m harness.run --adapter mock --max-rounds 3 --max-cost-usd 1.0

# 3. 启动 MuJoCo 实时 3D 交互窗口观看专家执行（支持 push_01 / pick_place_01 / drawer_01 等）
.\.venv\Scripts\python.exe demos\view_interactive.py --task pick_place_01 --loop

# 4. 重新渲染离线视频与关键帧对比图到 demos\outputs\
.\.venv\Scripts\python.exe demos\render_mujoco_demos.py
```

---

## 四、后续如何接入真实闭源模型 API（中转站 / 校内网关 / 官方）

由于代码层已通过 `ModelProviderAdapter` 与具体模型厂商解耦，拿到 API 经费与接口后 **无需修改任何业务代码**，只需按以下步骤切换：

### 1. 配置环境变量

在项目根目录的 PowerShell 中设置中转站地址与密钥（兼容任何 OpenAI Chat Completions 格式的代理/网关）：

```powershell
$env:OPENAI_BASE_URL = "https://你的中转站地址/v1"
$env:OPENAI_API_KEY  = "sk-你的真实API_KEY"
$env:OPENAI_MODEL    = "你的目标模型名"   # 可选，不设则默认 gpt-4o-mini
```

### 2. 启动真实 API 的 Harness v0 循环

将 `--adapter` 从 `mock` 改为 `openai`，并设置单次运行的硬费用上限 `--max-cost-usd`：

```powershell
.\.venv\Scripts\python.exe -m harness.run --adapter openai --max-rounds 3 --max-cost-usd 1.0
```

### 3. 内置保护与科研红线说明

- **防重复计费（`ResponseCache`）**：相同 `(model, messages, json_schema, seed)` 的请求会自动命中 `.cache/adapter_responses/` 本地缓存，计费 `$0.00` 直接返回。
- **费用硬熔断（`--max-cost-usd`）**：累计估算开销达到预算上限时自动抛出 `BudgetExceededError` 中止后续请求，防止循环失控烧费。
- **科研防作弊红线**：
  - **审测分离**：严禁在同一迭代轮次内同时修改世界生成器和放宽 `validators/` 中的验证阈值；
  - **零状态泄漏**：`get_policy_observation()` 禁止输出 `object_id`、`world_template_id`、`is_success` 等泄漏字段。
