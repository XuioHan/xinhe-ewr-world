# 新荷计划：代码智能体驱动的可执行物理世界与非视觉具身智能（Harness v0）

本项目围绕 **“自然语言任务描述 → 可执行世界表示（EWR）→ 确定性 MuJoCo 物理编译 → 7 层自动验证与局部修复 → 世界库与 Playbook 错题本沉淀”** 构建研究与工程闭环，目标是在 **纯低维结构化状态输入（无视觉图像）** 下训练与评测具身操作策略。

当前仓库已完成 **Harness v0 全闭环与 21 任务基准扩展**（5 个冒烟任务 + 15 个公开选型任务 + 3 个锁定隐藏组合任务 + 3 个 L2/L3 障碍/堆叠难题，共 21 个去重独立任务），支持零费用本地 Mock 全流程验证、`--prompt-mode natural` 防泄题提示词隔离以及 OpenAI 兼容中转站接口。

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
├── ewr\                  # [共享契约] 固定 6 顶层字段 EWR Schema、多阶段 TaskStage、校验与序列化
├── benchmarks\           # 任务规范集与切分清单
│   ├── loader.py         # StageSpec / TaskSpec 加载器与 load_selection_tasks()
│   ├── splits.yaml       # smoke / selection_dev / regression / hidden / hard 分组清单
│   ├── tasks\            # 首批 5 个冒烟任务（01–05）
│   ├── selection_tasks\  # 15 个公开选型任务（01–06 新建、07–12 六类故障修复、13–15 多阶段）
│   ├── hidden_tasks\     # 3 个锁定隐藏组合任务（16–18，仅用于泛化验收）
│   └── hard_tasks\       # 3 个 L2/L3 难题（19 跨挡板抓放、20 双块堆叠、21 绕障两阶段推物）
├── sim\                  # [成员 A 主责] EWR→MJCF 编译器、7 个标准世界接口、模板与专家/随机策略
├── validators\           # [A/B 协同] 7 层自动验证流水线、7 类错误诊断器与沙箱 CLI
├── adapters\             # [成员 B 主责] ModelProviderAdapter 抽象层、Mock/OpenAI 适配、缓存与费用熔断
├── harness\              # [成员 B 主责] 子进程沙箱、最多 3 轮自动修复主循环、--prompt-mode 与世界库落盘
├── demos\                # MuJoCo 离线渲染演示、一键摘要脚本与实时 3D 交互查看
│   ├── render_mujoco_demos.py
│   ├── view_interactive.py
│   ├── run_live_showcase.py
│   └── outputs\          # MP4 / GIF / 关键帧故事板与修复对比图
├── tests\                # 单元测试与端到端闭环测试（33 项用例）
├── world_bank\           # 15 个公开选型任务验证通过后落盘的世界资产
├── world_bank_hidden\    # 3 个隐藏组合任务验证结果（独立隔离存储）
├── world_bank_hard\      # 3 个 L2/L3 难题验证结果
└── playbook.json         # 自动沉淀的 6 条“失败症状 → 修复经验”错题本（pb_0001–pb_0006）
```

### 各核心目录详细说明

1. **`ewr/`（固定世界契约）**
   - [ewr/schema.py](ewr/schema.py)：定义固定 6 顶层字段 `EWR` 模型（`entities`、`relations`、`dynamics`、`task`、`observation`、`randomization`），新增 `TaskStage` 与 `composite` 模板支持，并在 `ALLOWED_OBS_FIELDS` 中支持 `"task_phase"`，同时强制拦截非法物理参数（负质量、零尺寸、越界摩擦系数）及观察泄漏字段（`object_id`、`world_template_id`、`is_success` 等）。
   - [ewr/serialization.py](ewr/serialization.py)：提供 `ewr_to_json`、`ewr_from_json`、`ewr_json_schema`、`ewr_hash` 规范化序列化与哈希计算。
2. **`benchmarks/`（分层任务集）**
   - [benchmarks/loader.py](benchmarks/loader.py) 与 [benchmarks/splits.yaml](benchmarks/splits.yaml) 管理 4 套任务目录：
     - `tasks/`（5 个冒烟任务）：`push_01`、`pick_place_01`、`drawer_01`、`push_fix_clipping`、`push_fix_unreachable`。
     - `selection_tasks/`（15 个公开选型任务）：涵盖新建任务（含重物高摩擦、圆柱体抓放、偏置深抽屉）、**6 类故障修复任务**（`fix_clipping`、`fix_unreachable`、`fix_invalid_physics`、`fix_handle_out`、`fix_obs_leakage`、`fix_trivial_goal`）以及 3 个多阶段任务（两段推物、双块抓放、抽屉先开后关）。
     - `hidden_tasks/`（3 个锁定隐藏组合任务）：`hidden_drawer_then_place`、`hidden_clear_then_drawer`、`hidden_push_then_place`。
     - `hard_tasks/`（3 个 L2/L3 难题）：`pick_over_barrier`（跨静态挡板抓放）、`stack_two_cubes`（双块稳定堆叠）、`push_around_barrier`（绕静态挡板两阶段推物）。
3. **`sim/`（MuJoCo 仿真后端与策略）**
   - [sim/compiler.py](sim/compiler.py)：`compile_ewr_to_mjcf(ewr)` 动态编译多物体（含 `movable: false` 静态挡板）、抽屉柜体与多阶段目标 marker site。
   - [sim/world.py](sim/world.py)：`MuJoCoWorld` 严格实现 **7 个冻结世界接口**（`reset(seed)`、`step(action)`、`get_state()`、`get_policy_observation()`、`check_invariants()`、`is_success()` / `is_failure()`、`replay(trace)`），内置多阶段 `stage_idx` 状态机推进，并在随机化重置时固定 `movable: false` 静态障碍物。
   - [sim/templates.py](sim/templates.py) & [sim/policies.py](sim/policies.py)：支持 `object_shape`、`physics_overrides`、`extra_objects`、`composite` 组合构建；`ScriptedExpertPolicy` 内置速度前馈阻尼控制、越障安全抬升高度自动计算（`max_static_obstacle_top_z + 0.06`）及阶段切换抬爪释放逻辑。
4. **`validators/`（7 层自动验证与诊断）**
   - [validators/pipeline.py](validators/pipeline.py) & [validators/diagnoser.py](validators/diagnoser.py)：按顺序执行程序/状态/几何（穿模 `<= 2 mm` + 单/多阶段工作空间可达性）/物理/回放（`< 1e-12`）/奖励与防泄漏/任务可解性（随机 `<= 0.40`、专家 `= 1.00`）7 层检查并输出 7 类结构化诊断提示。
5. **`adapters/`（模型统一接入层与费用保护）**
   - [adapters/base.py](adapters/base.py)：统一抽象 `ModelProviderAdapter.generate(...)` 与 `BudgetExceededError` 硬熔断异常。
   - [adapters/mock_adapter.py](adapters/mock_adapter.py)：`FixtureMockAdapter` 支持全部 21 个任务，可对 6 类故障任务在第 1 轮注入对应缺陷（含 Schema 级非法质量/摩擦与观察泄漏字段），收到诊断后第 2 轮返回修复后 EWR。
   - [adapters/openai_adapter.py](adapters/openai_adapter.py) & [adapters/cache.py](adapters/cache.py)：支持任意 OpenAI 兼容中转站，内置基于 `(model, prompt_hash, seed)` 的磁盘 `ResponseCache` 去重缓存。
6. **`harness/`（调度闭环、防泄题与经验库）**
   - [harness/sandbox.py](harness/sandbox.py)：在独立子进程与超时限制下运行 `validators.cli`。
   - [harness/run.py](harness/run.py)：Harness v0 主循环 CLI，新增 **`--prompt-mode structured|natural`**：
     - `structured`（默认）：兼容 `FixtureMockAdapter`；
     - `natural`（接真实模型评测用）：仅传入纯自然语言 `DESCRIPTION`、工作空间与历史 `PLAYBOOK_LESSONS`，**严禁暴露 `INIT_POS`、`GOAL_POS`、`GOAL_JOINT_POS`、`TARGET_ENTITY` 与 `FAULT_HINT`**。
7. **`demos/`（MuJoCo 可视化演示与一键展示）**
   - [demos/render_mujoco_demos.py](demos/render_mujoco_demos.py)：离屏渲染生成视频、GIF 与汇报大图，输出至 `demos/outputs/`：
     - 基础 3 模板：`push_01_demo.*`、`pick_place_01_demo.*`、`drawer_01_demo.*` 与 [all_demos_storyboard.png](demos/outputs/all_demos_storyboard.png)
     - 多阶段与隐藏组合：`drawer_open_and_close_demo.*`、`hidden_drawer_then_place_demo.*`、`hidden_clear_then_drawer_demo.*` 与 [multistage_composite_storyboard.png](demos/outputs/multistage_composite_storyboard.png)
     - 3 类几何故障修复前后对比：[repair_comparison.png](demos/outputs/repair_comparison.png) 与 [repairs_trio_comparison.png](demos/outputs/repairs_trio_comparison.png)
     - 3 个 L2/L3 难题：`pick_over_barrier_demo.*`、`stack_two_cubes_demo.*`、`push_around_barrier_demo.*` 与 [hard_tasks_storyboard.png](demos/outputs/hard_tasks_storyboard.png)
   - [demos/view_interactive.py](demos/view_interactive.py)：支持加载 `world_bank/`、`world_bank_hidden/`、`world_bank_hard/` 中的任意任务打开 MuJoCo 实时 3D 交互窗口。
   - [demos/run_live_showcase.py](demos/run_live_showcase.py)：一键打印 6 类故障修复摘要与 `playbook.json` 映射（`--headless` 模式不弹窗），默认启动 `hidden_drawer_then_place` 实时 3D 循环演示。

---

## 二、目前已完成的工作与验收情况

- **工程与环境**：基于 `uv 0.11.2` + `CPython 3.12.13` 完成环境初始化（严格隔离系统 Python 3.14），核心依赖 `mujoco==4.0.1`、`gymnasium==1.4.0`、`pydantic==2.14.4`、`openai==3.60.0`、`pytest==9.2.0` 等全部就绪。
- **全量测试通过**：`pytest -v` 共 **33 项用例全部通过**（覆盖 Schema 校验、10-seed × 50 步 `< 1e-12` 确定性回放、静态+动态防泄漏、6 类故障诊断修复、多阶段与隐藏组合任务、`--prompt-mode natural` 防泄题及 3 个 L2/L3 难题）。
- **基准闭环实测**：
  - `selection_tasks`（15 个公开任务）：**15/15 通过（`Pass@1 = 60.0%`，`Repair@3 = 100.0%`）**，6 条修复经验沉淀至 [playbook.json](playbook.json)（`pb_0001`–`pb_0006`），世界资产落盘至 `world_bank/`。
  - `hidden_tasks`（3 个隐藏组合任务）：**3/3 通过（`Pass@1 = 100.0%`）**，独立落盘至 `world_bank_hidden/`（未污染主 `playbook.json`）。
  - `hard_tasks`（3 个难题）：**3/3 通过（`Pass@1 = 100.0%`）**，落盘至 `world_bank_hard/`。
- **可视化与展示就绪**：全部 9 个任务演示视频/GIF、4 张汇总对比大图及 `run_live_showcase.py --headless` 均已实测通过。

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

### 2. 运行测试、三套任务闭环与 3D 演示

```powershell
# 1. 运行全量 33 项单测与端到端测试
.\.venv\Scripts\python.exe -m pytest -v

# 2. 运行 15 个公开选型任务 Mock 闭环（落盘到 world_bank/ 与 playbook.json）
.\.venv\Scripts\python.exe -m harness.run --adapter mock --tasks-dir benchmarks/selection_tasks --max-rounds 3 --max-cost-usd 1.0

# 3. 运行 3 个隐藏组合任务（独立落盘，不污染主 playbook.json）
.\.venv\Scripts\python.exe -m harness.run --adapter mock --tasks-dir benchmarks/hidden_tasks --world-bank-dir world_bank_hidden --playbook-path .cache/hidden_test_playbook.json --max-rounds 3 --max-cost-usd 1.0

# 4. 运行 3 个 L2/L3 难题
.\.venv\Scripts\python.exe -m harness.run --adapter mock --tasks-dir benchmarks/hard_tasks --world-bank-dir world_bank_hard --max-rounds 3

# 5. 一键展示 6 类故障修复摘要 + hidden_drawer_then_place 3D 实时交互演示（仅输出摘要可加 --headless）
.\.venv\Scripts\python.exe demos\run_live_showcase.py

# 6. 指定任务启动 MuJoCo 实时 3D 交互预览（支持 21 个任务中的任意 task_id）
.\.venv\Scripts\python.exe demos\view_interactive.py --task pick_over_barrier --loop
.\.venv\Scripts\python.exe demos\view_interactive.py --task stack_two_cubes --loop
.\.venv\Scripts\python.exe demos\view_interactive.py --task push_around_barrier --loop

# 7. 重新渲染离线视频与关键帧大图（默认增量渲染难题，追加 --force-all 可重渲全部）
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

### 2. 启动真实 API 的防泄题 RSI 评测循环

将 `--adapter` 设为 `openai`，并务必开启 **`--prompt-mode natural`** 与单次费用上限 `--max-cost-usd`：

```powershell
# 在 15 个公开选型任务上以纯自然语言描述启动真实模型（防坐标与故障提示泄题）
.\.venv\Scripts\python.exe -m harness.run --adapter openai --prompt-mode natural --tasks-dir benchmarks/selection_tasks --max-rounds 3 --max-cost-usd 1.0
```

### 3. 内置保护与科研红线说明

- **提示词防泄题（`--prompt-mode natural`）**：屏蔽 `INIT_POS`、`GOAL_POS`、`GOAL_JOINT_POS`、`TARGET_ENTITY` 与 `FAULT_HINT`，确保真实模型只从任务语义与 Playbook 历史经验出发构造世界。
- **防重复计费（`ResponseCache`）**：相同 `(model, messages, json_schema, seed)` 的请求会自动命中 `.cache/adapter_responses/` 本地缓存，计费 `$0.00` 直接返回。
- **费用硬熔断（`--max-cost-usd`）**：累计估算开销达到预算上限时自动抛出 `BudgetExceededError` 中止后续请求，防止循环失控烧费。
- **科研防作弊红线**：
  - **审测分离**：严禁在同一迭代轮次内同时修改世界生成器和放宽 `validators/` 中的验证阈值；
  - **零状态泄漏**：`get_policy_observation()` 禁止输出 `object_id`、`world_template_id`、`is_success` 等泄漏字段。
