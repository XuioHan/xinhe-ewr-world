# 新荷计划：代码智能体驱动的可执行物理世界与非视觉具身智能（Harness v0/v1）

本项目围绕 **“自然语言任务描述 → 可执行世界表示（EWR）→ 确定性 MuJoCo 物理编译 → 7 层自动验证与局部修复 → JSON Diff Playbook 沉淀与版本晋级”** 构建研究与工程闭环，目标是在 **纯低维结构化状态输入（无视觉图像）** 下训练与评测具身操作策略。

当前仓库已完成 **无 API 阶段四大工程板块（P0–P4 工程基建收口）**：具备 21 个去重独立任务、零费用网页人工桥接与中转站加固适配器、100-seed 确定性回放压测、JSON Diff 跨任务 Playbook 与 $H_t \to H_{t+1}$ 晋级门禁、E3/E4 消融实验开关以及结构多样性统计。

---

## 零、一分钟大白话看懂本项目

如果觉得上面术语有点绕，可以用 **“让 AI 当物理考场搭建师”** 来理解整个系统：

- **我们想解决什么问题？**
  训练机器人操作（比如推木块、抓放方块、拉抽屉、绕过障碍物），传统做法靠人工一个一个写仿真场景，既慢又容易偏科。本项目让大模型根据一句话任务描述（例如 *“把桌上的红方块绕过挡板推到右边”*），自动搭建出可运行的 **MuJoCo 3D 物理考场**，用来批量训练和评测机器人策略。

- **为什么不让大模型直接写 Python 仿真代码，而要设计 `EWR`？**
  直接写自由代码很容易出现“方块卡进桌子里”“目标点飞到机械臂够不到的地方”“一运行就数值爆炸”甚至“把答案字段直接写进机器人观测里作弊”。因此我们规定了一张 **固定 6 栏位的标准物理图纸（EWR）**——大模型只需填好图纸里的物体、关系、物理参数、任务目标和观测字段，剩下的 MuJoCo 编译与运行全由确定性引擎接管（同时仓库也保留了自由代码对照组 `E4` 来做对比实验）。

- **核心组件通俗对照表**：

| 专业名词 | 一句话大白话解释 |
| --- | --- |
| **EWR（可执行世界表示）** | 固定格式的 **“物理考场标准图纸”**（规定桌面、物体、机械臂、动力学、任务和观测），保证生成结果可控、可比、好修复。 |
| **7 层自动验证器** | 考场上线前的 **“7 道全自动安检 + 试考官”**：依次查语法能否编译、数值有没有 NaN、物体有没有穿模或够不着、物理稳不稳定、同一动作回放 100 次是否丝毫不差、机器人观测有没有偷看答案，以及随机乱动不会蒙过关但脚本专家一定能通关。 |
| **Harness 主循环** | 负责 **“派题 → 收图纸 → 送安检 → 报错打回修改（最多 3 轮）→ 合格入库”** 的自动调度工头。 |
| **Playbook 错题本 & RSI** | 每当系统把一个“穿模”或“越界”的废考场修好，它会自动对比修改前后的 JSON 差异，提炼出一条通用避坑经验记进 `playbook.json`；下次做新题时先翻错题本，越做越准。 |
| **版本晋级门禁（`promote.py`）** | 相当于 **“严谨的考核委员会”**：只有新版本在隐藏难题上的成功率显著提升或成本明显下降、旧题不退步、且没有偷改安检门槛时，才允许正式升级，并随机抽查 >= 20% 的世界供人工复核。 |
| **非视觉具身智能** | 训练机器人策略时不喂相机图像像素，只喂低维物理状态（夹爪坐标、速度、物体位置、任务阶段），方便干净地验证“自动生成的物理世界到底有没有用”。 |
| **为什么没买 API 也能跑通？** | 我们做了两套零费用替身：`mock`（自动模拟犯错并修复，跑通全链路测试）和 `manual`（把题目导出成文件，你可以复制到网页免费大模型再贴回 JSON）。等学校经费/中转站 API 到位，只需填两个环境变量就能无缝切到真实大模型跑实验。 |

---

## 一、工作目录结构与模块职责

```text
xinhe-harness-v0\              # 本地工作目录为 D:\新荷计划\；分享压缩包已剔除 .venv 与缓存
├── pyproject.toml             # 工程配置与依赖声明（CPython 3.12 + MuJoCo 4.0.1 + Pydantic + Pytest）
├── .venv\                     # [本地按需生成] 基于 uv 构建的 Python 3.12 独立虚拟环境（未打入分享包）
├── GEMINI.md                  # 项目背景记忆与科研红线约束
├── docs\                      # 项目总方案、环境记录与 24 周双人协作分工文档
├── ewr\                       # [共享契约] 固定 6 顶层字段 EWR Schema、多阶段 TaskStage、校验与序列化
├── benchmarks\                # 分层任务集与切分清单
│   ├── loader.py              # StageSpec / TaskSpec 加载器与 load_selection_tasks()
│   ├── splits.yaml            # smoke / selection_dev / regression / hidden / hard 分组清单
│   ├── tasks\                 # 首批 5 个冒烟任务（01–05）
│   ├── selection_tasks\       # 15 个公开选型任务（01–06 新建、07–12 六类故障修复、13–15 多阶段）
│   ├── hidden_tasks\          # 3 个锁定隐藏组合任务（16–18，仅用于泛化验收）
│   └── hard_tasks\            # 3 个 L2/L3 难题（19 跨挡板抓放、20 双块堆叠、21 绕障两阶段推物）
├── sim\                       # [成员 A 主责] EWR→MJCF 编译器、7 个标准世界接口、模板与专家/随机策略
├── validators\                # [A/B 协同] 7 层自动验证流水线、7 类错误诊断器与沙箱 CLI
├── adapters\                  # [成员 B 主责] 统一模型适配层与费用保护
│   ├── base.py                # ModelProviderAdapter 抽象基类与 BudgetExceededError 硬熔断
│   ├── json_utils.py          # Markdown 代码块与冗余解释文本剥离提取（extract_json_text）
│   ├── cache.py               # 基于 (model, prompt_hash, seed) 的磁盘 ResponseCache
│   ├── mock_adapter.py        # FixtureMockAdapter（覆盖全部 21 任务及 6 类故障夹具）
│   ├── manual_bridge_adapter.py # ManualBridgeAdapter（零费用导出 Prompt 到本地并导入网页端回复）
│   └── openai_adapter.py      # OpenAICompatibleAdapter（中转站参数自动降级重试 + 按模型单价计费）
├── harness\                   # [成员 B 主责] RSI 调度、晋级门禁与 E4 对照沙箱
│   ├── sandbox.py             # 子进程安全沙箱（EWR 隔离验证）
│   ├── free_code_baseline.py  # [E4] 自由 Python 代码对照沙箱（AST 安全拦截 + 同口径 7 层验证）
│   ├── playbook.py            # PlaybookStore（JSON Diff 规则提炼 + none/task_local/cross_task 检索）
│   ├── promote.py             # H_t -> H_{t+1} 版本晋级考核与 20% 人工抽查清单生成器
│   ├── world_bank.py          # 验证世界资产落盘
│   └── run.py                 # 主调度 CLI（支持 E1–E4 全参数开关与 --summary-json 导出）
├── scripts\                   # 压测与离线统计脚本
│   ├── verify_replay_100_seeds.py # 100-seed 确定性回放压测脚本
│   └── analyze_world_diversity.py # 世界库结构多样性统计与香农熵报告脚本
├── demos\                     # MuJoCo 离线渲染演示、一键摘要与实时 3D 交互查看
├── tests\                     # 单元测试与端到端闭环测试（43 项用例）
├── logs\                      # 压测报告与多样性统计 JSON 输出目录
├── world_bank\                # 15 个公开选型任务验证通过后落盘的世界资产
├── world_bank_hidden\         # 3 个隐藏组合任务验证结果（独立隔离存储）
├── world_bank_hard\           # 3 个 L2/L3 难题验证结果
└── playbook.json              # 自动沉淀的 6 条“失败症状 → 修复经验”错题本
```

---

## 二、P0–P4 工程进度与核心实测结果

| 阶段 | 核心内容 | 当前状态 | 关键验证数据 |
| --- | --- | --- | --- |
| **P0 契约冻结** | 固定 6 字段 `EWR`、`TaskStage`、7 个世界接口、`ModelProviderAdapter` | ✅ 已完成 | 覆盖 21 个独立任务与 6 类故障 |
| **P1 物理与验证** | MuJoCo 编译、3 模板+复合/障碍任务、7 层严格验证、Demo 渲染 | ✅ 已完成 | 100-seed 压测 **2100/2100 (100.00%)**，`qpos`/`qvel` 误差 `0.000e+00` |
| **P2 模型适配层** | `FixtureMockAdapter`、`ManualBridgeAdapter`、`OpenAICompatibleAdapter` 加固 | ✅ 已完成 | 支持 Markdown 剥离、`seed`/`response_format` 降级重试与按模型计费 |
| **P3 RSI 引擎** | JSON Diff 规则自动提炼、3 种 Playbook 检索模式、$H_t \to H_{t+1}$ 晋级门禁 | ✅ 已完成 | 支持 Hash 校验、隐含集提升/成本下降门禁与 20% 抽查清单 |
| **P4/E3/E4 基建** | `--strategy`（E3 三策略）、`--representation free-code`（E4）、结构多样性统计 | ✅ 已完成 | 21 世界涵盖 **11 种唯一结构签名**，香农熵 **2.1743**（归一化 **0.9068**） |

- **全量自动化测试**：`.\.venv\Scripts\python.exe -m pytest -v` 共 **43 项用例全部通过**。
- **100-seed 确定性回放压测**：[replay_100_seeds_report.json](logs/replay_100_seeds_report.json) — 21 个世界 × 100 独立随机种子 = **2100/2100（100.00%）** 连续状态误差 `< 1e-12` 且离散结果完全一致。
- **21 个世界结构多样性统计**：[world_diversity_report.json](logs/world_diversity_report.json) — 模板分布 `push=7, pick_place=7, drawer=4, composite=3`，静态障碍物世界 `2/21 (9.5%)`，多阶段世界 `7/21 (33.3%)`，质量 `0.18–2.0 kg`，滑动摩擦 `0.35–1.30`。

---

## 三、CLI 参数速查与常用命令（PowerShell）

### `python -m harness.run` 核心参数速查表

| 参数 | 可选值 | 默认值 | 用途说明 |
| --- | --- | --- | --- |
| `--adapter` | `mock` / `manual` / `openai` | `mock` | 选择本地夹具、零费用网页人工桥接或 OpenAI 兼容中转站 |
| `--prompt-mode` | `structured` / `natural` | `structured` | `natural` 隐藏精确坐标与故障提示，防止真实大模型泄题 |
| `--playbook-mode` | `none` / `task_local` / `cross_task` | `task_local` | 实验 E2/E7：控制不注入、同模板注入或跨任务迁移规则检索 |
| `--strategy` | `one-shot` / `best-of-3` / `iterative-repair` | `iterative-repair` | 实验 E3：对比单次生成、独立采样 Best@3 与诊断修复闭环 |
| `--representation` | `ewr` / `free-code` | `ewr` | 实验 E4：对比固定 EWR Schema 与 AST+子进程沙箱自由 Python 代码 |
| `--max-cost-usd` | 浮点数（如 `1.0`） | `1.0` | 费用硬熔断上限（触发 `BudgetExceededError`） |
| `--summary-json` | 文件路径 | `None` | 导出含 `Pass@1`、`Valid Rate`、`Cost/Valid` 与 `validator_sha256` 的摘要 JSON |

### 1. 首次解压后的环境初始化

```powershell
# 若本机尚未安装 uv，可先执行：winget install astral-sh.uv
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .

# （可选）如需重新渲染 demos\outputs\ 中的 MP4/GIF 视频与对比图，再补装渲染依赖：
uv pip install --python .venv\Scripts\python.exe pillow imageio imageio-ffmpeg
```

### 2. 日常测试、压测、多样性统计与 RSI 晋级命令

```powershell
# 1. 运行全量 43 项单元测试与端到端测试
.\.venv\Scripts\python.exe -m pytest -v

# 2. 运行 100-seed 确定性回放压测（生成 logs\replay_100_seeds_report.json）
.\.venv\Scripts\python.exe scripts\verify_replay_100_seeds.py --num-seeds 100

# 3. 统计世界库结构多样性（生成 logs\world_diversity_report.json）
.\.venv\Scripts\python.exe scripts\analyze_world_diversity.py

# 4. 零费用网页大模型人工演练（导出 Prompt 到 .cache\manual_bridge\ 并等待回填 JSON）
.\.venv\Scripts\python.exe -m harness.run --adapter manual --prompt-mode natural --tasks-dir benchmarks\tasks --max-rounds 3

# 5. 运行 E3 三策略消融示例 & 导出摘要 JSON
.\.venv\Scripts\python.exe -m harness.run --adapter mock --strategy one-shot --summary-json logs\summary_oneshot.json
.\.venv\Scripts\python.exe -m harness.run --adapter mock --strategy iterative-repair --playbook-mode cross_task --summary-json logs\summary_iter.json

# 6. 运行 H_t -> H_{t+1} 版本晋级考核与 20% 人工抽查清单生成
.\.venv\Scripts\python.exe -m harness.promote --baseline logs\summary_oneshot.json --candidate logs\summary_iter.json --world-bank-dir world_bank --output-dir logs\promotion

# 7. 启动 MuJoCo 实时 3D 交互演示与查看离线渲染成果
.\.venv\Scripts\python.exe demos\run_live_showcase.py
.\.venv\Scripts\python.exe demos\view_interactive.py --task pick_over_barrier --loop
.\.venv\Scripts\python.exe demos\render_mujoco_demos.py
```

---

## 四、接入真实闭源模型 API（中转站 / 校内网关 / 官方）

配置中转站环境变量后，即可在 `--prompt-mode natural` 防泄题模式下直接启动真实模型 E1/E2/E3/E4 实验：

```powershell
$env:OPENAI_BASE_URL = "https://你的中转站地址/v1"
$env:OPENAI_API_KEY  = "sk-你的真实API_KEY"
$env:OPENAI_MODEL    = "你的目标模型名"   # 内置 GPT/Claude/Gemini/DeepSeek 单价表，也可用 OPENAI_INPUT_COST_PER_1M 覆盖

# 示例：在 15 个公开选型任务上启动跨任务 Playbook + 迭代修复 + 防泄题评测
.\.venv\Scripts\python.exe -m harness.run `
  --adapter openai `
  --prompt-mode natural `
  --playbook-mode cross_task `
  --strategy iterative-repair `
  --tasks-dir benchmarks\selection_tasks `
  --max-rounds 3 `
  --max-cost-usd 1.0 `
  --summary-json logs\selection_openai_summary.json
```

### 科研防作弊与安全红线

1. **审测分离**：严禁在同一迭代轮次内同时修改世界生成器和放宽 `validators/pipeline.py` 阈值（`harness/promote.py` 通过 SHA-256 强制校验）。
2. **零状态泄漏**：`get_policy_observation()` 禁止输出 `object_id`、`world_template_id`、`is_success`、`is_failure`、`task_id`、`ewr_hash`、`seed`、`template`。
3. **费用硬熔断与缓存**：`ResponseCache` 对相同 `(model, prompt_hash, seed)` 零计费命中；`--max-cost-usd` 达到预算上限时立即熔断中止。
