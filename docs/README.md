# 文档索引

## 规划与背景（手写）
| 文档 | 说明 |
| --- | --- |
| [项目实施Pipeline.md](项目实施Pipeline.md) | 6 个月（24 周）总方案、实验矩阵 E1–E7 |
| [TEAM_PLAN_2P.md](TEAM_PLAN_2P.md) | 双人分工与 24 周时间表 |
| [ENVIRONMENT_AND_HISTORY.md](ENVIRONMENT_AND_HISTORY.md) | 本机环境、已验证资产与历史记录 |

## 阶段报告（脚本生成，见 `reports/`）
| 报告 | 阶段 | 生成脚本 |
| --- | --- | --- |
| [DATASET_REPORT.md](reports/DATASET_REPORT.md) | 数据集切分与防泄题统计 | `scripts/summarize_datasets.py` |
| [PRE_API_READINESS_REPORT.md](reports/PRE_API_READINESS_REPORT.md) | API 前全套就绪自检 | `scripts/run_pre_api_readiness.py` |
| [HARNESS_ITERATION_REPORT.md](reports/HARNESS_ITERATION_REPORT.md) | Harness 迭代 A/B | `scripts/iterate_harness.py` |
| [H14_HF_REPORT.md](reports/H14_HF_REPORT.md) | H14：通用规划 + 物体资产 + 攻克 T2 | `scripts/run_h14_general_planning_and_assets.py` |
| [H15_HF_RSI_REPORT.md](reports/H15_HF_RSI_REPORT.md) | H15：检验器加固 + 自动 RSI 闭环 | `scripts/run_h15_rsi_closed_loop.py` |
