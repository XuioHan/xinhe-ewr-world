# 本地实验环境与已完成验证记录

## 一、本机环境与已安装平台

- **操作系统**：Windows x86_64（PowerShell），本机未检测到 `nvidia-smi`（纯 CPU 环境）。
- **Python 与包管理工具**：
  - `uv 0.11.2`（`C:\Users\27367\.local\bin\uv.exe`）
  - 推荐使用 `CPython 3.12.13`（`uv` 已缓存可用）。
  - 注意避坑：不要使用系统默认 Python `3.14.5`（部分 RL/机器人库缺少 3.14 wheel），也不要直接调用失效的 `C:\Users\27367\AppData\Local\Microsoft\WindowsApps\python.exe` 占位符。
- **已搭建的 MuJoCo 工作区与虚拟环境**：
  - 参考项目路径：`c:\Users\27367\Desktop\mujoco-world-platform`
  - 虚拟环境解释器：`c:\Users\27367\Desktop\mujoco-world-platform\.venv\Scripts\python.exe`
  - 已验证核心依赖版本：
    - 物理引擎与交互：`mujoco==4.0.1`、`mujoco-core==4.0.1`、`mujoco-studio==4.0.1`、`mujoco-studio-wasm==4.0.1`、`gymnasium==1.4.0`、`gymnasium-robotics==1.4.2`、`numpy==2.5.5`、`scipy==1.18.1`
    - 强化学习与日志：`torch==2.15.0`、`stable-baselines3==2.9.2`、`tensorboard==2.21.0`
    - Schema 与验证：`pydantic==2.14.4`、`pyyaml==6.0.4`、`pytest==9.2.0`
    - 模型接入与视频导出：`openai==3.59.0`、`httpx==0.28.1`、`imageio-ffmpeg==0.8.1`

## 二、已完成的测试与原型验证

1. **基础环境与确定性回放自检（`verify_mujoco_env.py`）**
   - 位置：`c:\Users\27367\Desktop\mujoco-world-platform\verify_mujoco_env.py`
   - 验证结果：
     - 所有核心依赖及 `mujoco.viewer` 正常导入。
     - `Deterministic replay test`：`10/10` 个随机 seed × `50` 步双次运行，`qpos` 与 `qvel` 在 `atol=1e-12` 下完全一致。
     - `Gymnasium + PPO smoke test`：基于低维状态（`qpos`、`qvel`、相对目标位置）完成 `MinimalPushEnv` 与 `stable-baselines3` PPO 训练与推理闭环。

2. **基础物理视频渲染 Demo（`demos/falling_ball_demo.py`）**
   - 位置：`c:\Users\27367\Desktop\mujoco-world-platform\demos\falling_ball_demo.py`
   - 离屏渲染 `240` 帧（`640×480 @ 60 FPS`，`4.0s`）双小球下落与斜坡碰撞弹跳场景，成功导出 `.mp4` 与 `.gif`。

3. **视频前缀 → EWR → MuJoCo 执行与 2 秒未来轨迹渲染 Demo（`ewr_video_demo/`）**
   - 位置：`c:\Users\27367\Desktop\mujoco-world-platform\ewr_video_demo\`
   - 核心文件：
     - `ewr_schema.py`：实现 Pipeline 4.1 节固定 EWR Schema（支持 `box`/`sphere`/`cylinder`/`capsule`/`ellipsoid` 及部件材质参数）。
     - `video_prefix_ewr.json`：从上传的 2.8s 视频前缀（`媒体1.mp4`）解析生成的具体 EWR（含 13 部件 `blue_toy` 与 12 部件 `gray_object`）。
     - `run_ewr_future_rollout.py`：将 EWR 动态编译为高精度 MJCF XML（`compiled_world.xml` / `scene.xml`），执行 2.0 秒未来推动轨迹（120 步 @ 60 FPS，`640×640`，`2048` 阴影贴图与 `8×` MSAA）。
   - 验证结果：
     - `EWR validated`、`check_invariants` 全部通过。
     - `Deterministic replay (120 steps)`：`max_abs_diff = 0.000e+00`。
     - `gray_object` 从 `(0.015, -0.075)` 被推至 `(-0.016, -0.196)`（`goal_dist = 0.0234 m`），`blue_toy` 位移 `0.00004 m`，`is_success = True`。
     - 产出：`future_rollout_2s.mp4`、`future_rollout_2s.gif`、`prefix_to_future_strip.png`、`future_trajectory_log.json`。

4. **MuJoCo Studio Web Sidecar 交互流程验证**
   - 使用带 `mujoco>=4.0.1` 的 `.venv` 启动 `studiod.py --workspace_dir=<目录>` 可在 Antigravity 侧边栏打开实时 3D 交互、时间轴回看、鼠标拖拽扰动及热重载调试，与离线脚本批量验证互补。

## 三、原始会话存档位置

如需回溯本环境搭建与 Demo 调试的完整对话工具输出，可查阅原始转录文件：
`C:\Users\27367\.gemini\antigravity\brain\c3f4da65-e041-4b2d-9b92-9f385c257560\.system_generated\logs\transcript.jsonl`
