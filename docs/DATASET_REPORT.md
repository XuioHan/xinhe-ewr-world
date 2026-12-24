# Dataset Summary Report (Auto-Generated)

## Stage 1 Video Prefix & Ground-Truth Isolation Summary

- **Total samples**: `24`
- **Unique `source_episode_group`s**: `24`
- **Camera calibration coverage**: `0/24` (`0.0%`)
- **Mean clip duration (prefix + horizon)**: `1.60s`
- **Action dimensions**: `{5: 8, 7: 16}`

### Distribution by Split

| Split | Count |
| --- | ---: |
| `dev` | 14 |
| `val` | 5 |
| `test` | 5 |

### Distribution by Dataset Source

| Source | Count |
| --- | ---: |
| `droid` | 8 |
| `oxe` | 8 |
| `robonet` | 8 |

### Distribution by Robot Type

| Robot | Count |
| --- | ---: |
| `baxter` | 2 |
| `franka` | 1 |
| `franka_droid` | 8 |
| `google_robot` | 4 |
| `sawyer` | 5 |
| `widowx_250` | 4 |

### Distribution by Task Family

| Task Family | Count |
| --- | ---: |
| `drawer` | 2 |
| `other` | 2 |
| `pick_place` | 12 |
| `push` | 8 |

## Stage 2 Task Contracts (`benchmarks/stage2_tasks/`)

| Task | Benchmark | Mapped EWR Template | Robot | Action Dim | Demo Budget | Obs Whitelist |
| --- | --- | --- | --- | ---: | ---: | --- |
| `can` | `robomimic` | `pick_place` | `cartesian_gripper` | 4 | 20 | `ee_pos, ee_vel, gripper_width, target_pos, goal_delta` |
| `lift` | `robomimic` | `pick_place` | `cartesian_gripper` | 4 | 20 | `ee_pos, ee_vel, gripper_width, target_pos, goal_delta` |
| `pick_place` | `mimicgen` | `pick_place` | `cartesian_gripper` | 4 | 20 | `ee_pos, ee_vel, gripper_width, target_pos, goal_delta` |
| `push` | `mimicgen` | `push` | `cartesian_pusher` | 4 | 20 | `ee_pos, ee_vel, target_pos, target_vel, goal_delta` |
