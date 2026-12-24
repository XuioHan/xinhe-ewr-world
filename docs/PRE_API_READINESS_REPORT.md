# Pre-API Full Readiness Report (`xinhe-ewr-world` Unified Harness v1.4)

> Zero LLM API spend rehearsal verifying real DROID + RoboNet + OXE (`bridge` & `fractal20220817_data`) + robomimic (`Lift` & `Can`).

## 1. Integrity Locks & 5-Gate Dataset Validation

- **`validators/pipeline.py` SHA-256**: `068b8a7de07b77947647ea15986d093e1f0298dbe1841bbe657b300e31401fee`
- **`benchmarks/preregistration.yaml` SHA-256 valid**: `True` (`errors=[]`)
- **Dataset split (`real_all24`)**: `24` real samples | **All 5 anti-leakage gates passed**: `True`

## 2. Zero-Cost `ManualBridgeAdapter` Real-Video Multimodal Prompt Check

| Dataset Source | Sample ID | Robot | Exported Prefix JPGs | Action Condition | Prompt File |
| --- | --- | --- | ---: | :---: | --- |
| `droid` | `droid_real_0001` | `franka_droid` | 6 | `True` | `droid_real_0001_round1_prompt.md` |
| `oxe` | `oxe_bridge_0002` | `widowx_250` | 6 | `True` | `oxe_bridge_0002_round1_prompt.md` |
| `robonet` | `robonet_real_0001_franka` | `franka` | 6 | `True` | `robonet_real_0001_franka_round1_prompt.md` |

## 3. Stage 1 Real Test Split Dual-Engine Comparison

# Stage 1 Comparison Report: Animation Engine vs Physics Engine

- **Samples evaluated**: Group A `5`, Group B `5`
- **Position spaces (A / B)**: `{'normalized_2d': 5}` / `{'normalized_2d': 5}`

| Metric | animation_engine | physics_engine | Delta (B - A) |
| --- | ---: | ---: | ---: |
| EE Position RMSE | 1.0356 | 1.0495 | +0.0139 |
| Target Position RMSE | 0.0000 | 0.0000 | +0.0000 |
| EE Endpoint Error | 1.0293 | 1.0545 | +0.0252 |
| Target Endpoint Error | 0.0000 | 0.0000 | +0.0000 |
| EE Velocity RMSE | 0.5212 | 0.5376 | +0.0164 |
| Target Velocity RMSE | 0.0000 | 0.0000 | +0.0000 |
| Contact Event Time Error (ms) | 30.00 | 150.00 | +120.00 |
| Event Order Consistency | 0.800 | 0.000 | -0.800 |
| Constraint Violation Rate | 0.0118 | 0.0000 | -0.0118 |
| Penetration Rate | 0.0118 | 0.0000 | -0.0118 |
| Out-of-Bounds Rate | 0.0000 | 0.0000 | +0.0000 |
| Divergence Rate | 0.0118 | 0.0000 | -0.0118 |

### Breakdown by Dataset Source

| Source | Count | animation_engine EE RMSE | physics_engine EE RMSE | animation_engine Violation | physics_engine Violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| `droid` | 3 | 0.9071 | 0.9284 | 0.0196 | 0.0000 |
| `oxe` | 1 | 0.4195 | 0.4211 | 0.0000 | 0.0000 |
| `robonet` | 1 | 2.0372 | 2.0412 | 0.0000 | 0.0000 |

## 4. Stage 4 Frozen Iso-Budget A/B & Meta-Harness Aggregation

- **Fixed valid rate**: `100.0%` (`calls=5/30`)
- **Evolved valid rate**: `100.0%` (`calls=5/30`)
- **Meta-Harness runs aggregated**: `6` (top-ranked: `readiness_real24_ab_evolved`)
- **Consolidated 5-section skills exported**: `1` file(s) under `harness_runs/meta_summary/skills/`

## 5. Stage 2 Real robomimic HDF5 MLP-BC Training (Pure CPU NumPy)

| Task | Real HDF5 | Obs Dim | Action Dim | Demos | Steps | Initial Val MSE | Final Val MSE | MSE Drop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lift` | `lift_ph_sample10.hdf5` | 19 | 7 | 10 | 531 | 0.37149 | 0.02135 | **-94.3%** |
| `can` | `can_ph_sample10.hdf5` | 23 | 7 | 10 | 1160 | 0.46811 | 0.02631 | **-94.4%** |

## 6. Stage 2 Held-Out Demo-Budget Sweep (Both Preregistered Metrics)

| Task | Budgets | Group A Success | Group B Success | Min Demos @ Target (A / B) | Fixed-Budget Verdict | Data-Reduction Verdict |
| --- | --- | --- | --- | --- | :---: | :---: |
| `push` | `[2, 5, 10]` | `{'2': 1.0, '5': 1.0, '10': 1.0}` | `{'2': 1.0, '5': 1.0, '10': 1.0}` | `2 / 2` | `False` | `False` |
| `lift` | `[2, 5, 10]` | `{'2': 1.0, '5': 1.0, '10': 1.0}` | `{'2': 1.0, '5': 1.0, '10': 1.0}` | `2 / 2` | `False` | `False` |
