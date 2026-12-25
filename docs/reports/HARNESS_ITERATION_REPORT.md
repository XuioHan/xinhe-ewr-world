# Real-API Harness RSI Iteration Report (`H0 -> H1 -> H2 -> H3 -> H4 -> H5`, Full 24 Videos)

- **Model**: `gpt-6.3-astra` (`wire_api=responses`)
- **Frozen `validators/pipeline.py` SHA-256**: `068b8a7de07b77947647ea15986d093e1f0298dbe1841bbe657b300e31401fee`
- **Fair Cost Basis**: Cache-invariant token-equivalent USD (`$0.50 / 1M` input, `$1.50 / 1M` output); actual billed cash USD also shown.
- **Strict Split Hygiene**: `H5_dev14` (14 dev videos) -> `H5_val5` (5 val videos) -> `H5_test5` (5 unseen test videos); zero test peeking.

## 1. Full Iteration Scoreboard (Real `gpt-6.3-astra`, Frozen Validator)

| Run | Valid Worlds (Rate) | Pass@1 | Avg Rounds | Calls | Prompt / Comp Tokens | Fair Cost | Fair Cost/Valid | Billed USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H0_fast2` | 0/2 (**0.0%**) | 0.0% | 3.00 | 6/12 | 34335 / 6905 | $0.02753 | N/A | $0.00000 |
| `H1_fast2` | 0/2 (**0.0%**) | 0.0% | 3.00 | 6/12 | 35642 / 5080 | $0.02544 | N/A | $0.02544 |
| `H2_fast2` | 2/2 (**100.0%**) | 50.0% | 2.00 | 4/12 | 26763 / 2756 | $0.01752 | $0.00876 | $0.01752 |
| `H3_val` | 3/3 (**100.0%**) | 66.7% | 1.33 | 4/24 | 32560 / 2037 | $0.01934 | $0.00645 | $0.01934 |
| `H4_val` | 5/5 (**100.0%**) | 80.0% | 1.20 | 6/24 | 57924 / 4691 | $0.03600 | $0.00720 | $0.03600 |
| `H5_dev14` | 14/14 (**100.0%**) | 71.4% | 1.29 | 18/45 | 118163 / 20034 | $0.08913 | $0.00637 | $0.08913 |
| `H5_val5` | 5/5 (**100.0%**) | 100.0% | 1.00 | 5/20 | 32351 / 4904 | $0.02353 | $0.00471 | $0.02353 |
| `H0_test5` | 1/5 (**20.0%**) | 0.0% | 2.80 | 14/20 | 101574 / 16589 | $0.07567 | $0.07567 | $0.03844 |
| `H2_test5` | 5/5 (**100.0%**) | 80.0% | 1.20 | 6/20 | 57319 / 9496 | $0.04290 | $0.00858 | $0.03132 |
| `H3_test5` | 5/5 (**100.0%**) | 100.0% | 1.00 | 5/20 | 54943 / 6444 | $0.03714 | $0.00743 | $0.03714 |
| `H4_test5` | 5/5 (**100.0%**) | 100.0% | 1.00 | 5/20 | 58048 / 6053 | $0.03810 | $0.00762 | $0.03810 |
| `H5_test5` | 5/5 (**100.0%**) | 100.0% | 1.00 | 5/20 | 32380 / 5562 | $0.02453 | $0.00491 | $0.02453 |

## 2. Official Strict Dual-Track RSI Promotion Gate Verdicts (`harness/promote.py`)

- Enabled flags: `strict_fidelity=True`, `use_uncached_cost=True`, `stage1_baseline`/`stage1_candidate` attached.
- Sign-off decision JSON: `d:\新荷计划\harness_runs\promotions\strict_all24_H5_signoff\promotion_decision.json`
- Human audit checklist (manual intent/fidelity checkboxes, >=20% worlds): `d:\新荷计划\harness_runs\promotions\strict_all24_H5_signoff\human_audit_checklist.md`

| Transition | Decision | Valid Delta | Uncached Cost Red. | Pass@1 Delta | EE RMSE (Cand/Delta) | Contact Err (ms) | Violation | Audit | Reasons |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `test5 H0->H2` | **`PROMOTE`** | `+80.0%` | `+88.7%` | `+80.0%` | `0.9368 / N/A` | `150.0` | `0.0000` | `not_required` | All strict dual-track gates passed |
| `test5 H2->H4` | **`REJECT`** | `+0.0%` | `+11.2%` | `+20.0%` | `1.0051 / +0.0683` | `150.0` | `0.0000` | `not_required` | Stage 1 EE trajectory RMSE 1.0051 exceeds ceiling 0.9500; real-video motion fidelity too low (consider adding/improving language intent cues or trajectory alignment); Stage 1 EE RMSE regressed by +0.0683 (> +0.0500 limit); insufficient improvement: hidden_valid_rate_delta=+0.00% (< +5.00%) and cost_reduction=+11.19% (< +15.00%) |
| `test5 H2->H5` | **`REJECT`** | `+0.0%` | `+42.8%` | `+20.0%` | `0.9823 / +0.0456` | `150.0` | `0.0000` | `not_required` | Stage 1 EE trajectory RMSE 0.9823 exceeds ceiling 0.9500; real-video motion fidelity too low (consider adding/improving language intent cues or trajectory alignment) |
| `test5 H4->H5` | **`REJECT`** | `+0.0%` | `+35.6%` | `+0.0%` | `0.9823 / -0.0227` | `150.0` | `0.0000` | `not_required` | Stage 1 EE trajectory RMSE 0.9823 exceeds ceiling 0.9500; real-video motion fidelity too low (consider adding/improving language intent cues or trajectory alignment) |
| `test5 H0->H5` | **`REJECT`** | `+80.0%` | `+93.5%` | `+100.0%` | `0.9823 / N/A` | `150.0` | `0.0000` | `not_required` | Stage 1 EE trajectory RMSE 0.9823 exceeds ceiling 0.9500; real-video motion fidelity too low (consider adding/improving language intent cues or trajectory alignment) |
| `all24 H0->H5 (signoff)` | **`REJECT`** | `+80.0%` | `+92.4%` | `+83.3%` | `0.8911 / N/A` | `143.8` | `0.0000` | `pending_human_audit` | pending mandatory >=20% human trajectory & intent audit sign-off (re-run with --human-audit-approved after reviewing human_audit_checklist.md) |

## 2b. EE RMSE Exceedance & Empty/Generic-Intent Sample Audit (`all24` `H5`)

- **Explicit-intent subset (`n=14`) mean EE RMSE**: `0.6421`
- **Empty/Generic-intent subset (`n=10`) mean EE RMSE**: `1.2397`
- The samples below either exceeded `max_ee_pos_rmse=0.95` OR had empty/generic intent prompts (recommended for natural-language intent annotation and controlled re-evaluation):

| Split | Sample ID | Source / Family | Intent Type | EE RMSE | Contact Err (ms) | Current Intent Text |
| --- | --- | --- | :---: | ---: | ---: | --- |
| `dev` | `droid_real_0005` | `droid/other` | `empty_intent` | 0.8400 | 150.0 | (EMPTY) |
| `dev` | `robonet_real_0001_franka` | `robonet/push` | `generic_intent` | 1.5273 | 150.0 | Interact with the objects in the bin |
| `dev` | `robonet_real_0004_baxter` | `robonet/push` | `generic_intent` | 1.4350 | 150.0 | Interact with the objects in the bin |
| `dev` | `robonet_real_0005_baxter` | `robonet/push` | `generic_intent` | 0.8602 | 150.0 | Interact with the objects in the bin |
| `dev` | `robonet_real_0006_sawyer` | `robonet/push` | `generic_intent` | 0.5181 | 150.0 | Interact with the objects in the bin |
| `dev` | `robonet_real_0007_sawyer` | `robonet/push` | `generic_intent` | 0.8577 | 150.0 | Interact with the objects in the bin |
| `val` | `robonet_real_0000_sawyer` | `robonet/push` | `generic_intent` | 1.9281 | 150.0 | Interact with the objects in the bin |
| `val` | `robonet_real_0003_sawyer` | `robonet/push` | `generic_intent` | 1.6253 | 150.0 | Interact with the objects in the bin |
| `test` | `droid_real_0007` | `droid/other` | `empty_intent` | 0.9011 | 150.0 | (EMPTY) |
| `test` | `robonet_real_0002_sawyer` | `robonet/push` | `generic_intent` | 1.9042 | 150.0 | Interact with the objects in the bin |

## 3. Full 24-Video `H5` Stress-Test Aggregate (`14 dev + 5 val + 5 test`)

- **Valid Worlds**: **`24/24` (100.0%)**
- **Pass@1**: **`20/24` (83.3%)**
- **Avg Rounds**: **`1.17`**
- **Total Tokens**: `182894` prompt / `30500` completion (`213394` total)
- **Fair Token-Equiv Cost**: `$0.13720` (`$0.00572` / valid world) | **Billed Cash**: `$0.13720`

| Dataset Source | Valid Worlds (Rate) | Pass@1 | Avg Rounds |
| --- | --- | --- | ---: |
| `droid` | 8/8 (**100.0%**) | 8/8 (100.0%) | 1.00 |
| `oxe` | 8/8 (**100.0%**) | 5/8 (62.5%) | 1.38 |
| `robonet` | 8/8 (**100.0%**) | 7/8 (87.5%) | 1.12 |

## 4. Per-Task Repair Trace (Unseen Test 5: `H0` vs `H2` vs `H4` vs `H5`)

| Sample ID | Source / Family | H0 | H2 | H4 | H5 |
| --- | --- | --- | --- | --- | --- |
| `droid_real_0000` | `droid/pick_place` | FAIL (r=3, err=['schema', 'geometry', 'unsolvable']) | PASS (r=1, err=[]) | PASS (r=1, err=[]) | PASS (r=1, err=[]) |
| `droid_real_0003` | `droid/pick_place` | FAIL (r=3, err=['schema', 'geometry', 'geometry']) | PASS (r=2, err=['dynamics']) | PASS (r=1, err=[]) | PASS (r=1, err=[]) |
| `droid_real_0007` | `droid/other` | PASS (r=2, err=['schema']) | PASS (r=1, err=[]) | PASS (r=1, err=[]) | PASS (r=1, err=[]) |
| `oxe_bridge_0000` | `oxe/pick_place` | FAIL (r=3, err=['schema', 'geometry', 'unsolvable']) | PASS (r=1, err=[]) | PASS (r=1, err=[]) | PASS (r=1, err=[]) |
| `robonet_real_0002_sawyer` | `robonet/push` | FAIL (r=3, err=['schema', 'geometry', 'geometry']) | PASS (r=1, err=[]) | PASS (r=1, err=[]) | PASS (r=1, err=[]) |

## 5. Full 24-Video Per-Task Trace (`H5`: Dev + Val + Test)

| Split | Sample ID | Source / Family | Result | Rounds | Errors |
| --- | --- | --- | :---: | ---: | --- |
| `dev` | `droid_real_0001` | `droid/pick_place` | PASS | 1 | `[]` |
| `dev` | `droid_real_0005` | `droid/other` | PASS | 1 | `[]` |
| `dev` | `droid_real_0006` | `droid/pick_place` | PASS | 1 | `[]` |
| `dev` | `oxe_bridge_0002` | `oxe/pick_place` | PASS | 1 | `[]` |
| `dev` | `oxe_bridge_0003` | `oxe/pick_place` | PASS | 2 | `['schema']` |
| `dev` | `oxe_fractal20220817_data_0000` | `oxe/drawer` | PASS | 2 | `['unsolvable']` |
| `dev` | `oxe_fractal20220817_data_0001` | `oxe/drawer` | PASS | 2 | `['unsolvable']` |
| `dev` | `oxe_fractal20220817_data_0002` | `oxe/pick_place` | PASS | 1 | `[]` |
| `dev` | `oxe_fractal20220817_data_0003` | `oxe/pick_place` | PASS | 1 | `[]` |
| `dev` | `robonet_real_0001_franka` | `robonet/push` | PASS | 1 | `[]` |
| `dev` | `robonet_real_0004_baxter` | `robonet/push` | PASS | 1 | `[]` |
| `dev` | `robonet_real_0005_baxter` | `robonet/push` | PASS | 2 | `['unsolvable']` |
| `dev` | `robonet_real_0006_sawyer` | `robonet/push` | PASS | 1 | `[]` |
| `dev` | `robonet_real_0007_sawyer` | `robonet/push` | PASS | 1 | `[]` |
| `val` | `droid_real_0002` | `droid/pick_place` | PASS | 1 | `[]` |
| `val` | `droid_real_0004` | `droid/pick_place` | PASS | 1 | `[]` |
| `val` | `oxe_bridge_0001` | `oxe/pick_place` | PASS | 1 | `[]` |
| `val` | `robonet_real_0000_sawyer` | `robonet/push` | PASS | 1 | `[]` |
| `val` | `robonet_real_0003_sawyer` | `robonet/push` | PASS | 1 | `[]` |
| `test` | `droid_real_0000` | `droid/pick_place` | PASS | 1 | `[]` |
| `test` | `droid_real_0003` | `droid/pick_place` | PASS | 1 | `[]` |
| `test` | `droid_real_0007` | `droid/other` | PASS | 1 | `[]` |
| `test` | `oxe_bridge_0000` | `oxe/pick_place` | PASS | 1 | `[]` |
| `test` | `robonet_real_0002_sawyer` | `robonet/push` | PASS | 1 | `[]` |

## 6. Stage 1 Dual-Engine Physics Evaluation (All Validated `H5` Worlds)

# Stage 1 Comparison Report: Animation Engine vs Physics Engine

- **Samples evaluated**: Group A `24`, Group B `24`
- **Position spaces (A / B)**: `{'normalized_2d': 24}` / `{'normalized_2d': 24}`

| Metric | animation_engine | physics_engine | Delta (B - A) |
| --- | ---: | ---: | ---: |
| EE Position RMSE | 0.8833 | 0.8911 | +0.0078 |
| Target Position RMSE | 0.0000 | 0.0000 | +0.0000 |
| EE Endpoint Error | 0.8621 | 0.8744 | +0.0123 |
| Target Endpoint Error | 0.0000 | 0.0000 | +0.0000 |
| EE Velocity RMSE | 0.7272 | 0.7467 | +0.0195 |
| Target Velocity RMSE | 0.0000 | 0.0000 | +0.0000 |
| Contact Event Time Error (ms) | 37.50 | 143.75 | +106.25 |
| Event Order Consistency | 0.750 | 0.042 | -0.708 |
| Constraint Violation Rate | 0.0245 | 0.0000 | -0.0245 |
| Penetration Rate | 0.0245 | 0.0000 | -0.0245 |
| Out-of-Bounds Rate | 0.0000 | 0.0000 | +0.0000 |
| Divergence Rate | 0.0000 | 0.0000 | +0.0000 |

### Breakdown by Dataset Source

| Source | Count | animation_engine EE RMSE | physics_engine EE RMSE | animation_engine Violation | physics_engine Violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| `droid` | 8 | 0.7167 | 0.7370 | 0.0147 | 0.0000 |
| `oxe` | 8 | 0.6024 | 0.6043 | 0.0588 | 0.0000 |
| `robonet` | 8 | 1.3309 | 1.3320 | 0.0000 | 0.0000 |

## 7. Meta-Harness Synthesis

- **Runs aggregated**: `22` (top-ranked: `readiness_real24_ab_evolved`)
- **Failure category counts**: `{'schema': 11, 'unsolvable': 10, 'geometry': 22, 'compile': 2, 'dynamics': 2}`
- Prioritize pre-check prompt hints for top failure category 'geometry' (22 occurrences).
- Anchor H_{t+1} candidate on top-ranked run 'readiness_real24_ab_evolved' (playbook_mode=cross_task, strategy=iterative-repair, valid_rate=100.0%).
- Keep validator SHA-256 frozen and evaluate H_{t+1} via scripts/eval_frozen_harness_ab.py under identical call/token/USD budgets.
