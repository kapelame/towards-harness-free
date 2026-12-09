# Towards Harness-Free — Deep Statistical & Mechanistic Analysis

Total deduplicated verified trials analyzed: **1112**

## 1. Main Results & Paired Concordance vs. `L0_full`

| Model | Level | N | Pass (%) | Δ vs L0 | Paired (Win/Loss) | McNemar p | Avg Tok | Cost ($) | Time (s) | Tool Util | Bash % | Tax (%) | Emergent |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-v4-flash` | `L0_full` | 20 | 19/20 (95.0%) | 0.0pp | — | — | 553,815 | $0.352 | 144.5 | 12.3% | 86.4% | 8.8% | 19.4 |
| `deepseek-v4-flash` | `L2_no_prompt_rules` | 20 | 20/20 (100.0%) | +5.0pp | +1/-0 | 1.000 | 671,826 | $0.444 | 183.2 | 25.9% | 86.6% | 11.0% | 23.1 |
| `deepseek-v4-flash` | `L4_shell_only` | 20 | 17/20 (85.0%) | -10.0pp | +0/-2 | 0.500 | 638,930 | $0.407 | 170.8 | 100.0% | 100.0% | 12.0% | 26.6 |
| `deepseek-v4-flash` | `L5_near_free` | 20 | 16/20 (80.0%) | -15.0pp | +0/-3 | 0.250 | 340,804 | $0.273 | 155.9 | 100.0% | 100.0% | 10.5% | 18.2 |
| `deepseek-v4-flash` | `LOO_no_orchestration` | 20 | 18/20 (90.0%) | -5.0pp | +0/-1 | 1.000 | 570,667 | $0.417 | 163.9 | 23.2% | 87.1% | 8.6% | 17.4 |
| `deepseek-v4-flash` | `LOO_no_prompt_rules` | 20 | 16/20 (80.0%) | -15.0pp | +0/-3 | 0.250 | 884,795 | $0.517 | 204.1 | 13.9% | 84.2% | 7.1% | 22.6 |
| `deepseek-v4-flash` | `LOO_no_memory_mgmt` | 20 | 19/20 (95.0%) | 0.0pp | +0/-0 | 1.000 | 617,477 | $0.399 | 156.4 | 12.0% | 86.3% | 10.4% | 16.1 |
| `deepseek-v4-flash` | `LOO_shell_only` | 20 | 18/20 (90.0%) | -5.0pp | +1/-2 | 1.000 | 512,478 | $0.375 | 193.9 | 10.8% | 98.4% | 8.8% | 17.8 |
| `deepseek-v4-pro` | `L0_full` | 89 | 40/89 (44.9%) | 0.0pp | — | — | 1,101,100 | $12.556 | 424.1 | 13.9% | 79.6% | 7.7% | 24.4 |
| `deepseek-v4-pro` | `L2_no_prompt_rules` | 89 | 47/89 (52.8%) | +7.9pp | +9/-2 | 0.065 | 1,426,859 | $13.575 | 370.1 | 32.1% | 74.3% | 7.1% | 22.9 |
| `deepseek-v4-pro` | `L4_shell_only` | 89 | 39/89 (43.8%) | -1.1pp | +6/-7 | 1.000 | 1,373,318 | $13.449 | 381.2 | 93.3% | 93.3% | 7.0% | 27.9 |
| `deepseek-v4-pro` | `L5_near_free` | 89 | 41/89 (46.1%) | +1.1pp | +8/-7 | 1.000 | 812,242 | $8.846 | 300.2 | 94.4% | 94.4% | 7.9% | 20.0 |
| `deepseek-v4-pro` | `LOO_no_orchestration` | 20 | 17/20 (85.0%) | +40.1pp | +1/-0 | 1.000 | 735,664 | $1.971 | 248.7 | 26.4% | 81.0% | 7.4% | 19.5 |
| `deepseek-v4-pro` | `LOO_no_prompt_rules` | 20 | 18/20 (90.0%) | +45.1pp | +3/-1 | 0.625 | 638,209 | $1.715 | 237.9 | 15.0% | 78.8% | 7.1% | 15.9 |
| `deepseek-v4-pro` | `LOO_no_memory_mgmt` | 20 | 18/20 (90.0%) | +45.1pp | +2/-0 | 0.500 | 1,155,098 | $2.745 | 278.8 | 15.7% | 72.7% | 7.8% | 18.2 |
| `deepseek-v4-pro` | `LOO_shell_only` | 20 | 18/20 (90.0%) | +45.1pp | +3/-1 | 0.625 | 620,584 | $1.868 | 240.2 | 13.3% | 95.2% | 7.8% | 15.4 |
| `deepseek-v4.1-flash` | `L0_full` | 89 | 55/89 (61.8%) | 0.0pp | — | — | 1,150,461 | $2.902 | 315.3 | 11.3% | 82.7% | 11.4% | 30.8 |
| `deepseek-v4.1-flash` | `L2_no_prompt_rules` | 89 | 46/89 (51.7%) | -10.1pp | +7/-16 | 0.093 | 1,234,351 | $3.161 | 348.7 | 25.2% | 75.8% | 9.8% | 31.9 |
| `deepseek-v4.1-flash` | `L4_shell_only` | 89 | 45/89 (50.6%) | -11.2pp | +6/-16 | 0.052 | 991,749 | $2.705 | 327.0 | 87.6% | 87.6% | 12.0% | 33.0 |
| `deepseek-v4.1-flash` | `L5_near_free` | 89 | 22/89 (24.7%) | -37.1pp | +3/-36 | 0.000 | 455,379 | $1.538 | 196.0 | 84.3% | 84.3% | 7.8% | 20.2 |
| `qwen3-coder-30b-awq` | `L0_full` | 20 | 4/20 (20.0%) | 0.0pp | — | — | 493,285 | $0.000 | 476.5 | 23.2% | 53.5% | 15.8% | 4.2 |
| `qwen3-coder-30b-awq` | `L2_no_prompt_rules` | 20 | 4/20 (20.0%) | 0.0pp | +1/-1 | 1.000 | 592,224 | $0.000 | 531.6 | 35.0% | 54.6% | 8.6% | 6.5 |
| `qwen3-coder-30b-awq` | `L4_shell_only` | 20 | 3/20 (15.0%) | -5.0pp | +0/-1 | 1.000 | 271,844 | $0.000 | 412.0 | 105.0% | 99.9% | 9.6% | 8.1 |
| `qwen3-coder-30b-awq` | `L5_near_free` | 20 | 3/20 (15.0%) | -5.0pp | +0/-1 | 1.000 | 338,965 | $0.000 | 409.8 | 100.0% | 100.0% | 10.2% | 8.3 |
| `qwen4-35b-a3b-local` | `L0_full` | 20 | 15/20 (75.0%) | 0.0pp | — | — | 574,960 | $0.000 | 553.6 | 11.4% | 85.4% | 8.4% | 18.1 |
| `qwen4-35b-a3b-local` | `L2_no_prompt_rules` | 20 | 16/20 (80.0%) | +5.0pp | +2/-1 | 1.000 | 327,659 | $0.000 | 330.8 | 24.1% | 84.2% | 12.1% | 15.8 |
| `qwen4-35b-a3b-local` | `L4_shell_only` | 20 | 16/20 (80.0%) | +5.0pp | +2/-1 | 1.000 | 269,498 | $0.000 | 337.4 | 100.0% | 100.0% | 13.1% | 22.1 |
| `qwen4-35b-a3b-local` | `L5_near_free` | 20 | 14/20 (70.0%) | -5.0pp | +2/-3 | 1.000 | 231,814 | $0.000 | 269.8 | 100.0% | 100.0% | 10.6% | 16.2 |

## 2. Failure Mode Migration Matrix

| Model | Level | Pass | Wrong Solution | Timeout | Transport/Exit Err | Infra Docker Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `deepseek-v4-flash` | `L0_full` | 19 | 1 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `L2_no_prompt_rules` | 20 | 0 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `L4_shell_only` | 17 | 3 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `L5_near_free` | 16 | 2 | 1 | 1 | 0 |
| `deepseek-v4-flash` | `LOO_no_orchestration` | 18 | 2 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `LOO_no_prompt_rules` | 16 | 4 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `LOO_no_memory_mgmt` | 19 | 1 | 0 | 0 | 0 |
| `deepseek-v4-flash` | `LOO_shell_only` | 18 | 2 | 0 | 0 | 0 |
| `deepseek-v4-pro` | `L0_full` | 40 | 16 | 32 | 1 | 0 |
| `deepseek-v4-pro` | `L2_no_prompt_rules` | 47 | 16 | 25 | 1 | 0 |
| `deepseek-v4-pro` | `L4_shell_only` | 39 | 16 | 30 | 2 | 2 |
| `deepseek-v4-pro` | `L5_near_free` | 41 | 12 | 15 | 21 | 0 |
| `deepseek-v4-pro` | `LOO_no_orchestration` | 17 | 2 | 1 | 0 | 0 |
| `deepseek-v4-pro` | `LOO_no_prompt_rules` | 18 | 2 | 0 | 0 | 0 |
| `deepseek-v4-pro` | `LOO_no_memory_mgmt` | 18 | 1 | 1 | 0 | 0 |
| `deepseek-v4-pro` | `LOO_shell_only` | 18 | 2 | 0 | 0 | 0 |
| `deepseek-v4.1-flash` | `L0_full` | 55 | 19 | 14 | 1 | 0 |
| `deepseek-v4.1-flash` | `L2_no_prompt_rules` | 46 | 14 | 25 | 1 | 3 |
| `deepseek-v4.1-flash` | `L4_shell_only` | 45 | 15 | 22 | 2 | 5 |
| `deepseek-v4.1-flash` | `L5_near_free` | 22 | 12 | 9 | 38 | 8 |
| `qwen3-coder-30b-awq` | `L0_full` | 4 | 5 | 9 | 2 | 0 |
| `qwen3-coder-30b-awq` | `L2_no_prompt_rules` | 4 | 3 | 12 | 1 | 0 |
| `qwen3-coder-30b-awq` | `L4_shell_only` | 3 | 9 | 7 | 1 | 0 |
| `qwen3-coder-30b-awq` | `L5_near_free` | 3 | 11 | 5 | 1 | 0 |
| `qwen4-35b-a3b-local` | `L0_full` | 15 | 1 | 4 | 0 | 0 |
| `qwen4-35b-a3b-local` | `L2_no_prompt_rules` | 16 | 2 | 2 | 0 | 0 |
| `qwen4-35b-a3b-local` | `L4_shell_only` | 16 | 2 | 1 | 1 | 0 |
| `qwen4-35b-a3b-local` | `L5_near_free` | 14 | 4 | 2 | 0 | 0 |

## 3. Difficulty Stratification (Pass % by Task Difficulty)

| Model | Level | Easy | Medium | Hard |
| :--- | :--- | :---: | :---: | :---: |
| `deepseek-v4-flash` | `L0_full` | 3/3 (100%) | 11/11 (100%) | 5/6 (83%) |
| `deepseek-v4-flash` | `L2_no_prompt_rules` | 3/3 (100%) | 11/11 (100%) | 6/6 (100%) |
| `deepseek-v4-flash` | `L4_shell_only` | 3/3 (100%) | 9/11 (82%) | 5/6 (83%) |
| `deepseek-v4-flash` | `L5_near_free` | 1/3 (33%) | 10/11 (91%) | 5/6 (83%) |
| `deepseek-v4-pro` | `L0_full` | 3/4 (75%) | 29/55 (53%) | 8/30 (27%) |
| `deepseek-v4-pro` | `L2_no_prompt_rules` | 4/4 (100%) | 33/55 (60%) | 10/30 (33%) |
| `deepseek-v4-pro` | `L4_shell_only` | 4/4 (100%) | 26/55 (47%) | 9/30 (30%) |
| `deepseek-v4-pro` | `L5_near_free` | 4/4 (100%) | 29/55 (53%) | 8/30 (27%) |
| `deepseek-v4.1-flash` | `L0_full` | 3/4 (75%) | 38/55 (69%) | 14/30 (47%) |
| `deepseek-v4.1-flash` | `L2_no_prompt_rules` | 3/4 (75%) | 31/55 (56%) | 12/30 (40%) |
| `deepseek-v4.1-flash` | `L4_shell_only` | 4/4 (100%) | 31/55 (56%) | 10/30 (33%) |
| `deepseek-v4.1-flash` | `L5_near_free` | 2/4 (50%) | 16/55 (29%) | 4/30 (13%) |
| `qwen3-coder-30b-awq` | `L0_full` | 1/3 (33%) | 2/11 (18%) | 1/6 (17%) |
| `qwen3-coder-30b-awq` | `L2_no_prompt_rules` | 1/3 (33%) | 3/11 (27%) | 0/6 (0%) |
| `qwen3-coder-30b-awq` | `L4_shell_only` | 1/3 (33%) | 1/11 (9%) | 1/6 (17%) |
| `qwen3-coder-30b-awq` | `L5_near_free` | 0/3 (0%) | 2/11 (18%) | 1/6 (17%) |
| `qwen4-35b-a3b-local` | `L0_full` | 1/3 (33%) | 10/11 (91%) | 4/6 (67%) |
| `qwen4-35b-a3b-local` | `L2_no_prompt_rules` | 2/3 (67%) | 10/11 (91%) | 4/6 (67%) |
| `qwen4-35b-a3b-local` | `L4_shell_only` | 2/3 (67%) | 10/11 (91%) | 4/6 (67%) |
| `qwen4-35b-a3b-local` | `L5_near_free` | 2/3 (67%) | 9/11 (82%) | 3/6 (50%) |

## 4. Horizon Stratification (Short <15 / Medium 15–30 / Long >30 steps at L0)

| Model | Level | Short (<15) Pass / Tok | Medium (15–30) Pass / Tok | Long (>30) Pass / Tok |
| :--- | :--- | :---: | :---: | :---: |
| `deepseek-v4-flash` | `L0_full` | 9/10 (90%) · 131K | 6/6 (100%) · 493K | 4/4 (100%) · 1701K |
| `deepseek-v4-flash` | `L2_no_prompt_rules` | 10/10 (100%) · 367K | 6/6 (100%) · 255K | 4/4 (100%) · 2059K |
| `deepseek-v4-flash` | `L4_shell_only` | 8/10 (80%) · 149K | 5/6 (83%) · 544K | 4/4 (100%) · 2005K |
| `deepseek-v4-flash` | `L5_near_free` | 8/10 (80%) · 239K | 6/6 (100%) · 340K | 2/4 (50%) · 595K |
| `deepseek-v4-pro` | `L0_full` | 16/23 (70%) · 236K | 15/36 (42%) · 675K | 9/30 (30%) · 2276K |
| `deepseek-v4-pro` | `L2_no_prompt_rules` | 17/23 (74%) · 451K | 18/36 (50%) · 1439K | 12/30 (40%) · 2160K |
| `deepseek-v4-pro` | `L4_shell_only` | 14/23 (61%) · 416K | 15/36 (42%) · 1119K | 10/30 (33%) · 2412K |
| `deepseek-v4-pro` | `L5_near_free` | 16/23 (70%) · 271K | 18/36 (50%) · 1048K | 7/30 (23%) · 944K |
| `deepseek-v4.1-flash` | `L0_full` | 22/32 (69%) · 139K | 18/27 (67%) · 825K | 15/30 (50%) · 2523K |
| `deepseek-v4.1-flash` | `L2_no_prompt_rules` | 21/32 (66%) · 367K | 14/27 (52%) · 1138K | 11/30 (37%) · 2246K |
| `deepseek-v4.1-flash` | `L4_shell_only` | 21/32 (66%) · 181K | 15/27 (56%) · 982K | 9/30 (30%) · 1865K |
| `deepseek-v4.1-flash` | `L5_near_free` | 14/32 (44%) · 177K | 6/27 (22%) · 526K | 2/30 (7%) · 689K |
| `qwen3-coder-30b-awq` | `L0_full` | 1/2 (50%) · 300K | 3/10 (30%) · 365K | 0/8 (0%) · 701K |
| `qwen3-coder-30b-awq` | `L2_no_prompt_rules` | 0/2 (0%) · 757K | 4/10 (40%) · 437K | 0/8 (0%) · 745K |
| `qwen3-coder-30b-awq` | `L4_shell_only` | 1/2 (50%) · 134K | 2/10 (20%) · 260K | 0/8 (0%) · 321K |
| `qwen3-coder-30b-awq` | `L5_near_free` | 1/2 (50%) · 117K | 2/10 (20%) · 240K | 0/8 (0%) · 518K |
| `qwen4-35b-a3b-local` | `L0_full` | 8/10 (80%) · 179K | 5/7 (71%) · 655K | 2/3 (67%) · 1708K |
| `qwen4-35b-a3b-local` | `L2_no_prompt_rules` | 8/10 (80%) · 204K | 6/7 (86%) · 455K | 2/3 (67%) · 442K |
| `qwen4-35b-a3b-local` | `L4_shell_only` | 9/10 (90%) · 200K | 5/7 (71%) · 335K | 2/3 (67%) · 346K |
| `qwen4-35b-a3b-local` | `L5_near_free` | 5/10 (50%) · 95K | 7/7 (100%) · 397K | 2/3 (67%) · 301K |

## 5. Modality Stratification (Text/Code vs. Multimodal Tasks)

| Model | Level | All Tasks | Text/Code Only | Multimodal Only |
| :--- | :--- | :---: | :---: | :---: |
| `deepseek-v4-flash` | `L0_full` | 19/20 (95.0%) | 19/20 (95.0%) | — |
| `deepseek-v4-flash` | `L2_no_prompt_rules` | 20/20 (100.0%) | 20/20 (100.0%) | — |
| `deepseek-v4-flash` | `L4_shell_only` | 17/20 (85.0%) | 17/20 (85.0%) | — |
| `deepseek-v4-flash` | `L5_near_free` | 16/20 (80.0%) | 16/20 (80.0%) | — |
| `deepseek-v4-pro` | `L0_full` | 40/89 (44.9%) | 39/85 (45.9%) | 1/4 (25.0%) |
| `deepseek-v4-pro` | `L2_no_prompt_rules` | 47/89 (52.8%) | 46/85 (54.1%) | 1/4 (25.0%) |
| `deepseek-v4-pro` | `L4_shell_only` | 39/89 (43.8%) | 39/85 (45.9%) | 0/4 (0.0%) |
| `deepseek-v4-pro` | `L5_near_free` | 41/89 (46.1%) | 40/85 (47.1%) | 1/4 (25.0%) |
| `deepseek-v4.1-flash` | `L0_full` | 55/89 (61.8%) | 54/85 (63.5%) | 1/4 (25.0%) |
| `deepseek-v4.1-flash` | `L2_no_prompt_rules` | 46/89 (51.7%) | 44/85 (51.8%) | 2/4 (50.0%) |
| `deepseek-v4.1-flash` | `L4_shell_only` | 45/89 (50.6%) | 43/85 (50.6%) | 2/4 (50.0%) |
| `deepseek-v4.1-flash` | `L5_near_free` | 22/89 (24.7%) | 22/85 (25.9%) | 0/4 (0.0%) |
| `qwen3-coder-30b-awq` | `L0_full` | 4/20 (20.0%) | 4/20 (20.0%) | — |
| `qwen3-coder-30b-awq` | `L2_no_prompt_rules` | 4/20 (20.0%) | 4/20 (20.0%) | — |
| `qwen3-coder-30b-awq` | `L4_shell_only` | 3/20 (15.0%) | 3/20 (15.0%) | — |
| `qwen3-coder-30b-awq` | `L5_near_free` | 3/20 (15.0%) | 3/20 (15.0%) | — |
| `qwen4-35b-a3b-local` | `L0_full` | 15/20 (75.0%) | 15/20 (75.0%) | — |
| `qwen4-35b-a3b-local` | `L2_no_prompt_rules` | 16/20 (80.0%) | 16/20 (80.0%) | — |
| `qwen4-35b-a3b-local` | `L4_shell_only` | 16/20 (80.0%) | 16/20 (80.0%) | — |
| `qwen4-35b-a3b-local` | `L5_near_free` | 14/20 (70.0%) | 14/20 (70.0%) | — |

## 6. Per-Task Oracle Routing Upper Bound (`L0`, `L2`, `L4`, `L5`)

| Model | Shared N | Best Static | Oracle Pass | Oracle Δ vs L0 | Oracle Avg Tok (vs L0) | Oracle Cost (vs L0) | Oracle Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `deepseek-v4-flash` | 20 | `L2_no_prompt_rules` (100.0%) | 20/20 (100.0%) | +5.0pp | 362,674 (-35%) | $0.260 (-26%) | L5:7, L2:6, L0:4, L4:3 |
| `deepseek-v4-pro` | 89 | `L2_no_prompt_rules` (52.8%) | 55/89 (61.8%) | +16.9pp | 684,551 (-38%) | $8.209 (-35%) | L5:34, L2:28, L4:16, L0:11 |
| `deepseek-v4.1-flash` | 89 | `L0_full` (61.8%) | 63/89 (70.8%) | +9.0pp | 607,636 (-47%) | $1.750 (-40%) | L5:25, L4:25, L0:20, L2:19 |
| `qwen3-coder-30b-awq` | 20 | `L0_full` (20.0%) | 5/20 (25.0%) | +5.0pp | 210,332 (-57%) | $0.000 (-0%) | L5:9, L4:8, L2:2, L0:1 |
| `qwen4-35b-a3b-local` | 20 | `L4_shell_only` (80.0%) | 18/20 (90.0%) | +15.0pp | 209,442 (-64%) | $0.000 (-0%) | L5:8, L4:7, L2:3, L0:2 |
