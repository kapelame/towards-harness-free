# HarnessRouter Evaluation on Held-Out Terminal-Bench 2.0 Test Split (CUDA A100)

## Overall Held-Out Test Split

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 66 | 59.1% | 0.4409 | 940,735 | $4.3487 | 351.5s | 16.7% | 0 | `{'L0_full': 66}` |
| **Static L2_no_prompt_rules** | 66 | 60.6% | 0.4399 | 1,026,237 | $4.4503 | 279.8s | 24.2% | 0 | `{'L2_no_prompt_rules': 66}` |
| **Static L4_shell_only** | 66 | 60.6% | 0.4492 | 862,731 | $4.4356 | 299.0s | 27.3% | 0 | `{'L4_shell_only': 66}` |
| **Static L5_near_free** | 66 | 50.0% | 0.3968 | 416,105 | $2.2647 | 209.5s | 31.8% | 0 | `{'L5_near_free': 66}` |
| **Zero-Shot Qwen3-4B** | 66 | 59.1% | 0.4252 | 1,002,373 | $4.3739 | 281.9s | 24.2% | 561 | `{'L2_no_prompt_rules': 64, 'L0_full': 2}` |
| **SFT Qwen3-4B** | 66 | 59.1% | 0.4228 | 1,010,856 | $4.3788 | 291.8s | 22.7% | 1078 | `{'L2_no_prompt_rules': 62, 'L0_full': 4}` |
| **SFT+AA-GRPO Qwen3-4B** | 66 | 66.7% | 0.5236 | 748,621 | $3.8418 | 292.7s | 37.9% | 1032 | `{'L5_near_free': 5, 'L2_no_prompt_rules': 34, 'L0_full': 11, 'L4_shell_only': 16}` |
| **Oracle Upper Bound** | 66 | 77.3% | 0.6736 | 528,033 | $2.4783 | 225.2s | 100.0% | 0 | `{'L2_no_prompt_rules': 16, 'L4_shell_only': 18, 'L0_full': 11, 'L5_near_free': 21}` |

## Executor Model: `deepseek-v4-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 87.5% | 0.7250 | 366,075 | $0.1010 | 144.0s | 12.5% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 100.0% | 0.8173 | 617,282 | $0.1504 | 128.9s | 62.5% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.7286 | 293,251 | $0.0943 | 88.5s | 12.5% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 75.0% | 0.6099 | 242,532 | $0.0885 | 157.5s | 12.5% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen3-4B** | 8 | 100.0% | 0.8173 | 617,282 | $0.1504 | 128.9s | 62.5% | 561 | `{'L2_no_prompt_rules': 8}` |
| **SFT Qwen3-4B** | 8 | 100.0% | 0.8108 | 661,056 | $0.1553 | 161.0s | 50.0% | 1078 | `{'L2_no_prompt_rules': 7, 'L0_full': 1}` |
| **SFT+AA-GRPO Qwen3-4B** | 8 | 100.0% | 0.8316 | 474,248 | $0.1204 | 121.2s | 37.5% | 1032 | `{'L5_near_free': 1, 'L2_no_prompt_rules': 4, 'L0_full': 1, 'L4_shell_only': 2}` |
| **Oracle Upper Bound** | 8 | 100.0% | 0.8654 | 310,002 | $0.0881 | 83.8s | 100.0% | 0 | `{'L2_no_prompt_rules': 5, 'L4_shell_only': 1, 'L0_full': 1, 'L5_near_free': 1}` |

## Executor Model: `deepseek-v4-pro`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 40.0% | 0.2500 | 1,060,736 | $3.4439 | 423.1s | 12.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | 0.3439 | 1,189,422 | $3.3840 | 340.6s | 28.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 40.0% | 0.2200 | 1,197,830 | $3.5877 | 383.4s | 16.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 52.0% | 0.4240 | 457,593 | $1.7209 | 231.6s | 44.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen3-4B** | 25 | 52.0% | 0.3487 | 1,112,194 | $3.2939 | 340.6s | 32.0% | 561 | `{'L2_no_prompt_rules': 24, 'L0_full': 1}` |
| **SFT Qwen3-4B** | 25 | 52.0% | 0.3487 | 1,112,194 | $3.2939 | 340.6s | 32.0% | 1078 | `{'L2_no_prompt_rules': 24, 'L0_full': 1}` |
| **SFT+AA-GRPO Qwen3-4B** | 25 | 48.0% | 0.3271 | 917,370 | $3.0377 | 370.0s | 40.0% | 1032 | `{'L5_near_free': 1, 'L0_full': 5, 'L2_no_prompt_rules': 13, 'L4_shell_only': 6}` |
| **Oracle Upper Bound** | 25 | 64.0% | 0.5495 | 454,020 | $1.7902 | 229.8s | 100.0% | 0 | `{'L4_shell_only': 4, 'L0_full': 3, 'L5_near_free': 11, 'L2_no_prompt_rules': 7}` |

## Executor Model: `deepseek-v4.1-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 68.0% | 0.5300 | 1,143,310 | $0.8038 | 295.6s | 28.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | 0.3420 | 1,259,883 | $0.9159 | 282.6s | 16.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 64.0% | 0.4679 | 941,928 | $0.7536 | 324.3s | 28.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 36.0% | 0.2450 | 526,796 | $0.4553 | 208.9s | 28.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen3-4B** | 25 | 48.0% | 0.2984 | 1,274,109 | $0.9296 | 288.2s | 12.0% | 561 | `{'L2_no_prompt_rules': 24, 'L0_full': 1}` |
| **SFT Qwen3-4B** | 25 | 48.0% | 0.2984 | 1,274,109 | $0.9296 | 288.2s | 12.0% | 1078 | `{'L2_no_prompt_rules': 24, 'L0_full': 1}` |
| **SFT+AA-GRPO Qwen3-4B** | 25 | 68.0% | 0.5312 | 850,643 | $0.6837 | 290.7s | 44.0% | 1032 | `{'L5_near_free': 2, 'L0_full': 5, 'L2_no_prompt_rules': 12, 'L4_shell_only': 6}` |
| **Oracle Upper Bound** | 25 | 80.0% | 0.6861 | 802,193 | $0.6000 | 292.9s | 100.0% | 0 | `{'L5_near_free': 7, 'L2_no_prompt_rules': 4, 'L0_full': 7, 'L4_shell_only': 7}` |

## Executor Model: `qwen4-35b-a3b-local`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 62.5% | 0.4750 | 507,343 | $0.0000 | 509.8s | 0.0% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 75.0% | 0.6683 | 195,098 | $0.0000 | 231.9s | 0.0% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.8276 | 137,534 | $0.0000 | 166.4s | 75.0% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 62.5% | 0.5733 | 114,117 | $0.0000 | 194.5s | 25.0% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen3-4B** | 8 | 75.0% | 0.6683 | 195,098 | $0.0000 | 231.9s | 0.0% | 561 | `{'L2_no_prompt_rules': 8}` |
| **SFT Qwen3-4B** | 8 | 75.0% | 0.6552 | 221,314 | $0.0000 | 281.4s | 0.0% | 1078 | `{'L0_full': 1, 'L2_no_prompt_rules': 7}` |
| **SFT+AA-GRPO Qwen3-4B** | 8 | 87.5% | 0.8057 | 176,835 | $0.0000 | 228.6s | 12.5% | 1032 | `{'L5_near_free': 1, 'L2_no_prompt_rules': 5, 'L4_shell_only': 2}` |
| **Oracle Upper Bound** | 8 | 87.5% | 0.8306 | 120,608 | $0.0000 | 141.1s | 100.0% | 0 | `{'L4_shell_only': 6, 'L5_near_free': 2}` |
