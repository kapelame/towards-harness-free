# HarnessRouter Evaluation on Held-Out Terminal-Bench 2.0 Test Split (CUDA A100)

## Overall Held-Out Test Split

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 66 | 59.1% | 0.4409 | 940,735 | $4.3487 | 351.5s | 16.7% | 0 | `{'L0_full': 66}` |
| **Static L2_no_prompt_rules** | 66 | 60.6% | 0.4399 | 1,026,237 | $4.4503 | 279.8s | 24.2% | 0 | `{'L2_no_prompt_rules': 66}` |
| **Static L4_shell_only** | 66 | 60.6% | 0.4492 | 862,731 | $4.4356 | 299.0s | 27.3% | 0 | `{'L4_shell_only': 66}` |
| **Static L5_near_free** | 66 | 50.0% | 0.3968 | 416,105 | $2.2647 | 209.5s | 31.8% | 0 | `{'L5_near_free': 66}` |
| **Zero-Shot Qwen2.5-7B** | 66 | 60.6% | 0.4488 | 958,670 | $4.3130 | 286.2s | 30.3% | 360 | `{'L4_shell_only': 11, 'L2_no_prompt_rules': 51, 'L0_full': 4}` |
| **SFT Qwen2.5-7B** | 66 | 66.7% | 0.5175 | 905,397 | $3.9470 | 321.7s | 25.8% | 687 | `{'L0_full': 46, 'L2_no_prompt_rules': 19, 'L4_shell_only': 1}` |
| **SFT+AA-GRPO Qwen2.5-7B** | 66 | 66.7% | 0.5175 | 905,397 | $3.9470 | 321.7s | 25.8% | 709 | `{'L0_full': 46, 'L2_no_prompt_rules': 19, 'L4_shell_only': 1}` |
| **Oracle Upper Bound** | 66 | 77.3% | 0.6736 | 528,033 | $2.4783 | 225.2s | 100.0% | 0 | `{'L2_no_prompt_rules': 16, 'L4_shell_only': 18, 'L0_full': 11, 'L5_near_free': 21}` |

## Executor Model: `deepseek-v4-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 87.5% | 0.7250 | 366,075 | $0.1010 | 144.0s | 12.5% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 100.0% | 0.8173 | 617,282 | $0.1504 | 128.9s | 62.5% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.7286 | 293,251 | $0.0943 | 88.5s | 12.5% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 75.0% | 0.6099 | 242,532 | $0.0885 | 157.5s | 12.5% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen2.5-7B** | 8 | 100.0% | 0.8208 | 612,098 | $0.1507 | 131.8s | 50.0% | 360 | `{'L4_shell_only': 2, 'L2_no_prompt_rules': 6}` |
| **SFT Qwen2.5-7B** | 8 | 87.5% | 0.7344 | 346,705 | $0.0968 | 144.2s | 37.5% | 687 | `{'L0_full': 6, 'L2_no_prompt_rules': 2}` |
| **SFT+AA-GRPO Qwen2.5-7B** | 8 | 87.5% | 0.7344 | 346,705 | $0.0968 | 144.2s | 37.5% | 709 | `{'L0_full': 6, 'L2_no_prompt_rules': 2}` |
| **Oracle Upper Bound** | 8 | 100.0% | 0.8654 | 310,002 | $0.0881 | 83.8s | 100.0% | 0 | `{'L2_no_prompt_rules': 5, 'L4_shell_only': 1, 'L0_full': 1, 'L5_near_free': 1}` |

## Executor Model: `deepseek-v4-pro`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 40.0% | 0.2500 | 1,060,736 | $3.4439 | 423.1s | 12.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | 0.3439 | 1,189,422 | $3.3840 | 340.6s | 28.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 40.0% | 0.2200 | 1,197,830 | $3.5877 | 383.4s | 16.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 52.0% | 0.4240 | 457,593 | $1.7209 | 231.6s | 44.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen2.5-7B** | 25 | 48.0% | 0.3132 | 1,145,112 | $3.3345 | 348.5s | 40.0% | 360 | `{'L4_shell_only': 4, 'L0_full': 2, 'L2_no_prompt_rules': 19}` |
| **SFT Qwen2.5-7B** | 25 | 52.0% | 0.3811 | 850,212 | $2.9396 | 348.6s | 36.0% | 687 | `{'L0_full': 16, 'L2_no_prompt_rules': 8, 'L4_shell_only': 1}` |
| **SFT+AA-GRPO Qwen2.5-7B** | 25 | 52.0% | 0.3811 | 850,212 | $2.9396 | 348.6s | 36.0% | 709 | `{'L0_full': 16, 'L2_no_prompt_rules': 8, 'L4_shell_only': 1}` |
| **Oracle Upper Bound** | 25 | 64.0% | 0.5495 | 454,020 | $1.7902 | 229.8s | 100.0% | 0 | `{'L4_shell_only': 4, 'L0_full': 3, 'L5_near_free': 11, 'L2_no_prompt_rules': 7}` |

## Executor Model: `deepseek-v4.1-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 68.0% | 0.5300 | 1,143,310 | $0.8038 | 295.6s | 28.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | 0.3420 | 1,259,883 | $0.9159 | 282.6s | 16.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 64.0% | 0.4679 | 941,928 | $0.7536 | 324.3s | 28.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 36.0% | 0.2450 | 526,796 | $0.4553 | 208.9s | 28.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen2.5-7B** | 25 | 52.0% | 0.3514 | 1,130,329 | $0.8278 | 289.9s | 16.0% | 360 | `{'L2_no_prompt_rules': 20, 'L0_full': 2, 'L4_shell_only': 3}` |
| **SFT Qwen2.5-7B** | 25 | 72.0% | 0.5561 | 1,275,274 | $0.9105 | 303.9s | 20.0% | 687 | `{'L0_full': 18, 'L2_no_prompt_rules': 7}` |
| **SFT+AA-GRPO Qwen2.5-7B** | 25 | 72.0% | 0.5561 | 1,275,274 | $0.9105 | 303.9s | 20.0% | 709 | `{'L0_full': 18, 'L2_no_prompt_rules': 7}` |
| **Oracle Upper Bound** | 25 | 80.0% | 0.6861 | 802,193 | $0.6000 | 292.9s | 100.0% | 0 | `{'L5_near_free': 7, 'L2_no_prompt_rules': 4, 'L0_full': 7, 'L4_shell_only': 7}` |

## Executor Model: `qwen4-35b-a3b-local`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 62.5% | 0.4750 | 507,343 | $0.0000 | 509.8s | 0.0% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 75.0% | 0.6683 | 195,098 | $0.0000 | 231.9s | 0.0% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.8276 | 137,534 | $0.0000 | 166.4s | 75.0% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 62.5% | 0.5733 | 114,117 | $0.0000 | 194.5s | 25.0% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen2.5-7B** | 8 | 87.5% | 0.8052 | 186,178 | $0.0000 | 234.3s | 25.0% | 360 | `{'L4_shell_only': 2, 'L2_no_prompt_rules': 6}` |
| **SFT Qwen2.5-7B** | 8 | 75.0% | 0.6063 | 480,679 | $0.0000 | 470.7s | 0.0% | 687 | `{'L0_full': 6, 'L2_no_prompt_rules': 2}` |
| **SFT+AA-GRPO Qwen2.5-7B** | 8 | 75.0% | 0.6063 | 480,679 | $0.0000 | 470.7s | 0.0% | 709 | `{'L0_full': 6, 'L2_no_prompt_rules': 2}` |
| **Oracle Upper Bound** | 8 | 87.5% | 0.8306 | 120,608 | $0.0000 | 141.1s | 100.0% | 0 | `{'L4_shell_only': 6, 'L5_near_free': 2}` |
