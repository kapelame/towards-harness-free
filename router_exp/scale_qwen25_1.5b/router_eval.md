# HarnessRouter Evaluation on Held-Out Terminal-Bench 2.0 Test Split (CUDA A100)

## Overall Held-Out Test Split

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 66 | 59.1% | 0.0909 | 940,735 | $4.3487 | 351.5s | 16.7% | 0 | `{'L0_full': 66}` |
| **Static L2_no_prompt_rules** | 66 | 60.6% | 0.0656 | 1,026,237 | $4.4503 | 279.8s | 25.8% | 0 | `{'L2_no_prompt_rules': 66}` |
| **Static L4_shell_only** | 66 | 60.6% | 0.0857 | 862,731 | $4.4356 | 299.0s | 24.2% | 0 | `{'L4_shell_only': 66}` |
| **Static L5_near_free** | 66 | 50.0% | 0.1479 | 416,105 | $2.2647 | 209.5s | 33.3% | 0 | `{'L5_near_free': 66}` |
| **Zero-Shot Qwen2.5-1.5B** | 66 | 60.6% | 0.0656 | 1,026,089 | $4.4503 | 280.2s | 25.8% | 405 | `{'L2_no_prompt_rules': 65, 'L5_near_free': 1}` |
| **SFT Qwen2.5-1.5B** | 66 | 50.0% | 0.1479 | 416,105 | $2.2647 | 209.5s | 33.3% | 720 | `{'L5_near_free': 66}` |
| **SFT+AA-GRPO Qwen2.5-1.5B** | 66 | 53.0% | 0.0686 | 697,882 | $3.5325 | 258.0s | 28.8% | 736 | `{'L5_near_free': 27, 'L4_shell_only': 8, 'L2_no_prompt_rules': 25, 'L0_full': 6}` |
| **Oracle Upper Bound** | 66 | 75.8% | 0.4389 | 518,757 | $2.2822 | 212.9s | 100.0% | 0 | `{'L2_no_prompt_rules': 17, 'L4_shell_only': 16, 'L0_full': 11, 'L5_near_free': 22}` |

## Executor Model: `deepseek-v4-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 87.5% | 0.3750 | 366,075 | $0.1010 | 144.0s | 12.5% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 100.0% | 0.4035 | 617,282 | $0.1504 | 128.9s | 62.5% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.3935 | 293,251 | $0.0943 | 88.5s | 12.5% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 75.0% | 0.2741 | 242,532 | $0.0885 | 157.5s | 12.5% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen2.5-1.5B** | 8 | 100.0% | 0.4035 | 617,282 | $0.1504 | 128.9s | 62.5% | 405 | `{'L2_no_prompt_rules': 8}` |
| **SFT Qwen2.5-1.5B** | 8 | 75.0% | 0.2741 | 242,532 | $0.0885 | 157.5s | 12.5% | 720 | `{'L5_near_free': 8}` |
| **SFT+AA-GRPO Qwen2.5-1.5B** | 8 | 87.5% | 0.2500 | 575,589 | $0.1508 | 153.4s | 0.0% | 736 | `{'L5_near_free': 3, 'L4_shell_only': 1, 'L2_no_prompt_rules': 3, 'L0_full': 1}` |
| **Oracle Upper Bound** | 8 | 100.0% | 0.5563 | 310,002 | $0.0881 | 83.8s | 100.0% | 0 | `{'L2_no_prompt_rules': 5, 'L4_shell_only': 1, 'L0_full': 1, 'L5_near_free': 1}` |

## Executor Model: `deepseek-v4-pro`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 40.0% | -0.1000 | 1,060,736 | $3.4439 | 423.1s | 12.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | -0.0472 | 1,189,422 | $3.3840 | 340.6s | 28.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 40.0% | -0.1888 | 1,197,830 | $3.5877 | 383.4s | 12.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 52.0% | 0.1954 | 457,593 | $1.7209 | 231.6s | 48.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen2.5-1.5B** | 25 | 52.0% | -0.0472 | 1,189,422 | $3.3840 | 340.6s | 28.0% | 405 | `{'L2_no_prompt_rules': 25}` |
| **SFT Qwen2.5-1.5B** | 25 | 52.0% | 0.1954 | 457,593 | $1.7209 | 231.6s | 48.0% | 720 | `{'L5_near_free': 25}` |
| **SFT+AA-GRPO Qwen2.5-1.5B** | 25 | 44.0% | -0.0267 | 747,295 | $2.6573 | 328.1s | 36.0% | 736 | `{'L5_near_free': 9, 'L0_full': 2, 'L2_no_prompt_rules': 10, 'L4_shell_only': 4}` |
| **Oracle Upper Bound** | 25 | 60.0% | 0.3411 | 419,467 | $1.5886 | 217.4s | 100.0% | 0 | `{'L4_shell_only': 3, 'L0_full': 3, 'L5_near_free': 12, 'L2_no_prompt_rules': 7}` |

## Executor Model: `deepseek-v4.1-flash`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 25 | 68.0% | 0.1800 | 1,143,310 | $0.8038 | 295.6s | 28.0% | 0 | `{'L0_full': 25}` |
| **Static L2_no_prompt_rules** | 25 | 52.0% | -0.0609 | 1,259,883 | $0.9159 | 282.6s | 20.0% | 0 | `{'L2_no_prompt_rules': 25}` |
| **Static L4_shell_only** | 25 | 64.0% | 0.0607 | 941,928 | $0.7536 | 324.3s | 28.0% | 0 | `{'L4_shell_only': 25}` |
| **Static L5_near_free** | 25 | 36.0% | -0.0356 | 526,796 | $0.4553 | 208.9s | 24.0% | 0 | `{'L5_near_free': 25}` |
| **Zero-Shot Qwen2.5-1.5B** | 25 | 52.0% | -0.0609 | 1,259,883 | $0.9159 | 282.6s | 20.0% | 405 | `{'L2_no_prompt_rules': 25}` |
| **SFT Qwen2.5-1.5B** | 25 | 36.0% | -0.0356 | 526,796 | $0.4553 | 208.9s | 24.0% | 720 | `{'L5_near_free': 25}` |
| **SFT+AA-GRPO Qwen2.5-1.5B** | 25 | 48.0% | -0.0037 | 860,730 | $0.7244 | 232.5s | 32.0% | 736 | `{'L5_near_free': 9, 'L0_full': 2, 'L2_no_prompt_rules': 11, 'L4_shell_only': 3}` |
| **Oracle Upper Bound** | 25 | 80.0% | 0.4076 | 811,886 | $0.6055 | 273.6s | 100.0% | 0 | `{'L5_near_free': 6, 'L2_no_prompt_rules': 5, 'L0_full': 7, 'L4_shell_only': 7}` |

## Executor Model: `qwen4-35b-a3b-local`

| Policy | N | Pass (%) | Avg Reward | Avg Tokens | Total Cost ($) | Avg Time (s) | Oracle Match (%) | Router Lat (ms) | Picks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static L0_full** | 8 | 62.5% | 0.1250 | 507,343 | $0.0000 | 509.8s | 0.0% | 0 | `{'L0_full': 8}` |
| **Static L2_no_prompt_rules** | 8 | 75.0% | 0.4753 | 195,098 | $0.0000 | 231.9s | 0.0% | 0 | `{'L2_no_prompt_rules': 8}` |
| **Static L4_shell_only** | 8 | 87.5% | 0.7144 | 137,534 | $0.0000 | 166.4s | 62.5% | 0 | `{'L4_shell_only': 8}` |
| **Static L5_near_free** | 8 | 62.5% | 0.4467 | 114,117 | $0.0000 | 194.5s | 37.5% | 0 | `{'L5_near_free': 8}` |
| **Zero-Shot Qwen2.5-1.5B** | 8 | 75.0% | 0.4758 | 193,875 | $0.0000 | 235.0s | 0.0% | 405 | `{'L5_near_free': 1, 'L2_no_prompt_rules': 7}` |
| **SFT Qwen2.5-1.5B** | 8 | 62.5% | 0.4467 | 114,117 | $0.0000 | 194.5s | 37.5% | 720 | `{'L5_near_free': 8}` |
| **SFT+AA-GRPO Qwen2.5-1.5B** | 8 | 62.5% | 0.4110 | 156,864 | $0.0000 | 223.1s | 25.0% | 736 | `{'L5_near_free': 6, 'L2_no_prompt_rules': 1, 'L0_full': 1}` |
| **Oracle Upper Bound** | 8 | 87.5% | 0.7251 | 121,765 | $0.0000 | 138.5s | 100.0% | 0 | `{'L4_shell_only': 5, 'L5_near_free': 3}` |
