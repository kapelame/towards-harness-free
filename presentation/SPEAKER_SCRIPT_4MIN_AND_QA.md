# 4-Minute Final Project Presentation Script & 1-Minute Q&A Guide

**Course**: NYU CSCI-GA 3033 — RL for Foundation Models  
**Timing**: **4:00 presentation + 1:00 Q&A** (~530 spoken words @ ~132 WPM)  
**Slides**: [towards_harness_free_slides.pdf](file:///Users/kape/towards-harness-free/presentation/towards_harness_free_slides.pdf) (7 slides, 16:9 widescreen)

---

## Timed Word-for-Word Script

### Slide 1 — Title & Hook (`0:00 – 0:20`, ~40 words)
> Hi everyone, I'm Xinyu Yang. Today I'm presenting *Towards Harness-Free*, where we study whether frontier coding agents still benefit from heavy hand-engineered harnesses—and show how a 4-billion-parameter local RL router can dynamically choose harness complexity to beat static harnesses live.

### Slide 2 — Motivation (`0:20 – 1:00`, ~95 words)
> Modern terminal agents wrap LLMs in kilobytes of behavioral rules, 20+ specialized tools, memory compaction, and retry loops. To test whether this helps or hurts, we ran a controlled ablation of DeepSeek Harness across all 89 tasks of Terminal-Bench 2.0—1,112 trials across five models.
>
> Our headline finding is an **18 percentage-point opposite-sign phase transition**: removing the exact same 3 KB prompt rules *boosts* `DeepSeek-V4-Pro` by **+7.9 points** and cuts latency by 54 seconds, while *hurting* `DeepSeek-V4.1-Flash` by **-10.1 points**. Clearly, no static harness is optimal—and per-task Oracle routing unlocks up to **+16.9 points** at **35% lower cost**.

### Slide 3 — Prior Work (`1:00 – 1:30`, ~70 words)
> Prior work falls into three silos. SWE-agent and OpenHands evaluate monolithic model-plus-harness black boxes without single-runtime component ablations. FrugalGPT and RouteLLM route single-turn queries across *models*, trading accuracy for cost. And standard GRPO relies on Monte-Carlo rollouts, which suffer high variance over tiny discrete action spaces.
>
> We bridge all three: ablating one runtime cleanly, routing across *harness complexity* to improve both accuracy and cost, and eliminating rollout variance with exact all-action GRPO.

### Slide 4 — Method: HarnessRouter & Exact `AA-GRPO` (`1:30 – 2:20`, ~115 words)
> Here is our architecture. Given a task prompt and target executor, a compact local Qwen router selects one of four harness levels—`L0` Full, `L2` No-Rules, `L4` Shell-Only, or `L5` Near-Free—in under one second before launching the container.
>
> Because we have exact verified execution outcomes across all 4 actions, instead of sampling noisy rollouts, **Exact `AA-GRPO`** computes exact policy log-probabilities over all $G=4$ counterfactuals simultaneously with zero-variance group advantages, KL anchoring to LoRA SFT, and entropy regularization.
>
> Crucially, we discovered a **fast-crash reward-hacking pathology**: under a `0.50` efficiency penalty, `0`-token `L5` crashes out-scored slow passing `L2` runs, collapsing `Qwen3-4B` to `L5` 63 out of 66 times. Rebalancing to an **Accuracy-First `λ=0.15`** objective guarantees every pass dominates every fail, jumping pass rate by **+16.7 points**.

### Slide 5 — Experiments I: Mechanistic Evidence (`2:20 – 2:55`, ~80 words)
> Log auditing reveals *why* static harnesses fail. At `L0`, frontier models use only **11 to 14%** of 22 exposed tools, issuing over 80% raw `bash` calls; stripping tools triggers spontaneous shell self-scaffolding. Meanwhile, `L5` collapses almost entirely from unretried transport drops jumping from **1% to 38%**—proving lightweight retry plumbing, not prompt rules, is the irreducible harness floor.
>
> On paired Leave-One-Out ablations, stripping rules while keeping orchestration tools traps `V4-Flash` at **-15 points** and **+60% tokens**, whereas removing both jointly hits **100%**.

### Slide 6 — Experiments II: Held-Out Scaling & Pareto Frontier (`2:55 – 3:30`, ~75 words)
> Evaluating five router scales from `0.5B` to `7B` on a strictly zero-leakage 25-task held-out split, we observe a sharp capability threshold at **4B parameters**. Pure LoRA SFT collapses to predicting `L2` 62 of 66 times at `59.1%`.
>
> **Exact `AA-GRPO` on `Qwen3-4B`** breaks collapse cleanly and achieves **strict Pareto dominance** over every static baseline, zero-shot, SFT, and even `7B` on efficiency: **66.7% pass rate (`+7.6 pp`)**, **-20.4% tokens**, **-11.7% API cost**, and **-16.7% latency**.

### Slide 7 — Experiments III: Live DeepSeek Verification & Takeaway (`3:30 – 4:00`, ~65 words)
> Finally, we ran 50 completely fresh **live end-to-end DeepSeek trials** with zero simulation. On `DeepSeek-V4-Pro`, our live router strictly dominates `L0_full` on every single metric: **+4.0 points pass rate**, **-15.6% tokens**, **-18.5% API cost**, and **-11.9% wall-clock time**.
>
> Live testing on rule-dependent `V4.1-Flash` still saves tokens and cost but reveals single-seed live variance when routed off `L0`, pointing directly to CVaR risk-averse `AA-GRPO` as our next step. Thank you—happy to take questions!

---

## Anticipated 1-Minute Q&A Cheat Sheet

1. **Q: Why does Exact `AA-GRPO` beat standard Monte-Carlo GRPO here?**  
   *A:* Because $|\mathcal{A}|=4$ is small and our counterfactual benchmark gives exact verified rewards for all 4 actions on every training prompt, summing the exact policy gradient over all 4 actions gives **zero rollout-sampling variance** and prevents the router from missing rare winning modes like `L4` and `L5`.

2. **Q: Why did `Qwen3-4B` beat `Qwen2.5-Coder-7B` on tokens and Oracle match?**  
   *A:* Both hit `66.7%` pass rate, but `Qwen2.5-Coder-7B` SFT already leaned heavily on `L0` (`46/66`), leaving less entropy for `AA-GRPO` exploration; `Qwen3-4B`'s stronger reasoning pretraining let `AA-GRPO` discover a much more balanced 4-mode policy (`11/34/16/5`), cutting tokens by `-17.3%` relative to `7B`.

3. **Q: Is there any task leakage between train and test splits across different executor models?**  
   *A:* Zero. We split strictly by unique Terminal-Bench 2.0 `task_id` (`54 train / 10 valid / 25 test`) *before* expanding across executor models, so none of the 25 test tasks were ever seen during training or validation for any executor.

4. **Q: Why did live `DeepSeek-V4.1-Flash` drop from `68%` offline to `52%` live?**  
   *A:* Our router used nearly the same mode mix for Flash (`5/12/6/2`) as Pro (`5/13/6/1`), routing 20/25 Flash tasks off `L0`. Because `V4.1-Flash` has a `-10.1 pp` negative slope at `L2` and high `L5` transport-drop risk, single-seed live runs suffered stochastic flips. Adding executor-conditioned safety priors and multi-seed CVaR variance penalties directly addresses this.

5. **Q: How does this differ from RouteLLM / FrugalGPT?**  
   *A:* They route *between different LLMs* (trading accuracy for cost). We hold the LLM fixed and route *harness complexity*, which simultaneously improves **both** pass rate and cost—orthogonal and directly composable with model routing.

6. **Q: What happens if `L5` keeps retries enabled (`L4` without compaction)?**  
   *A:* Our Core-20 `LOO_no_memory_mgmt` ablation tested removing compaction while keeping retries: `V4-Pro` jumped `+10 pp` (`80% → 90%`) and `V4-Flash` stayed at `95%` (0 drop!), confirming that transport retry—not memory compaction—is what causes the `L5` cliff.
