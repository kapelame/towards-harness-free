# 4-Minute Presentation Script + 中文要点提词备注 & 1-Minute Q&A

**Course**: NYU CSCI-GA 3033 — RL for Foundation Models  
**Presenter**: **Xinkai Yuan** (`xy2537@nyu.edu`)  
**Timing**: **4:00 演讲 + 1:00 Q&A**（英文正文约 530 词，正常学术语速约 130 词/分钟）  
**Slides**: `towards_harness_free_slides.pdf`（7 页 16:9 宽屏）

---

## 逐页演讲稿与中文提词卡

### Slide 1 — Title & Hook（`0:00 – 0:20` · 20秒）
> Hi everyone, I'm **Xinkai Yuan**. Today I'm presenting *Towards Harness-Free*, where we study whether frontier coding agents still benefit from heavy hand-engineered harnesses—and show how a 4-billion-parameter local RL router can dynamically choose harness complexity to beat static harnesses live.

**【中文提词备注】**
- **一句话破题**：前沿模型还要不要重型 Harness？→ 用本地 4B 小模型做 RL 动态路由，线上实测直接打赢静态 Harness。
- **动作提示**：快速扫一眼底部 4 张 KPI 卡片，不用念数字，20 秒内直接切到 Slide 2。

---

### Slide 2 — Motivation（`0:20 – 1:00` · 40秒）
> Modern terminal agents wrap LLMs in kilobytes of behavioral rules, 20+ specialized tools, memory compaction, and retry loops. To test whether this helps or hurts, we ran a controlled ablation of DeepSeek Harness across all 89 tasks of Terminal-Bench 2.0—1,112 trials across five models.
>
> Our headline finding is an **18 percentage-point opposite-sign phase transition**: removing the exact same 3 KB prompt rules *boosts* `DeepSeek-V4-Pro` by **+7.9 points** and cuts latency by 54 seconds, while *hurting* `DeepSeek-V4.1-Flash` by **-10.1 points**. Clearly, no static harness is optimal—and per-task Oracle routing unlocks up to **+16.9 points** at **35% lower cost**.

**【中文提词备注】**
- **核心钩子（指着左图交叉点）**：**18.0 pp 反向交叉相变**！同一份 3KB 规则删掉后：
  - `V4-Pro` 反而 **+7.9 pp**、提速 **54 秒**（重规则束缚强推理模型）；
  - `V4.1-Flash` 暴跌 **-10.1 pp**（轻量模型仍依赖显式规则）。
- **落脚点**：不存在万能静态 Harness → 单模型内部做 Oracle 动态路由都能提 **+16.9 pp** 且省 **35% 费用** → 引出我们的 RL 路由器。

---

### Slide 3 — Prior Work（`1:00 – 1:30` · 30秒）
> Prior work falls into three silos. SWE-agent and OpenHands evaluate monolithic model-plus-harness black boxes without single-runtime component ablations. FrugalGPT and RouteLLM route single-turn queries across *models*, trading accuracy for cost. And standard GRPO relies on Monte-Carlo rollouts, which suffer high variance over tiny discrete action spaces.
>
> We bridge all three: ablating one runtime cleanly, routing across *harness complexity* to improve both accuracy and cost, and eliminating rollout variance with exact all-action GRPO.

**【中文提词备注】**
- **三块前人工作一句话对比（从上往下扫表格）**：
  1. **SWE-agent / OpenHands**：黑盒整体评测，没在单一运行时里逐层拆解；
  2. **FrugalGPT / RouteLLM**：跨**模型**路由（牺牲一点精度换省钱），我们是固定模型、跨 **Harness 复杂度**路由（**精度和省钱同时提升**）；
  3. **标准 GRPO**：蒙特卡洛采样方差大 → 我们用 **Exact All-Action GRPO** 零方差求解。

---

### Slide 4 — Method: HarnessRouter & Exact `AA-GRPO`（`1:30 – 2:20` · 50秒 · 最核心一页！）
> Here is our architecture. Given a task prompt and target executor, a compact local Qwen router selects one of four harness levels—`L0` Full, `L2` No-Rules, `L4` Shell-Only, or `L5` Near-Free—in under one second before launching the container.
>
> Because we have exact verified execution outcomes across all 4 actions, instead of sampling noisy rollouts, **Exact `AA-GRPO`** computes exact policy log-probabilities over all $G=4$ counterfactuals simultaneously with zero-variance group advantages, KL anchoring to LoRA SFT, and entropy regularization.
>
> Crucially, we discovered a **fast-crash reward-hacking pathology**: under a `0.50` efficiency penalty, `0`-token `L5` crashes out-scored slow passing `L2` runs, collapsing `Qwen3-4B` to `L5` 63 out of 66 times. Rebalancing to an **Accuracy-First `λ=0.15`** objective guarantees every pass dominates every fail, jumping pass rate by **+16.7 points**.

**【中文提词备注】**
- **结构三步讲法（顺着流程图从左到右）**：
  1. **输入输出**：输入 `(任务Prompt, 执行模型)` → 本地 Qwen `<1s` 选 `{L0, L2, L4, L5}`；
  2. **算法亮点（RL课老师最爱听！）**：`|A|=4` 离散动作空间 + 全部反事实真值已知 → **Exact AA-GRPO 同时算全部 4 个动作的精确 log-prob，零采样方差** + KL 约束防偏移 + 熵正则防坍缩；
  3. **Reward Hacking 故事（高光加分点！）**：`λ=0.50` 时 `L5` 秒崩（0 token, R≈0）居然比慢但做对的 `L2` 分高 → 路由器学坏，63/66 全选 `L5`；改成 **Accuracy-First `λ=0.15`**（保证任何 Pass > 任何 Fail），通过率瞬间拉升 **+16.7 pp**！

---

### Slide 5 — Experiments I: Mechanistic Evidence（`2:20 – 2:55` · 35秒）
> Log auditing reveals *why* static harnesses fail. At `L0`, frontier models use only **11 to 14%** of 22 exposed tools, issuing over 80% raw `bash` calls; stripping tools triggers spontaneous shell self-scaffolding. Meanwhile, `L5` collapses almost entirely from unretried transport drops jumping from **1% to 38%**—proving lightweight retry plumbing, not prompt rules, is the irreducible harness floor.
>
> On paired Leave-One-Out ablations, stripping rules while keeping orchestration tools traps `V4-Flash` at **-15 points** and **+60% tokens**, whereas removing both jointly hits **100%**.

**【中文提词备注】**
- **左图两个数字**：22 个工具只用 **11–14%**（80%+ 全是 `bash`）；`L5` 崩盘是因为**网络断连无重试从 1% 暴涨到 38%** → **真正不可简化的底层是轻量重试管道，不是 3KB 规则**。
- **右图一句话**：`V4-Flash` 单删规则不删编排工具会掉 **-15 pp / +60% token**（语义陷阱），一起删反而 **100%**。

---

### Slide 6 — Experiments II: Held-Out Pareto & Scaling Law（`2:55 – 3:30` · 35秒）
> Evaluating five router scales from `0.5B` to `7B` on a strictly zero-leakage 25-task held-out split, we observe a sharp capability threshold at **4B parameters**. Pure LoRA SFT collapses to predicting `L2` 62 of 66 times at `59.1%`.
>
> **Exact `AA-GRPO` on `Qwen3-4B`** breaks collapse cleanly and achieves **strict Pareto dominance** over every static baseline, zero-shot, SFT, and even `7B` on efficiency: **66.7% pass rate (`+7.6 pp`)**, **-20.4% tokens**, **-11.7% API cost**, and **-16.7% latency**.

**【中文提词备注】**
- **先强调严谨性**：89 题按 `task_id` 严格切分（54/10/25），**0% 跨模型任务泄漏**。
- **指着左图橙色箭头**：纯 SFT 坍缩到 62/66 全选 `L2`（59.1%）；**Exact AA-GRPO** 把 `Qwen3-4B` 一把拉向左上角帕累托最优：**66.7%（+7.6 pp）**，同时 **-20.4% Token / -11.7% 费用 / -16.7% 耗时**，且 4B 是明显能力相变门槛（效率反超 7B）。

---

### Slide 7 — Experiments III: Live DeepSeek Verification & Takeaway（`3:30 – 4:00` · 30秒）
> Finally, we ran 50 completely fresh **live end-to-end DeepSeek trials** with zero simulation. On `DeepSeek-V4-Pro`, our live router strictly dominates `L0_full` on every single metric: **+4.0 points pass rate**, **-15.6% tokens**, **-18.5% API cost**, and **-11.9% wall-clock time**.
>
> Live testing on rule-dependent `V4.1-Flash` still saves tokens and cost but reveals single-seed live variance when routed off `L0`, pointing directly to CVaR risk-averse `AA-GRPO` as our next step. Thank you—happy to take questions!

**【中文提词备注】**
- **指着右图全绿柱子（零模拟真枪实弹）**：真实线上 `DeepSeek-V4-Pro`（25 个全新测试题）**四项指标全面占优**：`+4.0 pp` 通过率、`-15.6%` Token、`-18.5%` 费用、`-11.9%` 耗时！
- **坦诚讲局限加科研分**：线上 `V4.1-Flash` 省钱提速但有单次随机波动（20/25 离开 `L0`）→ 下一步做 **CVaR 风险厌恶 AA-GRPO + 执行器安全先验**。
- **收尾**：微笑致谢，留 1 分钟 Q&A！

---

## 1-Minute Q&A 高频问题速答卡（每题控制在 15–20 秒）

1. **Q: Why does Exact `AA-GRPO` beat standard Monte-Carlo GRPO here?**  
   - **中文记忆点**：动作空间只有 4 个且反事实奖励全已知 → 枚举精确期望 = **零采样方差**，不漏掉稀缺的 `L4/L5` 最优解。  
   - *EN*: Because $|\mathcal{A}|=4$ and our counterfactual table gives exact verified rewards for all four modes, summing exact log-probabilities gives zero rollout variance and avoids missing rare winning modes like `L4` and `L5`.

2. **Q: Why did `Qwen3-4B` beat `Qwen2.5-Coder-7B` on tokens and Oracle match?**  
   - **中文记忆点**：两者通过率同为 66.7%，但 7B 在 SFT 阶段已经严重偏向 `L0`（46/66），熵太低限制了 RL 探索；`Qwen3-4B` 学到了均衡的四档分配（11/34/16/5），比 7B 省 **17.3%** Token。  
   - *EN*: Both hit 66.7% pass, but 7B SFT already over-committed to `L0` (46/66), leaving low entropy for exploration. `Qwen3-4B` learned a balanced 4-mode policy (`11/34/16/5`), cutting tokens by 17.3% versus 7B.

3. **Q: Is there any task leakage between train and test splits across executor models?**  
   - **中文记忆点**：完全零泄漏！先按 89 个独立 `task_id` 切分（54/10/25），再展开到各模型，25 个测试题任何模型训练阶段都没见过。  
   - *EN*: Zero leakage. We partitioned strictly by unique Terminal-Bench `task_id` (54/10/25) before expanding across executors, so none of the 25 test tasks ever appeared in training or validation for any model.

4. **Q: Why did live `DeepSeek-V4.1-Flash` drop from `68%` offline to `52%` live?**  
   - **中文记忆点**：路由器给 Flash 和 Pro 选了几乎相同的比例（20/25 离开了 `L0`），但 Flash 在 `L2` 有 `-10.1 pp` 负斜率且对 `L5` 断连敏感；加入多 seed 方差惩罚（CVaR）和执行器 `L0` 安全先验即可解决。  
   - *EN*: The router sent 20 of 25 Flash tasks off `L0` (nearly identical to Pro), exposing a rule-dependent executor (`-10.1 pp` at `L2`) to single-seed variance and transport drops. Adding executor-conditioned priors and CVaR variance penalties directly fixes this.

5. **Q: How is this different from RouteLLM or FrugalGPT?**  
   - **中文记忆点**：他们是跨**模型**路由（便宜模型换低成本，精度通常持平或略降）；我们是固定模型、跨 **Harness 复杂度**路由，**精度和效率双提升**，且完全正交可叠加。  
   - *EN*: They route across *models* to trade accuracy for cost. We fix the model and route *harness complexity*, improving both accuracy and efficiency simultaneously—completely orthogonal and composable with model routing.

6. **Q: How do you know `L5` collapsed from transport retries rather than missing memory compaction?**  
   - **中文记忆点**：看我们的 `LOO_no_memory_mgmt` 对照组！只关 memory compaction 但保留 retry 时，`V4-Pro` 涨了 +10 pp（80→90%），`V4-Flash` 保持 95% 零掉点，直接证伪了 compaction 主因，锁定是 `maxRetries=0` 导致的 44 次断连崩溃。  
   - *EN*: Our `LOO_no_memory_mgmt` ablation disabled compaction while keeping retries: `V4-Pro` actually gained +10 pp (80%→90%) and `V4-Flash` held steady at 95%. That isolates `maxRetries=0`—which caused 44 transport drops on Flash—as the true cause.
